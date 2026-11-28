"""
Pure JAX geometry kernel and cost function.
"""
from lucida.geometry.projective import _tilt
from .backend import jax, jnp, jit
from .priors import PriorInfo
from .layout import ParameterLayout


_eps = 1e-5
_tiny = 1e-12


def _jax_rotation_matrix(rvec):
    """Pure JAX Rodrigues formula."""
    theta_sq = jnp.sum(rvec ** 2, axis=-1, keepdims=True)
    theta = jnp.sqrt(theta_sq)

    kx, ky, kz = rvec[..., 0], rvec[..., 1], rvec[..., 2]
    zeros = jnp.zeros_like(kx)

    K = jnp.stack([
        jnp.stack([zeros, -kz, ky], axis=-1),
        jnp.stack([kz, zeros, -kx], axis=-1),
        jnp.stack([-ky, kx, zeros], axis=-1),
    ], axis=-2)

    I = jnp.eye(3)

    use_taylor = theta_sq < 1e-6
    # Taylor expansion for small angles to maintain gradient flow
    a_taylor = 1.0 - theta_sq / 6.0
    b_taylor = 0.5 - theta_sq / 24.0

    theta_safe = jnp.maximum(theta, 1e-12)
    a_normal = jnp.sin(theta_safe) / theta_safe
    b_normal = (1.0 - jnp.cos(theta_safe)) / (theta_safe ** 2)

    a = jnp.where(use_taylor, a_taylor, a_normal)
    b = jnp.where(use_taylor, b_taylor, b_normal)

    return I + a[..., None] * K + b[..., None] * (K @ K)


def _jax_compose_transform(rvec, tvec):
    """Pure JAX T mat (..., 4, 4) composition."""
    R = _jax_rotation_matrix(rvec)
    t = tvec[..., None]
    top = jnp.concatenate([R, t], axis=-1)
    bottom = jnp.broadcast_to(jnp.array([0., 0., 0., 1.]), top.shape[:-2] + (1, 4))
    return jnp.concatenate([top, bottom], axis=-2)


def _jax_distort(points_norm, D, model_idx):
    """Pure JAX application of distortion to normalised coordinates."""

    if model_idx not in (4, 5, 8, 12, 14, 99):
        raise ValueError(f"Distortion model with {model_idx} coefficients is not supported by the bundle adjustment.")

    x, y = points_norm[..., 0], points_norm[..., 1]
    r2 = x * x + y * y
    r = jnp.sqrt(r2 + _tiny)

    k1, k2 = D[..., 0], D[..., 1]
    p1, p2 = D[..., 2], D[..., 3]

    out_x, out_y = x, y

    # Models
    if model_idx == 4:  # Simple
        radial = 1.0 + k1 * r2 + k2 * r2 * r2
        out_x = x * radial
        out_y = y * radial

    elif model_idx == 5:  # Standard (k1, k2, p1, p2, k3)
        k3 = D[..., 4]
        radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        out_x = x * radial
        out_y = y * radial

    elif model_idx in (8, 12, 14):  # Rational, thin prism, tilted (rational radial part)
        k3, k4, k5, k6 = D[..., 4], D[..., 5], D[..., 6], D[..., 7]
        num = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        den = 1.0 + k4 * r2 + k5 * r2 * r2 + k6 * r2 * r2 * r2
        radial = num / (den + _tiny)
        out_x = x * radial
        out_y = y * radial

    elif model_idx == 99:  # Fisheye (mapped from string 'fisheye' in spec)
        theta = jnp.arctan(r)
        theta2 = theta * theta
        k1, k2, k3, k4 = D[..., 0], D[..., 1], D[..., 2], D[..., 3]
        scale = theta * (1.0 + k1 * theta2 + k2 * theta2 * theta2 + k3 * theta2 ** 3 + k4 * theta2 ** 4)
        factor = jnp.where(r < _tiny, 1.0, scale / r)
        return points_norm * factor[..., None]

    # Tangential
    if model_idx in [4, 5, 8, 12, 14]:
        xy = x * y
        x2 = x * x
        y2 = y * y
        dx = 2.0 * p1 * xy + p2 * (r2 + 2.0 * x2)
        dy = 2.0 * p2 * xy + p1 * (r2 + 2.0 * y2)
        out_x = out_x + dx
        out_y = out_y + dy

    # Thin prism (thin prism and tilted)
    if model_idx in (12, 14):
        s1, s2, s3, s4 = D[..., 8], D[..., 9], D[..., 10], D[..., 11]
        out_x = out_x + s1 * r2 + s2 * r2 * r2
        out_y = out_y + s3 * r2 + s4 * r2 * r2

    distorted = jnp.stack([out_x, out_y], axis=-1)

    # Tilted sensor: projection of distorted point through the tilt
    if model_idx == 14:
        distorted = _tilt(distorted, D[..., 12:13], D[..., 13:14], xp=jnp)

    return distorted


def _jax_project(points3d, T_w2c, K, D, dist_model_idx):
    """
    Pure JAX projection.
    Returns:
        uv: Projected 2D coordinates
        z_depth: The actual Z depth in camera frame (for barrier loss)
    """
    R = T_w2c[..., :3, :3]
    t = T_w2c[..., :3, 3]

    Xc = jnp.einsum('...ij,...nj->...ni', R, points3d) + t[..., None, :]

    z = Xc[..., 2]

    # Important: We avoid division by zero, but we do *not* clamp strictly to 1.0
    # We allow the math to proceed (even if negative) so gradients exist,
    # and rely on the cost function to heavily penalize negative Z values
    z_safe = jnp.where(jnp.abs(z) < _tiny, _tiny, z)

    xy_norm = Xc[..., :2] / z_safe[..., None]

    if dist_model_idx > 0:
        D_b = D[..., None, :]
        xy_dist = _jax_distort(xy_norm, D_b, dist_model_idx)
    else:
        xy_dist = xy_norm

    fx, fy = K[..., 0, 0], K[..., 1, 1]
    cx, cy = K[..., 0, 2], K[..., 1, 2]

    fx, fy = fx[..., None], fy[..., None]
    cx, cy = cx[..., None], cy[..., None]

    u = xy_dist[..., 0] * fx + cx
    v = xy_dist[..., 1] * fy + cy

    # returns the actual Z for the cost function to inspect
    return jnp.stack([u, v], axis=-1), z


def _jax_residual_weights(points2d, visibility_mask, K, edge_weight=0.5, edge_falloff=2.0):
    """
    Pure JAX computation of weights for BA residuals, based on points visibility mask,
    radial distance from principal point (downweight edges) and view count weighting
    to trust multi-view features more.

    Radial weight = 1 at the principal point
    Radial weight = edge_weight at the corners
    With:
        w = 1 / (1 + (1 / edge_weight - 1) * (d / d_max) ** edge_falloff)
    (larger edge_falloff -> weight drops closer to the corners)
    """
    cx = K[:, 0, 2][:, None, None]
    cy = K[:, 1, 2][:, None, None]

    # Replace nans with 0 before computing radial weights
    # (nans points will be masked out by visibility_mask anyway)
    points2d_safe = jnp.nan_to_num(points2d, nan=0.0)

    # Radial weighting
    dist_sq = jnp.square(points2d_safe[..., 0] - cx) + jnp.square(points2d_safe[..., 1] - cy)
    dist = jnp.sqrt(dist_sq)
    max_dist = jnp.sqrt(jnp.square(cx) + jnp.square(cy)) + 1e-8
    radial_weight = 1.0 / (1.0 + (1.0 / edge_weight - 1.0) * (dist / max_dist) ** edge_falloff)

    # View count weighting
    # visibility_mask is (C, P, N) or (C, N), sum across cameras
    nb_views = jnp.sum(visibility_mask, axis=0)

    # Broadcast back to (C, P, N)
    # (nb_views / (1 + nb_views)) scales from ~0.5 (2 views) to ~1.0 (all views)
    if visibility_mask.ndim == 3:  # need to handle the shapes depending on if P exists
        view_weight = nb_views[None, :, :]
    else:
        view_weight = nb_views[None, :]

    # Sigmoidal scaling for view count
    view_weight_factor = view_weight / (1.0 + view_weight)

    # Combine
    weights = visibility_mask.astype(jnp.float32) * radial_weight * view_weight_factor
    return weights


jax_residual_weights = jit(_jax_residual_weights)


def cost_function(
        params,
        fixed_params,
        image_points,
        points_weights,
        layout: ParameterLayout,
        prior_info: PriorInfo
    ):
    """
    Pure JAX. Computes weighted residuals using the JAX geometry kernels and covariance-based priors.
    """

    K, D, camera_rvecs, camera_tvecs, object_points, object_rvecs, object_tvecs = layout.unpack(params, fixed_params)

    if prior_info.points_mean is not None:
        held = prior_info.points_std <= 0     # e.g. a board's z: it stays a plane
        object_points = jnp.where(held, prior_info.points_mean, object_points)

    all_residuals = []

    dist_model = layout.dist_model_idx

    T_c2w = _jax_compose_transform(camera_rvecs, camera_tvecs)

    # Invert
    R_c2w = T_c2w[..., :3, :3]
    t_c2w = T_c2w[..., :3, 3]
    R_w2c = jnp.swapaxes(R_c2w, -1, -2)
    t_w2c = -jnp.einsum('...ij,...j->...i', R_w2c, t_c2w)

    T_w2c = jnp.concatenate([R_w2c, t_w2c[..., None]], axis=-1)
    bottom = jnp.broadcast_to(jnp.array([0., 0., 0., 1.]), T_w2c.shape[:-2] + (1, 4))
    T_w2c = jnp.concatenate([T_w2c, bottom], axis=-2)

    # Project
    if not layout.fix_object_poses:
        # Rigid object workflow: Points(N, 3) transformed by Poses(P, 4, 4) to world
        T_o2w = _jax_compose_transform(object_rvecs, object_tvecs)

        T_total = jnp.matmul(T_w2c[:, None, ...], T_o2w[None, :, ...])

        C, P = T_total.shape[:2]
        T_flat = T_total.reshape(C * P, 4, 4)

        # K and D also need broadcasting
        K_flat = jnp.repeat(K, P, axis=0)  # (C*P, 3, 3)
        D_flat = jnp.repeat(D, P, axis=0)

        reproj_flat, z_flat = _jax_project(object_points, T_flat, K_flat, D_flat, dist_model)

        # reshape back
        reproj = reproj_flat.reshape(C, P, -1, 2)
        z_depths = z_flat.reshape(C, P, -1)

    else:
        # Scaffolding / Non-rigid object workflow: object_points is (P*N, 3) or just (N, 3) shared
        # This path assumes object_points matches structure directly (world coordinates)
        pts_reshaped = object_points.reshape(layout.nb_frames, layout.nb_points, 3)

        reproj, z_depths = _jax_project(
            pts_reshaped[None, ...],
            T_w2c[:, None, ...],
            K[:, None, ...],
            D[:, None, ...],
            dist_model
        )

    # Reprojection residuals
    diff = reproj - image_points

    valid_mask = z_depths > _eps

    # If point is not visible, we zero it out here *but* we add the barrier cost below
    w_reproj = jnp.where(valid_mask, points_weights, 0.0)

    res = diff * w_reproj[..., None]
    all_residuals.append(res.ravel())

    # Depth barrier
    # If Z < near_plane, add a cost (near_plane - Z): this pushes points in front of the camera
    depth_violation = jnp.maximum(0.0, fixed_params['near_plane'] - z_depths)

    # Weight this heavily so the optimizer prioritizes validity over pixel error
    depth_penalty = depth_violation * fixed_params['depth_weight'] * points_weights

    # We only care about this for points that *should* be visible
    # (points_weights already contains the visibility mask from inputs)
    all_residuals.append(depth_penalty.ravel())

    if not layout.silent:
        # ──────────────────────────────────────────────────────────────────────────────
        # DEBUG: Print RMS Errors
        # ──────────────────────────────────────────────────────────────────────────────
        # Mask and count
        mask = w_reproj > 0
        N = jnp.maximum(jnp.sum(mask), 1.0)

        # Squared Euclidean distance per point
        # (zero out invalid points immediately so they don't affect sums)
        sq_dist_per_point = jnp.sum(jnp.square(diff), axis=-1) * mask

        # Component RMS: sqrt( Sum(dx^2 + dy^2) / 2N )
        total_sse = jnp.sum(sq_dist_per_point)
        comp_rms = jnp.sqrt(total_sse / (2.0 * N))

        # MRE: Sum( sqrt(dx^2 + dy^2) ) / N
        # Note: sqrt(0) is 0, so invalid points add nothing to the sum
        mre = jnp.sum(jnp.sqrt(sq_dist_per_point)) / N

        jax.debug.print("Component RMS: {x:.3f} px, MRE: {y:.3f} px", x=comp_rms, y=mre)
        # ──────────────────────────────────────────────────────────────────────────────

    # Priors with covariance matrices (SRIM)

    # Extrinsics
    if prior_info.extrinsics_srim is not None:
        optim_indices = jnp.array(layout.optim_cams, dtype=jnp.int32)

        # Current extrinsics for optimizable cameras: (nb_optim_cams, 6)
        current_extr = jnp.concatenate([camera_rvecs[optim_indices], camera_tvecs[optim_indices]], axis=-1)

        # Deviation from prior mean
        delta = current_extr - prior_info.extrinsics_mean

        # Apply SRIM: residual = SRIM @ delta for each camera
        # extrinsics_srim is (nb_optim_cams, 6, 6), delta is (nb_optim_cams, 6)
        extr_residuals = jnp.einsum('cij,cj->ci', prior_info.extrinsics_srim, delta)
        all_residuals.append(extr_residuals.ravel())

    # Intrinsics
    if prior_info.intrinsics_srim is not None:
        # Extract current intrinsics as vector matching the mean format
        current_intr = layout.intrinsics_vector(K[:layout.nb_sets], D[:layout.nb_sets], xp=jnp)

        # Deviation from prior mean
        delta = current_intr - prior_info.intrinsics_mean

        # Apply SRIM: residual = SRIM @ delta for each intrinsics set
        # intrinsics_srim is (nb_sets, dim, dim), delta is (nb_sets, dim)
        intr_residuals = jnp.einsum('sij,sj->si', prior_info.intrinsics_srim, delta)
        all_residuals.append(intr_residuals.ravel())

    # Object points
    if prior_info.points_mean is not None:
        all_residuals.append(((object_points - prior_info.points_mean) / jnp.where(held, 1.0, prior_info.points_std)).ravel())

    return jnp.concatenate(all_residuals)
