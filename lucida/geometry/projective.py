"""
Coordinate spaces:
    - Distorted pixels (dist): Raw sensor output with lens distortion
    - Undistorted pixels (px): Pixels without distortion, intrinsics applied
    - Normalised (norm): Dimensionless (x/z, y/z), no intrinsics or distortion
    - Camera 3D (cam): 3D points in camera frame
    - World 3D (world): 3D points in world frame
"""

from functools import partial
from typing import Tuple, Union, Optional
from .backend import xp, jit, lax, _tiny, align_batch_dims
from .ops import homogenize, dehomogenize, skew_symmetric, safe_det
from .transforms import invert_intrinsics


@jit
def px_to_norm(
        points_px: xp.ndarray,
        K: xp.ndarray
) -> xp.ndarray:
    """
    Convert undistorted pixel coordinates to normalised camera coordinates.
    Normalised coordinates lie on the z=1 plane: (x_norm, y_norm) = ((u - cx)/fx, (v - cy)/fy)

    Args:
        points_px: Undistorted pixel coordinates (..., 2)
        K: Camera intrinsics matrix (..., 3, 3)

    Returns:
        Normalised coordinates (..., 2)
    """
    target_ndim = points_px.ndim - 1
    K = align_batch_dims(target_ndim, K, data_dims=2)

    f = xp.stack([K[..., 0, 0], K[..., 1, 1]], axis=-1)
    c = K[..., :2, 2]

    return (points_px - c) / (f + _tiny)


@jit
def norm_to_px(
        points_norm: xp.ndarray,
        K: xp.ndarray
) -> xp.ndarray:
    """
    Convert normalised camera coordinates to undistorted pixel coordinates.

    Args:
        points_norm: Normalised coordinates (..., 2)
        K: Camera intrinsics matrix (..., 3, 3)

    Returns:
        Undistorted pixel coordinates (..., 2)
    """
    target_ndim = points_norm.ndim - 1
    K = align_batch_dims(target_ndim, K, data_dims=2)

    f = xp.stack([K[..., 0, 0], K[..., 1, 1]], axis=-1)
    c = K[..., :2, 2]

    return points_norm * f + c


@jit
def cam_to_norm(
        points_cam: xp.ndarray
) -> xp.ndarray:
    """
    Project 3D camera-frame points to normalised 2D coordinates via perspective division.
    Points behind the camera (z <= 0) are set to NaN.

    Args:
        points_cam: 3D points in camera frame (..., 3)

    Returns:
        Normalised 2D coordinates (..., 2)
    """
    z = points_cam[..., 2]
    is_valid = z > 1e-4

    z_safe = xp.where(is_valid, z, 1.0)
    xy_norm = points_cam[..., :2] / z_safe[..., None]

    return xp.where(is_valid[..., None], xy_norm, xp.nan)


@jit
def world_to_cam(
        points_world: xp.ndarray,
        T_w2c: xp.ndarray
) -> xp.ndarray:
    """
    Transform 3D points from world frame to camera frame.

    Args:
        points_world: 3D points in world coordinates (..., 3)
        T_w2c: World-to-camera transform (..., 4, 4)

    Returns:
        3D points in camera frame (..., 3)
    """
    target_ndim = points_world.ndim - 1
    T_w2c = align_batch_dims(target_ndim, T_w2c, data_dims=2)

    R = T_w2c[..., :3, :3]
    t = T_w2c[..., :3, 3]

    return xp.einsum('...ij,...j->...i', R, points_world) + t


@jit
def world_to_norm(
        points_world: xp.ndarray,
        T_w2c: xp.ndarray
) -> xp.ndarray:
    """
    Transform and project world points to normalised 2D coordinates.
    Points behind the camera are NaN.

    Args:
        points_world: 3D points in world coordinates (..., 3)
        T_w2c: World-to-camera transform (..., 4, 4)

    Returns:
        Normalized 2D coordinates (..., 2)
    """
    points_cam = world_to_cam(points_world, T_w2c)
    return cam_to_norm(points_cam)


@jit
def px_to_ray(
        points_px: xp.ndarray,
        K: xp.ndarray
) -> xp.ndarray:
    """
    Convert undistorted pixel coordinates to unit ray directions in camera frame.

    Args:
        points_px: Undistorted pixel coordinates (..., 2)
        K: Camera intrinsics matrix (..., 3, 3)

    Returns:
        Unit direction vectors in camera frame (..., 3)
    """
    xy_norm = px_to_norm(points_px, K)
    dirs_unscaled = homogenize(xy_norm)  # (x, y, 1)
    norm = xp.linalg.norm(dirs_unscaled, axis=-1, keepdims=True)
    return dirs_unscaled / (norm + _tiny)


@jit
def norm_to_ray(
        points_norm: xp.ndarray
) -> xp.ndarray:
    """
    Convert normalised coordinates to unit ray directions in camera frame.

    Args:
        points_norm: Normalised coordinates (..., 2)

    Returns:
        Unit direction vectors in camera frame (..., 3)
    """
    dirs_unscaled = homogenize(points_norm)  # (x, y, 1)
    norm = xp.linalg.norm(dirs_unscaled, axis=-1, keepdims=True)
    return dirs_unscaled / (norm + _tiny)


@partial(jit, static_argnames=['distortion_model'])
def apply_distortion(
        points_norm: xp.ndarray,
        D: xp.ndarray,
        distortion_model: str = 'standard'
) -> xp.ndarray:
    """
    Apply lens distortion to normalised coordinates.

    This operates entirely in normalised space (no intrinsics involved).

    Args:
        points_norm: Undistorted normalised coordinates (..., 2)
        D: Distortion coefficients (..., N)
        distortion_model: 'none', 'simple', 'standard', 'rational', 'thinprism', 'tilted', 'fisheye'

    Returns:
        Distorted normalised coordinates (..., 2)
    """
    if distortion_model == 'none':
        return points_norm

    req_len = {
        'simple': 4,        # k1, k2, p1, p2
        'fisheye': 4,       # k1, k2, k3, k4
        'standard': 5,      # k1, k2, p1, p2, k3
        'rational': 8,      # k1, k2, p1, p2, k3, k4, k5, k6
        'thinprism': 12,    # k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4
        'tilted': 14        # k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4, tauX, tauY
    }.get(distortion_model, 5)

    if D.shape[-1] < req_len:
        D = xp.pad(D, [(0, 0)] * (D.ndim - 1) + [(0, req_len - D.shape[-1])])

    D = align_batch_dims(points_norm.ndim - 1, D, data_dims=1)

    # Fisheye (Kannala-Brandt) uses theta-based model
    if distortion_model == 'fisheye':
        k1, k2, k3, k4 = D[..., 0:1], D[..., 1:2], D[..., 2:3], D[..., 3:4]

        r2 = xp.sum(xp.square(points_norm), axis=-1, keepdims=True)
        r = xp.sqrt(r2)
        theta = xp.arctan(r)
        theta2 = theta * theta
        theta4 = theta2 * theta2
        theta6 = theta4 * theta2
        theta8 = theta4 * theta4

        scale = 1.0 + k1 * theta2 + k2 * theta4 + k3 * theta6 + k4 * theta8
        theta_dist = theta * scale

        safe_r = xp.where(r < _tiny, 1.0, r)
        factor = xp.where(r < _tiny, 1.0, theta_dist / safe_r)

        return points_norm * factor

    coords = points_norm

    # Standard coefficients
    k1, k2 = D[..., 0:1], D[..., 1:2]
    p1, p2 = D[..., 2:3], D[..., 3:4]

    r2 = xp.sum(xp.square(points_norm), axis=-1, keepdims=True)
    r4 = r2 * r2
    r6 = r4 * r2

    # Radial component
    if distortion_model == 'simple':
        radial = 1.0 + k1 * r2 + k2 * r4
    elif distortion_model in ('rational', 'thinprism', 'tilted'):
        k3 = D[..., 4:5]
        k4, k5, k6 = D[..., 5:6], D[..., 6:7], D[..., 7:8]
        num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
        den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
        safe_den = xp.where(xp.abs(den) < _tiny, 1.0, den)
        radial = num / safe_den
    else:  # standard
        k3 = D[..., 4:5]
        radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6

    # Tangential
    x, y = coords[..., 0:1], coords[..., 1:2]
    xy = x * y
    x2, y2 = x * x, y * y

    dx = 2.0 * p1 * xy + p2 * (r2 + 2.0 * x2)
    dy = 2.0 * p2 * xy + p1 * (r2 + 2.0 * y2)
    tangential = xp.concatenate([dx, dy], axis=-1)

    # Thin prism (also part of tilted model)
    if distortion_model in ('thinprism', 'tilted'):
        s1, s2 = D[..., 8:9], D[..., 9:10]
        s3, s4 = D[..., 10:11], D[..., 11:12]
        prism_x = s1 * r2 + s2 * r4
        prism_y = s3 * r2 + s4 * r4

        tangential = tangential + xp.concatenate([prism_x, prism_y], axis=-1)

    distorted = coords * radial + tangential

    # Tilted sensor (Scheimpflug): project the distorted point through the tilt (same as OpenCV)
    if distortion_model == 'tilted':
        distorted = _tilt(distorted, D[..., 12:13], D[..., 13:14])

    return distorted


def _tilt(points, tau_x, tau_y, xp=xp):
    """
    Equivalent to OpenCV's tilt projection (computeTiltProjectionMatrix):
        R = Ry(tau_y) @ Rx(tau_x)
        then [[R22, 0, -R02], [0, R22, -R12], [0, 0, 1]] @ R applied to (x, y, 1) and dehomogenised.
    """
    cx, sx = xp.cos(tau_x), xp.sin(tau_x)
    cy, sy = xp.cos(tau_y), xp.sin(tau_y)
    x, y = points[..., 0:1], points[..., 1:2]

    v0 = cy * x + sy * sx * y - sy * cx
    v1 = cx * y + sx
    v2 = sy * x - cy * sx * y + cy * cx

    r22, r02, r12 = cy * cx, -sy * cx, sx
    w0 = r22 * v0 - r02 * v2
    w1 = r22 * v1 - r12 * v2

    safe_v2 = xp.where(xp.abs(v2) < _tiny, 1.0, v2)
    return xp.concatenate([w0 / safe_v2, w1 / safe_v2], axis=-1)


def _distortion_jacobian(
        points_norm: xp.ndarray,
        D: xp.ndarray,
        distortion_model: str,
        distorted: Optional[xp.ndarray] = None
) -> xp.ndarray:
    """
    Jacobian of apply_distortion at points_norm (forward differences, for every model).

    Returns:
        J (..., 2, 2), with J[..., i, j] = d distorted_i / d x_j
    """
    if distorted is None:
        distorted = apply_distortion(points_norm, D, distortion_model)

    h = float(xp.finfo(points_norm.dtype).eps) ** 0.5 * xp.maximum(1.0, xp.linalg.norm(points_norm, axis=-1, keepdims=True))
    columns = [
        (apply_distortion(points_norm + h * e, D, distortion_model) - distorted) / h
            for e in xp.eye(2, dtype=points_norm.dtype)
    ]

    return xp.stack(columns, axis=-1)


@partial(jit, static_argnames=['distortion_model', 'max_iters', 'tol'])
def remove_distortion(
        points_norm_dist: xp.ndarray,
        D: xp.ndarray,
        distortion_model: str = 'standard',
        max_iters: int = 20,
        tol: float = 1e-6
) -> xp.ndarray:
    """
    Remove lens distortion from normalised coordinates (damped Newton iteration, per point).
    This operates in normalised space.

    Uninvertible points, and any that do not converge, are returned as NaN.

    A solution counts if its residual is within tol and the model is not folded there (positive Jacobian determinant).

    Only the main branch (centre to first fold) is solved: the first guess inverts the radial part in 1D, and points
    that cross the fold are dropped.

    Args:
        points_norm_dist: Distorted normalised coordinates (..., 2)
        D: Distortion coefficients (..., N)
        distortion_model: Distortion model string
        max_iters: Maximum iterations for the solver
        tol: Convergence tolerance in normalised units (floored by float precision)

    Returns:
        Undistorted normalised coordinates (..., 2), NaN where the model cannot be inverted
    """

    if distortion_model == 'none' or points_norm_dist.size == 0:
        return points_norm_dist

    dtype = points_norm_dist.dtype

    eps = float(xp.finfo(dtype).eps)
    tol = max(float(tol), 50.0 * eps)

    # Iterate further than tol: model is flat near the fold
    # (so a residual of tol can still mean a much larger error on the undistorted point)
    target = max(1e-3 * tol, 50.0 * eps)

    identity = xp.eye(2, dtype=dtype)

    # First guess: radial part of the model, inverted in 1D by tables (per lens)
    radial = D
    if distortion_model != 'fisheye':
        radial = D * xp.asarray([i not in (2, 3, 8, 9, 10, 11, 12, 13) for i in range(D.shape[-1])], dtype=D.dtype)
    radial = align_batch_dims(points_norm_dist.ndim - 1, radial, data_dims=1)[..., None, :]     # (..., 1, N)

    S, M = 2048, 512
    r = xp.tan(xp.linspace(0.0, 0.499 * xp.pi, S, dtype=dtype))
    rho_s = apply_distortion(xp.stack([r, xp.zeros_like(r)], axis=-1), radial, distortion_model)[..., 0]  # (..., S)

    # Main branch: up to first sample where the (distorted) radius stops growing
    rising = xp.diff(rho_s, axis=-1) > 0
    last = xp.where(xp.all(rising, axis=-1), S - 1, xp.argmin(rising, axis=-1))[..., None]
    rho_max = xp.take_along_axis(rho_s, last, axis=-1)                                   # (..., 1)
    rho_s = xp.where(xp.arange(S) <= last, rho_s, rho_max)

    # Inverse over the radii the points need
    rho = xp.linalg.norm(points_norm_dist, axis=-1, keepdims=True)
    top = xp.minimum(rho_max, xp.nanmax(rho))
    rho_j = top * xp.linspace(0.0, 1.0, M, dtype=dtype)                                  # (..., M)

    k = xp.clip(xp.sum(rho_s[..., None, :] < rho_j[..., :, None], axis=-1), 1, S - 1)
    lo, hi = xp.take_along_axis(rho_s, k - 1, axis=-1), xp.take_along_axis(rho_s, k, axis=-1)
    r_j = r[k - 1] + (rho_j - lo) / xp.maximum(hi - lo, _tiny) * (r[k] - r[k - 1])

    u = rho / xp.maximum(top, _tiny) * (M - 1)
    j = xp.clip(xp.floor(xp.nan_to_num(u)), 0, M - 2).astype(xp.int32)
    table = xp.broadcast_to(r_j, xp.broadcast_shapes(u.shape[:-1], r_j.shape[:-1]) + (M,))
    r0, r1 = xp.take_along_axis(table, j, axis=-1), xp.take_along_axis(table, j + 1, axis=-1)
    r_start = xp.where(rho > rho_max, r[xp.maximum(last - 1, 0)], r0 + (u - j) * (r1 - r0))
    ratio = xp.where(rho > _tiny, r_start / xp.maximum(rho, _tiny), 1.0)

    def cond_fun(state):
        i, _, max_err = state
        return (i < max_iters) & (max_err > target)

    def body_fun(state):
        i, guess, _ = state
        distorted = apply_distortion(guess, D, distortion_model)
        error = distorted - points_norm_dist
        J = _distortion_jacobian(guess, D, distortion_model, distorted)

        # Newton step J^-1 @ error: where the model is folded (det <= 0) Newton would go the wrong way,
        # so solve against identity instead
        d = safe_det(J)
        folded = ~(d > _tiny)[..., None, None]
        step = xp.linalg.solve(xp.where(folded, identity, J), error[..., None])[..., 0]

        # Damping: a step is at most a fraction of current radius (+ a floor near the centre)
        max_len = 0.5 * xp.linalg.norm(guess, axis=-1, keepdims=True) + 0.05
        step = step * xp.minimum(1.0, max_len / xp.maximum(xp.linalg.norm(step, axis=-1, keepdims=True), _tiny))

        max_err = xp.max(xp.where(xp.isfinite(error), xp.abs(error), 0.0))

        # Started on main branch but clearly past the fold: point has left main branch
        return i + 1, xp.where((d < 0.0)[..., None], xp.nan, guess - step), max_err

    _, result, _ = lax.while_loop(cond_fun, body_fun, (0, points_norm_dist * ratio, xp.array(1e9, dtype=dtype)))

    # Keep converged and invertible only
    distorted = apply_distortion(result, D, distortion_model)
    converged = xp.linalg.norm(distorted - points_norm_dist, axis=-1) <= tol
    unfolded = safe_det(_distortion_jacobian(result, D, distortion_model, distorted)) > 0.0
    valid = converged & unfolded & xp.all(xp.isfinite(result), axis=-1)

    return xp.where(valid[..., None], result, xp.nan)


@partial(jit, static_argnames=['distortion_model'])
def undistort_points(
        points_dist: xp.ndarray,
        K: xp.ndarray,
        D: xp.ndarray,
        distortion_model: str = 'standard',
        K_new: Optional[xp.ndarray] = None
) -> xp.ndarray:
    """
    Convert distorted pixel coordinates to undistorted pixel coordinates.

    Args:
        points_dist: Distorted pixel coordinates (..., 2)
        K: Original camera intrinsics (..., 3, 3)
        D: Distortion coefficients (..., N)
        distortion_model: Distortion model string
        K_new: Optional new intrinsics for output. If None, uses K.

    Returns:
        Undistorted pixel coordinates (..., 2)
    """
    # dist_px -> norm (remove K from distorted)
    norm_dist = px_to_norm(points_dist, K)

    # norm_dist -> norm_undist (iterative)
    norm_undist = remove_distortion(norm_dist, D, distortion_model)

    # norm -> px (apply K or K_new)
    K_out = K if K_new is None else K_new
    return norm_to_px(norm_undist, K_out)


@partial(jit, static_argnames=['distortion_model'])
def undistort_to_norm(
        points_dist: xp.ndarray,
        K: xp.ndarray,
        D: xp.ndarray,
        distortion_model: str = 'standard'
) -> xp.ndarray:
    """
    Convert distorted pixel coordinates to undistorted normalised coordinates.

    Args:
        points_dist: Distorted pixel coordinates (..., 2)
        K: Camera intrinsics (..., 3, 3)
        D: Distortion coefficients (..., N)
        distortion_model: Distortion model string

    Returns:
        Undistorted normalised coordinates (..., 2)
    """
    norm_dist = px_to_norm(points_dist, K)
    return remove_distortion(norm_dist, D, distortion_model)


def uninvertible_image_fraction(
        K: xp.ndarray,
        D: xp.ndarray,
        image_size_wh,
        distortion_model: str = 'standard',
        samples_per_side: int = 32
) -> xp.ndarray:
    """
    Fraction of the image border that can't be undistorted: non-zero
    when the distortion model folds over inside the image.
     
    Pixels beyond the fold have no valid ray, so no valid undistortion.

    Args:
        K: Camera intrinsics (3, 3) or (C, 3, 3)
        D: Distortion coefficients (N,) or (C, N)
        image_size_wh: (w, h), or (C, 2)
        distortion_model: Distortion model string
        samples_per_side: Points sampled along each side of the image

    Returns:
        Fraction in [0, 1], () or (C,)
    """

    K = xp.asarray(K)
    single = K.ndim == 2
    K = xp.atleast_3d(K) if not single else K[None]
    D = xp.asarray(D).reshape(K.shape[0], -1)
    sizes = xp.broadcast_to(xp.asarray(image_size_wh, dtype=K.dtype).reshape(-1, 2), (K.shape[0], 2))

    t = xp.linspace(0.0, 1.0, samples_per_side)
    unit = xp.concatenate([xp.stack([t, xp.zeros_like(t)], -1), xp.stack([t, xp.ones_like(t)], -1),
                           xp.stack([xp.zeros_like(t), t], -1), xp.stack([xp.ones_like(t), t], -1)])   # (4S, 2)
    pixels = unit[None] * (sizes[:, None, :] - 1.0)                                                       # (C, 4S, 2)

    norm = undistort_to_norm(pixels, K[:, None], D[:, None], distortion_model)
    frac = xp.mean(xp.any(~xp.isfinite(norm), axis=-1).astype(K.dtype), axis=-1)

    return frac[0] if single else frac


@partial(jit, static_argnames=['distortion_model'])
def project_full(
        points_world: xp.ndarray,
        T_w2c: xp.ndarray,
        K: xp.ndarray,
        D: xp.ndarray,
        distortion_model: str = 'standard'
) -> xp.ndarray:
    """
    Full projection from world coordinates to distorted pixel coordinates.

    Args:
        points_world: 3D points in world coordinates (..., 3)
        T_w2c: World-to-camera transform (..., 4, 4)
        K: Camera intrinsics (..., 3, 3)
        D: Distortion coefficients (..., N)
        distortion_model: Distortion model string

    Returns:
        Distorted pixel coordinates (..., 2). Invalid points are NaN.
    """
    # world -> norm (transform + perspective division)
    points_norm = world_to_norm(points_world, T_w2c)

    # norm -> norm_dist
    points_norm_dist = apply_distortion(points_norm, D, distortion_model)

    # norm_dist -> dist_px
    return norm_to_px(points_norm_dist, K)


@jit
def homography_jacobian(
        H: xp.ndarray,
        points: xp.ndarray
) -> xp.ndarray:
    """
    Jacobian of a homography at points (its local affine part).

    Args:
        H: Homographies (..., 3, 3)
        points: 2D points (..., 2)

    Returns:
        d(mapped point) / d(point) (..., 2, 2)
    """
    p = (H @ homogenize(points)[..., None])[..., 0]
    u = dehomogenize(p)
    return (H[..., :2, :2] - u[..., :, None] * H[..., 2:3, :2]) / p[..., 2:3, None]


@jit
def project_linear(
        points_world: xp.ndarray,
        T_w2c: xp.ndarray,
        K: xp.ndarray
) -> xp.ndarray:
    """
    Linear projection from world coordinates to undistorted pixel coordinates.

    Args:
        points_world: 3D points in world coordinates (..., 3)
        T_w2c: World-to-camera transform (..., 4, 4)
        K: Camera intrinsics (..., 3, 3)

    Returns:
        Undistorted pixel coordinates (..., 2). Invalid points are NaN.
    """
    points_norm = world_to_norm(points_world, T_w2c)
    return norm_to_px(points_norm, K)


@partial(jit, static_argnames=['distortion_model'])
def unproject(
        points_px: xp.ndarray,
        depth: Union[float, xp.ndarray],
        K: xp.ndarray,
        T_c2w: xp.ndarray,
        D: Optional[xp.ndarray] = None,
        distortion_model: str = 'standard'
) -> xp.ndarray:
    """
    Back-project 2D points to 3D world coordinates at given depth.

    If D is provided, assumes input is distorted pixels and undistorts first.
    Otherwise, assumes input is undistorted pixels.

    Args:
        points_px: Pixel coordinates (..., 2). Distorted if D provided, else undistorted.
        depth: Depth value(s) in camera frame. Scalar or (...,)
        K: Camera intrinsics (..., 3, 3)
        T_c2w: Camera-to-world transform (..., 4, 4)
        D: Optional distortion coefficients for undistortion
        distortion_model: Distortion model string

    Returns:
        3D points in world coordinates (..., 3)
    """
    target_ndim = points_px.ndim - 1

    K = align_batch_dims(target_ndim, K, data_dims=2)
    T_c2w = align_batch_dims(target_ndim, T_c2w, data_dims=2)

    depth_arr = xp.asarray(depth)
    if depth_arr.ndim > 0:
        depth_arr = align_batch_dims(target_ndim, depth_arr, data_dims=0)

    # Get normalised coordinates
    if D is not None:
        points_norm = undistort_to_norm(points_px, K, D, distortion_model)
    else:
        points_norm = px_to_norm(points_px, K)

    # Scale by depth to get camera-frame 3D
    points_cam = homogenize(points_norm)  # (x, y, 1)
    if depth_arr.ndim == 0:
        points_cam = points_cam * depth_arr
    else:
        points_cam = points_cam * depth_arr[..., None]

    # Transform to world frame
    points_cam_h = homogenize(points_cam)
    points_world = xp.einsum('...ij,...j->...i', T_c2w[..., :3, :], points_cam_h)

    return points_world


def project_to_views(
        points_world: xp.ndarray,
        T_w2c: xp.ndarray,
        K: xp.ndarray,
        D: xp.ndarray,
        distortion_model: str = 'standard'
) -> xp.ndarray:
    """
    Project world points (N, 3) to C different camera views.

    Args:
        points_world: Points in world coordinates (N, 3)
        T_w2c: World-to-camera transforms (C, 4, 4)
        K: Camera intrinsics (C, 3, 3)
        D: Distortion coefficients (C, D)
        distortion_model: Distortion model string

    Returns:
        Distorted pixel coordinates (C, N, 2)
    """
    pts_exp = points_world[None, ...]   # (1, N, 3)
    T_exp = T_w2c[:, None, :, :]        # (C, 1, 4, 4)
    return project_full(pts_exp, T_exp, K, D, distortion_model)


def project_to_views_multi(
        points_world: xp.ndarray,
        T_w2c: xp.ndarray,
        K: xp.ndarray,
        D: xp.ndarray,
        distortion_model: str = 'standard'
) -> xp.ndarray:
    """
    Project P temporal snapshots of N points into C camera views.

    Args:
        points_world: Points in world coordinates (P, N, 3) or (N, 3)
        T_w2c: World-to-camera transforms (C, 4, 4)
        K: Camera intrinsics (C, 3, 3)
        D: Distortion coefficients (C, D)
        distortion_model: Distortion model string

    Returns:
        Distorted pixel coordinates (C, P, N, 2)
    """
    if points_world.ndim == 2:
        pts_exp = points_world[None, None, ...]  # (1, 1, N, 3)
    else:
        pts_exp = points_world[None, ...]         # (1, P, N, 3)

    T_exp = T_w2c[:, None, None, :, :]  # (C, 1, 1, 4, 4)
    K_exp = K[:, None, None, :, :]
    D_exp = D[:, None, None, :]

    return project_full(pts_exp, T_exp, K_exp, D_exp, distortion_model)


@partial(jit, static_argnames=['distortion_model'])
def project_object(
        object_points: xp.ndarray,
        T_w2c: xp.ndarray,
        T_o2w: xp.ndarray,
        K: xp.ndarray,
        D: xp.ndarray,
        distortion_model: str = 'standard'
) -> xp.ndarray:
    """
    Project object-frame points through object pose to camera view.
    Composes T_o2c = T_w2c @ T_o2w then projects.

    Args:
        object_points: Points in object coordinates (..., 3)
        T_w2c: World-to-camera transform (..., 4, 4)
        T_o2w: Object-to-world transform (..., 4, 4)
        K: Camera intrinsics (..., 3, 3)
        D: Distortion coefficients (..., D)
        distortion_model: Distortion model string

    Returns:
        Distorted pixel coordinates (..., 2)
    """
    target_dim = object_points.ndim - 1
    T_w2c = align_batch_dims(target_dim, T_w2c, 2)
    T_o2w = align_batch_dims(target_dim, T_o2w, 2)

    T_o2c = T_w2c @ T_o2w
    return project_full(object_points, T_o2c, K, D, distortion_model)


def project_object_to_views(
        object_points: xp.ndarray,
        T_w2c: xp.ndarray,
        T_o2w: xp.ndarray,
        K: xp.ndarray,
        D: xp.ndarray,
        distortion_model: str = 'standard'
) -> xp.ndarray:
    """
    Project N object points through P poses into C cameras.

    Args:
        object_points: Points in object coordinates (N, 3)
        T_w2c: Camera poses (C, 4, 4)
        T_o2w: Object poses (P, 4, 4)
        K: Camera intrinsics (C, 3, 3)
        D: Distortion coefficients (C, D)
        distortion_model: Distortion model string

    Returns:
        Distorted pixel coordinates (C, P, N, 2)
    """
    # (C, 1, 4, 4) @ (1, P, 4, 4) → (C, P, 4, 4)
    T_w2c_exp = T_w2c[:, None, :, :]
    T_o2w_exp = T_o2w[None, :, :, :]
    T_net = T_w2c_exp @ T_o2w_exp

    # Expand for points
    pts_exp = object_points[None, None, :, :]  # (1, 1, N, 3)
    T_exp = T_net[:, :, None, :, :]            # (C, P, 1, 4, 4)

    K_exp = K[:, None, None, :, :] if K.ndim == 3 else K
    D_exp = D[:, None, None, :] if D.ndim == 2 else D

    return project_full(pts_exp, T_exp, K_exp, D_exp, distortion_model)


@partial(jit, static_argnames=['lambda_reg'])
def triangulate_linear(
        points_norm: xp.ndarray,
        T_w2c: xp.ndarray,
        weights: Optional[xp.ndarray] = None,
        lambda_reg: float = 0.0
) -> xp.ndarray:
    """
    Triangulate 3D points from normalised 2D observations using linear SVD.

    Args:
        points_norm: Normalised 2D observations (C, ..., 2)
        T_w2c: World-to-camera transforms (C, 4, 4)
        weights: Optional confidence weights (C, ...)
        lambda_reg: Tikhonov regularization term

    Returns:
        Triangulated 3D points in world frame (..., 3)
    """

    # Build extrinsics-only "projection" matrices [R|t] for normalised coords
    # P_norm = [R | t] maps world points to normalised camera coords (before K)
    P_norm = T_w2c[:, :3, :]  # (C, 3, 4)

    return _triangulate_core(points_norm, P_norm, weights, lambda_reg)


@partial(jit, static_argnames=['lambda_reg'])
def triangulate_from_pixels(
        points_px: xp.ndarray,
        P: xp.ndarray,
        weights: Optional[xp.ndarray] = None,
        lambda_reg: float = 0.0
) -> xp.ndarray:
    """
    Triangulate 3D points from undistorted pixel observations using linear SVD.
    To be used with pixel coordinates and full projection matrices P = K @ [R|t].

    Args:
        points_px: Undistorted pixel observations (C, ..., 2)
        P: Full projection matrices K @ [R|t] (C, 3, 4)
        weights: Optional confidence weights (C, ...)
        lambda_reg: Tikhonov regularization term

    Returns:
        Triangulated 3D points in world frame (..., 3)
    """
    return _triangulate_core(points_px, P, weights, lambda_reg)


@partial(jit, static_argnames=['lambda_reg'])
def _triangulate_core(
        points2d: xp.ndarray,
        P: xp.ndarray,
        weights: Optional[xp.ndarray] = None,
        lambda_reg: float = 0.0
) -> xp.ndarray:
    """
    Core triangulation using Direct Linear Transform. DLT minimises an algebraic error,
    which weighs the cameras by their distance to the points. This matters if the cameras
    are at very different distances from the points.

    The input coordinates and projection matrices must be consistent:
    - Normalised coords with P = [R|t]
    - Pixel coords with P = K @ [R|t]

    Args:
        points2d: 2D observations (C, ..., 2)
        P: Projection matrices (C, 3, 4)
        weights: Optional confidence weights (C, ...)
        lambda_reg: Tikhonov regularization term

    Returns:
        Triangulated 3D points (..., 3)
    """
    C = points2d.shape[0]
    original_shape = points2d.shape[1:-1]

    pts_flat = points2d.reshape(C, -1, 2)
    valid_observations = xp.isfinite(pts_flat[..., 0])

    u = xp.where(valid_observations, pts_flat[..., 0], 0.0)
    v = xp.where(valid_observations, pts_flat[..., 1], 0.0)

    if weights is None:
        w = valid_observations.astype(pts_flat.dtype)
    else:
        w_flat = xp.asarray(weights).reshape(C, -1)
        w = xp.where(valid_observations, w_flat, 0.0)

    # view count: if a weight is 0.0, it is treated it as not observed
    n_obs = xp.sum((w > _tiny).astype(xp.float32), axis=0)

    P0 = P[:, None, 0, :]
    P1 = P[:, None, 1, :]
    P2 = P[:, None, 2, :]

    u_exp = u[..., None]
    v_exp = v[..., None]
    w_exp = w[..., None]

    r1 = (u_exp * P2 - P0) * w_exp
    r2 = (v_exp * P2 - P1) * w_exp

    A_stacked = xp.stack([r1, r2], axis=1)
    A_transposed = A_stacked.transpose(2, 0, 1, 3)
    A = A_transposed.reshape((-1, 2 * C, 4))

    if lambda_reg != 0.0:
        ATA = xp.einsum('pni,pnj->pij', A, A) + lambda_reg * xp.eye(4)
        _, _, Vh = xp.linalg.svd(ATA, full_matrices=False)
    else:
        _, _, Vh = xp.linalg.svd(A, full_matrices=False)

    Xh = Vh[:, -1, :]
    points3d_flat = dehomogenize(Xh)

    points3d = points3d_flat.reshape(original_shape + (3,))
    reliable = (n_obs >= 2).reshape(original_shape)

    return xp.where(reliable[..., None], points3d, xp.nan)


@jit
def triangulate_rays(
        points_norm: xp.ndarray,
        T_w2c: xp.ndarray,
        weights: Optional[xp.ndarray] = None
) -> xp.ndarray:
    """
    Triangulate 3D points as the points closest to the observation rays (least sum of squared distances).

    Every ray counts the same no matter the distance of the camera: use when uncertainty is in
    the object (a blob, a body part, an error of a given size in space) rather than in the image.

    Args:
        points_norm: Normalised 2D observations (C, ..., 2)
        T_w2c: World-to-camera transforms (C, 4, 4)
        weights: Optional confidence weights (C, ...)

    Returns:
        Triangulated 3D points in world frame (..., 3)
    """
    C = points_norm.shape[0]
    original_shape = points_norm.shape[1:-1]
    x = points_norm.reshape(C, -1, 2)

    seen = xp.isfinite(x[..., 0]) & xp.isfinite(x[..., 1])
    w = seen.astype(x.dtype) if weights is None else xp.where(seen, xp.asarray(weights).reshape(C, -1), 0.0)
    x = xp.where(seen[..., None], x, 0.0)
    n_obs = xp.sum((w > _tiny).astype(xp.float32), axis=0)

    R, t = T_w2c[:, :3, :3], T_w2c[:, :3, 3]
    centres = -xp.einsum('cji,cj->ci', R, t)

    d = xp.einsum('cji,cnj->cni', R, homogenize(x))     # Ray directions in world frame
    d = d / xp.linalg.norm(d, axis=-1, keepdims=True)

    Q = (xp.eye(3, dtype=d.dtype) - d[..., :, None] * d[..., None, :]) * (w ** 2)[..., None, None]
    M = Q.sum(axis=0)
    b = xp.einsum('cnij,cj->ni', Q, centres)

    damping = 1e-9 * xp.trace(M, axis1=-2, axis2=-1) + _tiny
    points3d = xp.linalg.solve(M + damping[:, None, None] * xp.eye(3, dtype=M.dtype), b[..., None])[..., 0]

    points3d = xp.where((n_obs >= 2)[:, None], points3d, xp.nan)

    return points3d.reshape(original_shape + (3,))


@partial(jit, static_argnames=['iterations'])
def refine_triangulation(
        points3d: xp.ndarray,
        points_norm: xp.ndarray,
        T_w2c: xp.ndarray,
        weights: Optional[xp.ndarray] = None,
        focal: Optional[xp.ndarray] = None,
        iterations: int = 3
) -> xp.ndarray:
    """
    Refine triangulated points by minimising their reprojection error (a few Gauss-Newton steps per point,
    cameras fixed).

    The error is measured in undistorted coordinates: normalised coordinates, or pixels if 'focal' is given
    (the lens distortion's local stretch is ignored)

    Args:
        points3d: Initial 3D points in world frame (..., 3), e.g. from triangulate_linear. NaN stay NaN
        points_norm: Normalised 2D observations (C, ..., 2). NaN when missing
        T_w2c: World-to-camera transforms (C, 4, 4)
        weights: Optional confidence weights (C, ...)
        focal: Optional focal lengths (C, 2): fx, fy of each camera
        iterations: Number of Gauss-Newton steps

    Returns:
        Refined 3D points (..., 3). Point whose error did not decrease are returned unchanged.
    """
    C = points_norm.shape[0]
    x = points_norm.reshape(C, -1, 2)
    X0 = points3d.reshape(-1, 3)

    seen = xp.isfinite(x[..., 0]) & xp.isfinite(x[..., 1])
    w = seen.astype(x.dtype) if weights is None else xp.where(seen, xp.asarray(weights).reshape(C, -1), 0.0)
    x = xp.where(seen[..., None], x, 0.0)
    scale = w[..., None] * (1.0 if focal is None else xp.asarray(focal)[:, None, :])    # (C, N, 2) or (C, N, 1)

    finite = xp.isfinite(X0).all(axis=-1)
    X_init = xp.where(finite[:, None], X0, 0.0)
    R, t = T_w2c[:, :3, :3], T_w2c[:, :3, 3]

    def project(X):
        Xc = xp.einsum('cij,nj->cni', R, X) + t[:, None, :]
        z = Xc[..., 2]
        z = xp.where(xp.abs(z) < _tiny, _tiny, z)
        return Xc, z, (Xc[..., :2] / z[..., None] - x) * scale

    X = X_init
    for _ in range(iterations):
        Xc, z, r = project(X)
        zero = xp.zeros_like(z)
        J = xp.stack([xp.stack([1.0 / z, zero, -Xc[..., 0] / z ** 2], axis=-1),
                      xp.stack([zero, 1.0 / z, -Xc[..., 1] / z ** 2], axis=-1)], axis=-2)     # (C, N, 2, 3), camera frame
        J = xp.einsum('cnij,cjk->cnik', J, R) * scale[..., None]
        H = xp.einsum('cnij,cnik->njk', J, J)
        g = xp.einsum('cnij,cni->nj', J, r)
        damping = 1e-9 * xp.trace(H, axis1=-2, axis2=-1) + _tiny
        H = H + damping[:, None, None] * xp.eye(3, dtype=H.dtype)
        X = X - xp.linalg.solve(H, g[..., None])[..., 0]

    improved = (project(X)[2] ** 2).sum(axis=(0, 2)) <= (project(X_init)[2] ** 2).sum(axis=(0, 2))
    X = xp.where((improved & finite)[:, None], X, X0)
    return X.reshape(points3d.shape)


def triangulate(
        points_dist: xp.ndarray,
        T_w2c: xp.ndarray,
        K: xp.ndarray,
        D: xp.ndarray,
        weights: Optional[xp.ndarray] = None,
        distortion_model: str = 'standard',
        skip_undistortion: bool = False,
        method: str = 'linear'
) -> xp.ndarray:
    """
    High-level triangulation from multi-view observations.
    Converts observations to normalised coordinates and triangulates.

    Args:
        points_dist: Observed pixel coordinates (C, ..., 2). Distorted unless already_undistorted.
        T_w2c: World-to-camera transforms (C, 4, 4)
        K: Camera intrinsics (C, 3, 3)
        D: Distortion coefficients (C, D)
        weights: Optional confidence weights (C, ...)
        distortion_model: Distortion model string
        skip_undistortion: If True, skip undistortion step (input is undistorted pixels)
        method: 'linear' (DLT, default), 'rays' (point closest to observation rays: for blobs, markers,
                    body parts) or 'reprojection' (least reprojection error: for sharp image features)

    Returns:
        Triangulated 3D points (..., 3)
    """
    if skip_undistortion:
        # Input is undistorted pixels, convert to normalised
        points_norm = px_to_norm(points_dist, K[:, None, :, :])
    else:
        # Input is distorted pixels, undistort to normalised
        K_exp = K[:, None, :, :]  # (C, 1, 3, 3) for broadcasting
        D_exp = D[:, None, :]     # (C, 1, D)
        points_norm = undistort_to_norm(points_dist, K_exp, D_exp, distortion_model)

    if weights is None:
        weights = xp.isfinite(points_dist[..., 0]).astype(points_dist.dtype)
    weights = weights.astype(xp.float32)

    return triangulate_norm(points_norm, T_w2c, weights, xp.stack([K[:, 0, 0], K[:, 1, 1]], axis=-1), method)


def triangulate_norm(
        points_norm: xp.ndarray,
        T_w2c: xp.ndarray,
        weights: Optional[xp.ndarray] = None,
        focal: Optional[xp.ndarray] = None,
        method: str = 'linear'
) -> xp.ndarray:
    """
    Triangulate from normalised observations (C, ..., 2) with the chosen method:

        'linear'        DLT. Fast, the default
        'rays'          The point closest to the observation rays. For blobs, markers, body parts: errors of a
                        given size in space, whatever the distance of the camera
        'reprojection'  The linear solution refined to minimise the reprojection error (in pixels with 'focal':
                        (C, 2)). For sharp image features: errors of a given size in the image

    These only really differ when cameras are at different distances from the points.
    """
    if method == 'rays':
        return triangulate_rays(points_norm, T_w2c, weights=weights)
    if method not in ('linear', 'reprojection'):
        raise ValueError(f"Unknown triangulation method '{method}': 'linear', 'rays' or 'reprojection'.")

    points3d = triangulate_linear(points_norm, T_w2c, weights=weights)
    if method == 'reprojection':
        points3d = refine_triangulation(points3d, points_norm, T_w2c, weights=weights, focal=focal)

    return points3d


@jit
def fundamental_matrix(
        K_pair: Tuple[xp.ndarray, xp.ndarray],
        T_w2c_pair: Tuple[xp.ndarray, xp.ndarray],
) -> xp.ndarray:
    """
    Compute the Fundamental Matrix (F) between two cameras.
    The fundamental matrix relates pixel coordinates: x2.T @ F @ x1 = 0

    Args:
        K_pair: Tuple of (K1, K2), each (..., 3, 3)
        T_w2c_pair: Tuple of (T1, T2), world-to-camera transforms, each (..., 4, 4)

    Returns:
        Fundamental matrix (..., 3, 3)
    """
    K1, K2 = K_pair
    T1, T2 = T_w2c_pair

    R1, R2 = T1[..., :3, :3], T2[..., :3, :3]
    t1, t2 = T1[..., :3, 3], T2[..., :3, 3]

    # Relative transformation
    R_rel = R2 @ xp.swapaxes(R1, -1, -2)
    t_rel = t2 - xp.einsum('...ij,...j->...i', R_rel, t1)

    t_skew = skew_symmetric(t_rel)
    E_mat = t_skew @ R_rel

    invK2_T = xp.swapaxes(invert_intrinsics(K2), -1, -2)
    invK1 = invert_intrinsics(K1)
    F = invK2_T @ E_mat @ invK1

    # Enforce rank-2
    U, S, Vt = xp.linalg.svd(F, full_matrices=False)
    S_new = S * xp.array([1.0, 1.0, 0.0], dtype=S.dtype)
    F_corrected = (U * S_new[..., None, :]) @ Vt

    norm = xp.linalg.norm(F_corrected, axis=(-1, -2), keepdims=True)
    safe_norm = xp.where(norm < _tiny, 1.0, norm)  # safety if F is degenerate

    return F_corrected / safe_norm


@jit
def essential_from_fundamental(
        F: xp.ndarray,
        K1: xp.ndarray,
        K2: xp.ndarray
) -> xp.ndarray:
    """
    Compute Essential Matrix from Fundamental Matrix.

    E = K2.T @ F @ K1

    Args:
        F: Fundamental matrix (..., 3, 3)
        K1: Intrinsics of camera 1 (..., 3, 3)
        K2: Intrinsics of camera 2 (..., 3, 3)

    Returns:
        Essential matrix (..., 3, 3)
    """
    K2_T = xp.swapaxes(K2, -1, -2)
    E_temp = xp.matmul(K2_T, xp.matmul(F, K1))

    # Enforce singular values [1, 1, 0]
    U, _, Vt = xp.linalg.svd(E_temp)
    E = xp.matmul(U[..., :, 0:1], Vt[..., 0:1, :]) + xp.matmul(U[..., :, 1:2], Vt[..., 1:2, :])

    return E

