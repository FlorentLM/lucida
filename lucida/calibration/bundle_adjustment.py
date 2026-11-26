import warnings
from contextlib import ExitStack

import numpy as np
from scipy.optimize import least_squares, OptimizeResult
from scipy.linalg import cho_factor, cho_solve, LinAlgError
from scipy.sparse import (
    bsr_matrix, csr_matrix, issparse, diags as sparse_diags, identity as sparse_identity, vstack as sparse_vstack
)
from scipy.sparse.linalg import splu
from typing import TYPE_CHECKING, Tuple, Dict, Optional, Any
from functools import partial
from dataclasses import dataclass
from alive_progress import alive_bar

from lucida.core.commons import dist_coeffs_names
from lucida.calibration.covariance import covariance_to_infmat, infmat_to_SRIM
from lucida.utils.general import CallbackOutputStream
from lucida.geometry.backend import USE_JAX
from lucida.geometry import compose_transform_matrix, decompose_transform_matrix, transform_points
from lucida.geometry.projective import uninvertible_image_fraction, undistort_to_norm


if TYPE_CHECKING:
    from lucida.core.commons import DistortionModel

if not USE_JAX:
    try:
        import jax
        import jax.numpy as jnp
        from jax import jit
        from jax.typing import ArrayLike
    except ImportError:
        raise ImportError(f'Bundle Adjustment requires JAX to be installed.')
    print(f'[INFO] Lucida math backend is set to NumPy. JAX will be enabled for Bundle Adjustment only.')


DEFAULT_TOLERANCE = 1e-5
QUICKMODE_TOLERANCE = 1e-4

SPARSE_JACOBIAN_THRESHOLD = 2.5e8  # Size of J (2.5e8 float32 = 1 GB)
DENSE_SOLVE_COST_LIMIT = 5e8       # jacobian_mode='auto' goes sparse above this

MAX_COVARIANCE_PARAMS = 6000       # for the dense posterior covariance

# for the sparse solver: use Cholesky on dense normal equations up to this, sparse LU above this
DENSE_NORMAL_EQUATIONS_MAX_PARAMS = 1000

# Fraction of points allowed beyond the distortion model's fold (these points can't be undistorted)
MAX_UNINVERTIBLE_OBSERVED = 0.01


# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
# Pure JAX geometry kernel
# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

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

    elif model_idx == 8:  # Rational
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

    # Tangential (for standard/rational)
    if model_idx in [4, 5, 8]:
        xy = x * y
        x2 = x * x
        y2 = y * y
        dx = 2.0 * p1 * xy + p2 * (r2 + 2.0 * x2)
        dy = 2.0 * p2 * xy + p1 * (r2 + 2.0 * y2)
        out_x = out_x + dx
        out_y = out_y + dy

    return jnp.stack([out_x, out_y], axis=-1)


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


# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
# Covariance and Information matrix helpers
# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

@dataclass
class PriorInfo:
    """
    Container for prior information matrices and their square roots.

    The information matrix (inverse covariance) is used in the cost function.
    The square root information matrix (SRIM) is used for residual weighting:
        residual = SRIM @ (x - x0)

    This ensures the residual contribution is ||SRIM @ (x - x0)||^2 = (x - x0)^T @ Info @ (x - x0)
    """

    # Intrinsics priors
    intrinsics_srim: Optional[jnp.ndarray] = None  # (nb_intr_sets, n_K + n_D, n_K + n_D), or None
    intrinsics_mean: Optional[jnp.ndarray] = None  # (nb_intr_sets, n_K + n_D)

    # Extrinsics priors (excluding origin camera if there is one)
    extrinsics_srim: Optional[jnp.ndarray] = None  # (nb_optim_cams, 6, 6), or None
    extrinsics_mean: Optional[jnp.ndarray] = None  # (nb_optim_cams, 6), rvec, tvec concatenated


def prepare_prior_info(
        spec: Dict,
        initial_params: Dict[str, np.ndarray],
        covariance_intrinsics: Optional[np.ndarray] = None,
        covariance_extrinsics: Optional[np.ndarray] = None
) -> Optional[PriorInfo]:
    """
    Prepares the prior information for use in the cost function.

    Args:
        spec: Parameter specification dictionary
        initial_params: Dictionary with initial parameter values (for means)
        covariance_intrinsics: Covariance matrix for intrinsics. Shape depends on distortion model
        covariance_extrinsics: Covariance matrix for extrinsics. Shape (C-1, 6, 6) because origin camera is fixed
                               (or (C, 6, 6) without origin camera)

    Returns:
        PriorInfo object with SRIMs and means, or None if no priors
    """
    if covariance_intrinsics is None and covariance_extrinsics is None:
        return None

    cfg = spec['config']
    optim_cams = list(cfg['optim_cam_indices'])

    extr_srim = None
    extr_mean = None
    intr_srim = None
    intr_mean = None

    # Extrinsics priors
    if covariance_extrinsics is not None and 'extrinsics' in spec['blocks']:
        extr_info = covariance_to_infmat(covariance_extrinsics)
        extr_srim = jnp.array(infmat_to_SRIM(extr_info))

        if np.shape(covariance_extrinsics)[0] != len(optim_cams):
            raise ValueError(f"covariance_extrinsics has {np.shape(covariance_extrinsics)[0]} entries, "
                             f"expected one per optimised camera ({len(optim_cams)}).")

        # Build mean from initial rvecs/tvecs (excluding origin)
        camera_rvecs = initial_params['camera_rvecs']
        camera_tvecs = initial_params['camera_tvecs']

        # Concatenate rvec and tvec for each camera
        extr_mean = jnp.concatenate([
            jnp.array(camera_rvecs[optim_cams]),
            jnp.array(camera_tvecs[optim_cams])
        ], axis=-1)  # (nb_optim_cams, 6)

    # Intrinsics priors
    if covariance_intrinsics is not None:
        has_K = 'K' in spec['blocks']
        has_D = 'D' in spec['blocks']

        if has_K or has_D:
            # Build mean from initial K and D
            is_shared = cfg['shared_intrinsics'] and cfg['nb_cams'] > 1
            K_init = initial_params['K']
            D_init = initial_params['D']

            if is_shared:
                K_init = np.mean(K_init, axis=0, keepdims=True)
                D_init = np.mean(D_init, axis=0, keepdims=True)

            # Extract the relevant parameters based on spec
            mean_parts = []

            if has_K:
                if cfg['fix_aspect_ratio']:
                    f = (K_init[:, 0, 0] + K_init[:, 1, 1]) * 0.5
                    mean_parts.append(np.column_stack([f, K_init[:, 0, 2], K_init[:, 1, 2]]))
                else:
                    mean_parts.append(np.column_stack([
                        K_init[:, 0, 0], K_init[:, 1, 1],
                        K_init[:, 0, 2], K_init[:, 1, 2]
                    ]))

            if has_D:
                nb_dist_coeffs = cfg['n_d_size']
                mean_parts.append(D_init[:, :nb_dist_coeffs])

            intr_mean_np = np.concatenate(mean_parts, axis=-1)
            expected_dim = intr_mean_np.shape[-1]
            prior_dim = covariance_intrinsics.shape[-1]

            # Check for dimension mismatch
            if expected_dim != prior_dim:
                warnings.warn(f"[BA] Ignoring intrinsics prior: Dimension mismatch {expected_dim} vs {prior_dim}.")
                intr_srim = None
                intr_mean = None
            else:
                intr_info = covariance_to_infmat(covariance_intrinsics)
                intr_srim = jnp.array(infmat_to_SRIM(intr_info))
                intr_mean = jnp.array(intr_mean_np)

    if extr_srim is None and intr_srim is None:
        return None

    return PriorInfo(
        intrinsics_srim=intr_srim,
        intrinsics_mean=intr_mean,
        extrinsics_srim=extr_srim,
        extrinsics_mean=extr_mean
    )


# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
# Helpers and specs config (NumPy)
# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def _get_parameter_spec(
        nb_cams, nb_frames, nb_points,
        nb_points_to_optim, origin_cam_idx, distortion_model,
        fix_intrinsics, fix_extrinsics, fix_object_points,
        fix_object_poses, fix_aspect_ratio, shared_intrinsics
):
    """Pure NumPy. Defines the structure of the optimization vector X."""

    spec = {'config': locals()}
    spec['blocks'] = {}
    current_offset = 0

    optim_cam_indices = tuple(c for c in range(nb_cams) if origin_cam_idx is None or c != origin_cam_idx)
    spec['config']['optim_cam_indices'] = optim_cam_indices

    is_shared = shared_intrinsics and nb_cams > 1
    nb_intr_sets = 1 if is_shared else nb_cams

    # Determine size and index for JAX
    nb_dist_coeffs = len(dist_coeffs_names(distortion_model))
    spec['config']['n_d_size'] = nb_dist_coeffs

    # Internal JAX kernel dist_model_idx logic
    if distortion_model == 'fisheye':
        spec['config']['dist_model_idx'] = 99
    else:
        spec['config']['dist_model_idx'] = nb_dist_coeffs

    if not fix_intrinsics:
        size_per_set = 3 if fix_aspect_ratio else 4
        size_cam_mat = size_per_set * nb_intr_sets
        spec['blocks']['K'] = {'offset': current_offset, 'size': size_cam_mat}
        current_offset += size_cam_mat

        if nb_dist_coeffs > 0:
            size_dist = nb_dist_coeffs * nb_intr_sets
            spec['blocks']['D'] = {'offset': current_offset, 'size': size_dist}
            current_offset += size_dist

    if not fix_extrinsics:
        nb_optim_cams = len(optim_cam_indices)
        spec['blocks']['extrinsics'] = {'offset': current_offset, 'size': 6 * nb_optim_cams}
        current_offset += 6 * nb_optim_cams

    if not fix_object_poses and nb_frames > 0:
        spec['blocks']['object_poses'] = {'offset': current_offset, 'size': 6 * nb_frames}
        current_offset += 6 * nb_frames

    if not fix_object_points and nb_points_to_optim > 0:
        spec['blocks']['object_points'] = {'offset': current_offset, 'size': 3 * nb_points_to_optim}
        current_offset += 3 * nb_points_to_optim

    spec['total_size'] = current_offset
    return spec


def scene_scale(cameras_poses, object_points, object_poses, visibility_mask) -> Optional[float]:
    """
    Pure NumPy. Median distance between cameras and the points they see (or None).

    Args:
        cameras_poses: Camera-to-world poses (C, 4, 4)
        object_points: 3D points (N, 3), or (P * N, 3) in world coordinates
        object_poses: Object-to-world poses (P, 4, 4), or None if the points are in world coordinates
        visibility_mask: (C, P, N)
    """

    if object_points is None:
        return None

    X = np.asarray(object_points, dtype=np.float64)
    if object_poses is not None:
        X = np.asarray(transform_points(X, np.asarray(object_poses, dtype=np.float64)))
    else:
        X = X.reshape(-1, np.shape(visibility_mask)[-1], 3)

    centres = np.asarray(cameras_poses, dtype=np.float64)[:, :3, 3]
    dist = np.linalg.norm(X[None] - centres[:, None, None], axis=-1)
    dist = np.broadcast_to(dist, np.shape(visibility_mask))[np.asarray(visibility_mask) > 0]
    scale = float(np.median(dist)) if dist.size else 0.0

    return scale if scale > 0 else None


def _get_parameter_scales(spec, initial_params, images_sizes_wh, depth: float):
    """Pure NumPy. Computes characteristic scales for optimiser."""

    cfg = spec['config']
    C = cfg['nb_cams']
    P = cfg['nb_frames']

    is_shared = cfg['shared_intrinsics'] and C > 1
    nb_intr_sets = 1 if is_shared else C
    scales = np.ones(spec['total_size'], dtype=np.float64)

    if 'K' in spec['blocks']:
        info = spec['blocks']['K']
        size_per_set = info['size'] // nb_intr_sets
        K_init = initial_params.get('K', None)

        for i in range(nb_intr_sets):
            cam_idx = 0 if is_shared else i
            w, h = images_sizes_wh[cam_idx]
            offset = info['offset'] + i * size_per_set
            f_val = (K_init[cam_idx, 0, 0] + K_init[cam_idx, 1, 1]) / 2.0 if K_init is not None else 0.0
            f_scale = max(float(f_val), 0.1 * max(w, h))

            if cfg['fix_aspect_ratio']:
                scales[offset:offset + 3] = [f_scale, w, h]
            else:
                scales[offset:offset + 4] = [f_scale, f_scale, w, h]

    if 'extrinsics' in spec['blocks']:
        info = spec['blocks']['extrinsics']
        nb_optim_cams = len(cfg['optim_cam_indices'])
        t_scales = np.ones(3 * nb_optim_cams)

        # Spread of the cameras (unless very close together)
        if 'camera_tvecs' in initial_params:
            spread = float(np.mean(np.std(initial_params['camera_tvecs'], axis=0)))
            t_scales[:] = max(spread, 0.01 * depth)

        scales[info['offset']:info['offset'] + info['size']] = np.concatenate(
            [np.full(3 * nb_optim_cams, 0.1), t_scales])

    if 'object_poses' in spec['blocks']:
        info = spec['blocks']['object_poses']
        scales[info['offset']:info['offset'] + info['size']] = np.concatenate([np.full(3 * P, 0.1),
                                                                               np.full(3 * P, 0.01 * depth)])

    if 'object_points' in spec['blocks']:
        info = spec['blocks']['object_points']
        scales[info['offset']:info['offset'] + info['size']] = 0.01 * depth

    return scales


def _get_bounds(spec, images_sizes_wh, k_lim: float = 0.1, k_higher: float = 0.05, p_lim: float = 0.05):
    """
    Pure NumPy. Computes bounds for optimiser.
    """
    cfg = spec['config']
    lb = np.full(spec['total_size'], -np.inf)
    ub = np.full(spec['total_size'], np.inf)

    if 'K' in spec['blocks']:
        info = spec['blocks']['K']
        is_shared = cfg['shared_intrinsics']
        nb_sets = 1 if is_shared else cfg['nb_cams']
        size_per_set = info['size'] // nb_sets

        for i in range(nb_sets):
            offset = info['offset'] + i * size_per_set
            w, h = images_sizes_wh[0 if is_shared else i]

            # Intrinsic bounds (fx, fy, cx, cy)
            if cfg['fix_aspect_ratio']:
                lb[offset:offset + 3] = [10.0, -w, -h]
                ub[offset:offset + 3] = [100000.0, 2 * w, 2 * h]
            else:
                lb[offset:offset + 4] = [10.0, 10.0, -w, -h]
                ub[offset:offset + 4] = [100000.0, 100000.0, 2 * w, 2 * h]

    # Distortion bounds
    if 'D' in spec['blocks']:
        info = spec['blocks']['D']
        nb_dist_coeffs = cfg['n_d_size']
        nb_sets = 1 if cfg['shared_intrinsics'] else cfg['nb_cams']
        model = cfg['distortion_model']

        if model == 'fisheye':
            # k1, k2, k3, k4
            dist_bounds_map = [(-k_lim, k_lim)] * 4
        else:
            # k1, k2, p1, p2, k3, k4, k5, k6
            dist_bounds_map = [
                (-k_lim, k_lim), (-k_lim, k_lim),
                (-p_lim, p_lim), (-p_lim, p_lim),
                (-k_lim, k_lim),
                (-k_higher, k_higher), (-k_higher, k_higher), (-k_higher, k_higher)
            ]

        # Slice to current model size
        bounds_to_use = dist_bounds_map[:nb_dist_coeffs]

        dist_lb = [b[0] for b in bounds_to_use]
        dist_ub = [b[1] for b in bounds_to_use]

        # Tile for all cameras
        dist_lb = np.tile(dist_lb, nb_sets)
        dist_ub = np.tile(dist_ub, nb_sets)

        lb[info['offset']:info['offset'] + info['size']] = dist_lb
        ub[info['offset']:info['offset'] + info['size']] = dist_ub

    return lb, ub


def _distortion_near_bounds(spec, x, lb, ub, near_bound_fraction=0.8):
    """
    Pure NumPy. Lists the distortion coefficients that ended up close to their bounds.
    """

    if 'D' not in spec['blocks']:
        return []

    cfg = spec['config']
    info = spec['blocks']['D']
    nb_sets = 1 if cfg['shared_intrinsics'] else cfg['nb_cams']
    nb_coeffs = info['size'] // nb_sets
    coeff_names = dist_coeffs_names(cfg['distortion_model'])

    messages = []
    for s in range(nb_sets):
        label = 'shared' if (nb_sets == 1 and cfg['nb_cams'] > 1) else f'cam {s}'

        for j in range(nb_coeffs):
            idx = info['offset'] + s * nb_coeffs + j
            lo, hi = lb[idx], ub[idx]
            frac = abs(x[idx] - 0.5 * (hi + lo)) / (0.5 * (hi - lo))  # 0 at centre, 1 at a bound

            if frac >= near_bound_fraction:
                messages.append(f"{label}: {coeff_names[j]}={x[idx]:+.4f} "
                                f"at {100 * frac:.0f}% of its bounds [{lo:g}, {hi:g}]")
    return messages


# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
# Packing and unpacking (JAX/NumPy compatible)
# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def _pack_params_numpy(spec, K, D, camera_rvecs, camera_tvecs, object_points, object_rvecs, object_tvecs):
    """
    Packs initial parameters into the optimization vector x0 using NumPy.
    This runs once at setup.
    """
    cfg = spec['config']
    parts = []
    is_shared = cfg['shared_intrinsics'] and cfg['nb_cams'] > 1

    if 'K' in spec['blocks']:
        # Extract f, cx, cy
        if cfg['fix_aspect_ratio']:
            f = (K[:, 0, 0] + K[:, 1, 1]) * 0.5
            block = np.column_stack([f, K[:, 0, 2], K[:, 1, 2]])
        else:
            block = np.column_stack([K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]])

        parts.append(np.mean(block, axis=0) if is_shared else block.ravel())

    if 'D' in spec['blocks']:
        nb_dist_coeffs = cfg['n_d_size']
        block = D[:, :nb_dist_coeffs]
        parts.append(np.mean(block, axis=0) if is_shared else block.ravel())

    if 'extrinsics' in spec['blocks']:
        optim_cams = list(cfg['optim_cam_indices'])
        parts.append(camera_rvecs[optim_cams].ravel())
        parts.append(camera_tvecs[optim_cams].ravel())

    if 'object_poses' in spec['blocks']:
        parts.append(object_rvecs.ravel())
        parts.append(object_tvecs.ravel())

    if 'object_points' in spec['blocks']:
        parts.append(object_points.ravel())

    return np.concatenate(parts) if parts else np.array([])


def _unpack_params_jax(spec, x, fixed_params):
    """Unpacks parameters inside the cost function using JAX."""

    cfg = spec['config']
    C, P = cfg['nb_cams'], cfg['nb_frames']
    is_shared = cfg['shared_intrinsics'] and C > 1

    # Start with fixed defaults
    K = fixed_params['K']  # (C, 3, 3)
    D = fixed_params['D']  # (C, nb_dist_coeffs)

    # Intrinsics
    if 'K' in spec['blocks']:
        info = spec['blocks']['K']
        vals = x[info['offset']:info['offset'] + info['size']]

        size_set = 3 if cfg['fix_aspect_ratio'] else 4
        block = vals.reshape(-1, size_set)  # (sets, params)

        if is_shared:
            block = jnp.tile(block, (C, 1))

        if cfg['fix_aspect_ratio']:
            K = K.at[:, 0, 0].set(block[:, 0])
            K = K.at[:, 1, 1].set(block[:, 0])
            K = K.at[:, 0, 2].set(block[:, 1])
            K = K.at[:, 1, 2].set(block[:, 2])
        else:
            K = K.at[:, 0, 0].set(block[:, 0])
            K = K.at[:, 1, 1].set(block[:, 1])
            K = K.at[:, 0, 2].set(block[:, 2])
            K = K.at[:, 1, 2].set(block[:, 3])

    if 'D' in spec['blocks']:
        info = spec['blocks']['D']
        vals = x[info['offset']:info['offset'] + info['size']]
        nb_dist_coeffs = cfg['n_d_size']
        block = vals.reshape(-1, nb_dist_coeffs)
        if is_shared:
            block = jnp.tile(block, (C, 1))
        D = D.at[:, :nb_dist_coeffs].set(block)

    # Extrinsics
    camera_rvecs = fixed_params['camera_rvecs']
    camera_tvecs = fixed_params['camera_tvecs']

    if 'extrinsics' in spec['blocks']:
        info = spec['blocks']['extrinsics']
        vals = x[info['offset']:info['offset'] + info['size']]
        nb_opt = len(cfg['optim_cam_indices'])
        r_opt = vals[:3 * nb_opt].reshape(nb_opt, 3)
        t_opt = vals[3 * nb_opt:].reshape(nb_opt, 3)

        optim_indices = jnp.array(cfg['optim_cam_indices'], dtype=jnp.int32)
        camera_rvecs = camera_rvecs.at[optim_indices].set(r_opt)
        camera_tvecs = camera_tvecs.at[optim_indices].set(t_opt)

    # Object poses
    object_rvecs = fixed_params.get('object_rvecs')
    object_tvecs = fixed_params.get('object_tvecs')

    if 'object_poses' in spec['blocks']:
        info = spec['blocks']['object_poses']
        vals = x[info['offset']:info['offset'] + info['size']]
        object_rvecs = vals[:3 * P].reshape(P, 3)
        object_tvecs = vals[3 * P:].reshape(P, 3)

    # Points
    object_points = fixed_params.get('object_points')
    if 'object_points' in spec['blocks']:
        info = spec['blocks']['object_points']
        vals = x[info['offset']:info['offset'] + info['size']]
        object_points = vals.reshape(-1, 3)

    return K, D, camera_rvecs, camera_tvecs, object_points, object_rvecs, object_tvecs


def _extract_current_intrinsics_vector(K, D, spec):
    """
    Extracts the current intrinsics as a flat vector matching the prior mean format.
    Used for computing intrinsics prior residuals.
    """
    cfg = spec['config']
    is_shared = cfg['shared_intrinsics'] and cfg['nb_cams'] > 1
    K_use = K[:1] if is_shared else K
    D_use = D[:1] if is_shared else D
    parts = []

    if 'K' in spec['blocks']:
        if cfg['fix_aspect_ratio']:
            f = K_use[:, 0, 0]
            parts.append(jnp.column_stack([f, K_use[:, 0, 2], K_use[:, 1, 2]]))
        else:
            parts.append(jnp.column_stack([
                K_use[:, 0, 0], K_use[:, 1, 1],
                K_use[:, 0, 2], K_use[:, 1, 2]
            ]))

    if 'D' in spec['blocks']:
        nb_dist_coeffs = cfg['n_d_size']
        parts.append(D_use[:, :nb_dist_coeffs])

    return jnp.concatenate(parts, axis=-1)  # (nb_sets, dim)


# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
# Cost function (pure JAX)
# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def cost_function(params, fixed_params, image_points, points_weights, spec, prior_info: Optional[PriorInfo]):
    """Pure JAX. Computes weighted residuals using the JAX geometry kernels and covariance-based priors."""

    K, D, camera_rvecs, camera_tvecs, object_points, object_rvecs, object_tvecs = _unpack_params_jax(
        spec=spec,
        x=params,
        fixed_params=fixed_params
    )

    all_residuals = []

    cfg = spec['config']
    dist_model = cfg['dist_model_idx']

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
    if not cfg['fix_object_poses']:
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
        pts_reshaped = object_points.reshape(cfg['nb_frames'], cfg['nb_points'], 3)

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

    if not cfg.get('silent', False):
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

    # Priors with covariance matrices
    if prior_info is not None:

        # Extrinsics priors using SRIM
        if prior_info.extrinsics_srim is not None:
            optim_indices = jnp.array(cfg['optim_cam_indices'], dtype=jnp.int32)

            # Current extrinsics for optimizable cameras: (nb_optim_cams, 6)
            current_extr = jnp.concatenate([camera_rvecs[optim_indices], camera_tvecs[optim_indices]], axis=-1)

            # Deviation from prior mean
            delta = current_extr - prior_info.extrinsics_mean

            # Apply SRIM: residual = SRIM @ delta for each camera
            # extrinsics_srim is (nb_optim_cams, 6, 6), delta is (nb_optim_cams, 6)
            extr_residuals = jnp.einsum('cij,cj->ci', prior_info.extrinsics_srim, delta)
            all_residuals.append(extr_residuals.ravel())

        # Intrinsics priors using SRIM
        if prior_info.intrinsics_srim is not None:
            # Extract current intrinsics as vector matching the mean format
            current_intr = _extract_current_intrinsics_vector(K, D, spec)

            # Deviation from prior mean
            delta = current_intr - prior_info.intrinsics_mean

            # Apply SRIM: residual = SRIM @ delta for each intrinsics set
            # intrinsics_srim is (nb_sets, dim, dim), delta is (nb_sets, dim)
            intr_residuals = jnp.einsum('sij,sj->si', prior_info.intrinsics_srim, delta)
            all_residuals.append(intr_residuals.ravel())

    return jnp.concatenate(all_residuals)


# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
# Jacobian sparsity creation, and Covariance from Jacobian (pure NumPy)
# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def jacobian_sparsity(spec, prior_info: Optional[PriorInfo]) -> csr_matrix:
    """
    Pure NumPy. Creates the Jacobian sparsity matrix.
    This runs once at setup.

    When covariance priors are used, the prior blocks are fully dense (not diagonal)
    since the SRIM couples all parameters within each block.
    """
    cfg = spec['config']
    C, P, N = cfg['nb_cams'], cfg['nb_frames'], cfg['nb_points']
    optim_cam_indices = np.array(cfg['optim_cam_indices'], dtype=np.int64)

    nb_residuals = 2 * P * C * N
    nb_depth_residuals = P * C * N
    nb_params = spec['total_size']

    is_shared = cfg['shared_intrinsics'] and C > 1
    nb_intr_sets = 1 if is_shared else C

    # One observation per (camera, frame, point), same order as residuals
    nb_obs = C * P * N
    obs = np.arange(nb_obs)
    c_idx, p_idx, n_idx = np.unravel_index(obs, (C, P, N))

    obs_rows, obs_cols = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.int64)]

    def depends(rows, first_cols, width):
        obs_rows.append(np.repeat(rows, width))
        obs_cols.append((np.asarray(first_cols)[:, None] + np.arange(width)[None, :]).ravel())

    # Dependency on camera intrinsics
    intr_set_idx = np.zeros(nb_obs, dtype=np.int64) if is_shared else c_idx

    for block in ('K', 'D'):
        if block in spec['blocks']:
            info = spec['blocks'][block]
            size_per_set = info['size'] // nb_intr_sets
            depends(obs, info['offset'] + intr_set_idx * size_per_set, size_per_set)

    # Dependency on camera extrinsics
    if 'extrinsics' in spec['blocks']:
        info = spec['blocks']['extrinsics']
        nb_optim_cams = len(optim_cam_indices)
        optim_pos = np.full(C, -1, dtype=np.int64)
        optim_pos[optim_cam_indices] = np.arange(nb_optim_cams)

        movable = optim_pos[c_idx] >= 0
        pos = optim_pos[c_idx[movable]]
        depends(obs[movable], info['offset'] + pos * 3, 3)
        depends(obs[movable], info['offset'] + nb_optim_cams * 3 + pos * 3, 3)

    # Dependency on structure poses
    if 'object_poses' in spec['blocks']:
        info = spec['blocks']['object_poses']
        depends(obs, info['offset'] + p_idx * 3, 3)
        depends(obs, info['offset'] + P * 3 + p_idx * 3, 3)

    # Dependency on 3D points
    if 'object_points' in spec['blocks']:
        info = spec['blocks']['object_points']

        if not cfg['fix_object_poses']:
            # Rigid object (calibration board) with poses optimised: all frames refer to same N points
            point_idx_in_optim_vector = n_idx
        else:
            # Scaffolding and non-rigid objects (animal): unique set of N points per frame
            point_idx_in_optim_vector = p_idx * N + n_idx

        depends(obs, info['offset'] + point_idx_in_optim_vector * 3, 3)

    obs_rows = np.concatenate(obs_rows)
    obs_cols = np.concatenate(obs_cols)
    S_obs = csr_matrix((np.ones(len(obs_rows), dtype=bool), (obs_rows, obs_cols)), shape=(nb_obs, nb_params))

    # 2 reproj rows (u, v) + 1 depth barrier row per observation
    S =sparse_vstack([S_obs[np.repeat(obs, 2)], S_obs], format='lil')

    curr_row = nb_residuals + nb_depth_residuals

    # Sparsity for covariance-based priors
    if prior_info is not None:
        if prior_info.extrinsics_srim is not None and 'extrinsics' in spec['blocks']:
            nb_optim_cams = len(optim_cam_indices)
            info = spec['blocks']['extrinsics']

            S.resize(curr_row + 6 * nb_optim_cams, nb_params)

            for cam_pos in range(nb_optim_cams):
                # Residual rows for this camera
                res_start = curr_row + cam_pos * 6

                # Parameter columns for this camera's rvec and tvec
                r_col = info['offset'] + cam_pos * 3
                t_col = info['offset'] + nb_optim_cams * 3 + cam_pos * 3

                # Dense block: all 6 residuals depend on all 6 params
                S[res_start:res_start + 6, r_col:r_col + 3] = True
                S[res_start:res_start + 6, t_col:t_col + 3] = True

            curr_row += 6 * nb_optim_cams

        # Intrinsics priors: each set's residuals depend on all its params
        if prior_info.intrinsics_srim is not None:
            # Determine total intrinsics dimension per set
            nb_K = 0
            nb_D = 0

            if 'K' in spec['blocks']:
                nb_K = 3 if cfg['fix_aspect_ratio'] else 4

            if 'D' in spec['blocks']:
                nb_D = cfg['n_d_size']

            intr_dim = nb_K + nb_D

            S.resize(curr_row + nb_intr_sets * intr_dim, nb_params)

            for set_idx in range(nb_intr_sets):
                res_start = curr_row + set_idx * intr_dim

                # All residuals for this set depend on all params for this set
                if 'K' in spec['blocks']:
                    info_K = spec['blocks']['K']
                    size_per_set_K = info_K['size'] // nb_intr_sets
                    col_K = info_K['offset'] + set_idx * size_per_set_K
                    S[res_start:res_start + intr_dim, col_K:col_K + size_per_set_K] = True

                if 'D' in spec['blocks']:
                    info_D = spec['blocks']['D']
                    size_per_set_D = info_D['size'] // nb_intr_sets
                    col_D = info_D['offset'] + set_idx * size_per_set_D
                    S[res_start:res_start + intr_dim, col_D:col_D + size_per_set_D] = True

    return S.tocsr()


def color_jacobian_columns(S: csr_matrix) -> np.ndarray:
    """
    Pure NumPy. Greedy colouring of the Jacobian's columns:
        Two params have same colour if no residual depends on both.
        Then each colour only costs a single forward pass.

    Args:
        S: Jacobian sparsity pattern (nb_residuals, nb_params)

    Returns:
        colors: colour index of each parameter (nb_params,)
    """
    S = csr_matrix(S, dtype=np.int32)
    nb_params = S.shape[1]

    conflicts = (S.T @ S).tocsr()   # columns i and j conflict if they share at least 1 row
    indptr, indices = conflicts.indptr, conflicts.indices
    degrees = np.diff(indptr)

    colors = np.full(nb_params, -1, dtype=np.int64)

    # Most constrained columns first
    for j in np.argsort(-degrees, kind='stable'):
        used = colors[indices[indptr[j]:indptr[j + 1]]]
        used = np.unique(used[used >= 0])
        gaps = np.nonzero(used != np.arange(len(used)))[0]
        colors[j] = gaps[0] if len(gaps) else len(used)

    return colors


def _local_block_layout(spec: Dict) -> Optional[Tuple[int, int, np.ndarray]]:
    """
    Per-frame / per-point parameters that can be eliminated with Schur complement.

    A single such block (object poses or object points) placed after all the camera parameters.
    Returns (offset, block size, order), where order groups each frame's (or point's) parameters together.
    """
    blocks = spec['blocks']
    local = [name for name in ('object_poses', 'object_points') if name in blocks]
    if len(local) != 1:
        return None
    info = blocks[local[0]]
    if info['offset'] + info['size'] != spec['total_size']:
        return None

    if local[0] == 'object_poses':
        # all rvecs, all tvecs -> [rvec_p, tvec_p] per frame
        P = info['size'] // 6
        first = np.concatenate([3 * np.arange(P)[:, None], 3 * P + 3 * np.arange(P)[:, None]], axis=1)   # (P, 2)
        order = (first[:, :, None] + np.arange(3)[None, None, :]).ravel()
        return info['offset'], 6, order

    return info['offset'], 3, np.arange(info['size'])     # [x, y, z] per point


def _camera_block_inverse(JtJ, nc: int, b: int, order: np.ndarray, reg: float) -> Optional[np.ndarray]:
    """
    Top-left (nc, nc) block of inv(JtJ + reg * I)
    Eliminates the trailing part with Schur complement (reordered by 'order' into blocks of size b).
    None if that part is not block-diagonal.
    """
    JtJ = csr_matrix(JtJ)
    n = JtJ.shape[0]
    idx = np.concatenate([np.arange(nc), nc + order])
    JtJ = JtJ[idx][:, idx]
    m = (n - nc) // b

    D = JtJ[nc:, nc:].tocoo()
    if np.any(D.row // b != D.col // b):
        return None     # Local parameters coupled to each other

    D_blocks = np.zeros((m, b, b))
    np.add.at(D_blocks, (D.row // b, D.row % b, D.col % b), D.data)
    D_blocks += reg * np.eye(b)
    D_inv = np.linalg.inv(D_blocks)

    D_inv_sparse = bsr_matrix((D_inv, np.arange(m), np.arange(m + 1)), shape=(n - nc, n - nc))
    B = JtJ[:nc, nc:]
    A = JtJ[:nc, :nc].toarray() + reg * np.eye(nc)

    S = A - (B @ D_inv_sparse @ B.T).toarray()

    return np.linalg.inv(S)


class SchurSolver:
    """
    Solves (H + mu I) p = rhs by eliminating the per-frame / per-point blocks.

    Only a small dense camera system is factorised. Exact like a direct solve.
    Parameters not in 'free' get p = 0.
    """

    def __init__(self, H, free: np.ndarray, nc: int, b: int, order: np.ndarray):
        n = H.shape[0]
        self.perm = np.concatenate([np.arange(nc), nc + order])
        self.nc, self.b, self.m = nc, b, (n - nc) // b

        # Fixed parameters -> 0
        self.free = free[self.perm]
        f = sparse_diags(self.free.astype(np.float64))
        Hp = (f @ csr_matrix(H)[self.perm][:, self.perm] @ f).tocsr()

        D = Hp[nc:, nc:].tocoo()
        self.ok = not np.any(D.row // b != D.col // b)
        if not self.ok:
            return      # Local parameters coupled to each other

        self.D_blocks = np.zeros((self.m, b, b))
        np.add.at(self.D_blocks, (D.row // b, D.row % b, D.col % b), D.data)
        fixed_local = ~self.free[nc:]
        self.D_blocks.reshape(self.m, b * b)[:, ::b + 1] += fixed_local.reshape(self.m, b)     # fixed -> identity

        self.B = Hp[:nc, nc:].tocsr()
        self.A = Hp[:nc, :nc].toarray()
        self.A[np.diag_indices(nc)] += ~self.free[:nc]

    def solve(self, rhs: np.ndarray, mu: float) -> np.ndarray:
        nc, b, m = self.nc, self.b, self.m
        rhs = np.where(self.free, rhs[self.perm], 0.0)

        D = self.D_blocks + mu * np.eye(b)
        np.linalg.cholesky(D)    # not positive definite -> raises LinalgError
        D_inv = np.linalg.inv(D)

        def apply_D_inv(v):
            return np.einsum('kij,kj->ki', D_inv, v.reshape(m, b)).ravel()

        y = apply_D_inv(rhs[nc:])
        if nc:
            S = self.A + mu * np.eye(nc) - (self.B @ bsr_matrix((D_inv, np.arange(m), np.arange(m + 1)),
                                                                  shape=(m * b, m * b)) @ self.B.T).toarray()
            p_cam = cho_solve(cho_factor(S, lower=True, overwrite_a=True, check_finite=False),
                              rhs[:nc] - self.B @ y, check_finite=False)
            p_local = y - apply_D_inv(self.B.T @ p_cam)
        else:
            p_cam, p_local = np.zeros(0), y

        p = np.empty_like(rhs)
        p[self.perm] = np.concatenate([p_cam, p_local])
        return p


def covariance_from_jacobian(
        result,
        jac_fn,
        spec: Dict,
        residual_variance: Optional[float] = None
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Estimates the camera intrinsics and extrinsics covariance from the Jacobian at the solution:
    Cov = sigma^2 * (J^T @ J)^{-1}, with sigma^2 the residual variance.

    Per-point / per-frame parameters are eliminated with the Schur complement if possible,
    otherwise the full matrix is inverted.

    Args:
        result: scipy.optimize.OptimizeResult from least_squares
        jac_fn: Function to compute the Jacobian at a point
        spec: Parameter specification dictionary
        residual_variance: If None, estimated from residuals. Otherwise use this value.

    Returns:
        camera_covariance: Covariance of the camera parameters (the [K, D, extrinsics] part of the vector)
        covariance_intrinsics: Optional per-set intrinsics covariance (nb_sets, dim, dim), or None
        covariance_extrinsics: Optional per-camera extrinsics covariance (C-1, 6, 6) (or (C, 6, 6) without
                               origin camera), or None
    """
    cfg = spec['config']
    n_params = len(result.x)

    # Compute Jacobian at solution
    J = jac_fn(result.x)

    # Estimate residual variance if not provided
    if residual_variance is None:
        n_residuals = len(result.fun)
        dof = max(1, n_residuals - n_params)
        residual_variance = np.sum(result.fun ** 2) / dof

    # J^T @ J (Hessian approximation)
    JtJ = (J.T @ J) if issparse(J) else (np.asarray(J).T @ np.asarray(J))
    reg = 1e-8 * float(JtJ.diagonal().sum()) / n_params    # regularisation

    camera_cov = None
    layout = _local_block_layout(spec)
    if layout is not None:
        nc, b, order = layout
        try:
            camera_cov = _camera_block_inverse(JtJ, nc, b, order, reg)
        except np.linalg.LinAlgError:
            camera_cov = None

    if camera_cov is None:
        if n_params > MAX_COVARIANCE_PARAMS:
            raise ValueError(f"Too many parameters ({n_params} > {MAX_COVARIANCE_PARAMS}) for dense covariance estimate")

        JtJ = JtJ.toarray() if issparse(JtJ) else np.asarray(JtJ, dtype=np.float64)
        JtJ_reg = JtJ + reg * np.eye(n_params)
        try:
            camera_cov = np.linalg.inv(JtJ_reg)
        except np.linalg.LinAlgError:
            camera_cov = np.linalg.pinv(JtJ_reg)    # fallback to pseudo-inverse

        local_offsets = [spec['blocks'][k]['offset'] for k in ('object_poses', 'object_points') if k in spec['blocks']]
        nc = min(local_offsets, default=n_params)
        camera_cov = camera_cov[:nc, :nc]

    full_cov = residual_variance * camera_cov

    # Extract block covariances
    C = cfg['nb_cams']
    is_shared = cfg['shared_intrinsics'] and C > 1
    nb_intr_sets = 1 if is_shared else C

    # Extrinsics covariance
    if 'extrinsics' in spec['blocks']:
        info = spec['blocks']['extrinsics']
        nb_optim_cams = len(cfg['optim_cam_indices'])

        extr_cov = np.zeros((nb_optim_cams, 6, 6))

        for cam_pos in range(nb_optim_cams):
            # rvec indices
            r_start = info['offset'] + cam_pos * 3
            r_end = r_start + 3

            # tvec indices
            t_start = info['offset'] + nb_optim_cams * 3 + cam_pos * 3
            t_end = t_start + 3

            # Build 6x6 covariance for this camera
            indices = list(range(r_start, r_end)) + list(range(t_start, t_end))
            extr_cov[cam_pos] = full_cov[np.ix_(indices, indices)]
    else:
        extr_cov = None

    # Intrinsics covariance
    if 'K' in spec['blocks'] or 'D' in spec['blocks']:
        nb_K = 0
        nb_D = 0

        if 'K' in spec['blocks']:
            nb_K = 3 if cfg['fix_aspect_ratio'] else 4
        if 'D' in spec['blocks']:
            nb_D = cfg['n_d_size']

        intr_dim = nb_K + nb_D
        intr_cov = np.zeros((nb_intr_sets, intr_dim, intr_dim))

        for set_idx in range(nb_intr_sets):
            indices = []

            if 'K' in spec['blocks']:
                info_K = spec['blocks']['K']
                size_per_set_K = info_K['size'] // nb_intr_sets
                start_K = info_K['offset'] + set_idx * size_per_set_K
                indices.extend(range(start_K, start_K + size_per_set_K))

            if 'D' in spec['blocks']:
                info_D = spec['blocks']['D']
                size_per_set_D = info_D['size'] // nb_intr_sets
                start_D = info_D['offset'] + set_idx * size_per_set_D
                indices.extend(range(start_D, start_D + size_per_set_D))

            intr_cov[set_idx] = full_cov[np.ix_(indices, indices)]
    else:
        intr_cov = None

    return full_cov, intr_cov, extr_cov


# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
# Solver for sparse Jacobians
# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def sparse_least_squares(
        fun, jac, x0,
        lb, ub,
        x_scale,
        f_scale: float = 2.5,
        tolerance: float = 1e-6,
        max_nfev: int = 500,
        local_blocks: Optional[Tuple[int, int, np.ndarray]] = None
    ) -> OptimizeResult:
    """
    Bounded Levenberg-Marquardt on the normal equations for sparse Jacobians.
    Same cost (Cauchy loss) and same kind of result as least_squares(loss='cauchy').

    SciPy's exact solver needs an SVD of J per iteration (that's way too slow), and
    its iterative one (LSMR) stops far from the optimum on the badly conditioned
    Jacobians we get with strong priors.

    Solving (J^T W J + mu I) p = -J^T W f directly has neither of these problems.
    Bounds are handled by projection.

    Args:
        fun: x -> residuals (m,)
        jac: x -> Jacobian (m, n), Scipy sparse matrix
        x0: Start vector
        lb, ub: Bounds
        x_scale: Typical scale of each variable (n,)
        f_scale: Soft margin between inlier and outlier residuals
        tolerance: ftol, xtol and gtol like in least_squares, but with x in units of x_scale relative to x0
        max_nfev: Maximum number of function evaluations
        local_blocks: (offset, block size, order) from _local_block_layout: these parameters are eliminated
            (Schur complement) instead of solving the whole system
    """

    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)

    scale = np.asarray(x_scale, dtype=np.float64) * np.ones_like(lb)
    x = x_init = np.clip(np.asarray(x0, dtype=np.float64), lb, ub)
    c2 = float(f_scale) ** 2

    def robust_cost(residuals):
        return 0.5 * c2 * float(np.sum(np.log1p(residuals * residuals / c2)))

    def solve_damped(H, rhs, mu):
        """
        Solves (H + mu I) p = rhs
        """
        if H.shape[0] == 0:
            return np.zeros(0)
        try:
            if H.shape[0] <= DENSE_NORMAL_EQUATIONS_MAX_PARAMS:
                A = H.toarray()
                A[np.diag_indices_from(A)] += mu
                p = cho_solve(cho_factor(A, lower=True, overwrite_a=True, check_finite=False), rhs, check_finite=False)
            else:
                A = (H + mu * sparse_identity(H.shape[0], format='csc')).tocsc()
                p = splu(A, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0).solve(rhs)

        except (LinAlgError, RuntimeError, ValueError):
            return None

        if not np.all(np.isfinite(p)):
            # Matrix is not numerically positive definite
            return None

        return p

    f = np.asarray(fun(x), dtype=np.float64)
    nfev, njev = 1, 0
    cost = robust_cost(f)
    if not np.isfinite(cost):
        raise ValueError("Residuals are not finite at the initial point.")

    status, mu, nu = None, None, 2.0
    J = H = g = free = None
    need_linearisation = True

    while status is None:

        if need_linearisation:
            J = csr_matrix(jac(x), dtype=np.float64)
            njev += 1

            weights = 1.0 / (1.0 + f * f / c2)
            Js = J @ sparse_diags(scale)         # Jacobian wrt x / x_scale
            g = np.asarray(Js.T @ (weights * f)).ravel()
            H = (Js.T @ sparse_diags(weights) @ Js).tocsr()

            free = ~(((x <= lb) & (g > 0)) | ((x >= ub) & (g < 0)))
            if mu is None:
                mu = 1e-3 * max(float(H.diagonal().max()), 1e-12)

            schur = None
            if local_blocks is not None and len(x) > DENSE_NORMAL_EQUATIONS_MAX_PARAMS:
                schur = SchurSolver(H, free, *local_blocks)
                if not schur.ok:
                    schur, local_blocks = None, None    # Same sparsity at every iteration

            need_linearisation = False

            if not free.any() or np.max(np.abs(g[free] / scale[free])) < tolerance:
                status = 1
                break

        if nfev >= max_nfev:
            status = 0
            break

        idx = np.nonzero(free)[0]
        if schur is not None:
            try:
                p_free = schur.solve(-g, mu)[idx]
                if not np.all(np.isfinite(p_free)):
                    p_free = None
            except (LinAlgError, ValueError):
                p_free = None
        else:
            p_free = solve_damped(H[idx][:, idx], -g[idx], mu)

        if p_free is None:
            mu, nu = mu * nu, nu * 2.0
            if not np.isfinite(mu) or mu > 1e30:
                status = 3
            continue

        x_new = x.copy()
        x_new[idx] = np.clip(x[idx] + scale[idx] * p_free, lb[idx], ub[idx])
        step = x_new - x
        p = step / scale

        # In units of x_scale relative to initial point (units and world origin independent)
        step_norm, x_norm = float(np.linalg.norm(p)), float(np.linalg.norm((x - x_init) / scale))
        predicted = -float(g @ p + 0.5 * p @ (H @ p))

        nfev += 1

        f_new = np.asarray(fun(x_new), dtype=np.float64)
        cost_new = robust_cost(f_new)
        actual = cost - cost_new

        ratio = actual / predicted if predicted > 0 and np.isfinite(cost_new) else -1.0
        if ratio > 1e-4:
            x, f, cost = x_new, f_new, cost_new
            mu, nu = mu * max(1.0 / 3.0, 1.0 - (2.0 * ratio - 1.0) ** 3), 2.0

            need_linearisation = True

            ftol_reached = actual < tolerance * cost and ratio > 0.25
            xtol_reached = step_norm < tolerance * (tolerance + x_norm)
            if ftol_reached or xtol_reached:
                status = 4 if (ftol_reached and xtol_reached) else (2 if ftol_reached else 3)
        else:
            mu, nu = mu * nu, nu * 2.0
            if step_norm < tolerance * (tolerance + x_norm) or not np.isfinite(mu):
                status = 3

    messages = {
        0: 'The maximum number of function evaluations is exceeded.',
        1: '`gtol` termination condition is satisfied.',
        2: '`ftol` termination condition is satisfied.',
        3: '`xtol` termination condition is satisfied.',
        4: 'Both `ftol` and `xtol` termination conditions are satisfied.'
    }

    g_raw = g / scale
    return OptimizeResult(
        x=x, cost=cost, fun=f, jac=J, grad=g_raw,
        optimality=float(np.max(np.abs(g_raw[free]))) if free.any() else 0.0,
        active_mask=np.where(free, 0, np.where(x <= lb, -1, 1)),
        nfev=nfev, njev=njev, status=status, message=messages[status], success=status > 0
    )


# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
# Main run
# ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def run_bundle_adjustment(
        K: jnp.ndarray,
        D: jnp.ndarray,
        cameras_poses: jnp.ndarray,
        images_sizes_wh: ArrayLike,
        points2d_observed: jnp.ndarray,
        visibility_mask: jnp.ndarray,
        object_points: Optional[jnp.ndarray] = None,
        object_poses: Optional[jnp.ndarray] = None,
        origin_cam_idx: Optional[int] = 0,
        distortion_model: 'DistortionModel' = 'standard',
        fix_intrinsics: bool = False,
        fix_extrinsics: bool = False,
        fix_object_points: bool = False,
        fix_object_poses: bool = True,
        fix_aspect_ratio: bool = False,
        shared_intrinsics: bool = False,
        edge_weight: float = 0.5,
        edge_falloff: float = 2.0,
        covariance_intrinsics: Optional[np.ndarray] = None,
        covariance_extrinsics: Optional[np.ndarray] = None,
        k_radial_bound: float = 0.1,
        k_higher_bound: float = 0.05,
        p_tangential_bound: float = 0.05,
        tolerance: float = 1e-6,
        max_nfev: int = 500,
        f_scale: float = 2.5,
        title: Optional[Any] = None,
        silent: bool = False,
        jacobian_mode: str = 'auto'
) -> Tuple[bool, Dict]:
    """
    Run bundle adjustment with optional covariance-based priors.

    Args:
        K: Initial camera matrices (C, 3, 3)
        D: Initial distortion coefficients (C, nb_dist_coeffs)
        cameras_poses: Initial camera poses as T matrices (C, 4, 4)
        images_sizes_wh: Image sizes (C, 2) or (2,) if shared
        points2d_observed: Observed 2D points (C, P, N, 2)
        visibility_mask: Visibility mask (C, P, N)
        object_points: Initial 3D points (N, 3), or None
        object_poses: Initial object poses as T matrices (P, 4, 4), or None
        origin_cam_idx: Optional, index of camera used as world origin (fixed pose). None if something else defines
                        the world frame: fixed 3D points (fix_object_points and fix_object_poses), or extrinsics priors
        distortion_model: Distortion model type
        fix_intrinsics: If True, don't optimize intrinsics
        fix_extrinsics: If True, don't optimize extrinsics
        fix_object_points: If True, don't optimize 3D points
        fix_object_poses: If True, don't optimize object poses
        fix_aspect_ratio: If True, fix fx = fy
        shared_intrinsics: If True, share intrinsics across cameras
        edge_weight: Weight for points in the image corners, relative to points at the principal point
                    (so 1 = uniform weights)
        edge_falloff: Exponent of weight falloff with distance to the principal point
                      (2 = quadratic, larger values drop weights closer to the corners)
        covariance_intrinsics: Optional covariance matrix for intrinsics. If None, no priors are applied.
        covariance_extrinsics: Optional covariance matrix for extrinsics. If None, no priors are applied.
        k_radial_bound: Bound for k1, k2, k3
        k_higher_bound: Bound for k4, k5, k6
        p_tangential_bound: Bound for p1, p2
        tolerance: Convergence tolerance
        max_nfev: Maximum function evaluations
        f_scale: Value of soft margin between inlier and outlier residuals. Default is 2.5.
        title: Optional BA name or label, for progress report only
        silent: Whether to silence the progress report completely or not
        jacobian_mode: 'dense' (full Jacobian + SciPy's least_squares), 'sparse' (coloured Jacobian +
                       custom sparse solver, same optimum, faster on big problems) or 'auto'

    Returns:
        (success, results_dict) where results_dict contains:
        - K_opt, D_opt: Optimized intrinsics
        - camera_poses_opt: Optimized camera poses (C, 4, 4)
        - object_poses_opt: Optimized object poses (P, 4, 4), or None
        - object_points_opt: Optimized 3D points, or None
        - covariance_intrinsics: Posterior intrinsics covariance
        - covariance_extrinsics: Posterior extrinsics covariance (C-1, 6, 6), or (C, 6, 6) without origin camera
        - distortion_diagnostics: Distortion coefficients that ended up close to their bounds
        - uninvertible_image_fraction: Fraction of image (border) beyond the distortion model's fold.
        - uninvertible_points_fraction: Fraction of observed points beyond the distortion model's fold.
    """

    if not 0.0 < edge_weight <= 1.0:
        raise ValueError(f"edge_weight must be in (0, 1], got {edge_weight}.")
    if not edge_falloff > 0.0:
        raise ValueError(f"edge_falloff must be > 0, got {edge_falloff}.")

    # Setup (NumPy)
    C, P, N, _ = points2d_observed.shape

    if origin_cam_idx is None:
        fixed_points = object_points is not None and fix_object_points and fix_object_poses
        if not (fix_extrinsics or fixed_points or covariance_extrinsics is not None):
            raise ValueError("origin_cam_idx=None needs fixed 3D points or extrinsics priors to define the world frame.")

    elif not 0 <= origin_cam_idx < C:
        raise ValueError(f"origin_cam_idx must be in [0, {C - 1}] or None, got {origin_cam_idx}.")

    else:
        origin_cam_idx = int(origin_cam_idx)

    camera_rvecs, camera_tvecs = decompose_transform_matrix(cameras_poses)
    object_rvecs, object_tvecs = decompose_transform_matrix(object_poses) if object_poses is not None else (None, None)
    nb_pts_opt = object_points.shape[0] if object_points is not None and not fix_object_points else 0

    # Determine needed distortion size and pad D
    nb_dist_coeffs_needed = len(dist_coeffs_names(distortion_model))
    D = np.array(D)
    if D.shape[1] < nb_dist_coeffs_needed:
        D = np.pad(D, ((0, 0), (0, nb_dist_coeffs_needed - D.shape[1])))

    # Create initial params dict
    initial_params = {
        'K': np.array(K).copy(),
        'D': np.array(D).copy(),
        'camera_rvecs': np.array(camera_rvecs).copy(),
        'camera_tvecs': np.array(camera_tvecs).copy(),
        'object_rvecs': np.array(object_rvecs).copy(),
        'object_tvecs': np.array(object_tvecs).copy()
    }

    # Create specs dict
    spec = _get_parameter_spec(
        nb_cams=C,
        nb_frames=P,
        nb_points=N,
        nb_points_to_optim=nb_pts_opt,
        origin_cam_idx=origin_cam_idx,
        distortion_model=distortion_model,
        fix_intrinsics=fix_intrinsics,
        fix_extrinsics=fix_extrinsics,
        fix_object_points=fix_object_points,
        fix_object_poses=fix_object_poses,
        fix_aspect_ratio=fix_aspect_ratio,
        shared_intrinsics=shared_intrinsics
    )
    spec['config']['silent'] = silent # just to pass down the flag to the cost function

    x0 = _pack_params_numpy(
        spec=spec,
        K=K,
        D=D,
        camera_rvecs=camera_rvecs,
        camera_tvecs=camera_tvecs,
        object_points=object_points,
        object_rvecs=object_rvecs,
        object_tvecs=object_tvecs
    )

    depth = scene_scale(cameras_poses, object_points, object_poses, visibility_mask) or 1.0

    # Determine parameters scales
    scales = _get_parameter_scales(
        spec=spec,
        initial_params=initial_params,
        images_sizes_wh=images_sizes_wh,
        depth=depth
    )

    lb, ub = _get_bounds(
        spec=spec,
        images_sizes_wh=images_sizes_wh,
        k_lim=k_radial_bound,
        k_higher=k_higher_bound,
        p_lim=p_tangential_bound
    )

    # Initial values outside the bounds are clipped (bounds too tight?)
    out_of_bounds = np.nonzero((x0 < lb) | (x0 > ub))[0]
    if len(out_of_bounds):
        names = {j: f'param {j}' for j in out_of_bounds}
        if 'D' in spec['blocks']:
            info = spec['blocks']['D']
            coeff_names = dist_coeffs_names(distortion_model)
            names.update({j: coeff_names[(j - info['offset']) % len(coeff_names)] for j in out_of_bounds
                          if 0 <= j - info['offset'] < info['size']})

        clipped = ', '.join(f"{names[j]}={x0[j]:+.4f} -> [{lb[j]:g}, {ub[j]:g}]" for j in out_of_bounds)
        warnings.warn(f"[BA] Initial values outside the bounds were clipped: {clipped}. "
                      f"Maybe the profile's [distortion_bounds] are too tight?")

    x0 = np.clip(x0, lb, ub)

    # Prepare fixed params and weights (JAX-ready)
    points_weights_np = (visibility_mask > 0).astype(np.float32)

    # Calculate advanced weights using the JAX kernel
    img_pts_jax = jnp.array(points2d_observed)
    points_weights_jax = jax_residual_weights(
        points2d=img_pts_jax,
        visibility_mask=jnp.array(points_weights_np),
        K=jnp.array(K),
        edge_weight=edge_weight,
        edge_falloff=edge_falloff
    )

    fixed_params = {
        'K': jnp.array(K),
        'D': jnp.array(D),
        'camera_rvecs': jnp.array(camera_rvecs),
        'camera_tvecs': jnp.array(camera_tvecs),
        'object_rvecs': jnp.array(object_rvecs) if object_rvecs is not None else None,
        'object_tvecs': jnp.array(object_tvecs) if object_tvecs is not None else None,
        'object_points': jnp.array(object_points) if object_points is not None else None,
        # Depth barrier: points closer than 1% of the typical distance are pushed away
        'near_plane': 0.01 * depth,
        'depth_weight': 1e5 / depth
    }

    # Prepare prior information from covariances
    prior_info = prepare_prior_info(
        spec=spec,
        initial_params=initial_params,
        covariance_intrinsics=covariance_intrinsics,
        covariance_extrinsics=covariance_extrinsics,
    )

    # JIT compilation
    # The static dictionary 'spec' and fixed data are baked in
    cost_fn = partial(cost_function,
                      fixed_params=fixed_params,
                      image_points=img_pts_jax,
                      points_weights=points_weights_jax,
                      prior_info=prior_info)

    cost_fn_jitted = jit(partial(cost_fn, spec=spec))

    # Scipy wrappers (they bridge the NumPy -> JAX -> NumPy merry-go-round)
    def fun_wrapped(x):
        return np.array(cost_fn_jitted(x), dtype=np.float64)

    # Dense or sparse Jacobian
    if jacobian_mode not in ('auto', 'dense', 'sparse'):
        raise ValueError(f"jacobian_mode must be 'auto', 'dense' or 'sparse', got '{jacobian_mode}'")

    nb_residuals = 3 * C * P * N  # (priors are negligible?)
    nb_params = spec['total_size']
    use_sparse = jacobian_mode == 'sparse' or (jacobian_mode == 'auto' and (
            nb_residuals * nb_params ** 2 > DENSE_SOLVE_COST_LIMIT or nb_residuals * nb_params > SPARSE_JACOBIAN_THRESHOLD))

    if use_sparse:
        # One forward pass (JVP) per colour, re scattered after
        S = jacobian_sparsity(spec, prior_info)
        colors = color_jacobian_columns(S)
        nb_colors = int(colors.max()) + 1 if len(colors) else 0

        seeds_np = np.zeros((nb_colors, spec['total_size']), dtype=np.float32)
        seeds_np[colors, np.arange(spec['total_size'])] = 1.0
        seeds = jnp.array(seeds_np)

        spec_jac = {**spec, 'config': {**spec['config'], 'silent': True}}
        cost_fn_jac = partial(cost_fn, spec=spec_jac)

        @jit
        def compressed_jac(x):
            return jax.vmap(lambda v: jax.jvp(cost_fn_jac, (x,), (v,))[1])(seeds)  # (nb_colors, nb_residuals)

        S_indices, S_indptr = S.indices, S.indptr
        entry_rows = np.repeat(np.arange(S.shape[0]), np.diff(S_indptr))
        entry_colors = colors[S_indices]

        def jac_wrapped(x):
            J_compressed = np.asarray(compressed_jac(jnp.asarray(x, dtype=jnp.float32)))
            data = J_compressed[entry_colors, entry_rows].astype(np.float64)
            return csr_matrix((data, S_indices, S_indptr), shape=S.shape)

    else:
        jac_fn_jitted = jit(jax.jacfwd(partial(cost_fn, spec=spec)))

        def jac_wrapped(x):
            return np.array(jac_fn_jitted(x))

    # Setup pretty progress report
    def status_formatter(match):
        rms, mre = match.groups()
        return f"| Component RMS: {rms} px | MRE: {mre} px"

    ls_verbose = 0 if silent else 2
    title_str = f'Stage: {title}' if title else 'Bundle Adjustment'

    with ExitStack() as stack:
        if not silent:
            try:
                bar = stack.enter_context(
                    alive_bar(title=title_str, length=20, force_tty=True, stats=False, monitor=False, spinner=None)
                )
            except Exception:
                # alive_progress refuses nested bars
                bar = None

            if bar is not None:
                stack.enter_context(
                    CallbackOutputStream(
                        bar,
                        pattern=r"Component RMS: ([0-9\.]+) px, MRE: ([0-9\.]+) px",
                        refresh_rate=5,
                        formatter=status_formatter
                    )
                )

        # Optimize
        if use_sparse:
            res = sparse_least_squares(
                fun_wrapped, jac_wrapped, np.asarray(x0),
                lb=np.asarray(lb), ub=np.asarray(ub),
                x_scale=scales,
                f_scale=f_scale,
                tolerance=tolerance,
                max_nfev=max_nfev,
                local_blocks=_local_block_layout(spec)
            )
        else:
            # Solved for (x - x0) / x_scale (so xtol does not depend on units or world origin)
            x0 = np.asarray(x0)
            res = least_squares(
                lambda z: fun_wrapped(x0 + z * scales), np.zeros_like(x0),
                jac=lambda z: np.asarray(jac_wrapped(x0 + z * scales)) * scales,
                bounds=((np.asarray(lb) - x0) / scales, (np.asarray(ub) - x0) / scales),
                method='trf',
                loss='cauchy',
                f_scale=f_scale,
                ftol=tolerance,
                xtol=tolerance,
                gtol=tolerance,
                max_nfev=max_nfev,
                verbose=ls_verbose
            )
            res.x = x0 + res.x * scales

    # Unpack (NumPy)
    K_opt, D_opt, cam_rvecs_opt, cam_tvecs_opt, obj_points_opt, obj_rvecs_opt, obj_tvecs_opt = _unpack_params_jax(
        spec,
        jnp.array(res.x),  # unpacking assumes x is a JAX array so we cast res.x just one time, it's fine
        fixed_params
    )

    # Recompose matrices using standard geometry lib
    cam_poses_opt = compose_transform_matrix(cam_rvecs_opt, cam_tvecs_opt)
    obj_poses_opt = compose_transform_matrix(obj_rvecs_opt, obj_tvecs_opt) if obj_rvecs_opt is not None else None

    # Final RMS from residuals
    n_reproj_residuals = 2 * C * P * N
    reproj_residuals = res.fun[:n_reproj_residuals].reshape(C, P, N, 2)
    residual_norms_sq = np.sum(reproj_residuals ** 2, axis=-1)  # (C, P, N)
    valid_mask = residual_norms_sq > 0
    n_valid = np.sum(valid_mask)

    if n_valid > 0:
        rms = float(np.sqrt(np.sum(residual_norms_sq) / (2.0 * n_valid)))
        mre = float(np.sum(np.sqrt(residual_norms_sq[valid_mask])) / n_valid)
    else:
        rms = np.inf
        mre = np.inf

    # Per-view (per-pose) RMS
    valid_per_view = valid_mask.sum(axis=(0, 2))
    sum_sq_per_view = residual_norms_sq.sum(axis=(0, 2))
    # TODO: this divide needs to be safe
    rms_per_view = np.sqrt(sum_sq_per_view / (2.0 * np.maximum(valid_per_view, 1)))
    rms_per_view = np.where(valid_per_view > 0, rms_per_view, np.inf)

    # Per-camera RMS
    valid_per_cam = valid_mask.sum(axis=(1, 2))
    sum_sq_per_cam = residual_norms_sq.sum(axis=(1, 2))
    rms_per_camera = np.sqrt(sum_sq_per_cam / (2.0 * np.maximum(valid_per_cam, 1)))
    rms_per_camera = np.where(valid_per_cam > 0, rms_per_camera, np.inf)

    results = {
        'K_opt': np.asarray(K_opt),
        'D_opt': np.asarray(D_opt),
        'camera_poses_opt': np.asarray(cam_poses_opt),
        'object_poses_opt': np.asarray(obj_poses_opt),
        'object_points_opt': np.asarray(obj_points_opt),
        'rms': rms,
        'mre': mre,
        'nb_obs': int(n_valid),
        'rms_per_view': rms_per_view,
        'rms_per_camera': rms_per_camera,
        'cost': float(res.cost),
        'status': res.status,
        'message': res.message
    }

    # Estimate posterior covariance
    try:
        full_cov, cov_intr_final, cov_extr_final = covariance_from_jacobian(res, jac_wrapped, spec)

        if cov_intr_final is not None:
            results['covariance_intrinsics'] = cov_intr_final

        if cov_extr_final is not None:
            results['covariance_extrinsics'] = cov_extr_final

    except Exception as e:
        warnings.warn(f"Failed to estimate covariance: {e}")

    # Coefficients close to their bounds: poorly observable or bounds too tight
    diagnostics = _distortion_near_bounds(spec, np.asarray(res.x), lb, ub)
    results['distortion_diagnostics'] = diagnostics

    if diagnostics:
        warnings.warn(f"[BA] Distortion coefficient(s) close to their bounds: {', '.join(diagnostics)}. These "
                      f"are either poorly observable, or the profile's [distortion_bounds] are too tight.")

    # Distortion models that fold over observations: these points can't be undistorted.
    # (folding in image corners is generally fine)
    try:
        K_opt, D_opt = np.asarray(results['K_opt']), np.asarray(results['D_opt'])

        results['uninvertible_image_fraction'] = np.atleast_1d(
            np.asarray(
                uninvertible_image_fraction(K_opt, D_opt, np.asarray(images_sizes_wh), distortion_model),
                dtype=np.float64
            )
        )

        obs, vis = np.asarray(points2d_observed, dtype=np.float64), np.asarray(visibility_mask) > 0
        observed = np.zeros(len(K_opt))

        for c in range(len(K_opt)):
            pts = obs[c][vis[c]].reshape(-1, 2)
            if len(pts):
                norm = np.asarray(undistort_to_norm(pts, K_opt[c], D_opt[c], distortion_model))
                observed[c] = float(np.mean(~np.isfinite(norm).all(axis=-1)))

        results['uninvertible_points_fraction'] = observed

        folded = [f"cam {i}: {100 * f:.1f}%" for i, f in enumerate(observed) if f > MAX_UNINVERTIBLE_OBSERVED]
        if folded:
            warnings.warn(
                f"[BA] The distortion model folds over some observations ({', '.join(folded)} of "
                f"observed points can't be undistorted). This model is probably not adapted for the lens."
            )

    except Exception as e:
        warnings.warn(f"[BA] Could not check where the distortion model is invertible: {e}")

    return res.success, results