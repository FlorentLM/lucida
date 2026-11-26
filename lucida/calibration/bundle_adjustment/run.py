"""
Bundle adjustment entry point.
"""
import warnings
from contextlib import ExitStack
from functools import partial
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix
from alive_progress import alive_bar

from lucida.core.commons import dist_coeffs_names
from lucida.utils.general import CallbackOutputStream
from lucida.geometry import compose_transform_matrix, decompose_transform_matrix
from lucida.geometry.projective import uninvertible_image_fraction, undistort_to_norm
from .backend import jax, jnp, jit, ArrayLike
from .kernel import cost_function, jax_residual_weights
from .priors import prepare_prior_info
from .layout import (
    _get_parameter_spec, scene_scale, _get_parameter_scales, _get_bounds, _distortion_near_bounds,
    _pack_params_numpy, _unpack_params_jax, _local_block_layout
)
from .solver import jacobian_sparsity, color_jacobian_columns, sparse_least_squares
from .posterior import covariance_from_jacobian

if TYPE_CHECKING:
    from lucida.core.commons import DistortionModel


DEFAULT_TOLERANCE = 1e-5
QUICKMODE_TOLERANCE = 1e-4

SPARSE_JACOBIAN_THRESHOLD = 2.5e8  # Size of J (2.5e8 float32 = 1 GB)
DENSE_SOLVE_COST_LIMIT = 5e8       # jacobian_mode='auto' goes sparse above this

# Fraction of points allowed beyond the distortion model's fold (these points can't be undistorted)
MAX_UNINVERTIBLE_OBSERVED = 0.01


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
