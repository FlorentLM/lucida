"""
Bundle adjustment entry point.
"""
import copy
import warnings
from contextlib import ExitStack
from functools import partial
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix
from alive_progress import alive_bar

from lucida.core.commons import dist_coeffs_names
from lucida.utils.general import CallbackOutputStream
from lucida.calibration.profiles import DistortionBounds
from lucida.calibration.intrinsics import MAX_FOLD
from lucida.geometry import compose_transform_matrix, decompose_transform_matrix
from lucida.geometry.projective import uninvertible_image_fraction, undistort_to_norm
from jax.typing import ArrayLike
from lucida.jaxconf import jax, jnp, jit
from .kernel import cost_function, jax_residual_weights
from .priors import PriorInfo
from .layout import ParameterLayout, scene_scale
from .solver import color_jacobian_columns, sparse_least_squares, JacobianPattern, CompressedJacobian
from .posterior import covariance_from_jacobian

if TYPE_CHECKING:
    from lucida.core.commons import DistortionModel


DEFAULT_TOLERANCE = 1e-5

SPARSE_JACOBIAN_THRESHOLD = 2.5e8  # Size of J (2.5e8 float32 = 1 GB)
DENSE_SOLVE_COST_LIMIT = 5e8       # jacobian_mode='auto' goes sparse above this

# Jacobian patterns of the last layouts (successive BAs can share one)
_patterns: Dict[tuple, JacobianPattern] = {}

# Compiled cost and Jacobian per layout structure: data are arguments so a BA of the same
# structure can reuse instead of recompiling
_compiled: Dict[tuple, dict] = {}


def _functions(layout: ParameterLayout, sparse: bool) -> dict:

    key = (layout.trace_key, sparse)
    fns = _compiled.get(key)

    if fns is None:
        # (x, fixed_params, image_points, points_weights, prior_info)
        cost = lambda x, f, uv, w, prior: cost_function(x, f, uv, w, layout=layout, prior_info=prior)
        fns = {'cost': jit(cost)}

        if sparse:
            quiet = copy.copy(layout)
            quiet.silent = True     # Skip printing the Jacobian passes
            cost_quiet = lambda x, f, uv, w, prior: cost_function(x, f, uv, w, layout=quiet, prior_info=prior)

            @jit
            def compressed_jac(x, seeds, *args):
                return jax.vmap(lambda v: jax.jvp(lambda y: cost_quiet(y, *args), (x,), (v,))[1])(seeds)

            fns['jac'] = compressed_jac

        else:
            fns['jac'] = jit(jax.jacfwd(cost))

        if len(_compiled) >= 8:
            _compiled.pop(next(iter(_compiled)))

        _compiled[key] = fns

    return fns


@dataclass(frozen=True)
class SolverSettings:
    """
    Tuning for a bundle adjustment run.

        edge_weight: Weight of points in the image corners relative to the principal point (1 = uniform)
        edge_falloff: Exponent of the weight falloff with distance to the principal point (2 = quadratic, larger
                      values drop the weights closer to the corners)
        outlier_scale: Cauchy loss scale in px: residuals above it count as outliers
        tolerance: Convergence tolerance
        max_evaluations: Maximum cost function evaluations
        jacobian_mode: 'dense' (full Jacobian + SciPy's least_squares), 'sparse' (coloured Jacobian + custom sparse
                       solver, same optimum, faster on big problems) or 'auto'
    """
    edge_weight: float = 0.5
    edge_falloff: float = 2.0
    outlier_scale: float = 2.5
    tolerance: float = 1e-6
    max_evaluations: int = 500
    jacobian_mode: str = 'auto'

    def __post_init__(self):
        if not 0.0 < self.edge_weight <= 1.0:
            raise ValueError(f"edge_weight must be in (0, 1], got {self.edge_weight}.")
        if not self.edge_falloff > 0.0:
            raise ValueError(f"edge_falloff must be > 0, got {self.edge_falloff}.")
        if self.jacobian_mode not in ('auto', 'dense', 'sparse'):
            raise ValueError(f"jacobian_mode must be 'auto', 'dense' or 'sparse', got '{self.jacobian_mode}'")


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
        fixed: Union[str, Sequence[str]] = (),
        shared: Sequence[Tuple[Sequence[str], Optional[Sequence[int]]]] = (),
        covariance_intrinsics: Optional[np.ndarray] = None,
        covariance_extrinsics: Optional[np.ndarray] = None,
        prior_noise: float = 1.0,
        pp_std: Optional[np.ndarray] = None,
        prior_K: Optional[np.ndarray] = None,
        object_points_std: Optional[ArrayLike] = None,
        known_distances: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        settings: SolverSettings = SolverSettings(),
        bounds: Optional[DistortionBounds] = None,
        title: Optional[Any] = None,
        silent: bool = False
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
                        the world frame: fixed 3D points ('points' and 'poses' fixed, or at least 3 with a finite
                        'object_points_std'), or extrinsics priors
        distortion_model: Distortion model type
        fixed: What is not optimised: 'extrinsics', 'points' (3D points), 'poses' (object poses), 'pixel_ratio' (fx/fy ratio),
               'intrinsics' (all), 'K' (focal and principal point), 'D' (distortion), or single intrinsics: 'f' (or
               'fx', 'fy'), 'cx', 'cy', 'k1', 'p1', ... E.g. ('poses', 'pixel_ratio', 'k4', 'k5', 'k6')
        shared: Intrinsics shared by more than one camera, as (parameters, camera indices) pairs (None = all cameras)
                    Parameters: 'f', 'fx', 'fy', 'cx', 'cy', 'K', 'D', 'intrinsics', single distortion coefficients,
                    or 'lens_focal' (same lens focal length).
                    Each shared intrinsics prior counts 1/n.
        covariance_intrinsics: Optional intrinsics covariance (C, dim, dim) in the stored layout [fx, fy, cx, cy, d...].
                               If None, no priors are applied.
        covariance_extrinsics: Optional covariance matrix for extrinsics. If None, no priors are applied.
        prior_K: Expected camera matrices (C, 3, 3), that the result should stay close to (how close is set by
                 covariance_intrinsics). Default: the initial ones
        object_points_std: Optional, std dev of the optimised 3D points around their initial values (same units):
                           one value, one per axis (0 = that coordinate stays fixed, e.g. z for a flat board), or
                           one per point and axis (inf = free).
                           For a rigid object (points and poses optimised), this is what defines its frame and its
                           scale: the points end as close to the initial ones as the observations allow
        known_distances: Optional, between optimised points: indices (M, 2), and the distances with their std dev (M, 2).
        settings: Solver tuning
        bounds: Distortion coefficient bounds (the profile's [distortion_bounds]), defaults if None
        title: Optional BA name or label, for progress report only
        silent: Whether to silence the progress report completely or not

    Returns:
        (success, results_dict) where results_dict contains:
        - K_opt, D_opt: Optimized intrinsics
        - camera_poses_opt: Optimized camera poses (C, 4, 4)
        - object_poses_opt: Optimized object poses (P, 4, 4), or None
        - object_points_opt: Optimized 3D points, or None
        - covariance_intrinsics: Posterior intrinsics covariance, stored layout [fx, fy, cx, cy, d...] (fixed
                                 parameters: their prior covariance, or the placeholder variance)
        - covariance_extrinsics: Posterior extrinsics covariance (C-1, 6, 6), or (C, 6, 6) without origin camera
        - covariance_cameras: Joint covariance of the cameras (poses and intrinsics together)
        - jacobian: Jacobian at the solution (sparse CSR, residuals x parameters of the layout)
        - layout: ParameterLayout of the optimisation vector
        - distortion_diagnostics: Distortion coefficients that ended up close to their bounds
        - uninvertible_image_fraction: Fraction of image (border) beyond the distortion model's fold.
        - uninvertible_points_fraction: Fraction of observed points beyond the distortion model's fold.
    """

    # Setup (NumPy)
    C, P, N, _ = points2d_observed.shape
    fixed = {fixed} if isinstance(fixed, str) else set(fixed)

    if origin_cam_idx is None:
        fixed_points = object_points is not None and 'poses' in fixed and ('points' in fixed or (
            np.ndim(object_points_std) == 2 and np.isfinite(object_points_std).all(axis=-1).sum() >= 3))
        if not ('extrinsics' in fixed or fixed_points or covariance_extrinsics is not None):
            raise ValueError("origin_cam_idx=None needs fixed 3D points or extrinsics priors to define the world frame.")

    elif not 0 <= origin_cam_idx < C:
        raise ValueError(f"origin_cam_idx must be in [0, {C - 1}] or None, got {origin_cam_idx}.")

    else:
        origin_cam_idx = int(origin_cam_idx)

    camera_rvecs, camera_tvecs = decompose_transform_matrix(cameras_poses)
    object_rvecs, object_tvecs = decompose_transform_matrix(object_poses) if object_poses is not None else (None, None)
    nb_pts_opt = object_points.shape[0] if object_points is not None and 'points' not in fixed else 0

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

    layout = ParameterLayout(
        nb_cams=C,
        nb_frames=P,
        nb_points=N,
        nb_points_to_optim=nb_pts_opt,
        origin_cam_idx=origin_cam_idx,
        distortion_model=distortion_model,
        fixed=fixed,
        shared=shared,
        focals=(np.asarray(K)[:, 0, 0] + np.asarray(K)[:, 1, 1]) / 2,
        silent=silent,
        pixel_ratio=np.asarray(K)[:, 0, 0] / np.asarray(K)[:, 1, 1],
        nb_tied_points=int(np.max(known_distances[0])) + 1 if known_distances is not None else 0
    )

    x0 = layout.pack(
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
    scales = layout.scales(
        initial_params=initial_params,
        images_sizes_wh=images_sizes_wh,
        depth=depth
    )

    lb, ub = layout.bounds(
        K=K,
        images_sizes_wh=images_sizes_wh,
        distortion_bounds=bounds if bounds is not None else DistortionBounds()
    )

    # Initial values outside the bounds are clipped (bounds too tight?)
    out_of_bounds = np.nonzero((x0 < lb) | (x0 > ub))[0]
    if len(out_of_bounds):
        labels = layout.labels()
        clipped = ', '.join(f"{labels[j][1]} {labels[j][2]}={x0[j]:+.4f} -> [{lb[j]:g}, {ub[j]:g}]"
                            for j in out_of_bounds)
        warnings.warn(f"[BA] Initial values were clipped: {clipped}. [distortion_bounds] too tight?")

    x0 = np.clip(x0, lb, ub)

    # Prepare fixed params and weights (JAX-ready)
    points_weights_np = (visibility_mask > 0).astype(np.float32)

    # Calculate advanced weights using the JAX kernel
    img_pts_jax = jnp.array(points2d_observed)
    points_weights_jax = jax_residual_weights(
        points2d=img_pts_jax,
        visibility_mask=jnp.array(points_weights_np),
        K=jnp.array(K),
        edge_weight=settings.edge_weight,
        edge_falloff=settings.edge_falloff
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
        'depth_weight': 1e5 / depth,
        **{k: jnp.array(v) for k, v in layout.arrays().items()}
    }

    # Prepare prior information from covariances
    prior_info = PriorInfo.build(layout, initial_params, covariance_intrinsics, covariance_extrinsics,
                                 object_points, object_points_std, prior_K, known_distances)

    # Compiled once per layout structure, data is passed in
    data = (fixed_params, img_pts_jax, points_weights_jax, prior_info)

    # Scipy wrappers (they bridge the NumPy -> JAX -> NumPy merry-go-round)
    def fun_wrapped(x):
        return np.array(fns['cost'](x, *data), dtype=np.float64)

    # Cauchy loss is for the reprojection residuals. The depth barrier and the priors
    # keep their full weight.
    nb_reprojection = 2 * C * P * N

    def reprojection_loss(z):
        rho = np.stack([z, np.ones_like(z), np.zeros_like(z)])
        zr = z[:nb_reprojection]
        rho[:, :nb_reprojection] = np.log1p(zr), 1.0 / (1.0 + zr), -1.0 / (1.0 + zr) ** 2
        return rho

    # Dense or sparse Jacobian

    nb_residuals = 3 * C * P * N  # (priors are negligible?)
    nb_params = layout.size
    use_sparse = settings.jacobian_mode == 'sparse' or (settings.jacobian_mode == 'auto' and (
            nb_residuals * nb_params ** 2 > DENSE_SOLVE_COST_LIMIT or nb_residuals * nb_params > SPARSE_JACOBIAN_THRESHOLD))

    fns = _functions(layout, use_sparse)

    if use_sparse:
        # One forward pass (JVP) per colour
        key = (
            layout.key,
            prior_info.extrinsics_srim is not None,
            prior_info.intrinsics_srim is not None,
            prior_info.points_mean is not None,
            None if known_distances is None else np.asarray(known_distances[0]).tobytes()
        )
        pattern = _patterns.get(key)

        if pattern is None:
            S = layout.sparsity(prior_info)
            pattern = JacobianPattern(layout, S, color_jacobian_columns(S))

            if len(_patterns) >= 4:
                _patterns.pop(next(iter(_patterns)))
            _patterns[key] = pattern

        colors = pattern.colors
        nb_colors = int(colors.max()) + 1 if len(colors) else 0

        seeds_np = np.zeros((nb_colors, layout.size), dtype=np.float32)
        seeds_np[colors, np.arange(layout.size)] = 1.0
        seeds = jnp.array(seeds_np)

        def jac_wrapped(x):     # (nb_colors, nb_residuals)
            return CompressedJacobian(pattern, np.asarray(fns['jac'](jnp.asarray(x, dtype=jnp.float32), seeds, *data)))

    else:
        def jac_wrapped(x):
            return np.array(fns['jac'](x, *data))

    # Setup pretty progress report
    def status_formatter(match):
        rms, mre = match.groups()
        return f"| RMS: {rms} px | MRE: {mre} px"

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
                        pattern=r"RMS: ([0-9\.]+) px, MRE: ([0-9\.]+) px",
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
                f_scale=settings.outlier_scale,
                tolerance=settings.tolerance,
                max_nfev=settings.max_evaluations,
                local_blocks=layout.local_blocks(),
                nb_robust=nb_reprojection,
                basis=partial(layout.step_basis, cameras_poses=np.asarray(cameras_poses, dtype=np.float64))
            )
        else:
            # Solved for (x - x0) / x_scale (so xtol does not depend on units or world origin)
            x0 = np.asarray(x0)
            res = least_squares(
                lambda z: fun_wrapped(x0 + z * scales), np.zeros_like(x0),
                jac=lambda z: np.asarray(jac_wrapped(x0 + z * scales)) * scales,
                bounds=((np.asarray(lb) - x0) / scales, (np.asarray(ub) - x0) / scales),
                method='trf',
                loss=reprojection_loss,
                f_scale=settings.outlier_scale,
                ftol=settings.tolerance,
                xtol=settings.tolerance,
                gtol=settings.tolerance,
                max_nfev=settings.max_evaluations,
                verbose=ls_verbose
            )
            res.x = x0 + res.x * scales

    # Unpack (NumPy)
    K_opt, D_opt, cam_rvecs_opt, cam_tvecs_opt, obj_points_opt, obj_rvecs_opt, obj_tvecs_opt = layout.unpack(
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
        rms = float(np.sqrt(np.sum(residual_norms_sq) / n_valid))
        mre = float(np.sum(np.sqrt(residual_norms_sq[valid_mask])) / n_valid)
    else:
        rms = np.inf
        mre = np.inf

    # Per-view (per-pose) RMS
    valid_per_view = valid_mask.sum(axis=(0, 2))
    sum_sq_per_view = residual_norms_sq.sum(axis=(0, 2))
    # TODO: this divide needs to be safe
    rms_per_view = np.sqrt(sum_sq_per_view / np.maximum(valid_per_view, 1))
    rms_per_view = np.where(valid_per_view > 0, rms_per_view, np.inf)

    # Per-camera RMS
    valid_per_cam = valid_mask.sum(axis=(1, 2))
    sum_sq_per_cam = residual_norms_sq.sum(axis=(1, 2))
    rms_per_camera = np.sqrt(sum_sq_per_cam / np.maximum(valid_per_cam, 1))
    rms_per_camera = np.where(valid_per_cam > 0, rms_per_camera, np.inf)

    results = {
        'K_opt': np.asarray(K_opt),
        'D_opt': np.asarray(D_opt),
        'camera_poses_opt': np.asarray(cam_poses_opt),
        'object_poses_opt': np.asarray(obj_poses_opt),
        'object_points_opt': np.asarray(obj_points_opt if prior_info.points_mean is None else jnp.where(
            prior_info.points_std <= 0, prior_info.points_mean, obj_points_opt)),
        'rms': rms,
        'mre': mre,
        'nb_obs': int(n_valid),
        'rms_per_view': rms_per_view,
        'rms_per_camera': rms_per_camera,
        'cost': float(res.cost),
        'status': res.status,
        'message': res.message,
        'layout': layout
    }

    # Jacobian at the solution and posterior covariance
    frames = np.broadcast_to(np.arange(P)[:, None], (C, P, N)).ravel()

    prior_std = np.full(len(res.fun) - 3 * C * P * N, prior_noise)
    if pp_std is not None and prior_info.intrinsics_srim is not None:
        first = 0 if prior_info.extrinsics_srim is None else prior_info.extrinsics_srim[..., 0].size
        names = [layout.k_names[i] if i < layout.nb_k else '' for i in layout.intr_free]
        rows = first + np.arange(C * len(names)).reshape(C, -1)[:, [n in ('cx', 'cy') for n in names]]
        used = np.sqrt(np.asarray(covariance_intrinsics)[:, [2, 3], [2, 3]])
        prior_std[rows] = (np.reshape(pp_std, (-1, 1)) / used)[:, [n in names for n in ('cx', 'cy')]]

    try:
        J = jac_wrapped(res.x).tocsr() if use_sparse else jac_wrapped(res.x)
        results['jacobian'] = csr_matrix(J)
        full_cov, cov_intr_final, cov_extr_final = covariance_from_jacobian(
            res, J, layout,
            nb_data=3 * C * P * N,
            nb_observed=2 * int(n_valid),
            frames=np.concatenate([np.repeat(frames, 2), frames]),
            prior_std=prior_std,
            board=object_points if object_poses is not None else None
        )

        if cov_intr_final is not None:
            results['covariance_intrinsics'] = layout.to_stored(cov_intr_final, covariance_intrinsics)

        if cov_extr_final is not None:
            results['covariance_extrinsics'] = cov_extr_final

        results['covariance_cameras'] = layout.camera_covariance(full_cov, np.asarray(cam_rvecs_opt))

    except Exception as e:
        warnings.warn(f"Failed to estimate covariance: {e}")

    # Coefficients close to their bounds: poorly observable or bounds too tight
    diagnostics = layout.near_bounds(np.asarray(res.x), lb, ub)
    results['distortion_diagnostics'] = diagnostics

    if diagnostics:
        warnings.warn(f"[BA] Distortion at its bounds: {', '.join(diagnostics)}.")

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

        folded = [f"cam {i}: {100 * f:.1f}%" for i, f in enumerate(observed) if f > MAX_FOLD]
        if folded:
            warnings.warn(f"[BA] Distortion model folds over observations ({', '.join(folded)}): wrong model?")

    except Exception as e:
        warnings.warn(f"[BA] Could not check where the distortion model is invertible: {e}")

    return res.success, results
