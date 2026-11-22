from functools import partial
from typing import Optional, Dict, Union, Tuple
from .backend import jit, xp, ArrayLike, xp_float, align_batch_dims, _tiny, _eps
from .ops import intersect_aabb
from .projective import px_to_norm, px_to_ray, world_to_cam, cam_to_norm, norm_to_px


def safe_nanmean(arr: ArrayLike, axis: Optional[Union[int, Tuple[int, ...]]] = None) -> xp.ndarray:
    """Compute mean ignoring NaN values, returning NaN if all values are NaN."""

    arr = xp.asarray(arr)

    is_valid = xp.isfinite(arr)
    arr_safe = xp.where(is_valid, arr, 0.0)
    sums = xp.sum(arr_safe, axis=axis)
    counts = xp.sum(is_valid.astype(xp_float), axis=axis)
    safe_counts = xp.maximum(counts, 1.0)
    result = sums / safe_counts

    return xp.where(counts > 0, result, xp.nan)


def safe_nanmin(arr: ArrayLike, axis: Optional[Union[int, Tuple[int, ...]]] = None) -> xp.ndarray:
    """Compute min ignoring NaN values, returning NaN if all values are NaN."""

    arr = xp.asarray(arr)

    is_valid = xp.isfinite(arr)
    arr_safe = xp.where(is_valid, arr, xp.inf)
    min_val = xp.min(arr_safe, axis=axis)
    has_data = xp.any(is_valid, axis=axis)

    return xp.where(has_data, min_val, xp.nan)


def safe_nanmax(arr: ArrayLike, axis: Optional[Union[int, Tuple[int, ...]]] = None) -> xp.ndarray:
    """Compute max ignoring NaN values, returning NaN if all values are NaN."""

    arr = xp.asarray(arr)

    is_valid = xp.isfinite(arr)
    arr_safe = xp.where(is_valid, arr, -xp.inf)
    max_val = xp.max(arr_safe, axis=axis)
    has_data = xp.any(is_valid, axis=axis)

    return xp.where(has_data, max_val, xp.nan)


@jit
def segment_distance(
        points: xp.ndarray,
        segments: xp.ndarray,
) -> xp.ndarray:
    """
    Compute shortest Euclidean distance from point(s) to line segment(s).
    Works in any coordinate space (2D or 3D).

    Args:
        points: Query points (..., 2 or 3)
        segments: Segment endpoints (..., 2, 2 or 3) where segments[..., 0, :] is start

    Returns:
        Distances (...,)
    """
    pts_batch_rank = points.ndim - 1
    seg_batch_rank = segments.ndim - 2  # segments data_dims=2 (start/end + coords)
    target_rank = max(pts_batch_rank, seg_batch_rank)

    points = align_batch_dims(target_rank, points, data_dims=1)
    segments = align_batch_dims(target_rank, segments, data_dims=2)

    a = segments[..., 0, :]
    b = segments[..., 1, :]

    ab = b - a
    ap = points - a

    dot_ap_ab = xp.sum(ap * ab, axis=-1)
    dot_ab_ab = xp.sum(ab * ab, axis=-1)

    t = dot_ap_ab / (dot_ab_ab + _tiny)
    t = xp.clip(t, 0.0, 1.0)

    closest = a + t[..., None] * ab

    return xp.linalg.norm(points - closest, axis=-1)


@jit
def epipolar_line_distance(
        points_src: xp.ndarray,
        points_tgt: xp.ndarray,
        F: xp.ndarray
) -> xp.ndarray:
    """
    Point-to-epipolar-line distance using fundamental matrix.

    Fast algebraic method. Computes distance from target point to the
    epipolar line induced by the source point. Works on undistorted pixels.

    Note: Unlike epipolar_distance_segment, this computes distance to the
    infinite epipolar line, not a bounded segment. This is faster but doesn't
    account for depth bounds.

    Args:
        points_src: Source points in undistorted pixels (..., 2)
        points_tgt: Target points in undistorted pixels (..., 2)
        F: Fundamental matrix from source to target camera (..., 3, 3)

    Returns:
        Distances in pixels (...,)
    """

    ones = xp.ones((*points_src.shape[:-1], 1), dtype=points_src.dtype)
    p1_h = xp.concatenate([points_src, ones], axis=-1)
    p2_h = xp.concatenate([points_tgt, ones], axis=-1)

    # Epiline in target image: l = F @ p1
    l = xp.einsum('...ij,...j->...i', F, p1_h)

    # Distance = |p2 · l| / ||l[:2]||
    num = xp.abs(xp.sum(p2_h * l, axis=-1))
    denom = xp.linalg.norm(l[..., :2], axis=-1) + _tiny

    return num / denom


@partial(jit, static_argnames=['depth_range'])
def epipolar_segment_distance(
        points_px_src: xp.ndarray,
        points_px_tgt: xp.ndarray,
        T_w2c_src: xp.ndarray,
        T_w2c_tgt: xp.ndarray,
        K_src: xp.ndarray,
        K_tgt: xp.ndarray,
        aabb_min: Optional[xp.ndarray] = None,
        aabb_max: Optional[xp.ndarray] = None,
        depth_range: Tuple[float, float] = (0.1, 1000.0)
) -> xp.ndarray:
    """
    Compute point-to-epipolar-segment distance in pixel space.

    Takes undistorted pixel coordinates (no distortion). The epipolar segment
    is defined either by AABB intersection or a near/far depth range.

    Note: This uses a linear pinhole model for the target projection.

    Args:
        points_px_src: Source points in undistorted pixels (..., 2)
        points_px_tgt: Target points in undistorted pixels (..., 2)
        T_w2c_src: Source world-to-camera transform (..., 4, 4)
        T_w2c_tgt: Target world-to-camera transform (..., 4, 4)
        K_src: Source intrinsics (..., 3, 3)
        K_tgt: Target intrinsics (..., 3, 3)
        aabb_min: Optional AABB minimum corner (3,)
        aabb_max: Optional AABB maximum corner (3,)
        depth_range: Fallback (near, far) depth if no AABB

    Returns:
        Distances in pixels (...,)
    """
    # Compute ray origin and direction in world frame
    R_w2c = T_w2c_src[..., :3, :3]
    t_w2c = T_w2c_src[..., :3, 3]

    R_c2w = xp.swapaxes(R_w2c, -1, -2)
    origin = -xp.einsum('...ij,...j->...i', R_c2w, t_w2c)

    # Ray direction: px -> norm -> ray in camera, then rotate to world
    dirs_cam = px_to_ray(points_px_src, K_src)
    dirs_world = xp.einsum('...ij,...j->...i', R_c2w, dirs_cam)

    # Compute 3D segment endpoints
    if aabb_min is not None and aabb_max is not None:
        p_near, p_far, mask = intersect_aabb(origin, dirs_world, aabb_min, aabb_max)
    else:
        d_min = xp.asarray(depth_range[0], dtype=xp_float)
        d_max = xp.asarray(depth_range[1], dtype=xp_float)
        p_near = origin + dirs_world * d_min
        p_far = origin + dirs_world * d_max
        mask = xp.ones(origin.shape[:-1], dtype=bool)

    segments_3d = xp.stack([p_near, p_far], axis=-2)  # (..., 2, 3)

    # Project segment to target image (linear, no distortion)
    # world -> cam
    points_cam = world_to_cam(segments_3d, T_w2c_tgt)
    # cam -> norm
    points_norm = cam_to_norm(points_cam)
    # norm -> px
    f = xp.stack([K_tgt[..., 0, 0], K_tgt[..., 1, 1]], axis=-1)
    c = K_tgt[..., :2, 2]
    f_aligned = align_batch_dims(points_norm.ndim - 1, f, data_dims=1)
    c_aligned = align_batch_dims(points_norm.ndim - 1, c, data_dims=1)
    segments_px = points_norm * f_aligned + c_aligned  # (..., 2, 2)

    # Compute distance from target point to epipolar segment
    dists = segment_distance(points_px_tgt, segments_px)

    return xp.where(mask, dists, 1e6)   # huge distance for non-intersecting rays


@partial(jit, static_argnames=['per_point_errors', 'per_view_errors', 'return_residuals', 'view_axis'])
def reprojection_metrics(
        points_observed: xp.ndarray,
        points_reprojected: xp.ndarray,
        visibility_mask: Optional[xp.ndarray] = None,
        per_view_errors: bool = False,
        per_point_errors: bool = False,
        return_residuals: bool = False,
        view_axis: int = 0,
        points3d: Optional[xp.ndarray] = None,
        camera_centers: Optional[xp.ndarray] = None
) -> Dict[str, Union[float, xp.ndarray]]:
    """
    Calculate reprojection error metrics.

    Both inputs should be in the same coordinate space (typically pixels).
    This function is agnostic to whether they're distorted or undistorted,
    but they must be consistent.

    Args:
        points_observed: Observed 2D points (..., N, 2)
        points_reprojected: Reprojected 2D points (..., N, 2)
        visibility_mask: Optional boolean mask (..., N)
        per_view_errors: Include 'rms_per_view' and 'mre_per_view'
        per_point_errors: Include 'mre_per_point', 'observation_count', 'std_per_point'
        return_residuals: Include 'residuals' (dx, dy)
        view_axis: Axis representing different views (default 0)
        points3d: Optional (..., N, 3) for parallax calculation
        camera_centers: Optional (..., C, 3) for parallax calculation

    Returns:
        Dictionary with 'rms', 'mre', and optional per-point/per-view metrics.
    """
    # Determine validity
    is_valid_observation = xp.isfinite(points_observed[..., 0])
    is_valid_projection = xp.isfinite(points_reprojected[..., 0])
    is_valid = is_valid_observation & is_valid_projection

    if visibility_mask is not None:
        final_mask = visibility_mask.astype(bool) & is_valid
    else:
        final_mask = is_valid

    # Calculate residuals
    diff = points_observed - points_reprojected
    sq_diff = xp.sum(xp.square(diff), axis=-1)
    dist = xp.sqrt(sq_diff)

    sq_diff_safe = xp.where(final_mask, sq_diff, 0.0)
    dist_safe = xp.where(final_mask, dist, 0.0)

    # Global metrics
    total_count = xp.sum(final_mask.astype(xp.float32))
    safe_total_count = xp.maximum(total_count, 1.0)

    total_sse = xp.sum(sq_diff_safe)

    # Euclidean RMS (standard PnP metric)
    rms_euclidean = xp.sqrt(total_sse / safe_total_count)

    # Component RMS (OpenCV calibrateCamera metric, divisor is 2*N)
    rms_component = xp.sqrt(total_sse / (2.0 * safe_total_count))

    # Mean Reprojection Error
    mre = xp.sum(dist_safe) / safe_total_count

    # Global Standard Deviation
    variance = (rms_euclidean ** 2) - (mre ** 2)
    std = xp.sqrt(xp.maximum(variance, 0.0))

    # Nothing to measure: inf error
    has_data = total_count > 0

    rms_euclidean = xp.where(has_data, rms_euclidean, xp.inf)[()]
    rms_component = xp.where(has_data, rms_component, xp.inf)[()]
    mre = xp.where(has_data, mre, xp.inf)[()]
    std = xp.where(has_data, std, xp.nan)[()]

    results = {
        'rms': rms_euclidean,
        'rms_euclidean': rms_euclidean,
        'rms_component': rms_component,
        'mre': mre,
        'std': std
    }

    if return_residuals:
        # NaNs for invalid points so they don't look like perfect 0.0 error
        results['residuals'] = xp.where(final_mask[..., None], diff, xp.nan)

    if per_point_errors:
        count_per_point = xp.sum(final_mask.astype(xp.float32), axis=view_axis)
        has_data = count_per_point > 0
        safe_point_counts = xp.maximum(count_per_point, 1.0)

        results['observation_count'] = count_per_point

        sum_dist_per_point = xp.sum(dist_safe, axis=view_axis)
        mre_per_point = sum_dist_per_point / safe_point_counts

        # set undefined points to NaN
        results['mre_per_point'] = xp.where(has_data, mre_per_point, xp.nan)

        sum_sq_dist_per_point = xp.sum(sq_diff_safe, axis=view_axis)
        mean_sq_dist = sum_sq_dist_per_point / safe_point_counts
        variance_per_point = xp.maximum(mean_sq_dist - (mre_per_point ** 2), 0.0)
        results['std_per_point'] = xp.where(has_data, xp.sqrt(variance_per_point), xp.nan)

        # Parallax
        if points3d is not None and camera_centers is not None:
            results['parallax_score'] = parallax_score(
                points3d=points3d,
                camera_centers=camera_centers,
                visibility_mask=final_mask
            )

    if per_view_errors:

        axes = tuple(range(sq_diff_safe.ndim))
        view_axes_tuple = (view_axis,) if isinstance(view_axis, int) else view_axis

        # sum over every axis that is not a view axis
        if len(axes) <= 1:
            sum_axes = axes
        else:
            sum_axes = tuple(ax for ax in axes if ax not in view_axes_tuple)

        count_per_view = xp.sum(final_mask.astype(xp.float32), axis=sum_axes)
        has_data_view = count_per_view > 0
        safe_view_counts = xp.maximum(count_per_view, 1.0)

        # collapsing all non-view dims (e.g. time and points)
        sse_per_view = xp.sum(sq_diff_safe, axis=sum_axes)
        rms_per_view = xp.sqrt(sse_per_view / safe_view_counts)
        results['rms_per_view'] = xp.where(has_data_view, rms_per_view, xp.nan)

        sum_dist_per_view = xp.sum(dist_safe, axis=sum_axes)
        mre_per_view = sum_dist_per_view / safe_view_counts
        results['mre_per_view'] = xp.where(has_data_view, mre_per_view, xp.nan)

    return results


@jit
def parallax_score(
        points3d: xp.ndarray,
        camera_centers: xp.ndarray,
        visibility_mask: xp.ndarray
) -> xp.ndarray:
    """
    Compute parallax quality score (0.0 to 1.0) for triangulated points.

    1.0 = excellent parallax (cameras spread around the point)
    0.0 = no parallax (cameras collinear relative to point)

    Args:
        points3d: 3D points (..., N, 3)
        camera_centers: Camera optical centers (C, 3) or (..., C, 3)
        visibility_mask: Which cameras see which point (C, ..., N)

    Returns:
        Parallax scores (..., N)
    """
    pts_expanded = points3d[None, ...]
    batch_rank_pts = points3d.ndim - 1
    centers_expanded = camera_centers

    for _ in range(batch_rank_pts):
        centers_expanded = centers_expanded[..., None, :]

    # Direction vectors from point to cameras
    vecs = centers_expanded - pts_expanded
    dists = xp.linalg.norm(vecs, axis=-1, keepdims=True)
    dirs = vecs / (dists + _tiny)

    # Mask out invisible cameras
    valid_dirs = xp.where(visibility_mask.astype(bool)[..., None], dirs, 0.0)
    counts = xp.sum(visibility_mask.astype(xp.float32), axis=0)

    # Compute mean direction magnitude
    safe_counts = xp.maximum(counts, 1.0)
    mean_vector = xp.sum(valid_dirs, axis=0) / safe_counts[..., None]
    magnitude = xp.linalg.norm(mean_vector, axis=-1)

    # invert: scattered cameras = high score
    return 1.0 - magnitude


@jit
def quaternion_distance(
        q1: xp.ndarray,
        q2: xp.ndarray
) -> xp.ndarray:
    """
    Compute geodesic angular distance between unit quaternions.

    Distance = 2 * arccos(|<q1, q2>|)

    Args:
        q1: First quaternions (..., 4)
        q2: Second quaternions (..., 4)

    Returns:
        Angular distances in radians (...,)
    """
    d = xp.abs(xp.sum(q1 * q2, axis=-1))
    d = xp.clip(d, -1.0 + _eps, 1.0 - _eps)
    return 2.0 * xp.arccos(d)


@jit
def angular_distance(
        R1: xp.ndarray,
        R2: xp.ndarray
) -> xp.ndarray:
    """
    Compute geodesic angular distance between rotation matrices.

    Args:
        R1: First rotation matrices (..., 3, 3)
        R2: Second rotation matrices (..., 3, 3)

    Returns:
        Angles in radians (...,)
    """
    trace = xp.sum(R1 * R2, axis=(-1, -2))
    cos_theta = (trace - 1.0) / 2.0
    cos_theta = xp.clip(cos_theta, -1.0 + _eps, 1.0 - _eps)
    return xp.arccos(cos_theta)


@jit
def pairwise_angular_distance(
        R_A: xp.ndarray,
        R_B: xp.ndarray
) -> xp.ndarray:
    """
    Compute angular distance between every pair of rotation matrices.

    Args:
        R_A: Set A of rotation matrices (N, 3, 3)
        R_B: Set B of rotation matrices (M, 3, 3)

    Returns:
        Distance matrix (N, M) in radians
    """
    trace = xp.einsum('nij,mij->nm', R_A, R_B)
    cos_theta = (trace - 1.0) / 2.0
    cos_theta = xp.clip(cos_theta, -1.0 + _eps, 1.0 - _eps)
    return xp.arccos(cos_theta)