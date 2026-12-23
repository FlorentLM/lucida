import numpy as np
from typing import Optional, Dict, Union, Tuple
from numpy.typing import ArrayLike
from .ops import align_batch_dims, intersect_aabb, finite_weights, _tiny, _eps
from .projective import px_to_norm, px_to_ray, world_to_cam, cam_to_norm, norm_to_px


def safe_nanmean(arr: ArrayLike, axis: Optional[Union[int, Tuple[int, ...]]] = None) -> np.ndarray:
    """Compute mean ignoring NaN values, returning NaN if all values are NaN."""

    arr = np.asarray(arr)

    is_valid = np.isfinite(arr)
    arr_safe = np.where(is_valid, arr, 0.0)
    sums = np.sum(arr_safe, axis=axis)
    counts = np.sum(is_valid.astype(np.float64), axis=axis)
    safe_counts = np.maximum(counts, 1.0)
    result = sums / safe_counts

    return np.where(counts > 0, result, np.nan)


def safe_nanmin(arr: ArrayLike, axis: Optional[Union[int, Tuple[int, ...]]] = None) -> np.ndarray:
    """Compute min ignoring NaN values, returning NaN if all values are NaN."""

    arr = np.asarray(arr)

    is_valid = np.isfinite(arr)
    arr_safe = np.where(is_valid, arr, np.inf)
    min_val = np.min(arr_safe, axis=axis)
    has_data = np.any(is_valid, axis=axis)

    return np.where(has_data, min_val, np.nan)


def safe_nanmax(arr: ArrayLike, axis: Optional[Union[int, Tuple[int, ...]]] = None) -> np.ndarray:
    """Compute max ignoring NaN values, returning NaN if all values are NaN."""

    arr = np.asarray(arr)

    is_valid = np.isfinite(arr)
    arr_safe = np.where(is_valid, arr, -np.inf)
    max_val = np.max(arr_safe, axis=axis)
    has_data = np.any(is_valid, axis=axis)

    return np.where(has_data, max_val, np.nan)


def segment_distance(
        points: np.ndarray,
        segments: np.ndarray,
) -> np.ndarray:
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

    dot_ap_ab = np.sum(ap * ab, axis=-1)
    dot_ab_ab = np.sum(ab * ab, axis=-1)

    t = dot_ap_ab / (dot_ab_ab + _tiny)
    t = np.clip(t, 0.0, 1.0)

    closest = a + t[..., None] * ab

    return np.linalg.norm(points - closest, axis=-1)


def ray_distance(
        points3d: np.ndarray,
        ray_origins: np.ndarray,
        ray_directions: np.ndarray
) -> np.ndarray:
    """
    Distance between 3D points and rays.

    Args:
        points3d: Points (..., 3)
        ray_origins: Ray origins (..., 3)
        ray_directions: Normalised ray directions (..., 3)

    Returns:
        Distances (...,)
    """
    v = points3d - ray_origins
    along = np.sum(v * ray_directions, axis=-1, keepdims=True)
    return np.linalg.norm(v - along * ray_directions, axis=-1)


def ellipse_distance(
        points: np.ndarray,
        ellipse: tuple
) -> np.ndarray:
    """
    Signed distance between 2D points and an ellipse, positive outside.

    Args:
        points: Points (..., 2)
        ellipse: same as OpenCV: centre, axes, angle of first axis (in degrees)

    Returns:
        Distances (...,)
    """
    center, axes, angle = ellipse
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    d = (points - np.asarray(center)) @ np.array([[c, -s], [s, c]])
    q = np.linalg.norm(d / (np.asarray(axes) / 2), axis=-1)     # 1 on the ellipse
    return (q - 1) * np.linalg.norm(d, axis=-1) / (q + _tiny)


def epipolar_line_distance(
        points_src: np.ndarray,
        points_tgt: np.ndarray,
        F: np.ndarray
) -> np.ndarray:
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

    ones = np.ones((*points_src.shape[:-1], 1), dtype=points_src.dtype)
    p1_h = np.concatenate([points_src, ones], axis=-1)
    p2_h = np.concatenate([points_tgt, ones], axis=-1)

    # Epiline in target image: l = F @ p1
    l = np.einsum('...ij,...j->...i', F, p1_h)

    # Distance = |p2 · l| / ||l[:2]||
    num = np.abs(np.sum(p2_h * l, axis=-1))
    denom = np.linalg.norm(l[..., :2], axis=-1) + _tiny

    return num / denom


def epipolar_distance(
        points2d_A: np.ndarray,
        points2d_B: np.ndarray,
        F: np.ndarray
) -> np.ndarray:
    """
    How far two points are from being views of the same 3D point.
    Distance to each other's epipolar line (larger of the two).

    Args:
        points2d_A: Points in the first view, undistorted (..., 2)
        points2d_B: Points in the second view, undistorted (..., 2)
        F: Fundamental matrix from the first view to the second (..., 3, 3)

    Returns:
        Distances (...,), in units of the points
    """
    return np.maximum(
        epipolar_line_distance(points2d_A, points2d_B, F),
        epipolar_line_distance(points2d_B, points2d_A, np.swapaxes(F, -1, -2))
    )


def epipolar_segment_distance(
        points_px_src: np.ndarray,
        points_px_tgt: np.ndarray,
        T_w2c_src: np.ndarray,
        T_w2c_tgt: np.ndarray,
        K_src: np.ndarray,
        K_tgt: np.ndarray,
        aabb_min: Optional[np.ndarray] = None,
        aabb_max: Optional[np.ndarray] = None,
        depth_range: Tuple[float, float] = (0.1, 1000.0)
) -> np.ndarray:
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

    R_c2w = np.swapaxes(R_w2c, -1, -2)
    origin = -np.einsum('...ij,...j->...i', R_c2w, t_w2c)

    # Ray direction: px -> norm -> ray in camera, then rotate to world
    dirs_cam = px_to_ray(points_px_src, K_src)
    dirs_world = np.einsum('...ij,...j->...i', R_c2w, dirs_cam)

    # Compute 3D segment endpoints
    if aabb_min is not None and aabb_max is not None:
        p_near, p_far, mask = intersect_aabb(origin, dirs_world, aabb_min, aabb_max)
    else:
        d_min = np.asarray(depth_range[0], dtype=np.float64)
        d_max = np.asarray(depth_range[1], dtype=np.float64)
        p_near = origin + dirs_world * d_min
        p_far = origin + dirs_world * d_max
        mask = np.ones(origin.shape[:-1], dtype=bool)

    segments_3d = np.stack([p_near, p_far], axis=-2)  # (..., 2, 3)

    # Project segment to target image (linear, no distortion)
    # world -> cam
    points_cam = world_to_cam(segments_3d, T_w2c_tgt)
    # cam -> norm
    points_norm = cam_to_norm(points_cam)
    # norm -> px
    f = np.stack([K_tgt[..., 0, 0], K_tgt[..., 1, 1]], axis=-1)
    c = K_tgt[..., :2, 2]
    f_aligned = align_batch_dims(points_norm.ndim - 1, f, data_dims=1)
    c_aligned = align_batch_dims(points_norm.ndim - 1, c, data_dims=1)
    segments_px = points_norm * f_aligned + c_aligned  # (..., 2, 2)

    # Compute distance from target point to epipolar segment
    dists = segment_distance(points_px_tgt, segments_px)

    return np.where(mask, dists, 1e6)   # huge distance for non-intersecting rays


def reprojection_metrics(
        points_observed: np.ndarray,
        points_reprojected: np.ndarray,
        visibility_mask: Optional[np.ndarray] = None,
        per_view_errors: bool = False,
        per_point_errors: bool = False,
        return_residuals: bool = False,
        view_axis: int = 0,
        points3d: Optional[np.ndarray] = None,
        camera_centers: Optional[np.ndarray] = None
) -> Dict[str, Union[float, np.ndarray]]:
    """
    Calculate reprojection error metrics.

    Both inputs should be in the same coordinate space (typically pixels).
    This function is agnostic to whether they're distorted or undistorted,
    but they must be consistent.

    Args:
        points_observed: Observed 2D points (..., N, 2)
        points_reprojected: Reprojected 2D points (..., N, 2)
        visibility_mask: Optional mask (..., N) (or weights, only zeros matter)
        per_view_errors: Include 'rms_per_view' and 'mre_per_view'
        per_point_errors: Include 'mre_per_point', 'observation_count', 'std_per_point'
        return_residuals: Include 'residuals' (dx, dy)
        view_axis: Axis representing different views (default 0)
        points3d: Optional (..., N, 3) for parallax calculation
        camera_centers: Optional (..., C, 3) for parallax calculation

    Returns:
        Dictionary with 'rms', 'mre', and optional per-point/per-view metrics.
    """
    final_mask = finite_weights(points_observed, points_reprojected, weights=visibility_mask)[0] != 0

    # Calculate residuals
    diff = points_observed - points_reprojected
    sq_diff = np.sum(np.square(diff), axis=-1)
    dist = np.sqrt(sq_diff)

    sq_diff_safe = np.where(final_mask, sq_diff, 0.0)
    dist_safe = np.where(final_mask, dist, 0.0)

    # Global metrics
    total_count = np.sum(final_mask.astype(np.float32))
    safe_total_count = np.maximum(total_count, 1.0)

    total_sse = np.sum(sq_diff_safe)

    # Euclidean RMS
    rms_euclidean = np.sqrt(total_sse / safe_total_count)

    # Mean Reprojection Error
    mre = np.sum(dist_safe) / safe_total_count

    # Global Standard Deviation
    variance = (rms_euclidean ** 2) - (mre ** 2)
    std = np.sqrt(np.maximum(variance, 0.0))

    # Nothing to measure: inf error
    has_data = total_count > 0

    rms_euclidean = np.where(has_data, rms_euclidean, np.inf)[()]
    mre = np.where(has_data, mre, np.inf)[()]
    std = np.where(has_data, std, np.nan)[()]

    results = {
        'rms': rms_euclidean,
        'rms_euclidean': rms_euclidean,
        'mre': mre,
        'std': std
    }

    if return_residuals:
        # NaNs for invalid points so they don't look like perfect 0.0 error
        results['residuals'] = np.where(final_mask[..., None], diff, np.nan)

    if per_point_errors:
        count_per_point = np.sum(final_mask.astype(np.float32), axis=view_axis)
        has_data = count_per_point > 0
        safe_point_counts = np.maximum(count_per_point, 1.0)

        results['observation_count'] = count_per_point

        sum_dist_per_point = np.sum(dist_safe, axis=view_axis)
        mre_per_point = sum_dist_per_point / safe_point_counts

        # set undefined points to NaN
        results['mre_per_point'] = np.where(has_data, mre_per_point, np.nan)

        sum_sq_dist_per_point = np.sum(sq_diff_safe, axis=view_axis)
        mean_sq_dist = sum_sq_dist_per_point / safe_point_counts
        variance_per_point = np.maximum(mean_sq_dist - (mre_per_point ** 2), 0.0)
        results['std_per_point'] = np.where(has_data, np.sqrt(variance_per_point), np.nan)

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

        count_per_view = np.sum(final_mask.astype(np.float32), axis=sum_axes)
        has_data_view = count_per_view > 0
        safe_view_counts = np.maximum(count_per_view, 1.0)

        # collapsing all non-view dims (e.g. time and points)
        sse_per_view = np.sum(sq_diff_safe, axis=sum_axes)
        rms_per_view = np.sqrt(sse_per_view / safe_view_counts)
        results['rms_per_view'] = np.where(has_data_view, rms_per_view, np.nan)

        sum_dist_per_view = np.sum(dist_safe, axis=sum_axes)
        mre_per_view = sum_dist_per_view / safe_view_counts
        results['mre_per_view'] = np.where(has_data_view, mre_per_view, np.nan)

    return results


def parallax_score(
        points3d: np.ndarray,
        camera_centers: np.ndarray,
        visibility_mask: np.ndarray
) -> np.ndarray:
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
    dists = np.linalg.norm(vecs, axis=-1, keepdims=True)
    dirs = vecs / (dists + _tiny)

    # Mask out invisible cameras
    valid_dirs = np.where(visibility_mask.astype(bool)[..., None], dirs, 0.0)
    counts = np.sum(visibility_mask.astype(np.float32), axis=0)

    # Compute mean direction magnitude
    safe_counts = np.maximum(counts, 1.0)
    mean_vector = np.sum(valid_dirs, axis=0) / safe_counts[..., None]
    magnitude = np.linalg.norm(mean_vector, axis=-1)

    # invert: scattered cameras = high score
    return 1.0 - magnitude


def quaternion_distance(
        q1: np.ndarray,
        q2: np.ndarray
) -> np.ndarray:
    """
    Compute geodesic angular distance between unit quaternions.

    Distance = 2 * arccos(|<q1, q2>|)

    Args:
        q1: First quaternions (..., 4)
        q2: Second quaternions (..., 4)

    Returns:
        Angular distances in radians (...,)
    """
    d = np.abs(np.sum(q1 * q2, axis=-1))
    d = np.clip(d, -1.0 + _eps, 1.0 - _eps)
    return 2.0 * np.arccos(d)


def angular_distance(
        R1: np.ndarray,
        R2: np.ndarray
) -> np.ndarray:
    """
    Compute geodesic angular distance between rotation matrices.

    Args:
        R1: First rotation matrices (..., 3, 3)
        R2: Second rotation matrices (..., 3, 3)

    Returns:
        Angles in radians (...,)
    """
    trace = np.sum(R1 * R2, axis=(-1, -2))
    cos_theta = (trace - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0 + _eps, 1.0 - _eps)
    return np.arccos(cos_theta)


def pairwise_angular_distance(
        R_A: np.ndarray,
        R_B: np.ndarray
) -> np.ndarray:
    """
    Compute angular distance between every pair of rotation matrices.

    Args:
        R_A: Set A of rotation matrices (N, 3, 3)
        R_B: Set B of rotation matrices (M, 3, 3)

    Returns:
        Distance matrix (N, M) in radians
    """
    trace = np.einsum('nij,mij->nm', R_A, R_B)
    cos_theta = (trace - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0 + _eps, 1.0 - _eps)
    return np.arccos(cos_theta)