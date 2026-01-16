from functools import partial
from typing import Optional, Dict, Union, Tuple
from .backend import jit, xp, ArrayLike, xp_float, align_batch_dims, _tiny, _eps
from .ops import intersect_aabb
from .projective import pixels_to_rays, project_to_normalized


def safe_nanmean(arr: ArrayLike, axis: Optional[Union[int, Tuple[int, ...]]] = None) -> xp.ndarray:
    arr = xp.asarray(arr)

    is_valid = xp.isfinite(arr)
    arr_safe = xp.where(is_valid, arr, 0.0)
    sums = xp.sum(arr_safe, axis=axis)
    counts = xp.sum(is_valid.astype(xp_float), axis=axis)
    safe_counts = xp.maximum(counts, 1.0)
    result = sums / safe_counts

    return xp.where(counts > 0, result, xp.nan)

def safe_nanmin(arr: ArrayLike, axis: Optional[Union[int, Tuple[int, ...]]] = None) -> xp.ndarray:
    arr = xp.asarray(arr)

    is_valid = xp.isfinite(arr)
    arr_safe = xp.where(is_valid, arr, xp.inf)
    min_val = xp.min(arr_safe, axis=axis)
    has_data = xp.any(is_valid, axis=axis)

    return xp.where(has_data, min_val, xp.nan)


def safe_nanmax(arr: ArrayLike, axis: Optional[Union[int, Tuple[int, ...]]] = None) -> xp.ndarray:
    arr = xp.asarray(arr)

    is_valid = xp.isfinite(arr)
    arr_safe = xp.where(is_valid, arr, -xp.inf)
    max_val = xp.max(arr_safe, axis=axis)
    has_data = xp.any(is_valid, axis=axis)

    return xp.where(has_data, max_val, xp.nan)


@jit
def segment_distance(
        points3d: xp.ndarray,
        segments: xp.ndarray,
) -> xp.ndarray:
    """
    Computes the shortest Euclidean distance from point(s) P to line segment(s) AB,
    in 2D or 3D.

    Args:
        points3d: Point(s) to query (..., 2 or 3)
        segments: Start and end point(s) of the segment(s) (..., 2 or 3)

    Returns:
        Distance(s) (..., )
    """

    # Determine target batch rank
    pts_batch_rank = points3d.ndim - 1  # points data_dims=1
    seg_batch_rank = segments.ndim - 2  # segments data_dims=2 (start/end + coords)

    target_rank = max(pts_batch_rank, seg_batch_rank)

    # Align ranks (inserts singleton dims at the start of batch dims)
    points3d = align_batch_dims(target_rank, points3d, data_dims=1)
    segments = align_batch_dims(target_rank, segments, data_dims=2)

    a = segments[..., 0, :]
    b = segments[..., 1, :]

    ab = b - a
    ap = points3d - a

    dot_ap_ab = xp.sum(ap * ab, axis=-1)
    dot_ab_ab = xp.sum(ab * ab, axis=-1)

    t = dot_ap_ab / (dot_ab_ab + _tiny)
    t = xp.clip(t, 0.0, 1.0)

    closest = a + t[..., None] * ab

    return xp.linalg.norm(points3d - closest, axis=-1)


@partial(jit, static_argnames=['depth_range'])
def epipolar_distance(
        points2d_src: xp.ndarray,
        points2d_tgt: xp.ndarray,
        T_src: xp.ndarray,
        T_tgt: xp.ndarray,
        K_src: xp.ndarray,
        K_tgt: xp.ndarray,
        aabb_min: Optional[xp.ndarray] = None,
        aabb_max: Optional[xp.ndarray] = None,
        depth_range: Tuple[float, float] = (0.1, 1000.0)
) -> xp.ndarray:
    """
    Computes the point-to-epipolar segment distance between two sets of 2D observations.
    The segment is defined either an AABB, or by a near/far depth range along the ray.

    The projection to the target image uses a linear pinhole model (no distortion).

    Args:
        points2d_src: Source points (..., 2)
        points2d_tgt: Target points (..., 2)
        T_src: Source world-to-camera T matrix (..., 4, 4)
        T_tgt: Target world-to-camera T matrix (..., 4, 4)
        K_src: Source K matrix (..., 3, 3)
        K_tgt: Target K matrix (..., 3, 3)
        aabb_min: Optional AABB min (3,)
        aabb_max: Optional AABB max (3,)
        depth_range: Fallback depth range (near, far) if no AABB

    Returns:
        distances: Euclidean distances in pixels (..., )
    """

    # Raycast source
    R_w2c = T_src[..., :3, :3]
    t_w2c = T_src[..., :3, 3]

    R_c2w = xp.swapaxes(R_w2c, -1, -2)
    origin = -xp.einsum('...ij,...j->...i', R_c2w, t_w2c)

    # Ray direction in world frame
    dirs_cam = pixels_to_rays(points2d_src, K_src)
    dirs_world = xp.einsum('...ij,...j->...i', R_c2w, dirs_cam)

    # Define 3D segments (AABB or depth)
    if aabb_min is not None and aabb_max is not None:
        p_near, p_far, mask = intersect_aabb(origin, dirs_world, aabb_min, aabb_max)
    else:
        d_min = xp.asarray(depth_range[0], dtype=xp_float)
        d_max = xp.asarray(depth_range[1], dtype=xp_float)
        p_near = origin + dirs_world * d_min
        p_far = origin + dirs_world * d_max
        mask = xp.ones(origin.shape[:-1], dtype=bool)

    segments_3d = xp.stack([p_near, p_far], axis=-2)

    # Project to target (linear)
    segments_norm = project_to_normalized(segments_3d, T_tgt)
    f = xp.stack([K_tgt[..., 0, 0], K_tgt[..., 1, 1]], axis=-1)
    c = K_tgt[..., :2, 2]
    f_aligned = align_batch_dims(segments_norm.ndim - 1, f, data_dims=1)
    c_aligned = align_batch_dims(segments_norm.ndim - 1, c, data_dims=1)

    segments_2d = segments_norm * f_aligned + c_aligned

    # Compute distance and mask
    dists = segment_distance(points2d_tgt, segments_2d)

    return xp.where(mask, dists, 1e6) # huge distance for non-intersecting rays


@partial(jit, static_argnames=['per_point_errors', 'per_view_errors', 'return_residuals', 'view_axis'])
def reprojection_metrics(
        points2d_observed: xp.ndarray,
        points2d_reprojected: xp.ndarray,
        visibility_mask: Optional[xp.ndarray] = None,
        per_view_errors: bool = False,
        per_point_errors: bool = False,
        return_residuals: bool = False,
        view_axis: int = 0,
        points3d: Optional[xp.ndarray] = None,
        camera_centers: Optional[xp.ndarray] = None
) -> Dict[str, Union[float, xp.ndarray]]:
    """
    Calculates various reprojection error metrics.

    Invalid points (masked out or NaN) result in NaNs in per-point/per-view outputs,
    and are excluded from global RMS calculations.

    Args:
        points2d_observed: Observed 2D image points (..., N, 2). Usually (C, N, 2)
        points2d_reprojected: Reprojected 2D image points (..., N, 2)
        visibility_mask: Optional explicit Boolean mask (..., N)
        per_view_errors: If True, include 'rms_per_view' and 'mre_per_view' in output
        per_point_errors: If True, include 'mre_per_point', 'observation_count', 'std_per_point'
        return_residuals: If True, include 'residuals' (dx, dy) in output. Invalid residuals are NaN.
        view_axis: The axis representing the different views/cameras (default 0).
        points3d: Optional (..., N, 3). Required for parallax calculation.
        camera_centers: Optional (..., C, 3). Required for parallax calculation.

    Returns:
        Dictionary with 'rms', 'mre', and optional per-point/per-view errors.
    """

    # Infer validity from data
    # Check if observation is finite and if projection is finite
    # (projection can be NaN if point is behind camera)
    is_valid_observation = xp.isfinite(points2d_observed[..., 0])
    is_valid_projection = xp.isfinite(points2d_reprojected[..., 0])
    is_valid = is_valid_observation & is_valid_projection

    # Combine with explicit mask if provided
    if visibility_mask is not None:
        final_mask = visibility_mask.astype(bool) & is_valid
    else:
        final_mask = is_valid

    # Calculate raw differences (residuals)
    diff = points2d_observed - points2d_reprojected

    # Compute raw squared differences
    # (if inputs are NaN, sq_diff is NaN, but they are filtered out using final_mask below)
    sq_diff = xp.sum(xp.square(diff), axis=-1)  # (..., N)
    dist = xp.sqrt(sq_diff)  # (..., N)

    # Zero-out invalid/invisible points
    sq_diff_safe = xp.where(final_mask, sq_diff, 0.0)
    dist_safe = xp.where(final_mask, dist, 0.0)

    # Global count
    total_count = xp.sum(final_mask.astype(xp.float32))
    safe_total_count = xp.maximum(total_count, 1.0)

    # Global metrics
    total_sse = xp.sum(sq_diff_safe)

    # Euclidean RMS (standard PnP metric)
    rms_euclidean = xp.sqrt(total_sse / safe_total_count)

    # Component RMS (OpenCV calibrateCamera metric, divisor is 2*N)
    rms_component = xp.sqrt(total_sse / (2.0 * safe_total_count))

    # Mean Reprojection Error (human readable)
    mre = xp.sum(dist_safe) / safe_total_count

    # Global Standard Deviation
    variance = (rms_euclidean ** 2) - (mre ** 2)
    std = xp.sqrt(xp.maximum(variance, 0.0))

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
        # Assuming shape (C, N) where view_axis=0, sum over 0
        count_per_point = xp.sum(final_mask.astype(xp.float32), axis=view_axis)

        # Mask for points that have no valid observations
        has_data = count_per_point > 0
        safe_point_counts = xp.maximum(count_per_point, 1.0)

        results['observation_count'] = count_per_point

        # Mean Reprojection Error per point
        sum_dist_per_point = xp.sum(dist_safe, axis=view_axis)
        mre_per_point = sum_dist_per_point / safe_point_counts
        # Set undefined points to NaN
        results['mre_per_point'] = xp.where(has_data, mre_per_point, xp.nan)

        # Standard Deviation per point
        sum_sq_dist_per_point = xp.sum(sq_diff_safe, axis=view_axis)
        mean_sq_dist = sum_sq_dist_per_point / safe_point_counts
        variance_per_point = mean_sq_dist - (mre_per_point ** 2)
        variance_per_point = xp.maximum(variance_per_point, 0.0)  # numerical safety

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

        # Sum over every axis that is not a view axis
        if len(axes) <= 1:
            sum_axes = axes
        else:
            # sum_axes will be (1, 2) if input is (C, P, N) and view_axis is 0
            sum_axes = tuple(ax for ax in axes if ax not in view_axes_tuple)

        count_per_view = xp.sum(final_mask.astype(xp.float32), axis=sum_axes)
        has_data_view = count_per_view > 0
        safe_view_counts = xp.maximum(count_per_view, 1.0)

        # RMS per view (collapsing all non-view dimensions, e.g. time and points)
        sse_per_view = xp.sum(sq_diff_safe, axis=sum_axes)
        rms_per_view = xp.sqrt(sse_per_view / safe_view_counts)
        results['rms_per_view'] = xp.where(has_data_view, rms_per_view, xp.nan)

        # MRE per view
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
    Computes a score (0.0 to 1.0) representing the angular spread of cameras observing a point.

    1.0: Excellent parallax
    0.0: No parallax (cameras are effectively collinear/at the same spot relative to the point)

    Args:
        points3d: The 3D points (..., N, 3)
        camera_centers: Camera optical centres (C, 3) or (..., C, 3)
        visibility_mask: Which cameras see which point (C, ..., N)

    Returns:
        Parallax score (..., N)
    """

    # We want C to be the first dimension to broadcast against mask correctly
    pts_expanded = points3d[None, ...]  # (1, ..., N, 3)

    # points3d rank is (ndim - 1) (coordinates)
    # for instance (N, 3) -> 1 dim gap, (P, N, 3) -> 2 dim gap
    batch_rank_pts = points3d.ndim - 1
    centers_expanded = camera_centers

    # We assume camera_centers ends with (... C, 3)
    for _ in range(batch_rank_pts):
        centers_expanded = centers_expanded[..., None, :]

    # Calculate vectors (C, ..., N, 3)
    vecs = centers_expanded - pts_expanded

    # Normalise to unit direction vectors
    dists = xp.linalg.norm(vecs, axis=-1, keepdims=True)
    dirs = vecs / (dists + _tiny)

    # Mask out invisible cameras (set direction to 0)
    # visibility_mask: (C, ..., N)
    valid_dirs = xp.where(visibility_mask.astype(bool)[..., None], dirs, 0.0)
    counts = xp.sum(visibility_mask.astype(xp.float32), axis=0)  # sum over C (axis 0)

    # Magnitude of the *mean direction vector*
    # valid_dirs (C, ..., N, 3)
    # Sum over C (axis 0) aggregates cameras for each point
    safe_counts = xp.maximum(counts, 1.0)
    mean_vector = xp.sum(valid_dirs, axis=0) / safe_counts[..., None]

    magnitude = xp.linalg.norm(mean_vector, axis=-1)

    # invert so 1 is good, 0 is bad
    return 1.0 - magnitude


@jit
def quaternion_distance(
        q1: xp.ndarray,
        q2: xp.ndarray
) -> xp.ndarray:
    """
    Computes the geodesic angular distance (in radians) between two unit quaternions.
    Defined as 2 * acos(|<q1, q2>|).

    Args:
        q1: First set of quaternions (..., 4)
        q2: Second set of quaternions (..., 4)

    Returns:
        Angular distance in radians (..., )
    """
    d = xp.abs(xp.sum(q1 * q2, axis=-1))
    d = xp.clip(d, -1.0 + _eps, 1.0 - _eps)  # clip for gradient safety
    return 2.0 * xp.arccos(d)


@jit
def angular_distance(
        R1: xp.ndarray,
        R2: xp.ndarray
) -> xp.ndarray:
    """
    Computes the element-wise geodesic angular distance between corresponding
    rotation matrices in two arrays.

    Args:
        R1: First set of rotation matrices (..., 3, 3)
        R2: Second set of rotation matrices (..., 3, 3)

    Returns:
        Angles in radians (..., )
    """

    # trace(R1 @ R2.T) is the sum of element-wise multiplication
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
    Computes the angular distance between EVERY matrix in R_A and EVERY matrix in R_B.
    Useful for comparing a trajectory against ground truth or finding nearest neighbors.

    Args:
        R_A: Set A of rotation matrices (N, 3, 3)
        R_B: Set B of rotation matrices (M, 3, 3)

    Returns:
        Matrix of angles in radians (N, M)
    """

    # Einstein summation to compute trace(Ra @ Rb.T) for all pairs
    trace = xp.einsum('nij,mij->nm', R_A, R_B)

    cos_theta = (trace - 1.0) / 2.0
    cos_theta = xp.clip(cos_theta, -1.0 + _eps, 1.0 - _eps)

    return xp.arccos(cos_theta)