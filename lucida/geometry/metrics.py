from functools import partial
from typing import Optional, Dict, Union
from .backend import jit, xp, align_batch_dims, _tiny, _eps


@jit
def segment_distance(
        points3d: xp.ndarray,
        segments: xp.ndarray,
) -> xp.ndarray:
    """
    Computes the shortest Euclidean distance from point(s) P to line segment(s) AB.

    Args:
        points3d: Point(s) to query (..., 3)
        segments: Start and end point(s) of the segment(s) (..., 2, 3)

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


@partial(jit, static_argnames=['per_point_errors'])
def reprojection_errors(
        points2d_observed: xp.ndarray,
        points2d_reprojected: xp.ndarray,
        visibility_mask: Optional[xp.ndarray] = None,
        per_view_errors: bool = False,
        per_point_errors: bool = False
) -> Dict[str, Union[float, xp.ndarray]]:
    """
    Calculates various reprojection error metrics.

    Args:
        points2d_observed: Observed 2D image points (..., N, 2)
        points2d_reprojected: Reprojected 2D image points (..., N, 2)
        visibility_mask: Boolean mask of visible points (..., N)
        per_point_errors: If True, include 'rms_per_view' and 'mre_per_view' in output
        per_point_errors: If True, include 'mre_per_point' in output

    Returns:
        Dictionary with 'rms' (also aliased to 'rms_euclidean'), 'rms_component', 'mre',
        and optional per-point ('mre_per_point') and per-view ('rms_per_view', 'mre_per_view') errors.
    """

    sq_diff = xp.square(points2d_observed - points2d_reprojected)

    if visibility_mask is not None:
        # Mask out invalid points in the sum
        sq_diff_masked = xp.where(visibility_mask[..., None], sq_diff, 0.0)
        count_per_view = xp.sum(visibility_mask.astype(xp.float32), axis=-1)
    else:
        sq_diff_masked = sq_diff
        # All points are valid
        N = points2d_observed.shape[-2]
        batch_shape = points2d_observed.shape[:-2]
        count_per_view = xp.full(batch_shape, N, dtype=xp.float32)

    # Global metrics (aggregated over all dimensions)
    total_sse = xp.sum(sq_diff_masked)
    total_count = xp.sum(count_per_view)
    safe_total_count = xp.maximum(total_count, 1.0)

    # Component RMS error: x and y treated as two independent observations.
    # Divisor is 2*N
    # This matches what cv2.CalibrateCamera() returns as the global RMS
    rms_component = xp.sqrt(total_sse / (2.0 * safe_total_count))

    # Euclidean RMS error: Standard RMS. Strictly related to MRE but penalizes outliers more.
    # Divisor is N
    # This is the one used in PnP
    rms_euclidean = xp.sqrt(total_sse / safe_total_count)

    # Mean Reprojection Error (MRE): Average pixel distance
    # This is the human-friendly one
    dist_per_point = xp.sqrt(xp.sum(sq_diff, axis=-1))  # (..., N)
    dist_masked = xp.where(visibility_mask, dist_per_point, 0.0) if visibility_mask is not None else dist_per_point
    mre = xp.sum(dist_masked) / safe_total_count

    results = {
        'rms_component': rms_component, # Matches calibrateCamera() return value
        'rms_euclidean': rms_euclidean, # Matches typical PnP expectation
        'mre': mre,                     # Best for humans-readable report
        'rms': rms_euclidean            # just an alias
    }

    # Per-point errors (optional)
    if per_point_errors:
        # For a single point, Euclidean RMS and MRE are the same thing
        if visibility_mask is not None:
            results['mre_per_point'] = xp.where(visibility_mask, dist_per_point, xp.nan)
        else:
            results['mre_per_point'] = dist_per_point

    # Per-view errors (optional)
    if per_view_errors:
        # Aggregating over the points axis (-2)
        safe_view_count = xp.maximum(count_per_view, 1.0) # to handle views with 0 valid points to avoid div/0
        # Sum of squared errors per view
        sse_per_view = xp.sum(xp.sum(sq_diff_masked, axis=-1), axis=-1)  # (...,)

        # Euclidean RMS per view
        rms_per_view = xp.sqrt(sse_per_view / safe_view_count)

        valid_view_mask = count_per_view > 0  # mask out views that had 0 points
        results['rms_per_view'] = xp.where(valid_view_mask, rms_per_view, xp.nan)

        # MRE per view
        sum_dist_per_view = xp.sum(dist_masked, axis=-1)
        mre_per_view = sum_dist_per_view / safe_view_count
        results['mre_per_view'] = xp.where(valid_view_mask, mre_per_view, xp.nan)

    return results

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

    Args:
        points2d_observed: Observed 2D image points (..., N, 2). Usually (C, N, 2)
        points2d_reprojected: Reprojected 2D image points (..., N, 2)
        visibility_mask: Boolean mask of visible points (..., N)
        per_view_errors: If True, include 'rms_per_view' and 'mre_per_view' in output
        per_point_errors: If True, include 'mre_per_point', 'observation_count', 'std_per_point'
        return_residuals: If True, include 'residuals' (dx, dy) in output
        view_axis: The axis representing the different views/cameras (default 0).
                   Used to aggregate per-point metrics.
        points3d: Optional (..., N, 3). Required for parallax calculation.
        camera_centers: Optional (..., C, 3). Required for parallax calculation.

    Returns:
        Dictionary with 'rms', 'mre', and optional per-point/per-view errors.
    """

    # Calculate raw differences (residuals)
    diff = points2d_observed - points2d_reprojected

    # Compute raw squared differences
    sq_diff = xp.sum(xp.square(diff), axis=-1)  # (..., N)
    dist = xp.sqrt(sq_diff)  # (..., N)

    if visibility_mask is not None:
        sq_diff_masked = xp.where(visibility_mask, sq_diff, 0.0)
        dist_masked = xp.where(visibility_mask, dist, 0.0)

        # Global count
        total_count = xp.sum(visibility_mask.astype(xp.float32))
    else:
        sq_diff_masked = sq_diff
        dist_masked = dist
        total_count = xp.array(points2d_observed.shape[:-1]).prod().astype(xp.float32)

    safe_total_count = xp.maximum(total_count, 1.0)

    # Global metrics
    total_sse = xp.sum(sq_diff_masked)

    # Euclidean RMS (standard PnP metric)
    rms_euclidean = xp.sqrt(total_sse / safe_total_count)

    # Component RMS (OpenCV calibrateCamera metric, divisor is 2*N)
    rms_component = xp.sqrt(total_sse / (2.0 * safe_total_count))

    # Mean Reprojection Error (human readable)
    mre = xp.sum(dist_masked) / safe_total_count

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
        if visibility_mask is not None:
            results['residuals'] = xp.where(visibility_mask[..., None], diff, 0.0)
        else:
            results['residuals'] = diff

    if per_point_errors:
        # Assuming shape (C, N) where view_axis=0, sum over 0
        if visibility_mask is not None:
            count_per_point = xp.sum(visibility_mask.astype(xp.float32), axis=view_axis)
        else:
            # Full observation
            shape = list(points2d_observed.shape[:-1]) # remove coord dim
            C = shape[view_axis]
            shape.pop(view_axis)
            count_per_point = xp.full(shape, C, dtype=xp.float32)

        safe_point_counts = xp.maximum(count_per_point, 1.0)

        results['observation_count'] = count_per_point

        # Mean Reprojection Error per point
        sum_dist_per_point = xp.sum(dist_masked, axis=view_axis)
        mre_per_point = sum_dist_per_point / safe_point_counts
        results['mre_per_point'] = mre_per_point

        # Standard Deviation per point
        sum_sq_dist_per_point = xp.sum(sq_diff_masked, axis=view_axis)
        mean_sq_dist = sum_sq_dist_per_point / safe_point_counts
        variance_per_point = mean_sq_dist - (mre_per_point ** 2)
        variance_per_point = xp.maximum(variance_per_point, 0.0) # numerical safety
        results['std_per_point'] = xp.sqrt(variance_per_point)

        # Parallax
        if points3d is not None and camera_centers is not None:
            results['parallax_score'] = parallax_angle(points3d, camera_centers, visibility_mask)

    if per_view_errors:
        # Summing over points: last dimension of the batch excluding coords
        # (if input is (C, N, 2), points axis is -2, which becomes -1 in sq_diff (C, N))
        points_axis = -1

        if visibility_mask is not None:
            count_per_view = xp.sum(visibility_mask.astype(xp.float32), axis=points_axis)
        else:
            count_per_view = xp.full(sq_diff.shape[:-1], sq_diff.shape[-1], dtype=xp.float32)

        safe_view_counts = xp.maximum(count_per_view, 1.0)
        valid_view_mask = count_per_view > 0

        # RMS per view
        sse_per_view = xp.sum(sq_diff_masked, axis=points_axis)
        rms_per_view = xp.sqrt(sse_per_view / safe_view_counts)
        results['rms_per_view'] = xp.where(valid_view_mask, rms_per_view, xp.nan)

        # MRE per view
        sum_dist_per_view = xp.sum(dist_masked, axis=points_axis)
        mre_per_view = sum_dist_per_view / safe_view_counts
        results['mre_per_view'] = xp.where(valid_view_mask, mre_per_view, xp.nan)

    return results


@jit
def parallax_angle(
        points3d: xp.ndarray,
        camera_centers: xp.ndarray,
        visibility_mask: Optional[xp.ndarray] = None
) -> xp.ndarray:
    """
    Computes a score (0.0 to 1.0) representing the angular spread of cameras observing a point.

    1.0: Excellent parallax
    0.0: No parallax (cameras are effectively collinear/at the same spot relative to the point)

    Args:
        points3d: The 3D points (..., 3)
        camera_centers: Camera optical centers (..., 3)
        visibility_mask: Which cameras see which point (..., C, N)

    Returns:
        Parallax score (..., N)
    """

    # data_dims=2 so that (N, 3) and (C, 3) are treated as the atomic data blocks.
    # (prevents align_batch_dims from trying to align N against C)
    pts_batch_rank = max(0, points3d.ndim - 2)
    cam_batch_rank = max(0, camera_centers.ndim - 2)
    target_rank = max(pts_batch_rank, cam_batch_rank)

    points3d = align_batch_dims(target_rank, points3d, data_dims=2)  # (..., N, 3)
    camera_centers = align_batch_dims(target_rank, camera_centers, data_dims=2)  # (..., C, 3)

    # Compute vectors from points to cameras
    centers_exp = xp.expand_dims(camera_centers, axis=-2)
    points_exp = xp.expand_dims(points3d, axis=-3)

    vecs = centers_exp - points_exp  # (..., C, N, 3)

    # Normalize to unit direction vectors
    dists = xp.linalg.norm(vecs, axis=-1, keepdims=True)
    dirs = vecs / (dists + _tiny)

    if visibility_mask is not None:
        # Mask out invisible cameras (set direction to 0)
        valid_dirs = xp.where(visibility_mask[..., None], dirs, 0.0)
        counts = xp.sum(visibility_mask.astype(xp.float32), axis=-2)
    else:
        valid_dirs = dirs
        C = camera_centers.shape[-2]
        counts = xp.full(points3d.shape[:-1], C, dtype=xp.float32)

    # Magnitude of the *mean direction vector*
    # If cameras surround the point, the mean vector is length 0.0
    # If cameras are all in one spot, mean vector is length 1.0
    safe_counts = xp.maximum(counts, 1.0)
    mean_vector = xp.sum(valid_dirs, axis=-2) / safe_counts[..., None]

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
