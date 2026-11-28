from functools import partial
from typing import Tuple, Optional, Dict

import numpy as np
from scipy.spatial import ConvexHull

from .backend import jit, xp, lax, USE_JAX, vmap, _tiny, xp_float
from .ops import homogenize, safe_det
from .metrics import quaternion_distance, safe_nanmean, safe_nanmin, safe_nanmax


@jit
def align_rigid(
        points3d_A: xp.ndarray,
        points3d_B: xp.ndarray,
        weights: Optional[xp.ndarray] = None
) -> Tuple[xp.ndarray, xp.ndarray]:
    """
    Estimates the rigid transformation (rotation R, translation t) between two
    sets of corresponding 3D points using the (weighted) Kabsch algorithm.
    Finds T such that: B ~ T(A) = R @ A + t

    Args:
        points3d_A: Source points (..., N, 3)
        points3d_B: Destination points (..., N, 3)
        weights: Optional weights (..., N). If None, inferred from finite points.

    Returns:
        R: Rotation matrix (..., 3, 3)
        t: Translation vector (..., 3)
    """

    # Handle weights / masks
    if weights is None:
        # only use points where both A and B are valid
        valid_A = xp.all(xp.isfinite(points3d_A), axis=-1)
        valid_B = xp.all(xp.isfinite(points3d_B), axis=-1)
        weights = (valid_A & valid_B).astype(points3d_A.dtype)
    else:
        weights = weights.astype(points3d_A.dtype)

    # Normalize weights to sum to 1
    total_weight = xp.sum(weights, axis=-1, keepdims=True)
    w_norm = weights / (total_weight + _tiny)
    w_norm_exp = w_norm[..., None]  # (..., N, 1)

    # Compute weighted centroids
    centroid_A = xp.sum(points3d_A * w_norm_exp, axis=-2, keepdims=True)
    centroid_B = xp.sum(points3d_B * w_norm_exp, axis=-2, keepdims=True)

    # Center the points
    A_centered = points3d_A - centroid_A
    B_centered = points3d_B - centroid_B

    # Compute weighted covariance matrix H
    # H = (A_centered)^T * W * (B_centered)
    # (apply weights to one side before matmul)
    A_weighted = A_centered * w_norm_exp

    # swap axes to perform the transpose of A: (..., 3, N) @ (..., N, 3) -> (..., 3, 3)
    H = xp.matmul(xp.swapaxes(A_weighted, -1, -2), B_centered)

    # Find the rotation using SVD
    U, S, Vt = xp.linalg.svd(H, full_matrices=False)

    # Compute Rotation R = Vt.T @ U.T
    # Note: V from svd is V^T (Vt), so we need Vt.T @ U.T
    R = xp.matmul(xp.swapaxes(Vt, -1, -2), xp.swapaxes(U, -1, -2))

    # Reflection Correction (if det(R) < 0)
    det_R = safe_det(R)

    # Need to scale the last column of U by sign(det_R) * 1.0 (since det is -1 or 1 usually)
    ones = xp.ones_like(det_R)
    s = xp.stack([ones, ones, xp.sign(det_R)], axis=-1)  # (..., 3)

    # Apply scaling to U before recomputing R
    s_mat = s[..., None, :]
    U_corrected = U * s_mat

    R_corrected = xp.matmul(xp.swapaxes(Vt, -1, -2), xp.swapaxes(U_corrected, -1, -2))

    # Compute translation
    # t = centroid_B - R @ centroid_A
    cA_t = xp.swapaxes(centroid_A, -1, -2)
    cB_t = xp.swapaxes(centroid_B, -1, -2)

    t_t = cB_t - xp.matmul(R_corrected, cA_t)
    t = t_t.squeeze(-1)  # (..., 3)

    return R_corrected, t


@jit
def align_affine(
        points3d_A: xp.ndarray,
        points3d_B: xp.ndarray,
        weights: Optional[xp.ndarray] = None
) -> Tuple[xp.ndarray, xp.ndarray]:
    """
    Estimates the affine transformation (A, t) between two sets of corresponding 3D points.
    Finds T such that: B ~ T(A) = A @ A.T + t. Uses Weighted Linear Least Squares.

    Args:
        points3d_A: Source points (..., M, 3)
        points3d_B: Destination points (..., M, 3)
        weights: Optional weights (..., M). If None, inferred from finite points.

    Returns:
        A_mat: The affine transformation matrix (..., 3, 3)
        t_vec: The translation vector (..., 3)
    """

    # Weights
    if weights is None:
        valid_A = xp.all(xp.isfinite(points3d_A), axis=-1)
        valid_B = xp.all(xp.isfinite(points3d_B), axis=-1)
        weights = (valid_A & valid_B).astype(points3d_A.dtype)
    else:
        weights = weights.astype(points3d_A.dtype)

    # Broadcast weights for element-wise multiplication with coordinates
    # Weights need to be sqrt(w) for linear least squares design matrix
    # X_weighted = sqrt(W) * X
    w_sqrt = xp.sqrt(weights)[..., None]  # (..., M, 1)

    # Construct Design Matrix X: [x, y, z, 1]
    X = homogenize(points3d_A)  # (..., M, 4)

    # Apply weights
    X_w = X * w_sqrt
    B_w = points3d_B * w_sqrt

    # Solve T = (X^T X)^-1 X^T B
    XT_w = xp.swapaxes(X_w, -1, -2)  # (..., 4, M)

    XTX = xp.matmul(XT_w, X_w)
    XTB = xp.matmul(XT_w, B_w)

    # Solve (..., 4, 4) * T = (..., 4, 3)
    eye_reg = xp.eye(4) * 1e-6  # small regularization to diagonal for stability
    T = xp.linalg.solve(XTX + eye_reg, XTB)  # (..., 4, 3)

    # Extract A and t
    # T is [ A.T ]
    #      [  t  ]
    A_mat_T = T[..., :3, :]  # (..., 3, 3)
    t_vec = T[..., 3, :]  # (..., 3)

    A_mat = xp.swapaxes(A_mat_T, -1, -2)

    return A_mat, t_vec


@jit
def weighted_median(
        data: xp.ndarray,
        weights: xp.ndarray
) -> xp.ndarray:
    """
    Computes the weighted median of data.
    Works for both continuous weights and binary masks (0/1)

    Args:
        data: (N,) values
        weights: (N,) weights or mask

    Returns:
        The weighted median value
    """

    # Sort data and weights based on data
    sort_idx = xp.argsort(data, axis=-1)
    sorted_data = xp.take_along_axis(data, sort_idx, axis=-1)
    sorted_weights = xp.take_along_axis(weights, sort_idx, axis=-1)

    # Compute cumulative weights
    cumsum = xp.cumsum(sorted_weights, axis=-1)

    # Handle total weight safely (keepdims to broadcast later)
    total_weight = xp.take(cumsum, xp.array([-1]), axis=-1)  # take last element of cumsum
    target = 0.5 * total_weight

    # Find insertion point
    # Already sorted, so we can use a comparison mask

    # Find first index where cumsum >= target
    condition = cumsum >= target
    median_idx = xp.argmax(condition, axis=-1)  # index of first True

    # Expand dims and take_along_axis
    median_idx_expanded = median_idx[..., None]
    result = xp.take_along_axis(sorted_data, median_idx_expanded, axis=-1)

    return result.squeeze(-1)


@jit
def fill_missing_points(
        points3d: xp.ndarray,
        points3d_theoretical: xp.ndarray,
        visibility_mask: Optional[xp.ndarray] = None
) -> xp.ndarray:
    """
    Fills in missing points in a cloud using a theoretical template.
    Uses Weighted Least Squares (via Normal Equations) to align the template to visible points.

    Args:
        points3d: Observed points (N, 3)
        points3d_theoretical: Template points (N, 3)
        visibility_mask: Optional visibility (N,). If None, inferred from points3d.

    Returns:
        Completed point cloud (N, 3)
    """

    if visibility_mask is None:
        visibility_mask = xp.all(xp.isfinite(points3d), axis=-1)

    mask = visibility_mask.astype(xp.float32)

    # Design matrix [X_th | 1]
    A = homogenize(points3d_theoretical)  # (N, 4)

    # We want to solve A * T = Y, but weighted by mask
    # W is diagonal of mask
    # Normal eq: (A.T W A) T = A.T W Y

    # Multiply A and Y by sqrt(weights) (which is just mask (0 or 1) here)
    # Broadcasting mask: (N, 1)
    mask_col = mask[:, None]

    A_weighted = A * mask_col
    Y_weighted = points3d * mask_col

    # Solve
    AT_W_A = A_weighted.T @ A_weighted
    AT_W_Y = A_weighted.T @ Y_weighted

    # Regularize slightly
    eps = 1e-6 * xp.eye(4)
    T = xp.linalg.solve(AT_W_A + eps, AT_W_Y)  # (4, 3)

    # Predict all
    filled_all = A @ T

    # Combine original and filled
    return xp.where(mask_col.astype(bool), points3d, filled_all)


@partial(jit, static_argnames=['iters', 'delta'])
def translation_average(
        tvec_stack: xp.ndarray,
        iters: int = 3,
        delta: float = 1.0
) -> xp.ndarray:
    """
    Computes the robust average of translation vectors using Iteratively Reweighted Least Squares (IRLS).
    Uses Huber weights to suppress outliers.

    Args:
        tvec_stack: Input translation vectors (M, 3)
        iters: Number of IRLS iterations
        delta: Huber loss threshold

    Returns:
        The robustly averaged translation vector (3,)
    """

    M = tvec_stack.shape[0]

    # Handle empty input safely
    if M == 0:
        return xp.zeros((3,), dtype=tvec_stack.dtype)

    # Initial guess: Median
    t0 = xp.median(tvec_stack, axis=0)

    def body_fn(t_curr):
        res = tvec_stack - t_curr  # (M, 3)
        norms = xp.linalg.norm(res, axis=1)  # (M,)

        # Huber weight
        w = xp.where(norms <= delta, 1.0, delta / (norms + 1e-12))  # (M,)

        sum_w = xp.sum(w)
        # Normalise weights safely
        w_norm = w / (sum_w + 1e-12)

        t_next = xp.sum(w_norm[:, None] * tvec_stack, axis=0)
        return t_next

    # Using the shim for the loop
    def loop_body(i, t_val):
        return body_fn(t_val)

    t_final = lax.fori_loop(0, iters, loop_body, t0)
    return t_final


@jit
def quaternion_average(
        q_stack: xp.ndarray,
        weights: Optional[xp.ndarray] = None
) -> xp.ndarray:
    """
    Computes the weighted average of quaternions using Markley's Eigen-decomposition method.
    Robustly handles the antipodal ambiguity (q == -q).

    Args:
        q_stack: Input quaternions (N, 4)
        weights: Optional weights for each quaternion (N,). Defaults to uniform (checking finite).

    Returns:
        The averaged unit quaternion (4,)
    """

    if weights is None:
        # default to uniform, but mask out NaNs
        valid = xp.all(xp.isfinite(q_stack), axis=-1)
        weights = valid.astype(q_stack.dtype)

    # Normalise weights
    weights = weights / (xp.sum(weights) + 1e-8)

    # Align quaternions to handle q = -q ambiguity
    # Pick the one with largest weight as reference
    idx_ref = xp.argmax(weights)
    q_ref = q_stack[idx_ref]

    # Dot product with reference
    dots = xp.sum(q_ref * q_stack, axis=-1)
    flip = xp.sign(dots)
    # if dot is 0, sign is 0, which destroys data, so default to 1
    flip = xp.where(flip == 0, 1.0, flip)

    quats_aligned = q_stack * flip[:, None]

    # Build M = sum(w_i * q_i * q_i.T)
    # Weighted sum over N
    q_outer = quats_aligned[..., :, None] * quats_aligned[..., None, :]  # (N, 4, 4)
    M = xp.sum(weights[:, None, None] * q_outer, axis=0)

    # Eigen decomposition
    vals, vecs = xp.linalg.eigh(M)  # eigh returns eigenvalues in ascending order

    # The eigenvector with largest eigenvalue is the average
    avg_quat = vecs[:, -1]

    # Ensure positive w for canonical representation
    s = xp.sign(avg_quat[0])
    s = xp.where(s < 0, -1.0, 1.0)

    return avg_quat * s


@partial(jit, static_argnames=['thresh_radians', 'thresh_distance', 'iters'])
def average_qtposes(
        qt_stack: xp.ndarray,
        thresh_radians: float = xp.pi / 6.0,
        thresh_distance: float = 1.0,
        weights: Optional[xp.ndarray] = None,
        iters: int = 3
) -> Tuple[xp.ndarray, xp.ndarray, bool]:
    """
    Robustly averages a stack of pose hypotheses (quaternions and translations).
    Filters outliers based on angular and Euclidean distance from the current estimate.

    Args:
        qt_stack: Stack of poses (N, 7), where each row is [qx, qy, qz, qw, tx, ty, tz]
        thresh_radians: Max angular distance (radians) for a sample to be considered an inlier
        thresh_distance: Max Euclidean distance for a sample to be considered an inlier
        weights: Optional weights for each quaternion (N,). Defaults to uniform.
        iters: Number of IRLS iterations

    Returns:
        q_final: Robust average quaternion (4,)
        t_final: Robust average translation (3,)
        valid: Boolean indicating if enough inliers were found to form a valid estimate
    """

    # Clean data
    finite_mask = xp.all(xp.isfinite(qt_stack), axis=1)
    finite_mask = finite_mask.astype(xp_float)

    if weights is not None:
        weights = xp.array(weights, dtype=xp_float)
        weights_init = finite_mask * weights
    else:
        weights_init = finite_mask

    quats = qt_stack[:, :4]
    trans = qt_stack[:, 4:]

    # Check if we have any valid data
    count = xp.sum(weights_init)

    # Initial guess

    # Rotation: Eigen-analysis (weighted average equivalent for quats)
    q_curr = quaternion_average(quats, weights_init)

    # Translation: Masked median (dimension-wise)
    # JAX vmap to apply the 1D median function to each column (x, y, z)
    # axis 0 is batch (N), axis 1 is coords (3), so we move coords to front
    trans_T = trans.T  # (3, N)

    def _med(d):
        return weighted_median(d, weights_init)

    if USE_JAX:
        # JAX vmap magic
        t_curr = vmap(_med)(trans_T)
    else:
        # numpy fallback
        t_curr = xp.array([_med(trans_T[0]), _med(trans_T[1]), _med(trans_T[2])])

    # Fallback if median fails (e.g. all weights were 0): we use [0, 0, 0]
    t_curr = xp.where(count > 0, t_curr, xp.zeros(3))

    def body_fn(state):
        q_c, t_c, _ = state

        # Calculate errors
        q_c_broad = xp.broadcast_to(q_c, quats.shape)
        ang_errs = quaternion_distance(quats, q_c_broad)

        trans_errs = xp.linalg.norm(trans - t_c, axis=1)

        # Determine inliers
        is_inlier = (ang_errs <= thresh_radians) & (trans_errs <= thresh_distance)
        new_weights = is_inlier.astype(xp.float32) * weights_init

        total_w = xp.sum(new_weights)
        has_data = total_w > 1e-4

        # If we lost all data, keep previous estimate

        # Update Q
        q_new = quaternion_average(quats, new_weights)
        q_next = xp.where(has_data, q_new, q_c)

        # Update T
        w_norm = new_weights / (total_w + 1e-12)
        t_new = xp.sum(w_norm[:, None] * trans, axis=0)
        t_next = xp.where(has_data, t_new, t_c)

        return q_next, t_next, has_data

    def loop_wrapper(i, state):
        return body_fn(state)

    # Initial state
    init_state = (q_curr, t_curr, count > 0)

    q_final, t_final, valid = lax.fori_loop(0, iters, loop_wrapper, init_state)

    return q_final, t_final, valid


@jit
def fit_plane(
        points3d: xp.ndarray
) -> Tuple[xp.ndarray, xp.ndarray]:
    """
    Fits a plane to a set of 3D points using SVD.
    Equation: normal . (x - centroid) = 0

    Args:
        points3d: Input 3D points (..., N, 3)

    Returns:
        centroid: (..., 3)
        normal: Unit normal vector (..., 3)
    """

    centroid = xp.mean(points3d, axis=-2)
    centered = points3d - centroid[..., None, :]

    # last row of Vh is the smallest singular value
    _, _, Vh = xp.linalg.svd(centered)

    normal = Vh[..., -1, :]

    return centroid, normal


def are_collinear(
        points: xp.ndarray,
        tolerance: float = 0.2
) -> xp.ndarray:
    """
    Whether a set of points lies on (or close to) a line: their spread across the line (second singular value of the
    centred points) is under tolerance x their spread along it (first singular value).

    Args:
        points: Input points (..., N, 2) or (..., N, 3)
        tolerance: Max spread across the line relative to the spread along it (0 = exactly on a line)

    Returns:
        collinear: (...) bool. True for fewer than 3 points
    """

    if points.shape[-2] < 3:
        return xp.ones(points.shape[:-2], dtype=bool)

    centered = points - xp.mean(points, axis=-2, keepdims=True)
    spread = xp.linalg.svd(centered, compute_uv=False)

    return spread[..., 1] <= tolerance * spread[..., 0]


def estimate_volume(
        points3d: xp.ndarray,
        errors: Optional[xp.ndarray] = None,
        error_threshold: float = 2.0,
        method: str = 'iqr',
        percentile: float = 1.0,
        iqr_factor: float = 1.5,
        padding: float = 0.0
) -> Tuple[Optional[xp.ndarray], Optional[xp.ndarray], Dict[str, Tuple[float, float]]]:
    """
    Compute a working volume (convex hull) from calibration points.
    Performs statistical filtering (error + spatial) before computing the hull.

    Args:
        points3d: (N, 3) 3D points
        errors: (N,) or (C, N) Reprojection errors
        error_threshold: Max allowed mean error
        method: 'iqr' or 'percentile' for spatial outlier removal
        percentile: Percentile to clip (0-100) if method='percentile'
        iqr_factor: Multiplier for IQR if method='iqr'
        padding: Fractional expansion of the hull (e.g. 0.05)

    Returns:
        hull_equations: (F, 4) Array of plane equations [nx, ny, nz, offset], or None if failed
        aabb: Dictionary {'x': (min, max), ...} representing the bounding box of the hull
    """

    p3d_shape = points3d.shape[:-1]

    if points3d.ndim > 2:
        points3d = points3d.reshape(-1, 3)

    if errors is None:
        errors = xp.zeros(len(points3d))
    elif errors.ndim > 1:
        if errors.shape == p3d_shape:
            errors = errors.reshape(-1)
        else:
            errors = safe_nanmean(errors, axis=0)

    # Error filtering
    # numpy here because boolean indexing with dynamic shapes
    p3d = xp.asarray(points3d)
    errs = xp.asarray(errors)

    mask_err = (errs < error_threshold) & xp.all(xp.isfinite(p3d), axis=-1)
    valid_p3d = p3d[mask_err]

    if len(valid_p3d) < 4:
        raise ValueError(f"Not enough points ({len(valid_p3d)}) under error threshold ({error_threshold}).")

    # Spatial filtering
    if method == 'iqr':
        q25 = xp.nanpercentile(valid_p3d, 25, axis=0)
        q75 = xp.nanpercentile(valid_p3d, 75, axis=0)
        iqr = q75 - q25
        low = q25 - iqr_factor * iqr
        high = q75 + iqr_factor * iqr
    elif method == 'percentile':
        low = xp.nanpercentile(valid_p3d, percentile, axis=0)
        high = xp.nanpercentile(valid_p3d, 100 - percentile, axis=0)
    else:
        low = xp.min(valid_p3d, axis=0)
        high = xp.max(valid_p3d, axis=0)

    mask_spatial = xp.all((valid_p3d >= low) & (valid_p3d <= high), axis=-1)
    inliers = valid_p3d[mask_spatial]

    if len(inliers) < 4:
        raise ValueError("Spatial filtering removed too many points. Cannot compute hull.")

    # Convex hull (Scipy / CPU)
    inliers_np = np.asarray(inliers)
    vertices = None

    if padding > 0:
        centroid = np.mean(inliers_np, axis=0)
        inliers_np = centroid + (inliers_np - centroid) * (1.0 + padding)

    try:
        hull = ConvexHull(inliers_np)
        hull_equations = xp.asarray(hull.equations)

        vertices_np = inliers_np[hull.vertices]
        vertices = xp.asarray(vertices_np)

        min_v = np.min(vertices_np, axis=0)
        max_v = np.max(vertices_np, axis=0)

        aabb = {
            'x': (float(min_v[0]), float(max_v[0])),
            'y': (float(min_v[1]), float(max_v[1])),
            'z': (float(min_v[2]), float(max_v[2]))
        }

    except Exception:
        # Fallback if hull fails (collinear points, etc)
        hull_equations = None
        vertices = inliers

        min_v = safe_nanmin(inliers, axis=0)
        max_v = safe_nanmax(inliers, axis=0)

        if xp.all(xp.isfinite(min_v)) and xp.all(xp.isfinite(max_v)):
            aabb = {
                'x': (float(min_v[0]), float(max_v[0])),
                'y': (float(min_v[1]), float(max_v[1])),
                'z': (float(min_v[2]), float(max_v[2]))
            }
        else:
            aabb = {}

    return vertices, hull_equations, aabb


@jit
def check_hull_inclusion(
        points3d: xp.ndarray,
        hull_equations: xp.ndarray
) -> xp.ndarray:
    """
    Checks if points are inside a convex hull defined by plane equations.

    Args:
        points3d: (..., 3) Points to check
        hull_equations: (F, 4) Plane equations [nx, ny, nz, offset]

    Returns:
        Boolean mask (...,)
    """

    normals = hull_equations[:, :3]
    offsets = hull_equations[:, 3]

    projections = xp.matmul(points3d, normals.T)

    distances = projections + offsets

    # Check if all distances are <= 0 (with tiny epsilon for float noise)
    return xp.all(distances <= 1e-5, axis=-1)