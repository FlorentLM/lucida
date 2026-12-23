from typing import Tuple, Optional, Dict

import numpy as np
from scipy.spatial import ConvexHull
from .ops import homogenize, safe_det, finite_weights, gauss_newton, _tiny
from .metrics import epipolar_distance, quaternion_distance, safe_nanmean, safe_nanmin, safe_nanmax


def rotation_from_covariance(H: np.ndarray) -> np.ndarray:
    """
    Kabsch: find rotation R (..., 3, 3) taking A to B, from their covariance H = A^T B (..., 3, 3)
    """

    U, _, Vt = np.linalg.svd(H, full_matrices=False)
    flip = np.sign(safe_det(np.swapaxes(Vt, -1, -2) @ np.swapaxes(U, -1, -2)))     # no reflections

    U = U * np.stack([np.ones_like(flip), np.ones_like(flip), flip], axis=-1)[..., None, :]

    return np.swapaxes(Vt, -1, -2) @ np.swapaxes(U, -1, -2)


def align_rotation(
        vectors_A: np.ndarray,
        vectors_B: np.ndarray,
        weights: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Estimates the rotation between two sets of corresponding directions (e.g. rays from the same point).
    Finds R such that: B ~ R @ A (no translation)

    Args:
        vectors_A: Source vectors (..., N, 3)
        vectors_B: Destination vectors (..., N, 3)
        weights: Optional weights (..., N). If None, inferred from finite vectors.

    Returns:
        R: Rotation matrix (..., 3, 3)
    """
    weights, vectors_A, vectors_B = finite_weights(vectors_A, vectors_B, weights=weights)
    return rotation_from_covariance(np.swapaxes(vectors_A * weights[..., None], -1, -2) @ vectors_B)


def align_rigid(
        points3d_A: np.ndarray,
        points3d_B: np.ndarray,
        weights: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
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

    weights, points3d_A, points3d_B = finite_weights(points3d_A, points3d_B, weights=weights)

    # Normalize weights to sum to 1
    total_weight = np.sum(weights, axis=-1, keepdims=True)
    w_norm = weights / (total_weight + _tiny)
    w_norm_exp = w_norm[..., None]  # (..., N, 1)

    # Compute weighted centroids
    centroid_A = np.sum(points3d_A * w_norm_exp, axis=-2, keepdims=True)
    centroid_B = np.sum(points3d_B * w_norm_exp, axis=-2, keepdims=True)

    # Center the points
    A_centered = points3d_A - centroid_A
    B_centered = points3d_B - centroid_B

    # Compute weighted covariance matrix H
    # H = (A_centered)^T * W * (B_centered)
    # (apply weights to one side before matmul)
    A_weighted = A_centered * w_norm_exp

    # swap axes to perform the transpose of A: (..., 3, N) @ (..., N, 3) -> (..., 3, 3)
    H = np.matmul(np.swapaxes(A_weighted, -1, -2), B_centered)

    R = rotation_from_covariance(H)

    # Compute translation
    # t = centroid_B - R @ centroid_A
    cA_t = np.swapaxes(centroid_A, -1, -2)
    cB_t = np.swapaxes(centroid_B, -1, -2)

    t_t = cB_t - np.matmul(R, cA_t)
    t = t_t.squeeze(-1)  # (..., 3)

    return R, t


def align_affine(
        points3d_A: np.ndarray,
        points3d_B: np.ndarray,
        weights: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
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

    weights, points3d_A, points3d_B = finite_weights(points3d_A, points3d_B, weights=weights)

    # Broadcast weights for element-wise multiplication with coordinates
    # Weights need to be sqrt(w) for linear least squares design matrix
    # X_weighted = sqrt(W) * X
    w_sqrt = np.sqrt(weights)[..., None]  # (..., M, 1)

    # Construct Design Matrix X: [x, y, z, 1]
    X = homogenize(points3d_A)  # (..., M, 4)

    # Apply weights
    X_w = X * w_sqrt
    B_w = points3d_B * w_sqrt

    # Solve T = (X^T X)^-1 X^T B
    XT_w = np.swapaxes(X_w, -1, -2)  # (..., 4, M)

    XTX = np.matmul(XT_w, X_w)
    XTB = np.matmul(XT_w, B_w)

    # Solve (..., 4, 4) * T = (..., 4, 3)
    eye_reg = np.eye(4) * 1e-6  # small regularization to diagonal for stability
    T = np.linalg.solve(XTX + eye_reg, XTB)  # (..., 4, 3)

    # Extract A and t
    # T is [ A.T ]
    #      [  t  ]
    A_mat_T = T[..., :3, :]  # (..., 3, 3)
    t_vec = T[..., 3, :]  # (..., 3)

    A_mat = np.swapaxes(A_mat_T, -1, -2)

    return A_mat, t_vec


def hartley_norm(points2d: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Centred points with unit RMS distance (Hartley), and the transforms that do it (..., 3, 3)
    """

    n = np.maximum(w.sum(-1), _tiny)
    c = (w[..., None] * points2d).sum(-2) / n[..., None]

    centred = points2d - c[..., None, :]
    s = np.sqrt((w * (centred ** 2).sum(-1)).sum(-1) / n)
    s = np.where(s > _tiny, s, 1.0)

    T = np.zeros(s.shape + (3, 3))
    T[..., 0, 0] = T[..., 1, 1] = 1 / s
    T[..., :2, 2] = -c / s[..., None]
    T[..., 2, 2] = 1.0

    return centred / s[..., None, None], T


def align_homography(
        points2d_A: np.ndarray,
        points2d_B: np.ndarray,
        weights: Optional[np.ndarray] = None,
        iterations: int = 2
) -> np.ndarray:
    """
    Estimate the homographies H mapping points A to points B (B ~ H A), least squares on the error in B:
    normalised DLT then Gauss-Newton (same as cv2.findHomography with method 0)

    Args:
        points2d_A: Source points (..., M, 2)
        points2d_B: Destination points (..., M, 2)
        weights: Optional weights (..., M). Points that are not finite are ignored
        iterations: Number of Gauss-Newton steps

    Returns:
        H: Homographies (..., 3, 3), NaN where fewer than 4 points or degenerate
    """

    shape = np.broadcast_shapes(
        np.shape(points2d_A)[:-1],
        np.shape(points2d_B)[:-1],
        np.shape(weights) if weights is not None else ()
    )

    w, A, B = finite_weights(
        np.broadcast_to(np.asarray(points2d_A, np.float64), shape + (2,)),
        np.broadcast_to(np.asarray(points2d_B, np.float64), shape + (2,)),
        weights=weights
    )

    x, T_A = hartley_norm(A, w)
    y, T_B = hartley_norm(B, w)

    x = homogenize(x)
    zero = np.zeros_like(x)

    with np.errstate(divide='ignore', invalid='ignore'):

        # DLT: smallest eigenvector of A^T W A
        rows = np.stack([
            np.concatenate([x, zero, -y[..., :1] * x], -1),
            np.concatenate([zero, x, -y[..., 1:] * x], -1)
        ], -2)     # (..., M, 2, 9)

        M = np.einsum('...m,...mai,...maj->...ij', w, rows, rows)
        h = np.linalg.eigh(np.where(np.isfinite(M), M, 0.0))[1][..., 0]
        h = h / h[..., 8:9]

        # Gauss-Newton on error in B
        for _ in range(iterations):
            q = x @ h.reshape(shape[:-1] + (3, 3)).swapaxes(-1, -2)
            iz = 1 / q[..., 2:]
            r = q[..., :2] * iz - y

            J = np.stack([
                np.concatenate([x * iz, zero, -x[..., :2] * q[..., :1] * iz ** 2], -1),
                np.concatenate([zero, x * iz, -x[..., :2] * q[..., 1:2] * iz ** 2], -1)
            ], -2)

            step = gauss_newton(
                J=J.reshape(shape[:-1] + (-1, 8)),
                r=r.reshape(shape[:-1] + (-1,)),
                weights=np.repeat(w, 2, axis=-1)
            )

            h = h - np.concatenate([step, np.zeros_like(step[..., :1])], -1)

    # Undo normalisations: H = T_B^-1 H_n T_A
    with np.errstate(divide='ignore', invalid='ignore'):
        H = np.linalg.inv(T_B) @ h.reshape(shape[:-1] + (3, 3)) @ T_A
        H = H / H[..., 2:3, 2:3]

    ok = ((w > 0).sum(-1) >= 4) & np.isfinite(H).all((-1, -2))
    return np.where(ok[..., None, None], H, np.nan)


def weighted_median(
        data: np.ndarray,
        weights: np.ndarray
) -> np.ndarray:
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
    sort_idx = np.argsort(data, axis=-1)
    sorted_data = np.take_along_axis(data, sort_idx, axis=-1)
    sorted_weights = np.take_along_axis(weights, sort_idx, axis=-1)

    # Compute cumulative weights
    cumsum = np.cumsum(sorted_weights, axis=-1)

    # Handle total weight safely (keepdims to broadcast later)
    total_weight = np.take(cumsum, np.array([-1]), axis=-1)  # take last element of cumsum
    target = 0.5 * total_weight

    # Find insertion point
    # Already sorted, so we can use a comparison mask

    # Find first index where cumsum >= target
    condition = cumsum >= target
    median_idx = np.argmax(condition, axis=-1)  # index of first True

    # Expand dims and take_along_axis
    median_idx_expanded = median_idx[..., None]
    result = np.take_along_axis(sorted_data, median_idx_expanded, axis=-1)

    return result.squeeze(-1)


def fill_missing_points(
        points3d: np.ndarray,
        points3d_theoretical: np.ndarray,
        weights: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Fills in missing points in a cloud from a template: the template aligned to the seen points (affine, weighted
    least squares) gives the others.

    Args:
        points3d: Observed points (N, 3), NaN where missing
        points3d_theoretical: Template points (N, 3)
        weights: Optional weights (N,), e.g. a visibility mask. Points that are not finite are not used

    Returns:
        Completed point cloud (N, 3): the observed points where used, the aligned template elsewhere
    """
    # TODO: This isn't used anymore, might remove

    A, t = align_affine(points3d_theoretical, points3d, weights)
    seen = finite_weights(points3d, points3d_theoretical, weights=weights)[0] > 0

    return np.where(seen[..., None], points3d, points3d_theoretical @ np.swapaxes(A, -1, -2) + t[..., None, :])


def translation_average(
        tvec_stack: np.ndarray,
        iters: int = 3,
        delta: float = 1.0
) -> np.ndarray:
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
    # TODO: This isn't used anymore, might remove

    M = tvec_stack.shape[0]

    # Handle empty input safely
    if M == 0:
        return np.zeros((3,), dtype=tvec_stack.dtype)

    # Initial guess: Median
    t0 = np.median(tvec_stack, axis=0)

    t = t0
    for _ in range(iters):
        norms = np.linalg.norm(tvec_stack - t, axis=1)  # (M,)

        # Huber weight, normalised
        w = np.where(norms <= delta, 1.0, delta / (norms + 1e-12))  # (M,)
        w_norm = w / (np.sum(w) + 1e-12)

        t = np.sum(w_norm[:, None] * tvec_stack, axis=0)
    return t


def quaternion_average(
        q_stack: np.ndarray,
        weights: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Computes the weighted average of quaternions using Markley's Eigen-decomposition method.
    Robustly handles the antipodal ambiguity (q == -q).

    Args:
        q_stack: Input quaternions (N, 4)
        weights: Optional weights for each quaternion (N,). Defaults to uniform (checking finite).

    Returns:
        The averaged unit quaternion (4,)
    """

    weights, q_stack = finite_weights(q_stack, weights=weights)

    # Normalise weights
    weights = weights / (np.sum(weights) + 1e-8)

    # Align quaternions to handle q = -q ambiguity
    # Pick the one with largest weight as reference
    idx_ref = np.argmax(weights)
    q_ref = q_stack[idx_ref]

    # Dot product with reference
    dots = np.sum(q_ref * q_stack, axis=-1)
    flip = np.sign(dots)
    # if dot is 0, sign is 0, which destroys data, so default to 1
    flip = np.where(flip == 0, 1.0, flip)

    quats_aligned = q_stack * flip[:, None]

    # Build M = sum(w_i * q_i * q_i.T)
    # Weighted sum over N
    q_outer = quats_aligned[..., :, None] * quats_aligned[..., None, :]  # (N, 4, 4)
    M = np.sum(weights[:, None, None] * q_outer, axis=0)

    # Eigen decomposition
    vals, vecs = np.linalg.eigh(M)  # eigh returns eigenvalues in ascending order

    # The eigenvector with largest eigenvalue is the average
    avg_quat = vecs[:, -1]

    # Ensure positive w for canonical representation
    s = np.sign(avg_quat[0])
    s = np.where(s < 0, -1.0, 1.0)

    return avg_quat * s


def average_qtposes(
        qt_stack: np.ndarray,
        thresh_radians: float = np.pi / 6.0,
        thresh_distance: float = 1.0,
        weights: Optional[np.ndarray] = None,
        iters: int = 3
) -> Tuple[np.ndarray, np.ndarray, bool]:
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

    weights_init, qt_stack = finite_weights(qt_stack, weights=weights)

    quats = qt_stack[:, :4]
    trans = qt_stack[:, 4:]

    # Check if we have any valid data
    count = np.sum(weights_init)

    # Initial guess

    # Rotation: Eigen-analysis (weighted average equivalent for quats)
    q_curr = quaternion_average(quats, weights_init)

    # Translation: weighted median of each coordinate
    t_curr = np.array([weighted_median(d, weights_init) for d in trans.T])

    # Fallback if median fails (e.g. all weights were 0): we use [0, 0, 0]
    t_curr = np.where(count > 0, t_curr, np.zeros(3))

    q_c, t_c, valid = q_curr, t_curr, count > 0
    for _ in range(iters):
        # Calculate errors
        q_c_broad = np.broadcast_to(q_c, quats.shape)
        ang_errs = quaternion_distance(quats, q_c_broad)

        trans_errs = np.linalg.norm(trans - t_c, axis=1)

        # Determine inliers
        is_inlier = (ang_errs <= thresh_radians) & (trans_errs <= thresh_distance)
        new_weights = is_inlier.astype(np.float32) * weights_init

        total_w = np.sum(new_weights)
        has_data = total_w > 1e-4

        # If we lost all data, keep previous estimate

        # Update Q
        q_new = quaternion_average(quats, new_weights)
        q_next = np.where(has_data, q_new, q_c)

        # Update T
        w_norm = new_weights / (total_w + 1e-12)
        t_new = np.sum(w_norm[:, None] * trans, axis=0)
        t_next = np.where(has_data, t_new, t_c)

        q_c, t_c, valid = q_next, t_next, has_data

    return q_c, t_c, valid


def fit_plane(
        points3d: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fits a plane to a set of 3D points using SVD.
    Equation: normal . (x - centroid) = 0

    Args:
        points3d: Input 3D points (..., N, 3)

    Returns:
        centroid: (..., 3)
        normal: Unit normal vector (..., 3)
    """

    centroid = np.mean(points3d, axis=-2)
    centered = points3d - centroid[..., None, :]

    # last row of Vh is the smallest singular value
    _, _, Vh = np.linalg.svd(centered)

    normal = Vh[..., -1, :]

    return centroid, normal


def fit_fundamental(
        points2d_A: np.ndarray,
        points2d_B: np.ndarray,
        weights: Optional[np.ndarray] = None,
        robust: bool = False
) -> np.ndarray:
    """
    Fit the fundamental matrices F between two views of the same points (B.T @ F @ A = 0)
    (normalised 8-point algorithm).

    Args:
        points2d_A: Points in the first view, undistorted (..., M, 2)
        points2d_B: Same points in the second view, undistorted (..., M, 2)
        weights: Optional weights (..., M). Points that are not finite are ignored
        robust: Fit again with less weight on the points far from their epipolar lines

    Returns:
        F: Fundamental matrices (..., 3, 3) of unit norm, NaN where fewer than 8 points
    """

    w, A, B = finite_weights(
        np.asarray(points2d_A, np.float64), np.asarray(points2d_B, np.float64),
        weights=weights
    )
    base = w

    for i in range(10 if robust else 1):
        if i:
            distance = np.where(base > 0, epipolar_distance(A, B, F[..., None, :, :]), np.nan)
            typical = np.nanmedian(distance, axis=-1, keepdims=True)
            previous, w = w, np.where(base > 0, base / (1 + (distance / (3 * typical + _tiny)) ** 2), 0.0)
            if i > 1 and np.abs(w - previous).max() < 0.05 * base.max():
                break

        x, T_A = hartley_norm(A, w)
        y, T_B = hartley_norm(B, w)

        rows = (homogenize(y)[..., :, None] * homogenize(x)[..., None, :]).reshape(x.shape[:-1] + (9,))
        M = np.swapaxes(rows * w[..., None], -1, -2) @ rows
        F = np.linalg.eigh(M)[1][..., 0].reshape(M.shape[:-2] + (3, 3))

        # Rank 2: all epipolar lines meet
        U, S, Vt = np.linalg.svd(F)
        F = (U * (S * [1.0, 1.0, 0.0])[..., None, :]) @ Vt

        F = np.swapaxes(T_B, -1, -2) @ F @ T_A
        F = F / np.linalg.norm(F, axis=(-1, -2), keepdims=True)

    ok = (base > 0).sum(-1) >= 8
    return np.where(ok[..., None, None], F, np.nan)


def fit_cone(
        rays: np.ndarray
) -> Tuple[np.ndarray, float]:
    """
    Fit a cone to rays, from its apex.

    Args:
        rays: Unit directions (N, 3), NaN ignored

    Returns:
        axis: Unit direction of the axis (3,)
        angle: Half angle in radians
    """
    rays = rays[np.isfinite(rays).all(axis=-1)]

    # a . ray = 1, with a = axis / cos(angle)
    a = np.linalg.lstsq(rays, np.ones(len(rays)), rcond=None)[0]
    norm = np.linalg.norm(a)
    return a / norm, float(np.arccos(min(1.0 / norm, 1.0)))


def find_circles(
        points: np.ndarray,
        radius: Tuple[float, float],
        bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        min_arc: float = 0.6,
        max_circles: int = 8
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Circles in a set of 2D points (e.g. the contours of discs) using RANSAC.

    Args:
        points: Points (N, 2)
        radius: Smallest and largest radius
        bounds: Optional, low (2,) and high (2,) corners of the box that the circles must be in
        min_arc: Fraction of a circle that must have points on it (within 2 % of the radius, at least 1.5)
        max_circles: Number of circles after which the search stops

    Returns:
        centers: (M, 2)
        radii: (M,)
    """

    rng = np.random.default_rng(0)
    sectors = 36
    centers = []
    radii = []

    while len(points) >= 20 and len(radii) < max_circles:

        # Circles through 3 random points
        a, b, c = (points[rng.integers(len(points), size=400)] for _ in range(3))
        M = 2 * np.stack([b - a, c - a], axis=1)
        y = np.stack([np.sum(b ** 2 - a ** 2, axis=-1), np.sum(c ** 2 - a ** 2, axis=-1)], axis=-1)

        ok = np.abs(np.linalg.det(M)) > radius[0] ** 2
        center = np.linalg.solve(M[ok], y[ok][..., None])[..., 0]

        r = np.linalg.norm(a[ok] - center, axis=-1)

        ok = (r > radius[0]) & (r < radius[1])
        if bounds is not None:
            ok &= ((center - r[:, None] > bounds[0]) & (center + r[:, None] < bounds[1])).all(axis=-1)
        if not ok.any():
            break

        center = center[ok]
        r = r[ok]

        d = points[None] - center[:, None]      # (circles, N, 2)
        on_circle = np.abs(np.linalg.norm(d, axis=-1) - r[:, None]) < np.maximum(1.5, 0.02 * r)[:, None]
        sector = ((np.arctan2(d[..., 1], d[..., 0]) / (2 * np.pi) + 0.5) * sectors).astype(int) % sectors

        covered = np.zeros((len(r), sectors), dtype=bool)
        covered[np.nonzero(on_circle)[0], sector[on_circle]] = True

        best = int(np.argmax(covered.sum(axis=1)))
        if covered[best].mean() < min_arc:
            break

        centers.append(center[best])
        radii.append(r[best])

        points = points[np.linalg.norm(d[best], axis=-1) > r[best] + max(2.0, 0.03 * r[best])]

    return np.array(centers).reshape(-1, 2), np.array(radii)


def are_collinear(
        points: np.ndarray,
        tolerance: float = 0.2
) -> np.ndarray:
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
        return np.ones(points.shape[:-2], dtype=bool)

    centered = points - np.mean(points, axis=-2, keepdims=True)
    spread = np.linalg.svd(centered, compute_uv=False)

    return spread[..., 1] <= tolerance * spread[..., 0]


def outlier_bounds(
        values: np.ndarray,
        method: str = 'iqr',
        percentile: float = 1.0,
        iqr_factor: float = 1.5
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Range (low, high) of the values (N, ...) that are not outliers.
    Method is 'iqr' or 'percentile' (any other: range of all the values).
    """

    if method == 'iqr':
        q25, q75 = np.nanpercentile(values, (25, 75), axis=0)
        return q25 - iqr_factor * (q75 - q25), q75 + iqr_factor * (q75 - q25)

    if method == 'percentile':
        return tuple(np.nanpercentile(values, (percentile, 100 - percentile), axis=0))

    return np.min(values, axis=0), np.max(values, axis=0)


def estimate_volume(
        points3d: np.ndarray,
        errors: Optional[np.ndarray] = None,
        error_threshold: float = 2.0,
        method: str = 'iqr',
        percentile: float = 1.0,
        iqr_factor: float = 1.5,
        padding: float = 0.0,
        uncertainty: Optional[np.ndarray] = None,
        max_uncertainty: Optional[float] = None
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Dict[str, Tuple[float, float]], Optional[float]]:
    """
    Compute a working volume (convex hull) from calibration points.
    Performs statistical filtering (error + uncertainty + spatial) before computing the hull.

    Args:
        points3d: (N, 3) 3D points
        errors: (N,) or (C, N) Reprojection errors
        error_threshold: Max allowed mean error
        method: 'iqr' or 'percentile' for spatial outlier removal
        percentile: Percentile to clip (0-100) if method='percentile'
        iqr_factor: Multiplier for IQR if method='iqr'
        padding: Fractional expansion of the hull (e.g. 0.05)
        uncertainty: (N,) std devs of the points, NaN where unknown (points left out, unless all are unknown)
        max_uncertainty: Largest std dev allowed. Default: outliers are left out (with 'method')

    Returns:
        vertices: (V, 3) Vertices of the hull
        hull_equations: (F, 4) Array of plane equations [nx, ny, nz, offset], or None if failed
        aabb: Dictionary {'x': (min, max), ...} representing the bounding box of the hull
        uncertainty: Largest std dev of the points used, or None if unknown
    """

    p3d_shape = points3d.shape[:-1]

    if points3d.ndim > 2:
        points3d = points3d.reshape(-1, 3)

    if errors is None:
        errors = np.zeros(len(points3d))
    elif errors.ndim > 1:
        if errors.shape == p3d_shape:
            errors = errors.reshape(-1)
        else:
            errors = safe_nanmean(errors, axis=0)

    # Error filtering
    # numpy here because boolean indexing with dynamic shapes
    p3d = np.asarray(points3d)
    errs = np.asarray(errors)

    mask_err = (errs < error_threshold) & np.all(np.isfinite(p3d), axis=-1)

    # Uncertainty filtering (points seen by few cameras, from similar directions...)
    std = None if uncertainty is None else np.reshape(uncertainty, -1)

    known = np.isfinite(std) if std is not None else np.zeros(1, dtype=bool)
    if known.any():
        if max_uncertainty is None:
            max_uncertainty = outlier_bounds(std[known], method, percentile, iqr_factor)[1]
        mask_err &= std <= max_uncertainty

    valid_p3d = p3d[mask_err]

    if len(valid_p3d) < 4:
        raise ValueError(
            f"Not enough points ({len(valid_p3d)}) under error threshold ({error_threshold})"
            + (f" and uncertainty threshold ({max_uncertainty:.3g})." if known.any() else ".")
        )

    # Spatial filtering
    low, high = outlier_bounds(valid_p3d, method, percentile, iqr_factor)
    mask_spatial = np.all((valid_p3d >= low) & (valid_p3d <= high), axis=-1)

    inliers = valid_p3d[mask_spatial]
    largest = float(std[mask_err][mask_spatial].max(initial=0.0)) if known.any() else None

    if len(inliers) < 4:
        raise ValueError('Spatial filtering removed too many points. Cannot compute hull.')

    # Convex hull (Scipy / CPU)
    inliers_np = np.asarray(inliers)
    vertices = None

    if padding > 0:
        centroid = np.mean(inliers_np, axis=0)
        inliers_np = centroid + (inliers_np - centroid) * (1.0 + padding)

    try:
        hull = ConvexHull(inliers_np)
        hull_equations = np.asarray(hull.equations)

        vertices_np = inliers_np[hull.vertices]
        vertices = np.asarray(vertices_np)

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

        if np.all(np.isfinite(min_v)) and np.all(np.isfinite(max_v)):
            aabb = {
                'x': (float(min_v[0]), float(max_v[0])),
                'y': (float(min_v[1]), float(max_v[1])),
                'z': (float(min_v[2]), float(max_v[2]))
            }
        else:
            aabb = {}

    return vertices, hull_equations, aabb, largest


def check_hull_inclusion(
        points3d: np.ndarray,
        hull_equations: np.ndarray
) -> np.ndarray:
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

    projections = np.matmul(points3d, normals.T)

    distances = projections + offsets

    # Check if all distances are <= 0 (with tiny epsilon for float noise)
    return np.all(distances <= 1e-5, axis=-1)