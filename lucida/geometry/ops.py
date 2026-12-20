from functools import reduce
from typing import Tuple, Union, Optional
import numpy as np


_tiny = 1e-12
_eps = 1e-8


def align_batch_dims(target_ndim: int, arr, data_dims: int = 1, xp=np):
    """
    Reshapes 'arr' to broadcast against data with 'target_ndim' batch dimensions: singleton dimensions go between
    the array's batch dims and its data dims.

    Args:
        target_ndim: The number of batch dimensions in the reference data (e.g. points)
        arr: The parameter array (e.g. K, D, rvec)
        data_dims: How many dimensions at the end of 'arr' are data (1 for vec, 2 for matrix)
        xp: Array module (NumPy, or jax.numpy in the JAX kernels)
    """
    arr = xp.asarray(arr)
    if arr.ndim == 0:
        return arr

    arr_batch_ndim = max(0, arr.ndim - data_dims)
    pad_needed = target_ndim - arr_batch_ndim
    if pad_needed <= 0:
        return arr

    # e.g. K (3, 3) against points (B, N, 2): (1, 1, 3, 3)
    if data_dims == 0:
        return arr.reshape(arr.shape + (1,) * pad_needed)

    prefix = arr.shape[:-data_dims] if arr_batch_ndim > 0 else ()

    return arr.reshape(prefix + (1,) * pad_needed + arr.shape[-data_dims:])


def homogenize(
        points: np.ndarray
) -> np.ndarray:
    """
    Converts Euclidean points to homogeneous coordinates by appending 1.

    Args:
        points: Input points (..., D)

    Returns:
        Homogeneous points (..., D+1)
    """
    points = np.asarray(points)
    return np.concatenate([points, np.ones_like(points[..., :1])], axis=-1)


def dehomogenize(
        points: np.ndarray
) -> np.ndarray:
    """
    Converts homogeneous coordinates to Euclidean by dividing by the last component.

    Args:
        points: Homogeneous points (..., D+1)

    Returns:
        Euclidean points (..., D)
    """
    points = np.asarray(points)
    w_coord = points[..., -1:]
    safe_w = np.where(np.abs(w_coord) < _tiny, _tiny, w_coord)

    # Divide the coordinate components (all but the last) by w
    return points[..., :-1] / safe_w


def finite_weights(
        *points: np.ndarray,
        weights: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, ...]:
    """
    Weights of the points that are finite in every set (0 for the others),
    (with non-finite points zeroed)

    Args:
        points: Point sets (..., N, D)
        weights: Optional weights (..., N). If None, all = 1.0

    Returns:
        weights (..., N), and each point set
    """
    seen = reduce(np.logical_and, [np.isfinite(p).all(-1) for p in points])
    w = np.where(seen, 1.0 if weights is None else np.asarray(weights, np.float64), 0.0)
    return (w, *(np.where(seen[..., None], p, 0.0) for p in points))


def gauss_newton(
        J: np.ndarray,
        r: np.ndarray,
        weights: np.ndarray = None
) -> np.ndarray:
    """
    Gauss-Newton step of a batch of least squares problems: solves (J^T W J + damping) step = J^T W r,
    damping 1e-9 of the trace (rank-deficient problems stay solvable).
    Problems with non-finite terms get a zero step.

    Args:
        J: Jacobians of the residuals (..., M, n)
        r: Residuals (..., M)
        weights: Optional weights of the residuals (..., M)

    Returns:
        The step to subtract from the parameters (..., n)
    """
    Jw = np.swapaxes(J if weights is None else J * weights[..., None], -1, -2)
    H, g = Jw @ J, (Jw @ r[..., None])[..., 0]

    eye = np.eye(H.shape[-1], dtype=H.dtype)
    ok = np.isfinite(H).all(axis=(-1, -2)) & np.isfinite(g).all(axis=-1)
    damping = 1e-9 * np.trace(H, axis1=-2, axis2=-1) + _tiny

    H = np.where(ok[..., None, None], H + damping[..., None, None] * eye, eye)

    return np.linalg.solve(H, np.where(ok[..., None], g, 0.0)[..., None])[..., 0]


def normalize_vector(
        v: np.ndarray,
        axis: int = -1
) -> np.ndarray:
    """
    Normalizes vectors to unit length. Handles zero-vectors safely.

    Args:
        v: Input vectors (..., D)
        axis: Axis to normalize along

    Returns:
        Unit vectors (..., D)
    """
    norm = np.linalg.norm(v, axis=axis, keepdims=True)
    safe_norm = np.where(norm < _tiny, 1.0, norm)
    return v / safe_norm


def safe_det(
        M: np.ndarray
) -> np.ndarray:
    """
    Determinant of a stack of square matrices, NaN (without a warning) for any matrix with a non-finite entry.

    Args:
        M: Square matrices (..., N, N)

    Returns:
        Determinants (...)
    """
    finite = np.all(np.isfinite(M), axis=(-2, -1))
    filled = np.where(finite[..., None, None], M, np.eye(M.shape[-1], dtype=M.dtype))
    return np.where(finite, np.linalg.det(filled), np.nan)


def skew_symmetric(v: np.ndarray) -> np.ndarray:
    """
    Returns the skew-symmetric cross-product matrix of vector v.
    [0 -z  y]
    [z  0 -x]
    [-y x  0]

    Args:
        v: Input vector (..., 3)

    Returns:
        Skew-symmetric cross-product matrix (..., 3, 3)
    """
    v = np.asarray(v)
    x, y, z = v[..., 0], v[..., 1], v[..., 2]

    S = np.zeros(v.shape[:-1] + (3, 3), dtype=v.dtype)
    S[..., 0, 1], S[..., 0, 2] = -z, y
    S[..., 1, 0], S[..., 1, 2] = z, -x
    S[..., 2, 0], S[..., 2, 1] = -y, x
    return S


def intersect_rays(
        ray_origins: np.ndarray,
        ray_directions: np.ndarray,
        weights: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Finds the 3D points closest to sets of C rays (least sum of squared distances).

    Args:
        ray_origins: Origins of the rays (C, 3), or (C, ..., 3) if not the same for all the points
        ray_directions: Normalised directions of the rays (C, ..., 3), NaN ignored
        weights: Optional weights of the distances (C, ...)

    Returns:
        The closest points (..., 3). If all the rays of a point are parallel: the solution closest to the origin
    """
    w, d = finite_weights(ray_directions, weights=weights)
    if ray_origins.ndim < d.ndim:
        ray_origins = ray_origins.reshape(len(d), *[1] * (d.ndim - 2), 3)

    # Sum of the projections on the planes orthogonal to the rays: sum(w^2 (I - d d^T)) x = sum(w^2 (I - d d^T) origin)
    P = np.sum(d ** 2, axis=-1)[..., None, None] * np.eye(3) - d[..., :, None] * d[..., None, :]

    P = P * (w ** 2)[..., None, None]
    A = np.sum(P, axis=0)
    b = np.sum(P @ ray_origins[..., None], axis=0)

    # Pseudo-inverse is ok with parallel rays (singular A)
    return (np.linalg.pinv(A, rcond=3 * np.finfo(A.dtype).eps, hermitian=True) @ b)[..., 0]


def intersect_cones(
        origins: np.ndarray,
        axes: np.ndarray,
        angles: np.ndarray
) -> Tuple[np.ndarray, float]:
    """
    Finds the sphere that best fits a set of cones tangent to it (linear least squares).

    Args:
        origins: Apexes of the cones (C, 3)
        axes: Unit directions of their axes (C, 3)
        angles: Their half angles, in radians (C,)

    Returns:
        center: (3,)
        radius: Radius of the sphere
    """
    C = len(axes)
    across = np.eye(3) - axes[:, :, None] * axes[:, None, :]    # (C, 3, 3)
    along = axes * np.sin(angles)[:, None]                      # (C, 3)

    # The centre is on the axes, and at radius / sin(angle) from the origins
    A = np.block([[across.reshape(-1, 3), np.zeros((3 * C, 1))], [along, -np.ones((C, 1))]])
    b = np.concatenate([np.einsum('cij,cj->ci', across, origins).ravel(), np.sum(along * origins, axis=-1)])

    x = np.linalg.lstsq(A, b, rcond=None)[0]
    return x[:3], float(x[3])


def intersect_aabb(
        ray_origins: np.ndarray,
        ray_directions: np.ndarray,
        aabb_min: np.ndarray,
        aabb_max: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Slab method for AABB intersection. Supports batched rays.

    Args:
        ray_origins: Ray origins (..., 3)
        ray_directions: Ray directions (..., 3)
        aabb_min: Box min corner (3,)
        aabb_max: Box max corner (3,)

    Returns:
        p_near: Entry points (..., 3)
        p_far: Exit points (..., 3)
        has_intersection: Boolean mask
    """
    # Safe inverse direction
    is_zero = np.abs(ray_directions) < _tiny
    safe_dir = np.where(is_zero, _tiny, ray_directions)
    dir_inv = 1.0 / safe_dir

    # Broadcast AABB to rays
    t1 = (aabb_min - ray_origins) * dir_inv
    t2 = (aabb_max - ray_origins) * dir_inv

    # Find entering and exiting planes
    t_min = np.max(np.minimum(t1, t2), axis=-1)
    t_max = np.min(np.maximum(t1, t2), axis=-1)

    has_intersection = t_min < t_max

    # Compute points
    p_near = ray_origins + t_min[..., None] * ray_directions
    p_far = ray_origins + t_max[..., None] * ray_directions

    # Masking
    nan_v = np.full_like(p_near, np.nan)
    mask = has_intersection[..., None]

    p_near = np.where(mask, p_near, nan_v)
    p_far = np.where(mask, p_far, nan_v)

    return p_near, p_far, has_intersection


def intersect_ray_sphere(
        ray_origins: np.ndarray,
        ray_directions: np.ndarray,
        sphere_center: np.ndarray,
        sphere_radius: Union[float, np.ndarray]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes the intersection points of rays with a sphere.

    Args:
        ray_origins: Ray origins (..., 3)
        ray_directions: Ray directions (..., 3)
        sphere_center: Sphere center coordinates (..., 3)
        sphere_radius: Sphere radius (...,) or scalar

    Returns:
        p1: First intersection point (..., 3). NaN where no intersection.
        p2: Second intersection point (..., 3). NaN where no intersection.
        has_intersection: Boolean mask (...,) indicating valid hits.
    """

    v = ray_origins - sphere_center

    a = np.sum(ray_directions * ray_directions, axis=-1)
    b = 2.0 * np.sum(v * ray_directions, axis=-1)
    c = np.sum(v * v, axis=-1) - (sphere_radius ** 2)

    discriminant = (b ** 2) - (4.0 * a * c)

    has_intersection = discriminant >= 0

    sqrt_delta = np.sqrt(np.maximum(discriminant, 0.0))

    safe_2a = np.where(a < _tiny, 1.0, 2.0 * a)
    inv_2a = 1.0 / safe_2a

    # Solutions for t
    t1 = (-b - sqrt_delta) * inv_2a
    t2 = (-b + sqrt_delta) * inv_2a

    # Compute 3D points
    p1 = ray_origins + t1[..., None] * ray_directions
    p2 = ray_origins + t2[..., None] * ray_directions

    nan_v = np.full_like(p1, np.nan)
    mask_exp = has_intersection[..., None]

    p1_out = np.where(mask_exp, p1, nan_v)
    p2_out = np.where(mask_exp, p2, nan_v)

    return p1_out, p2_out, has_intersection