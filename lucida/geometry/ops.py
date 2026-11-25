from typing import Tuple, Union
from .backend import xp, _tiny, jit


def homogenize(
        points: xp.ndarray
) -> xp.ndarray:
    """
    Converts Euclidean points to homogeneous coordinates by appending 1.

    Args:
        points: Input points (..., D)

    Returns:
        Homogeneous points (..., D+1)
    """
    points = xp.asarray(points)
    return xp.concatenate([points, xp.ones_like(points[..., :1])], axis=-1)


def dehomogenize(
        points: xp.ndarray
) -> xp.ndarray:
    """
    Converts homogeneous coordinates to Euclidean by dividing by the last component.

    Args:
        points: Homogeneous points (..., D+1)

    Returns:
        Euclidean points (..., D)
    """
    points = xp.asarray(points)
    w_coord = points[..., -1:]
    safe_w = xp.where(xp.abs(w_coord) < _tiny, _tiny, w_coord)

    # Divide the coordinate components (all but the last) by w
    return points[..., :-1] / safe_w


@jit
def normalize_vector(
        v: xp.ndarray,
        axis: int = -1
) -> xp.ndarray:
    """
    Normalizes vectors to unit length. Handles zero-vectors safely.

    Args:
        v: Input vectors (..., D)
        axis: Axis to normalize along

    Returns:
        Unit vectors (..., D)
    """
    norm = xp.linalg.norm(v, axis=axis, keepdims=True)
    safe_norm = xp.where(norm < _tiny, 1.0, norm)
    return v / safe_norm


@jit
def safe_det(
        M: xp.ndarray
) -> xp.ndarray:
    """
    Determinant of a stack of square matrices, NaN (without a warning) for any matrix with a non-finite entry.

    Args:
        M: Square matrices (..., N, N)

    Returns:
        Determinants (...)
    """
    finite = xp.all(xp.isfinite(M), axis=(-2, -1))
    filled = xp.where(finite[..., None, None], M, xp.eye(M.shape[-1], dtype=M.dtype))
    return xp.where(finite, xp.linalg.det(filled), xp.nan)


@jit
def skew_symmetric(v: xp.ndarray) -> xp.ndarray:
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
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    zeros = xp.zeros_like(x)

    return xp.stack([
        xp.stack([zeros, -z, y], axis=-1),
        xp.stack([z, zeros, -x], axis=-1),
        xp.stack([-y, x, zeros], axis=-1),
    ], axis=-2)


@jit
def intersect_rays(
        ray_origins: xp.ndarray,
        ray_directions: xp.ndarray
) -> xp.ndarray:
    """
    Finds the single 3D point that minimizes the sum of squared distances to a set of rays.
    Mathematically equivalent to the least-squares intersection.

    Args:
        ray_origins: Origins of the rays (C, 3)
        ray_directions: Normalized directions of the rays (C, 3)

    Returns:
        The optimal intersection point (3,)
    """

    # Per-ray projection matrix onto the plane orthogonal to the direction
    I = xp.eye(3)

    # Projections: I - v v.T
    P_i = I - xp.einsum('ci,cj->cij', ray_directions, ray_directions)

    # Sum of matrices: A = sum(P_i)
    A = xp.sum(P_i, axis=0)  # (3, 3)

    # RHS: b = sum(P_i @ origin)
    b_vecs = xp.einsum('cij,cj->ci', P_i, ray_origins)
    b = xp.sum(b_vecs, axis=0)  # (3,)

    # Solve 3x3
    # lstsq makes it robust against parallel rays (singular A)
    pt, _, _, _ = xp.linalg.lstsq(A, b, rcond=None)
    return pt


@jit
def intersect_aabb(
        ray_origins: xp.ndarray,
        ray_directions: xp.ndarray,
        aabb_min: xp.ndarray,
        aabb_max: xp.ndarray
) -> Tuple[xp.ndarray, xp.ndarray, xp.ndarray]:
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
    is_zero = xp.abs(ray_directions) < _tiny
    safe_dir = xp.where(is_zero, _tiny, ray_directions)
    dir_inv = 1.0 / safe_dir

    # Broadcast AABB to rays
    t1 = (aabb_min - ray_origins) * dir_inv
    t2 = (aabb_max - ray_origins) * dir_inv

    # Find entering and exiting planes
    t_min = xp.max(xp.minimum(t1, t2), axis=-1)
    t_max = xp.min(xp.maximum(t1, t2), axis=-1)

    has_intersection = t_min < t_max

    # Compute points
    p_near = ray_origins + t_min[..., None] * ray_directions
    p_far = ray_origins + t_max[..., None] * ray_directions

    # Masking
    nan_v = xp.full_like(p_near, xp.nan)
    mask = has_intersection[..., None]

    p_near = xp.where(mask, p_near, nan_v)
    p_far = xp.where(mask, p_far, nan_v)

    return p_near, p_far, has_intersection


@jit
def intersect_ray_sphere(
        ray_origins: xp.ndarray,
        ray_directions: xp.ndarray,
        sphere_center: xp.ndarray,
        sphere_radius: Union[float, xp.ndarray]
) -> Tuple[xp.ndarray, xp.ndarray, xp.ndarray]:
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

    a = xp.sum(ray_directions * ray_directions, axis=-1)
    b = 2.0 * xp.sum(v * ray_directions, axis=-1)
    c = xp.sum(v * v, axis=-1) - (sphere_radius ** 2)

    discriminant = (b ** 2) - (4.0 * a * c)

    has_intersection = discriminant >= 0

    sqrt_delta = xp.sqrt(xp.maximum(discriminant, 0.0))

    safe_2a = xp.where(a < _tiny, 1.0, 2.0 * a)
    inv_2a = 1.0 / safe_2a

    # Solutions for t
    t1 = (-b - sqrt_delta) * inv_2a
    t2 = (-b + sqrt_delta) * inv_2a

    # Compute 3D points
    p1 = ray_origins + t1[..., None] * ray_directions
    p2 = ray_origins + t2[..., None] * ray_directions

    nan_v = xp.full_like(p1, xp.nan)
    mask_exp = has_intersection[..., None]

    p1_out = xp.where(mask_exp, p1, nan_v)
    p2_out = xp.where(mask_exp, p2, nan_v)

    return p1_out, p2_out, has_intersection