from typing import Union
from .backend import jit, xp, _tiny, _eps, ArrayLike
from .ops import skew_symmetric, normalize_vector


@jit
def rotation_matrix(
        rvec: xp.ndarray
) -> xp.ndarray:
    """
    Converts rotation vector(s) to rotation matrix(ces).
    Uses Taylor expansion for small angles to ensure numerical stability.

    Args:
        rvec: Rotation vectors (..., 3)

    Returns:
        Rotation matrices (..., 3, 3)
    """

    # Magnitude of each vector
    theta_sq = xp.sum(rvec ** 2, axis=-1, keepdims=True)  # (..., 1)

    # When theta is small, we use the Taylor expansion of R = I + [r_x] to avoid division by theta
    is_zero = theta_sq < _tiny
    theta_sq_safe = xp.where(is_zero, 1.0, theta_sq)
    theta_safe = xp.sqrt(theta_sq_safe)

    is_small_angle = theta_sq < (_eps * _eps)

    # Path A: Normal angle
    # if rvec is 0, theta_safe is 1, k is 0. Gradients are fine.
    k = rvec / theta_safe  # (..., 3)
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]

    zeros = xp.zeros_like(kx)  # kx is (...)

    K = xp.stack([
        xp.stack([zeros, -kz, ky], axis=-1),
        xp.stack([kz, zeros, -kx], axis=-1),
        xp.stack([-ky, kx, zeros], axis=-1),
    ], axis=-2)

    sin_t = xp.sin(theta_safe)[..., None]
    cos_t = xp.cos(theta_safe)[..., None]

    I = xp.eye(3)  # broadcasts to (..., 3, 3)

    R_normal = I + sin_t * K + (1 - cos_t) * (K @ K)

    # Path B: Small angle (Taylor expansion)
    R_skew = skew_symmetric(rvec)
    R_small = I + R_skew

    return xp.where(is_small_angle[..., None], R_small, R_normal)


@jit
def rotation_vector(
        R: xp.ndarray
) -> xp.ndarray:
    """
    Converts rotation matrix(ces) to rotation vector(s).
    Handles small angles (Taylor) and 180-degree singularities (Eigen-analysis).

    Args:
        R: Rotation matrices (..., 3, 3)

    Returns:
        Rotation vectors (..., 3)
    """

    # Calculate angle
    trace = xp.trace(R, axis1=-2, axis2=-1)
    costheta = (trace - 1.0) / 2.0
    safe_costheta = xp.clip(costheta, -1.0 + _eps, 1.0 - _eps)
    theta = xp.arccos(safe_costheta)

    # Extract skew components (matrix -> vector)
    rv_unscaled = xp.stack([
        R[..., 2, 1] - R[..., 1, 2],
        R[..., 0, 2] - R[..., 2, 0],
        R[..., 1, 0] - R[..., 0, 1]
    ], axis=-1)

    # Define conditions
    is_small = theta < 1e-2
    # trace near -1 implies theta near pi (180 deg)
    is_pi = (trace + 1.0) < 1e-2

    # Path A: Normal angle
    # rvec = rv_unscaled * (theta / 2sin(theta))
    sin_t = xp.sin(theta)
    # Add tiny to denominator to prevent div/0 in the is_small/is_pi branches
    scale_normal = theta / (2.0 * sin_t + _tiny)
    rvec_normal = rv_unscaled * scale_normal[..., None]

    # Path B: Small angle (Taylor expansion)
    # theta / 2sin(theta) approx 0.5 * (1 + theta^2/6)
    rvec_small = rv_unscaled * (0.5 * (1.0 + theta[..., None] ** 2 / 6.0))

    # Path C: 180 deg singularity
    # R + I = 2 * v * v.T
    # The columns of (R+I) are parallel to the axis.
    # -> pick the column corresponding to the largest diagonal element to avoid numerical issues

    # Identify which column to take (max diagonal index)
    diag = xp.stack([R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]], axis=-1)
    k = xp.argmax(diag, axis=-1)

    # Mask to extract column k
    mask = xp.eye(3, dtype=R.dtype)[k]

    # Extract the column: (R+I) @ mask
    I = xp.eye(3, dtype=R.dtype)
    R_plus_I = R + I

    # Matmul: (..., 3, 3) @ (..., 3, 1) -> (..., 3, 1) -> squeeze to (..., 3)
    col_k = xp.matmul(R_plus_I, mask[..., None]).squeeze(-1)

    # Normalise to get unit vector then scale by pi
    axis_pi = normalize_vector(col_k)
    rvec_pi = axis_pi * xp.pi

    # Select result
    # Priority small angle, then pi singularity, then normal
    rvec = xp.where(is_small[..., None], rvec_small, rvec_normal)
    rvec = xp.where(is_pi[..., None], rvec_pi, rvec)

    return rvec


@jit
def matrix_from_axis_angle(
        angle_degrees: Union[float, xp.ndarray],
        axis: ArrayLike,
) -> xp.ndarray:
    """
    Creates rotation matrices from angle-axis representation.

    Args:
        angle_degrees: Rotation angle in degrees (scalar or (N,))
        axis: Rotation axis (3,) or (N, 3), will be normalised

    Returns:
        Rotation matrices (..., 3, 3)
    """
    angle_degrees = xp.atleast_1d(angle_degrees)
    axis = xp.asarray(axis)

    theta = xp.deg2rad(angle_degrees)

    # Broadcast theta against axis if necessary
    if theta.ndim == axis.ndim - 1:
        theta = theta[..., None]

    # Normalise axis
    axis_norm = xp.linalg.norm(axis, axis=-1, keepdims=True)
    axis_u = axis / (axis_norm + _tiny)

    rvec = axis_u * theta
    return rotation_matrix(rvec)


@jit
def quaternion_from_vector(
        rvec: xp.ndarray
) -> xp.ndarray:
    """
    Convert axis-angle (Rodrigues) vectors rvec to unit quaternions [w, x, y, z].

    Args:
        rvec: Rotation vectors (..., 3).

    Returns:
        Quaternions (..., 4).
    """
    theta_sq = xp.sum(rvec ** 2, axis=-1, keepdims=True)

    # Safe theta for division
    is_zero = theta_sq < _tiny
    theta_sq_safe = xp.where(is_zero, 1.0, theta_sq)
    theta_safe = xp.sqrt(theta_sq_safe)

    is_small = theta_sq < (_eps * _eps)

    # Path A: Normal case
    half = 0.5 * theta_safe
    w = xp.cos(half)

    axis = rvec / theta_safe
    xyz = axis * xp.sin(half)

    q_normal = xp.concatenate([w, xyz], axis=-1)

    # Path B: Small angle (identity quat)
    q_identity = xp.array([1.0, 0.0, 0.0, 0.0], dtype=rvec.dtype)
    q_small = xp.broadcast_to(q_identity, rvec.shape[:-1] + (4,))

    return xp.where(is_small, q_small, q_normal)


@jit
def vector_from_quaternion(
        q: xp.ndarray
) -> xp.ndarray:
    """
    Convert unit quaternions [w, x, y, z] to axis-angle rvec.

    Args:
        q: Quaternions (..., 4).

    Returns:
        rvec: Rotation vectors (..., 3).
    """
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    w_clamped = xp.clip(w, -1.0 + _eps, 1.0 - _eps)  # clip w to avoid NaN gradients in arccos
    theta = 2.0 * xp.arccos(w_clamped)

    s2 = 1.0 - w_clamped * w_clamped

    # Avoid div/0 and sqrt(0) gradients
    is_small = s2 < (_eps * _eps)
    safe_s2 = xp.where(is_small, 1.0, s2)
    s = xp.sqrt(safe_s2)

    # Path A: Normal case
    xyz = xp.stack([x, y, z], axis=-1)  # (..., 3)
    axis = xyz / s[..., None]
    normal_res = axis * theta[..., None]

    # Path B: Small angle case
    small_res = xp.zeros_like(xyz)

    return xp.where(is_small[..., None], small_res, normal_res)


@jit
def matrix_from_quaternion(
        q: xp.ndarray
) -> xp.ndarray:
    """
    Converts unit quaternions [w, x, y, z] to 3x3 rotation matrices.

    Args:
        q: Unit quaternions (..., 4)

    Returns:
        Rotation matrices (..., 3, 3)
    """

    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    x2, y2, z2 = x * 2, y * 2, z * 2
    wx, wy, wz = w * x2, w * y2, w * z2
    xx, xy, xz = x * x2, x * y2, x * z2
    yy, yz, zz = y * y2, y * z2, z * z2

    row0 = xp.stack([1 - (yy + zz), xy - wz, xz + wy], axis=-1)
    row1 = xp.stack([xy + wz, 1 - (xx + zz), yz - wx], axis=-1)
    row2 = xp.stack([xz - wy, yz + wx, 1 - (xx + yy)], axis=-1)

    return xp.stack([row0, row1, row2], axis=-2)


@jit
def quaternion_from_matrix(
        R: xp.ndarray
) -> xp.ndarray:
    """
    Converts 3x3 rotation matrices to unit quaternions [w, x, y, z].
    Shepperd's algorithm, to handle numerical instability near trace=0 or singularities.

    Args:
        R: Rotation matrices (..., 3, 3)

    Returns:
        Quaternions (..., 4)
    """

    # 4 candidate squared terms for the denominator
    # t = 1 + trace
    t = 1.0 + R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]

    # Candidates for 4 * q_w^2, 4 * q_x^2, etc
    c0 = t
    c1 = 1.0 + R[..., 0, 0] - R[..., 1, 1] - R[..., 2, 2]
    c2 = 1.0 - R[..., 0, 0] + R[..., 1, 1] - R[..., 2, 2]
    c3 = 1.0 - R[..., 0, 0] - R[..., 1, 1] + R[..., 2, 2]

    # Stack to find the largest candidate index (..., 4)
    candidates = xp.stack([c0, c1, c2, c3], axis=-1)
    best_idx = xp.argmax(candidates, axis=-1)

    # Get largest denominator
    largest = xp.max(candidates, axis=-1)
    scale = 0.5 * xp.sqrt(xp.maximum(largest, _tiny))
    inv_scale = 0.25 / scale

    # Compute all 4 potential quaternion sets
    # Case 0: w is dominant
    q0 = xp.stack([
        scale,
        (R[..., 2, 1] - R[..., 1, 2]) * inv_scale,
        (R[..., 0, 2] - R[..., 2, 0]) * inv_scale,
        (R[..., 1, 0] - R[..., 0, 1]) * inv_scale
    ], axis=-1)

    # Case 1: x is dominant
    q1 = xp.stack([
        (R[..., 2, 1] - R[..., 1, 2]) * inv_scale,
        scale,
        (R[..., 0, 1] + R[..., 1, 0]) * inv_scale,
        (R[..., 0, 2] + R[..., 2, 0]) * inv_scale
    ], axis=-1)

    # Case 2: y is dominant
    q2 = xp.stack([
        (R[..., 0, 2] - R[..., 2, 0]) * inv_scale,
        (R[..., 0, 1] + R[..., 1, 0]) * inv_scale,
        scale,
        (R[..., 1, 2] + R[..., 2, 1]) * inv_scale
    ], axis=-1)

    # Case 3: z is dominant
    q3 = xp.stack([
        (R[..., 1, 0] - R[..., 0, 1]) * inv_scale,
        (R[..., 0, 2] + R[..., 2, 0]) * inv_scale,
        (R[..., 1, 2] + R[..., 2, 1]) * inv_scale,
        scale
    ], axis=-1)

    # Select result based on best_idx
    m0 = (best_idx == 0)[..., None]
    m1 = (best_idx == 1)[..., None]
    m2 = (best_idx == 2)[..., None]
    m3 = (best_idx == 3)[..., None]

    return q0 * m0 + q1 * m1 + q2 * m2 + q3 * m3


@jit
def invert_quaternion(
        q: xp.ndarray
) -> xp.ndarray:
    """
    Inverts unit quaternions. q_inv = [w, -x, -y, -z].
    """
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return xp.stack([w, -x, -y, -z], axis=-1)


@jit
def multiply_quaternions(q1: xp.ndarray, q2: xp.ndarray) -> xp.ndarray:
    """
    Computes the Hamilton product of two sets of quaternions.

    Args:
        q1: Left quaternions (..., 4)
        q2: Right quaternions (..., 4)

    Returns:
        Product quaternions (..., 4)
    """

    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    return xp.stack([w, x, y, z], axis=-1)


@jit
def apply_quaternion(
        q: xp.ndarray,
        v: xp.ndarray
) -> xp.ndarray:
    """
    Rotates 3D vectors v by unit quaternions q.
    Implements the operation v' = q * v * q_inverse.

    Args:
        q: Unit quaternions (..., 4)
        v: 3D vectors (..., 3)

    Returns:
        Rotated vectors (..., 3)
    """

    # Pad v (..., 3) to quaternion [0, v] (..., 4)
    zeros = xp.zeros_like(v[..., :1])
    v_quat = xp.concatenate([zeros, v], axis=-1)

    q_inv = invert_quaternion(q)

    # q * v * q_inv
    temp = multiply_quaternions(v_quat, q_inv)
    v_rot_quat = multiply_quaternions(q, temp)

    return v_rot_quat[..., 1:]


@jit
def flip_rotation_180(
        R: xp.ndarray
) -> xp.ndarray:
    """
    Generates the ambiguous "flipped" rotation matrix for a planar object.
    This corresponds to a 180-degree rotation of the object around its own X-axis.

    Args:
        R: Original rotation matrix (..., 3, 3)

    Returns:
        R_alt: Flipped rotation matrix (..., 3, 3)

    """

    #                 [1, 0, 0]
    # Flip matrix is  [0,-1, 0]
    #                 [0, 0,-1]
    diag = xp.array([1.0, -1.0, -1.0], dtype=R.dtype)
    R_flip = xp.diag(diag)  # (3, 3)

    # R_alt = R @ R_flip
    return xp.matmul(R, R_flip)
