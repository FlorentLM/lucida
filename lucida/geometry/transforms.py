from typing import Tuple, Union
from .rotations import rotation_matrix, matrix_from_axis_angle, flip_rotation_180, rotation_vector
from .backend import xp, jit, ArrayLike, set_at
from .ops import homogenize


@jit
def compose_transform_matrix(
        rvec: xp.ndarray,
        tvec: xp.ndarray
) -> xp.ndarray:
    """
    Combines rotation and translation vectors into 4x4 Homogeneous Transform matrices (T).

                     R_mat                      t
              [  r00  r01  r02   |    t0    ]   v
    T_mat  =  [  r10  r11  r12   |    t1    ]   e
              [  r20  r21  r22   |    t2    ]   c
              [ -----------------+--------- ]
              [   0    0    0    |     1    ]

    Args:
        rvec: Rotation vectors (..., 3)
        tvec: Translation vectors (..., 3)

    Returns:
        T: Homogeneous Transform matrices (..., 4, 4)
    """

    R = rotation_matrix(rvec)  # (..., 3, 3)
    t = tvec[..., None]  # (..., 3, 1)

    # Concatenate R and t into the extrinsics matrix (..., 3, 4)
    extmat = xp.concatenate([R, t], axis=-1)

    # Append the homogeneous coordinates row to make it a T mat
    batch_shape = extmat.shape[:-2]
    bottom_row = xp.array([0.0, 0.0, 0.0, 1.0], dtype=extmat.dtype)
    bottom_row = xp.broadcast_to(bottom_row, batch_shape + (1, 4))

    return xp.concatenate([extmat, bottom_row], axis=-2)


@jit
def decompose_transform_matrix(
        T: xp.ndarray
) -> Tuple[xp.ndarray, xp.ndarray]:
    """
    Decomposes a Transform matrix (T) into rotation and translation vectors.

    Args:
        T: Homogeneous transform matrices (..., 4, 4), or extrinsics matrix (..., 3, 4)

    Returns:
        rvec: Rotation vectors (..., 3)
        tvec: Translation vectors (..., 3)
    """
    R = T[..., :3, :3]  # (..., 3, 3)
    tvec = T[..., :3, 3]  # (..., 3)
    rvec = rotation_vector(R)  # (..., 3)
    return rvec, tvec


@jit
def transform_points(
        points3d: xp.ndarray,
        transform: xp.ndarray
) -> xp.ndarray:
    """
    Applies a 4x4 rigid transform to 3D points.
    Handles the homogeneous coordinate conversion internally.

    Args:
        points3d: (..., N, 3) or (3,) for single point
        transform: (..., 4, 4)
    """

    # Handle single point input case explicitly
    is_1d = (points3d.ndim == 1)
    if is_1d:
        points3d = points3d[None, :]

    points_h = homogenize(points3d)

    # '...ij,...nj->...ni' expects points to have dimension N (n)
    # With is_1d fix above, points_h is guaranteed to have at least 2 dims here
    transformed_h = xp.einsum('...ij,...nj->...ni', transform, points_h)

    return transformed_h[..., :3].squeeze(0) if is_1d else transformed_h[..., :3]


@jit
def transform_vectors(
        vectors: xp.ndarray,
        transform: xp.ndarray
) -> xp.ndarray:
    """
    Applies a 4x4 Homogeneous Transform to 3D vectors.
    This ignores the translation component of the transform because, well, vectors.

    Args:
        vectors: Input vectors (..., N, 3)
        transform: Homogeneous transform matrices (..., 4, 4)

    Returns:
        Rotated vectors (..., N, 3)
    """
    is_1d = (vectors.ndim == 1)
    if is_1d:
        vectors = vectors[None, :]

    # We slice only the Rotation block (top-left 3x3)
    R = transform[..., :3, :3]

    # We do *not* add the translation vector
    rotated = xp.einsum('...ij,...nj->...ni', R, vectors)
    return rotated.squeeze(0) if is_1d else rotated


@jit
def projection_matrix(
        K: xp.ndarray,
        T: xp.ndarray
) -> xp.ndarray:
    """
    Computes projection matrices P = K @ [R|t].
    The projection matrix maps 3D points in homogeneous world coordinates (X, Y, Z, 1)
     to 2D points in homogeneous image coordinates (u, v, 1).

    2d_point      matrix_K          matrix_ext       3d_point
                (intrinsics)       (extrinsics)

    [ u ]     [ fx, 0, cx ]   [ r00, r01, r02, t0 ]   [ X ]
    [ v ]  =  [ 0, fy, cy ] . [ r10, r11, r12, t1 ] . [ Y ]
    [ 1 ]     [ 0,  0,  1 ]   [ r20, r21, r22, t2 ]   [ Z ]
                                                      [ 1 ]
    Args:
        K: Camera intrinsics matrices (..., 3, 3)
        T: Homogeneous transform matrices (..., 4, 4), or extrinsics matrix (..., 3, 4)

    Returns:
        P: Projection matrices (..., 3, 4)
    """

    extmat = T[..., :3, :]
    return xp.einsum('...ij,...jk->...ik', K, extmat)


@jit
def invert_intrinsics(
        K: xp.ndarray
) -> xp.ndarray:
    """
    Computes the analytical inverse of camera matrix K.

              [ 1/fx,   0,  -cx/fx ]
    inv_K  =  [  0,   1/fy,  cy/fy ]
              [  0,     0,     1   ]

    Args:
        K: Camera matrices (..., 3, 3)

    Returns:
        Inverse camera matrices (..., 3, 3)
    """
    fx = K[..., 0, 0]
    fy = K[..., 1, 1]
    cx = K[..., 0, 2]
    cy = K[..., 1, 2]

    zeros = xp.zeros_like(fx)
    ones = xp.ones_like(fx)

    invK = xp.stack([
        xp.stack([ones / fx, zeros, -cx / fx], axis=-1),
        xp.stack([zeros, ones / fy, -cy / fy], axis=-1),
        xp.stack([zeros, zeros, ones], axis=-1)
    ], axis=-2)
    return invK


@jit
def invert_transform(
        T: xp.ndarray
) -> xp.ndarray:
    """
    Inverts a 4x4 Homogeneous Transform Matrix (T).
    Exploits the structure of [R|t] to invert efficiently without general matrix inversion.

    Args:
        T: Transform matrices (..., 4, 4)

    Returns:
        Inverse transform matrices (..., 4, 4)
    """
    R = T[..., :3, :3]
    t = T[..., :3, 3]

    R_inv = xp.swapaxes(R, -1, -2)
    t_inv = -xp.einsum('...ij,...j->...i', R_inv, t)

    extmat = xp.concatenate([R_inv, t_inv[..., None]], axis=-1)

    batch_shape = T.shape[:-2]
    bottom_row = xp.broadcast_to(
        xp.array([0., 0., 0., 1.], dtype=T.dtype),
        batch_shape + (1, 4)
    )
    return xp.concatenate([extmat, bottom_row], axis=-2)


@jit
def invert_vectors(
        rvec: xp.ndarray,
        tvec: xp.ndarray
) -> Tuple[xp.ndarray, xp.ndarray]:
    """
    Inverts a pose defined by a rotation vector and translation vector.
    Computes (R^T, -R^T @ t).

    Args:
        rvec: Rotation vectors (..., 3)
        tvec: Translation vectors (..., 3)

    Returns:
        rvec_inv: Inverse rotation vectors (..., 3)
        tvec_inv: Inverse translation vectors (..., 3)
    """
    T = compose_transform_matrix(rvec, tvec)
    T_inv = invert_transform(T)
    return decompose_transform_matrix(T_inv)


@jit
def rotate_points(
        points3d: xp.ndarray,
        angle_degrees: Union[float, xp.ndarray],
        axis: ArrayLike,
) -> xp.ndarray:
    """
    Rotates 3D points around a specific axis.

     Args:
        points3d: 3D points to rotate (..., 3)
        angle_degrees: Rotation angle in degrees (scalar or (N,))
        axis: Rotation axis (3,) or (N, 3), will be normalised

    Returns:
        The rotated points (..., 3)
    """

    R = matrix_from_axis_angle(angle_degrees, axis)
    return xp.einsum('...ij,...j->...i', R, points3d)


@jit
def rotate_pose(
        T: xp.ndarray,
        angle_degrees: Union[float, xp.ndarray],
        axis: ArrayLike,
) -> xp.ndarray:
    """
    Rotates a pose matrix T by a global rotation defined by an axis and angle.

    Args:
        T: Homogeneous transform matrices (..., 4, 4)
        angle_degrees: Rotation angle in degrees (scalar or N)
        axis: Rotation axis (3,) or (N, 3)

    Returns:
        Rotated transform matrices (..., 4, 4)
    """
    Rg = matrix_from_axis_angle(angle_degrees, axis)

    R = T[..., :3, :3]
    t = T[..., :3, 3]

    R_new = Rg @ R
    t_new = xp.einsum('...ij,...j->...i', Rg, t)

    extmat_new = xp.concatenate([R_new, t_new[..., None]], axis=-1)

    batch_shape = T.shape[:-2]
    bottom_row = xp.broadcast_to(
        xp.array([0., 0., 0., 1.], dtype=T.dtype),
        batch_shape + (1, 4)
    )
    return xp.concatenate([extmat_new, bottom_row], axis=-2)


@jit
def translate_pose(
        T: xp.ndarray,
        translation: xp.ndarray
) -> xp.ndarray:
    """
    Applies a translation to an existing pose matrix T in its local frame.
    Equivalent to T_new = T + translation (applied to position column).

    Args:
        T: Homogeneous transform matrices (..., 4, 4)
        translation: Translation vectors (..., 3)

    Returns:
        Translated transform matrices (..., 4, 4)
    """

    R = T[..., :3, :3]
    t = T[..., :3, 3]

    t_new = t + translation

    extmat_new = xp.concatenate([R, t_new[..., None]], axis=-1)

    batch_shape = T.shape[:-2]
    bottom_row = xp.broadcast_to(
        xp.array([0., 0., 0., 1.], dtype=T.dtype),
        batch_shape + (1, 4)
    )
    return xp.concatenate([extmat_new, bottom_row], axis=-2)


@jit
def compose_transforms(
        pose: xp.ndarray,
        modifier: xp.ndarray
) -> xp.ndarray:
    """
    Just a mini wrapper for clarity.
    Applies a rigid transformation (modifier) to an existing pose.

    Args:
        pose: The target pose (..., 4, 4)
        modifier: The transformation to apply (..., 4, 4)

    Returns:
        pose_new = modifier @ pose
    """
    return modifier @ pose


@jit
def flip_transform_180(
        T_o2c: xp.ndarray
) -> xp.ndarray:
    """
    Generates the ambiguous "flipped" transform solution often found in planar PnP problems.
    This corresponds to a 180-degree rotation of the object around its own X-axis.

    Args:
        T_o2c: Original transform matrix (..., 4, 4)

    Returns:
        T_alt: Flipped transform matrix (..., 4, 4)
    """
    R = T_o2c[..., :3, :3]
    t = T_o2c[..., :3, 3]

    R_alt = flip_rotation_180(R)

    # Build output matrix
    batch_shape = T_o2c.shape[:-2]
    extmat = xp.concatenate([R_alt, t[..., None]], axis=-1)
    bottom_row = xp.broadcast_to(
        xp.array([0., 0., 0., 1.], dtype=T_o2c.dtype),
        batch_shape + (1, 4)
    )
    return xp.concatenate([extmat, bottom_row], axis=-2)


@jit
def lookat_matrix(
        eye: xp.ndarray,
        target: xp.ndarray,
        up: ArrayLike = xp.array([0.0, -1.0, 0.0])
) -> xp.ndarray:
    """
    Computes world-to-camera (w2c) matrices that orient a camera to face a target.

    This follows the OpenCV/Lucida convention (X-Right, Y-Down, Z-Forward).
    The resulting matrix will place the camera at 'eye' with its optical axis
    pointing directly at 'target'.

    Args:
        eye: Camera position in world coordinates (3,) or (N, 3)
        target: Point to face in world coordinates (3,) or (N, 3)
        up: The "up" direction in world coordinates, defining camera roll (3,)
            Defaults to (0, -1, 0) to align with Y-Down convention

    Returns:
        T_w2c: 4x4 Homogeneous world-to-camera transformation matrix (or N x 4 x 4)
    """

    up, eye, target = xp.asarray(up), xp.asarray(eye), xp.asarray(target)

    # Forward vector (Z-axis)
    z_axis = target - eye
    z_axis /= (xp.linalg.norm(z_axis, axis=-1, keepdims=True) + 1e-9)

    # Right vector (X-axis)
    x_axis = xp.cross(z_axis, up, axis=-1)
    x_axis /= (xp.linalg.norm(x_axis, axis=-1, keepdims=True) + 1e-9)

    # Down vector (Y-axis)
    y_axis = xp.cross(z_axis, x_axis, axis=-1)

    R_c2w = xp.stack([x_axis, y_axis, z_axis], axis=-1)
    batch_dims = eye.shape[:-1]
    T_c2w = xp.eye(4)
    if batch_dims:
        T_c2w = xp.broadcast_to(T_c2w, batch_dims + (4, 4))

    T_c2w = set_at(T_c2w, (..., slice(3), slice(3)), R_c2w)
    T_c2w = set_at(T_c2w, (..., slice(3), 3), eye)

    return invert_transform(T_c2w)