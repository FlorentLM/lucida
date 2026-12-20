"""
Posterior covariance of the camera parameters, from the Jacobian at the solution.
"""
from typing import TYPE_CHECKING, Optional, Tuple

import numpy as np
from scipy.sparse import bsr_matrix, csr_matrix, diags as sparse_diags

if TYPE_CHECKING:
    from .layout import ParameterLayout


# For the dense posterior covariance
MAX_COVARIANCE_PARAMS = 6000       # for the dense posterior covariance


def _camera_block_inverse(JtJ, nc: int, b: int, order: np.ndarray, reg: float) -> Optional[np.ndarray]:
    """
    Top-left (nc, nc) block of inv(JtJ + reg * I)
    Eliminates the trailing part with Schur complement (reordered by 'order' into blocks of size b).
    None if that part is not block-diagonal.
    """
    JtJ = csr_matrix(JtJ)
    n = JtJ.shape[0]
    idx = np.concatenate([np.arange(nc), nc + order])
    JtJ = JtJ[idx][:, idx]
    m = (n - nc) // b

    D = JtJ[nc:, nc:].tocoo()
    if np.any(D.row // b != D.col // b):
        return None     # Local parameters coupled to each other

    D_blocks = np.zeros((m, b, b))
    np.add.at(D_blocks, (D.row // b, D.row % b, D.col % b), D.data)
    D_blocks += reg * np.eye(b)
    D_inv = np.linalg.inv(D_blocks)

    D_inv_sparse = bsr_matrix((D_inv, np.arange(m), np.arange(m + 1)), shape=(n - nc, n - nc))
    B = JtJ[:nc, nc:]
    A = JtJ[:nc, :nc].toarray() + reg * np.eye(nc)

    S = A - (B @ D_inv_sparse @ B.T).toarray()

    return np.linalg.inv(S)


def covariance_from_jacobian(
        result,
        J,
        layout: 'ParameterLayout',
        nb_data: Optional[int] = None,
        nb_observed: Optional[int] = None,
        residual_variance: Optional[float] = None
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Estimates the camera intrinsics and extrinsics covariance from the Jacobian at the solution:
    Cov = (Jd^T @ Jd / sigma^2 + Jp^T @ Jp)^{-1}, with Jd the rows of the data (noise variance sigma^2,
        estimated from their residuals) and Jp the rows of the priors.

    Per-point / per-frame parameters are eliminated with the Schur complement if possible,
    otherwise the full matrix is inverted.

    Args:
        result: scipy.optimize.OptimizeResult from least_squares
        J: Jacobian at the solution (dense or sparse)
        layout: Layout of the optimisation vector
        nb_data: Number of leading rows that are data (reprojection and depth barrier), the rest are priors.
                 None: all of them.
        nb_observed: Number of actual observations among them (2 per visible point: the rows of points that are
                     not seen are always zero and do not count as degrees of freedom). None: all of them
        residual_variance: If None, estimated from residuals. Otherwise use this value.

    Returns:
        camera_covariance: Covariance of the camera parameters (the [K, D, extrinsics] part of the vector)
        covariance_intrinsics: Optional per-camera intrinsics covariance (C, dim, dim), or None
        covariance_extrinsics: Optional per-camera extrinsics covariance (C-1, 6, 6) (or (C, 6, 6) without
                               origin camera), or None
    """
    n_params = len(result.x)

    # Estimate residual variance if not provided
    nb_data = len(result.fun) if nb_data is None else nb_data
    nb_observed = nb_data if nb_observed is None else nb_observed

    J = csr_matrix(J)

    if residual_variance is None:
        # (points not seen, held, or free of their prior have empty columns or rows)
        squares = J.multiply(J)
        nb_priors = np.count_nonzero(squares[nb_data:].sum(axis=1))
        dof = max(1, nb_observed + nb_priors - np.count_nonzero(squares.sum(axis=0)))
        residual_variance = np.sum(result.fun[:nb_data] ** 2) / dof

    # Prior rows (in units of the data rows (x sigma) so that sigma^2 * (J^T @ J)^{-1} is the covariance above)
    row_scale = np.ones(len(result.fun))
    row_scale[nb_data:] = np.sqrt(residual_variance)
    J = J.multiply(row_scale[:, None]).tocsr()

    # J^T @ J (Hessian approximation)
    JtJ = J.T @ J
    sensitivity = np.sqrt(JtJ.diagonal())
    sensitivity[sensitivity == 0] = 1.0
    units = sparse_diags(1.0 / sensitivity)
    JtJ = (units @ JtJ @ units).tocsr()
    reg = 1e-12

    camera_cov = None
    local = layout.local_blocks()
    if local is not None:
        nc, b, order = local
        try:
            camera_cov = _camera_block_inverse(JtJ, nc, b, order, reg)
        except np.linalg.LinAlgError:
            camera_cov = None

    if camera_cov is None:
        if n_params > MAX_COVARIANCE_PARAMS:
            raise ValueError(f"Too many parameters ({n_params} > {MAX_COVARIANCE_PARAMS}) for dense covariance estimate")

        JtJ_reg = JtJ.toarray() + reg * np.eye(n_params)
        try:
            camera_cov = np.linalg.inv(JtJ_reg)
        except np.linalg.LinAlgError:
            camera_cov = np.linalg.pinv(JtJ_reg)    # fallback to pseudo-inverse

    nc = layout.nb_camera_params
    camera_cov = camera_cov[:nc, :nc]

    sensitivity = sensitivity[:len(camera_cov)]
    full_cov = residual_variance * camera_cov / (sensitivity[:, None] * sensitivity)

    intr_cov, extr_cov = layout.split_covariance(full_cov)

    return full_cov, intr_cov, extr_cov
