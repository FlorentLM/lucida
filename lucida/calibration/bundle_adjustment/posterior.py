"""
Posterior covariance of the camera parameters, from the Jacobian at the solution.
"""
from typing import TYPE_CHECKING, Optional, Tuple

import numpy as np
from scipy.sparse import bsr_matrix, csr_matrix, issparse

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
        jac_fn,
        layout: 'ParameterLayout',
        residual_variance: Optional[float] = None
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Estimates the camera intrinsics and extrinsics covariance from the Jacobian at the solution:
    Cov = sigma^2 * (J^T @ J)^{-1}, with sigma^2 the residual variance.

    Per-point / per-frame parameters are eliminated with the Schur complement if possible,
    otherwise the full matrix is inverted.

    Args:
        result: scipy.optimize.OptimizeResult from least_squares
        jac_fn: Function to compute the Jacobian at a point
        layout: Layout of the optimisation vector
        residual_variance: If None, estimated from residuals. Otherwise use this value.

    Returns:
        camera_covariance: Covariance of the camera parameters (the [K, D, extrinsics] part of the vector)
        covariance_intrinsics: Optional per-set intrinsics covariance (nb_sets, dim, dim), or None
        covariance_extrinsics: Optional per-camera extrinsics covariance (C-1, 6, 6) (or (C, 6, 6) without
                               origin camera), or None
    """
    n_params = len(result.x)

    # Compute Jacobian at solution
    J = jac_fn(result.x)

    # Estimate residual variance if not provided
    if residual_variance is None:
        n_residuals = len(result.fun)
        dof = max(1, n_residuals - n_params)
        residual_variance = np.sum(result.fun ** 2) / dof

    # J^T @ J (Hessian approximation)
    JtJ = (J.T @ J) if issparse(J) else (np.asarray(J).T @ np.asarray(J))
    reg = 1e-8 * float(JtJ.diagonal().sum()) / n_params    # regularisation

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

        JtJ = JtJ.toarray() if issparse(JtJ) else np.asarray(JtJ, dtype=np.float64)
        JtJ_reg = JtJ + reg * np.eye(n_params)
        try:
            camera_cov = np.linalg.inv(JtJ_reg)
        except np.linalg.LinAlgError:
            camera_cov = np.linalg.pinv(JtJ_reg)    # fallback to pseudo-inverse

        nc = layout.nb_camera_params
        camera_cov = camera_cov[:nc, :nc]

    full_cov = residual_variance * camera_cov

    intr_cov, extr_cov = layout.split_covariance(full_cov)

    return full_cov, intr_cov, extr_cov
