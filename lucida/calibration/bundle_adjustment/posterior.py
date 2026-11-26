"""
Posterior covariance of the camera parameters, from the Jacobian at the solution.
"""
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.sparse import bsr_matrix, csr_matrix, issparse

from .layout import _local_block_layout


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
        spec: Dict,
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
        spec: Parameter specification dictionary
        residual_variance: If None, estimated from residuals. Otherwise use this value.

    Returns:
        camera_covariance: Covariance of the camera parameters (the [K, D, extrinsics] part of the vector)
        covariance_intrinsics: Optional per-set intrinsics covariance (nb_sets, dim, dim), or None
        covariance_extrinsics: Optional per-camera extrinsics covariance (C-1, 6, 6) (or (C, 6, 6) without
                               origin camera), or None
    """
    cfg = spec['config']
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
    layout = _local_block_layout(spec)
    if layout is not None:
        nc, b, order = layout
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

        local_offsets = [spec['blocks'][k]['offset'] for k in ('object_poses', 'object_points') if k in spec['blocks']]
        nc = min(local_offsets, default=n_params)
        camera_cov = camera_cov[:nc, :nc]

    full_cov = residual_variance * camera_cov

    # Extract block covariances
    C = cfg['nb_cams']
    is_shared = cfg['shared_intrinsics'] and C > 1
    nb_intr_sets = 1 if is_shared else C

    # Extrinsics covariance
    if 'extrinsics' in spec['blocks']:
        info = spec['blocks']['extrinsics']
        nb_optim_cams = len(cfg['optim_cam_indices'])

        extr_cov = np.zeros((nb_optim_cams, 6, 6))

        for cam_pos in range(nb_optim_cams):
            # rvec indices
            r_start = info['offset'] + cam_pos * 3
            r_end = r_start + 3

            # tvec indices
            t_start = info['offset'] + nb_optim_cams * 3 + cam_pos * 3
            t_end = t_start + 3

            # Build 6x6 covariance for this camera
            indices = list(range(r_start, r_end)) + list(range(t_start, t_end))
            extr_cov[cam_pos] = full_cov[np.ix_(indices, indices)]
    else:
        extr_cov = None

    # Intrinsics covariance
    if 'K' in spec['blocks'] or 'D' in spec['blocks']:
        nb_K = 0
        nb_D = 0

        if 'K' in spec['blocks']:
            nb_K = 3 if cfg['fix_aspect_ratio'] else 4
        if 'D' in spec['blocks']:
            nb_D = cfg['n_d_size']

        intr_dim = nb_K + nb_D
        intr_cov = np.zeros((nb_intr_sets, intr_dim, intr_dim))

        for set_idx in range(nb_intr_sets):
            indices = []

            if 'K' in spec['blocks']:
                info_K = spec['blocks']['K']
                size_per_set_K = info_K['size'] // nb_intr_sets
                start_K = info_K['offset'] + set_idx * size_per_set_K
                indices.extend(range(start_K, start_K + size_per_set_K))

            if 'D' in spec['blocks']:
                info_D = spec['blocks']['D']
                size_per_set_D = info_D['size'] // nb_intr_sets
                start_D = info_D['offset'] + set_idx * size_per_set_D
                indices.extend(range(start_D, start_D + size_per_set_D))

            intr_cov[set_idx] = full_cov[np.ix_(indices, indices)]
    else:
        intr_cov = None

    return full_cov, intr_cov, extr_cov
