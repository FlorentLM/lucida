"""
Posterior covariance of the camera parameters, from the Jacobian at the solution.
"""
from typing import TYPE_CHECKING, Optional, Tuple, Union

import numpy as np
from scipy.sparse import bsr_matrix, csr_matrix, diags as sparse_diags

if TYPE_CHECKING:
    from .layout import ParameterLayout


# For the dense posterior covariance
MAX_COVARIANCE_PARAMS = 6000

# Errors last longer than a frame (blur, detection bias in one part of the image, etc): group frames to better estimate
NB_GROUPS = 30


def _influence(J: csr_matrix, local: Optional[Tuple[int, int, np.ndarray]]) -> np.ndarray:
    """
    Effect of each residual on the shared parameters: inv(J^T @ J) @ J^T, transposed.
    The 'local' ones (per frame / point) are eliminated first if they are not coupled to each other.
    """
    n = J.shape[1]
    reg = 1e-12

    if local is not None:
        nc, b, order = local

        ordered = J[:, np.concatenate([np.arange(nc), nc + order])]
        H = (ordered.T @ ordered).tocsr()
        blocks = H[nc:, nc:].tocoo()

        if np.all(blocks.row // b == blocks.col // b):
            m = (n - nc) // b
            D = np.zeros((m, b, b))
            np.add.at(D, (blocks.row // b, blocks.row % b, blocks.col % b), blocks.data)
            D_inv = bsr_matrix((np.linalg.inv(D + reg * np.eye(b)), np.arange(m), np.arange(m + 1)), shape=(n - nc, n - nc))

            follow = (D_inv @ H[nc:, :nc]).tocsr()      # How local params follow shared params
            S = (H[:nc, :nc] - H[:nc, nc:] @ follow).toarray() + reg * np.eye(nc)

            return (ordered[:, :nc] - ordered[:, nc:] @ follow) @ np.linalg.inv(S)

    if n > MAX_COVARIANCE_PARAMS:
        raise ValueError(f"Too many parameters ({n} > {MAX_COVARIANCE_PARAMS}) for dense covariance estimate")

    JtJ = (J.T @ J).toarray() + reg * np.eye(n)

    try:
        return J @ np.linalg.inv(JtJ)
    except np.linalg.LinAlgError:
        return J @ np.linalg.pinv(JtJ)


def covariance_from_jacobian(
        result,
        J,
        layout: 'ParameterLayout',
        nb_data: Optional[int] = None,
        nb_observed: Optional[int] = None,
        frames: Optional[np.ndarray] = None,
        prior_std: Union[float, np.ndarray] = 1.0,
        board: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Covariance of the camera intrinsics and extrinsics, from the Jacobian at the solution.

    Nearby frames have similar errors, so it is measured from groups of frames, then averaged with
    the covariance for independent errors (more stable, but too small on its own).

    Args:
        result: scipy.optimize.OptimizeResult from least_squares
        J: Jacobian at the solution (dense or sparse)
        layout: Layout of the optimisation vector
        nb_data: Number of leading rows that are data (reprojection and depth barrier), the rest are priors.
                 None: all of them.
        nb_observed: Number of actual observations among them (2 per visible point: the rows of points that are
                     not seen are always zero and do not count as degrees of freedom). None: all of them
        frames: Frame of each data row, in order of time. None: all errors are independent
        prior_std: Actual std dev of the priors' residuals (one value, or one per row)
        board: Nominal board points (N, 3), if they are optimised: the covariance is then the scene covariance scaled
               to the size of this board

    Returns:
        camera_covariance: Covariance of the camera parameters (the [K, D, extrinsics] part of the vector)
        covariance_intrinsics: Optional per-camera intrinsics covariance (C, dim, dim), or None
        covariance_extrinsics: Optional per-camera extrinsics covariance (C-1, 6, 6) (or (C, 6, 6) without
                               origin camera), or None
    """

    fun = np.asarray(result.fun, dtype=np.float64)
    nb_data = len(fun) if nb_data is None else nb_data
    nb_observed = nb_data if nb_observed is None else nb_observed

    J = csr_matrix(J, dtype=np.float64)
    squares = J.multiply(J)
    sensitivity = np.sqrt(np.asarray(squares.sum(axis=0)).ravel())

    # (points not seen, held, or free of their prior have empty columns or rows)
    free = sensitivity > 0
    nb_priors = np.count_nonzero(squares[nb_data:].sum(axis=1))
    dof = max(1, nb_observed + nb_priors - np.count_nonzero(free))

    units = 1.0 / np.where(free, sensitivity, 1.0)
    W = _influence((J @ sparse_diags(units)).tocsr(), layout.local_blocks())
    W = np.asarray(W) * units[:W.shape[1]]

    nc = layout.nb_camera_params

    if board is not None and 'extrinsics' in layout and 'object_points' in layout:
        points = layout.blocks['object_points']
        P = np.asarray(board, dtype=np.float64) - np.mean(board, axis=0)
        scale = W[:, points] @ (P / np.sum(P ** 2)).ravel()

        for i in range(len(layout.optim_cams)):
            t = layout.extrinsics_indices(i)[3:]
            W[:, t] -= scale[:, None] * np.asarray(result.x)[t]

    W, free = W[:, :nc], free[:nc]
    data, priors = W[:nb_data], W[nb_data:] * np.reshape(prior_std, (-1, 1))

    cov = np.sum(fun[:nb_data] ** 2) / dof * (data.T @ data)

    if frames is not None:
        used = np.asarray(squares[:nb_data].sum(axis=1)).ravel() > 0
        found, rank = np.unique(np.asarray(frames)[used], return_inverse=True)

        G = min(len(found), NB_GROUPS)

        if G > 1:
            pull = np.zeros((G, nc))
            np.add.at(pull, rank * G // len(found), data[used] * fun[:nb_data][used, None])
            grouped = G / (G - 1) * nb_observed / dof * (pull.T @ pull)

            std = np.sqrt(np.diag(cov))[free]
            corr = lambda c: c[np.ix_(free, free)] / (std[:, None] * std)

            k = np.count_nonzero(free)

            ratio = np.trace(np.linalg.pinv(corr(cov), rcond=1e-10, hermitian=True) @ corr(grouped)) / k
            cov = (G * grouped + k * max(ratio, 1.0) * cov) / (G + k)

    cov += priors.T @ priors

    return cov, *layout.split_covariance(cov)
