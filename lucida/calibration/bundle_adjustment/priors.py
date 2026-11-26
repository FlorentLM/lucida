"""
Covariance priors (information matrices and their square roots).
"""
import warnings
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from scipy.linalg import cholesky

from .backend import jnp


def covariance_to_infmat(covariance_matrix: np.ndarray, regularization: float = 1e-8) -> np.ndarray:
    """
    Converts covariance matrix to information matrix (inverse).

    Args:
        regularization: Small regularisation added to diagonal for numerical stability.
    """
    reg_cov = covariance_matrix.copy()

    if reg_cov.ndim == 2:
        reg_cov += np.eye(reg_cov.shape[0]) * regularization
        return np.linalg.inv(reg_cov)

    else:
        batch_shape = reg_cov.shape[:-2]
        n = reg_cov.shape[-1]
        reg_cov = reg_cov + np.eye(n) * regularization

        # flatten batch dims, invert, reshape
        flat = reg_cov.reshape(-1, n, n)
        inv_flat = np.linalg.inv(flat)
        return inv_flat.reshape(batch_shape + (n, n))


def infmat_to_SRIM(information_matrix: np.ndarray) -> np.ndarray:
    """
    Computes the square root information matrix (SRIM) from the information matrix via Cholesky decomposition.

    The SRIM L satisfies: L @ L.T = Info
    So: residual = L @ (x - x0) gives ||residual||^2 = (x-x0)^T @ Info @ (x-x0)

    Handles batched inputs: (..., N, N) -> (..., N, N)
    """
    if information_matrix.ndim == 2:
        return cholesky(information_matrix, lower=True)
    else:
        batch_shape = information_matrix.shape[:-2]
        n = information_matrix.shape[-1]
        flat = information_matrix.reshape(-1, n, n)

        srim_flat = np.zeros_like(flat)
        for i in range(flat.shape[0]):
            srim_flat[i] = cholesky(flat[i], lower=True)

        return srim_flat.reshape(batch_shape + (n, n))


@dataclass
class PriorInfo:
    """
    Container for prior information matrices and their square roots.

    The information matrix (inverse covariance) is used in the cost function.
    The square root information matrix (SRIM) is used for residual weighting:
        residual = SRIM @ (x - x0)

    This ensures the residual contribution is ||SRIM @ (x - x0)||^2 = (x - x0)^T @ Info @ (x - x0)
    """

    # Intrinsics priors
    intrinsics_srim: Optional[jnp.ndarray] = None  # (nb_intr_sets, n_K + n_D, n_K + n_D), or None
    intrinsics_mean: Optional[jnp.ndarray] = None  # (nb_intr_sets, n_K + n_D)

    # Extrinsics priors (excluding origin camera if there is one)
    extrinsics_srim: Optional[jnp.ndarray] = None  # (nb_optim_cams, 6, 6), or None
    extrinsics_mean: Optional[jnp.ndarray] = None  # (nb_optim_cams, 6), rvec, tvec concatenated


def prepare_prior_info(
        spec: Dict,
        initial_params: Dict[str, np.ndarray],
        covariance_intrinsics: Optional[np.ndarray] = None,
        covariance_extrinsics: Optional[np.ndarray] = None
) -> Optional[PriorInfo]:
    """
    Prepares the prior information for use in the cost function.

    Args:
        spec: Parameter specification dictionary
        initial_params: Dictionary with initial parameter values (for means)
        covariance_intrinsics: Covariance matrix for intrinsics. Shape depends on distortion model
        covariance_extrinsics: Covariance matrix for extrinsics. Shape (C-1, 6, 6) because origin camera is fixed
                               (or (C, 6, 6) without origin camera)

    Returns:
        PriorInfo object with SRIMs and means, or None if no priors
    """
    if covariance_intrinsics is None and covariance_extrinsics is None:
        return None

    cfg = spec['config']
    optim_cams = list(cfg['optim_cam_indices'])

    extr_srim = None
    extr_mean = None
    intr_srim = None
    intr_mean = None

    # Extrinsics priors
    if covariance_extrinsics is not None and 'extrinsics' in spec['blocks']:
        extr_info = covariance_to_infmat(covariance_extrinsics)
        extr_srim = jnp.array(infmat_to_SRIM(extr_info))

        if np.shape(covariance_extrinsics)[0] != len(optim_cams):
            raise ValueError(f"covariance_extrinsics has {np.shape(covariance_extrinsics)[0]} entries, "
                             f"expected one per optimised camera ({len(optim_cams)}).")

        # Build mean from initial rvecs/tvecs (excluding origin)
        camera_rvecs = initial_params['camera_rvecs']
        camera_tvecs = initial_params['camera_tvecs']

        # Concatenate rvec and tvec for each camera
        extr_mean = jnp.concatenate([
            jnp.array(camera_rvecs[optim_cams]),
            jnp.array(camera_tvecs[optim_cams])
        ], axis=-1)  # (nb_optim_cams, 6)

    # Intrinsics priors
    if covariance_intrinsics is not None:
        has_K = 'K' in spec['blocks']
        has_D = 'D' in spec['blocks']

        if has_K or has_D:
            # Build mean from initial K and D
            is_shared = cfg['shared_intrinsics'] and cfg['nb_cams'] > 1
            K_init = initial_params['K']
            D_init = initial_params['D']

            if is_shared:
                K_init = np.mean(K_init, axis=0, keepdims=True)
                D_init = np.mean(D_init, axis=0, keepdims=True)

            # Extract the relevant parameters based on spec
            mean_parts = []

            if has_K:
                if cfg['fix_aspect_ratio']:
                    f = (K_init[:, 0, 0] + K_init[:, 1, 1]) * 0.5
                    mean_parts.append(np.column_stack([f, K_init[:, 0, 2], K_init[:, 1, 2]]))
                else:
                    mean_parts.append(np.column_stack([
                        K_init[:, 0, 0], K_init[:, 1, 1],
                        K_init[:, 0, 2], K_init[:, 1, 2]
                    ]))

            if has_D:
                nb_dist_coeffs = cfg['n_d_size']
                mean_parts.append(D_init[:, :nb_dist_coeffs])

            intr_mean_np = np.concatenate(mean_parts, axis=-1)
            expected_dim = intr_mean_np.shape[-1]
            prior_dim = covariance_intrinsics.shape[-1]

            # Check for dimension mismatch
            if expected_dim != prior_dim:
                warnings.warn(f"[BA] Ignoring intrinsics prior: Dimension mismatch {expected_dim} vs {prior_dim}.")
                intr_srim = None
                intr_mean = None
            else:
                intr_info = covariance_to_infmat(covariance_intrinsics)
                intr_srim = jnp.array(infmat_to_SRIM(intr_info))
                intr_mean = jnp.array(intr_mean_np)

    if extr_srim is None and intr_srim is None:
        return None

    return PriorInfo(
        intrinsics_srim=intr_srim,
        intrinsics_mean=intr_mean,
        extrinsics_srim=extr_srim,
        extrinsics_mean=extr_mean
    )
