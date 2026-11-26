"""
Covariance priors (information matrices and their square roots).
"""
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Optional
import numpy as np

from .backend import jnp

if TYPE_CHECKING:
    from .layout import ParameterLayout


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


def information_matrix(covariance_matrix: np.ndarray, reg: float = 1e-8) -> np.ndarray:
    """
    Get the Information matrix (inverse covariance).

    Args:
        reg: Regularisation added to the variances for numerical stability
             Relative to each variance (absolute for zero variances)
    """
    cov = np.asarray(covariance_matrix, dtype=np.float64)
    variances = np.einsum('...ii->...i', cov)
    reg = reg * np.where(variances > 0, variances, 1.0)
    return np.linalg.inv(cov + np.eye(cov.shape[-1]) * reg[..., None, :])


def prepare_prior_info(
        layout: 'ParameterLayout',
        initial_params: Dict[str, np.ndarray],
        covariance_intrinsics: Optional[np.ndarray] = None,
        covariance_extrinsics: Optional[np.ndarray] = None
    ) -> Optional[PriorInfo]:
    """
    Prepares the prior information for use in the cost function.

    Args:
        layout: Layout of the optimisation vector
        initial_params: Dictionary with initial parameter values (for means)
        covariance_intrinsics: Covariance matrix for intrinsics. Shape depends on distortion model
        covariance_extrinsics: Covariance matrix for extrinsics. Shape (C-1, 6, 6) because origin camera is fixed
                               (or (C, 6, 6) without origin camera)

    Returns:
        PriorInfo object with SRIMs and means, or None if no priors
    """
    if covariance_intrinsics is None and covariance_extrinsics is None:
        return None

    optim_cams = list(layout.optim_cams)

    extr_srim = None
    extr_mean = None
    intr_srim = None
    intr_mean = None

    # Extrinsics priors
    if covariance_extrinsics is not None and 'extrinsics' in layout:
        # Square root information matrix U = L.T (Info = L @ L.T): ||U @ (x - x0)||^2 = (x - x0)^T @ Info @ (x - x0)
        extr_info = information_matrix(covariance_extrinsics)
        extr_srim = jnp.array(np.swapaxes(np.linalg.cholesky(extr_info), -1, -2))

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
        if 'K' in layout:
            # Mean from the initial K and D
            K_init = initial_params['K']
            D_init = initial_params['D']

            if layout.is_shared:
                K_init = np.mean(K_init, axis=0, keepdims=True)
                D_init = np.mean(D_init, axis=0, keepdims=True)

            intr_mean_np = layout.intrinsics_vector(K_init, D_init)
            expected_dim = intr_mean_np.shape[-1]
            prior_dim = covariance_intrinsics.shape[-1]

            # Check for dimension mismatch
            if expected_dim != prior_dim:
                warnings.warn(f"[BA] Ignoring intrinsics prior: Dimension mismatch {expected_dim} vs {prior_dim}.")
                intr_srim = None
                intr_mean = None
            else:
                intr_info = information_matrix(covariance_intrinsics)
                intr_srim = jnp.array(np.swapaxes(np.linalg.cholesky(intr_info), -1, -2))     # as above
                intr_mean = jnp.array(intr_mean_np)

    if extr_srim is None and intr_srim is None:
        return None

    return PriorInfo(
        intrinsics_srim=intr_srim,
        intrinsics_mean=intr_mean,
        extrinsics_srim=extr_srim,
        extrinsics_mean=extr_mean
    )
