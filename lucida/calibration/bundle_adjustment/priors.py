"""
Covariance priors: square root information matrices and means.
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
    Priors as residuals SRIM @ (x - mean), with the square root information matrix SRIM (SRIM.T @ SRIM = inv(cov)):
    ||SRIM @ (x - mean)||^2 = (x - mean)^T @ inv(cov) @ (x - mean). None where there is no prior.
    """
    intrinsics_srim: Optional[jnp.ndarray] = None   # (nb_intr_sets, dim, dim), BA layout
    intrinsics_mean: Optional[jnp.ndarray] = None   # (nb_intr_sets, dim)
    extrinsics_srim: Optional[jnp.ndarray] = None   # (nb_optim_cams, 6, 6), origin camera excluded
    extrinsics_mean: Optional[jnp.ndarray] = None   # (nb_optim_cams, 6), [rvec, tvec]

    @classmethod
    def build(cls,
            layout: 'ParameterLayout',
            initial_params: Dict[str, np.ndarray],
            covariance_intrinsics: Optional[np.ndarray] = None,
            covariance_extrinsics: Optional[np.ndarray] = None,
            reg: float = 1e-8
        ) -> 'PriorInfo':
        """
        Args:
            layout: Layout of the optimisation vector
            initial_params: Initial parameter values (the means)
            covariance_intrinsics: (sets, dim, dim) in the stored layout [fx, fy, cx, cy, d...]
            covariance_extrinsics: (C-1, 6, 6), origin camera excluded (or (C, 6, 6) without origin camera)
            reg: Regularisation added to the variances before inverting, relative to each variance
                 (absolute for zero variances)
        """

        def srim(cov):
            cov = np.asarray(cov, dtype=np.float64)
            variances = np.einsum('...ii->...i', cov)
            info = np.linalg.inv(cov + np.eye(cov.shape[-1]) * (reg * np.where(variances > 0, variances, 1.0))[..., None, :])
            return jnp.array(np.swapaxes(np.linalg.cholesky(info), -1, -2))     # U = L.T, with info = L @ L.T

        prior = cls()
        optim_cams = list(layout.optim_cams)

        if covariance_extrinsics is not None and 'extrinsics' in layout:

            if np.shape(covariance_extrinsics)[0] != len(optim_cams):
                raise ValueError(
                    f"covariance_extrinsics has {np.shape(covariance_extrinsics)[0]} entries, "
                    f"expected one per optimised camera ({len(optim_cams)})."
                )

            prior.extrinsics_srim = srim(covariance_extrinsics)
            prior.extrinsics_mean = jnp.concatenate([
                jnp.array(initial_params['camera_rvecs'][optim_cams]),
                jnp.array(initial_params['camera_tvecs'][optim_cams])
            ], axis=-1)

        if covariance_intrinsics is not None and 'K' in layout:
            cov = layout.from_stored(covariance_intrinsics)

            K_init, D_init = initial_params['K'], initial_params['D']
            if layout.is_shared:
                K_init = np.mean(K_init, axis=0, keepdims=True)
                D_init = np.mean(D_init, axis=0, keepdims=True)

            mean = layout.intrinsics_vector(K_init, D_init)

            if mean.shape[-1] != cov.shape[-1]:
                warnings.warn(f"[BA] Ignoring intrinsics prior: Dimension mismatch {mean.shape[-1]} vs {cov.shape[-1]}.")
            else:
                prior.intrinsics_srim = srim(cov)
                prior.intrinsics_mean = jnp.array(mean)

        return prior
