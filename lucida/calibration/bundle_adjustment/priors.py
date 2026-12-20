"""
Covariance priors: square root information matrices and means.
"""
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Optional, Tuple
import numpy as np

from lucida.jaxconf import jax, jnp

if TYPE_CHECKING:
    from .layout import ParameterLayout


@dataclass
class PriorInfo:
    """
    Priors as residuals SRIM @ (x - mean), with the square root information matrix SRIM (SRIM.T @ SRIM = inv(cov)):
    ||SRIM @ (x - mean)||^2 = (x - mean)^T @ inv(cov) @ (x - mean). None where there is no prior.
    """
    intrinsics_srim: Optional[jnp.ndarray] = None   # (C, dim, dim), BA layout
    intrinsics_mean: Optional[jnp.ndarray] = None   # (C, dim)
    extrinsics_srim: Optional[jnp.ndarray] = None   # (nb_optim_cams, 6, 6), origin camera excluded
    extrinsics_mean: Optional[jnp.ndarray] = None   # (nb_optim_cams, 6), [rvec, tvec]
    points_mean: Optional[jnp.ndarray] = None       # (nb_points_to_optim, 3)
    points_std: Optional[jnp.ndarray] = None        # (3,) per axis or (nb_points_to_optim, 3), 0 = held at the mean, inf = free
    distance_pairs: Optional[jnp.ndarray] = None    # (M, 2) indices of the points
    distances: Optional[jnp.ndarray] = None         # (M, 2) distance, std dev

    @classmethod
    def build(cls,
            layout: 'ParameterLayout',
            initial_params: Dict[str, np.ndarray],
            covariance_intrinsics: Optional[np.ndarray] = None,
            covariance_extrinsics: Optional[np.ndarray] = None,
            object_points: Optional[np.ndarray] = None,
            object_points_std=None,
            prior_K: Optional[np.ndarray] = None,
            known_distances: Optional[Tuple[np.ndarray, np.ndarray]] = None,
            reg: float = 1e-8
        ) -> 'PriorInfo':
        """
        Args:
            layout: Layout of the optimisation vector
            initial_params: Initial parameter values (the means)
            covariance_intrinsics: (C, dim, dim) in the stored layout [fx, fy, cx, cy, d...] (or (1, dim, dim) for all).
                                    On a parameter shared by n cameras, each camera's prior is 1/n
            covariance_extrinsics: (C-1, 6, 6), origin camera excluded (or (C, 6, 6) without origin camera)
            object_points: Initial 3D points (the means), with object_points_std their std dev (same units),
                           one value, one per axis, or (nb_points, 3) (0 = that coordinate is not optimised, inf = free)
            prior_K: Expected camera matrices (C, 3, 3), that the result should stay close to. Default: the initial ones
            known_distances: Points indices (M, 2) and corresponding distances with their std dev (M, 2)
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

        if covariance_intrinsics is not None and layout.intrinsics_dim:
            cov = np.asarray(covariance_intrinsics, dtype=np.float64)
            cov = layout.from_stored(np.broadcast_to(cov, (layout.nb_cams,) + cov.shape[-2:]))

            K_init = initial_params['K'] if prior_K is None else np.asarray(prior_K)

            mean = layout.intrinsics_vector(K_init, initial_params['D'])

            if cov is not None:     # Shared
                idx = np.array([layout.intrinsics_indices(c) for c in range(layout.nb_cams)])
                n = np.sqrt(np.bincount(idx.ravel(), minlength=layout.size)[idx])
                cov = cov * n[:, :, None] * n[:, None, :]

            if cov is None:
                warnings.warn(f"[BA] Ignoring intrinsics prior: its size {np.shape(covariance_intrinsics)} does not match "
                              f"the '{layout.distortion_model}' model.")
            else:
                prior.intrinsics_srim = srim(cov)
                prior.intrinsics_mean = jnp.array(mean)

        if object_points_std is not None and 'object_points' in layout:
            prior.points_mean = jnp.array(object_points).reshape(-1, 3)
            std = np.asarray(object_points_std, dtype=np.float64)
            prior.points_std = jnp.array(std if std.ndim == 2 else np.broadcast_to(std, (3,)))

        if known_distances is not None and 'object_points' in layout:
            prior.distance_pairs, prior.distances = (jnp.array(a) for a in known_distances)

        return prior


jax.tree_util.register_dataclass(
    PriorInfo, meta_fields=[],
    data_fields=[
        'intrinsics_srim',
        'intrinsics_mean',
        'extrinsics_srim',
        'extrinsics_mean',
        'points_mean',
        'points_std',
        'distance_pairs',
        'distances'
    ]
)
