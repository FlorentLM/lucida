"""
Covariance priors: square root information matrices and means.
"""
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Optional, Tuple
import numpy as np
from jax.typing import ArrayLike

from lucida.calibration.covariance import synthetic_prior_covariances
from lucida.core.commons import dist_coeffs_names
from lucida.jaxconf import jax, jnp
from .layout import long_lens_factor

if TYPE_CHECKING:
    from lucida import DistortionModel
    from lucida.calibration.profiles import RefineSettings
    from .layout import ParameterLayout

# Standard dev of the principal points around the image centre or a first guess (% of largest image side)
PP_STD = 1.0


@dataclass
class Priors:
    """
    What is known before a bundle adjustment, in world units.

        intrinsics: Covariance (C, dim, dim), or (1, dim, dim) for all cameras, in the stored layout [fx, fy, cx, cy, d...]
        K: Expected camera matrices (C, 3, 3). Default: the initial ones
        pp_std: Uncertainty of the principal points (px, per camera), if 'intrinsics' holds them tighter than that.
                Only for the reported covariances
        extrinsics: Covariance (C-1, 6, 6), origin camera excluded (or (C, 6, 6) without origin camera)
        points_std: Standard dev of the optimised 3D points around the initial ones: scalar, one value per axis, or (nb_points, 3).
                    0 = that coordinate stays fixed (e.g. z of a flat board), inf = free.
                    This is what sets the frame and scale of a refined board
        distances: Known distances between optimised points: indices (M, 2), and distances with their std dev (M, 2)
        robot: For an object carried by a robot: poses of the end effector in the world (P, 4, 4), and their std devs
               (rotation, translation)
        in_hand: The robot carries the cameras: the world is the end effector, and 'robot' has its poses in the robot's base
    """
    intrinsics: Optional[np.ndarray] = None
    K: Optional[np.ndarray] = None
    pp_std: Optional[np.ndarray] = None
    extrinsics: Optional[np.ndarray] = None
    points_std: Optional[ArrayLike] = None
    distances: Optional[Tuple[np.ndarray, np.ndarray]] = None
    robot: Optional[Tuple[np.ndarray, Tuple[float, float]]] = None
    in_hand: bool = False


def loose_priors(
        settings: 'RefineSettings',
        K: np.ndarray,
        images_sizes_wh: np.ndarray,
        distortion_model: 'DistortionModel',
        fix_pixel_ratio: bool,
        sigma_f: Optional[np.ndarray] = None,
        depth: float = 1.0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Priors for cameras without covariances (i.e. how far the BA can move from the starting values).

    Args:
        settings: Settings of the scenario (its *_change values)
        K: Starting camera matrices (C, 3, 3)
        images_sizes_wh: (C, 2)
        sigma_f: Focal length (px), one per camera. Default: from the settings
        depth: Typical distance from the cameras to the board

    Returns:
        Extrinsics covariance (C-1, 6, 6), intrinsics covariance (C, dim, dim), and pp_std (px, per camera): how far off
        the principal points can really be. The covariance holds them tighter, so they don't drift
    """

    sizes = np.max(images_sizes_wh, axis=1)
    if sigma_f is None:
        sigma_f = settings.focal_change / 100 * (K[:, 0, 0] + K[:, 1, 1]) / 2

    sigma_d = np.full((len(K), len(dist_coeffs_names(distortion_model))), settings.distortion_change)
    if distortion_model != 'fisheye':
        sigma_d[:, 0] *= long_lens_factor(K, images_sizes_wh)     # k1

    cov_extr, cov_intr = synthetic_prior_covariances(
        nb_cameras=len(K),
        distortion_model=distortion_model,
        fix_pixel_ratio=fix_pixel_ratio,
        sigma_f=sigma_f,
        sigma_c=settings.pp_change / 100 * sizes,
        sigma_d=sigma_d,
        sigma_r=np.deg2rad(settings.rotation_change),
        sigma_t=settings.position_change / 100 * depth
    )

    return cov_extr, cov_intr, PP_STD / 100 * sizes


@dataclass
class PriorInfo:
    """
    Priors for the solver, as residuals SRIM @ (x - mean), with the square root information matrix SRIM (SRIM.T @ SRIM = inv(cov)):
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
    robot_w2e: Optional[jnp.ndarray] = None         # (P, 4, 4) world to end effector (or to robot base, camera in hand)
    robot_std: Optional[jnp.ndarray] = None         # (6,) rotation, translation
    in_hand: bool = False

    @classmethod
    def build(cls,
            layout: 'ParameterLayout',
            initial_params: Dict[str, np.ndarray],
            priors: Priors,
            object_points: Optional[np.ndarray] = None,
            noise: float = 1.0,
            reg: float = 1e-8
        ) -> 'PriorInfo':
        """
        Args:
            layout: Layout of the optimisation vector
            initial_params: Initial parameter values (the means)
            priors: The priors. On an intrinsic shared by n cameras, each camera's prior counts 1/n
            object_points: Initial 3D points (the means)
            noise: Noise of the observations (px per axis), that the std devs are divided by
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

        if priors.extrinsics is not None and 'extrinsics' in layout:

            if np.shape(priors.extrinsics)[0] != len(optim_cams):
                raise ValueError(
                    f"Extrinsics prior has {np.shape(priors.extrinsics)[0]} entries, "
                    f"expected one per optimised camera ({len(optim_cams)})."
                )

            prior.extrinsics_srim = srim(np.asarray(priors.extrinsics) / noise ** 2)
            prior.extrinsics_mean = jnp.concatenate([
                jnp.array(initial_params['camera_rvecs'][optim_cams]),
                jnp.array(initial_params['camera_tvecs'][optim_cams])
            ], axis=-1)

        if priors.intrinsics is not None and layout.intrinsics_dim:
            cov = np.asarray(priors.intrinsics, dtype=np.float64) / noise ** 2
            cov = layout.from_stored(np.broadcast_to(cov, (layout.nb_cams,) + cov.shape[-2:]))

            K_init = initial_params['K'] if priors.K is None else np.asarray(priors.K)

            mean = layout.intrinsics_vector(K_init, initial_params['D'])

            if cov is not None:     # Shared
                idx = np.array([layout.intrinsics_indices(c) for c in range(layout.nb_cams)])
                n = np.sqrt(np.bincount(idx.ravel(), minlength=layout.size)[idx])
                cov = cov * n[:, :, None] * n[:, None, :]

            if cov is None:
                warnings.warn(f"[BA] Ignoring intrinsics prior: its size {np.shape(priors.intrinsics)} does not match "
                              f"the '{layout.distortion_model}' model.")
            else:
                prior.intrinsics_srim = srim(cov)
                prior.intrinsics_mean = jnp.array(mean)

        if priors.points_std is not None and 'object_points' in layout:
            prior.points_mean = jnp.array(object_points).reshape(-1, 3)
            std = np.asarray(priors.points_std, dtype=np.float64) / noise
            prior.points_std = jnp.array(std if std.ndim == 2 else np.broadcast_to(std, (3,)))

        if priors.distances is not None and 'object_points' in layout:
            pairs, distances = priors.distances
            prior.distance_pairs = jnp.array(pairs)
            prior.distances = jnp.array(np.asarray(distances) / (1.0, noise))

        if priors.robot is not None and 'hand_eye' in layout:
            poses, std = priors.robot
            poses = np.asarray(poses, dtype=np.float64)
            prior.robot_w2e = jnp.array(poses if priors.in_hand else np.linalg.inv(poses))
            prior.in_hand = priors.in_hand
            prior.robot_std = jnp.array(np.repeat(np.asarray(std, dtype=np.float64) / noise, 3))

        return prior


jax.tree_util.register_dataclass(
    PriorInfo, meta_fields=['in_hand'],
    data_fields=[
        'intrinsics_srim',
        'intrinsics_mean',
        'extrinsics_srim',
        'extrinsics_mean',
        'points_mean',
        'points_std',
        'distance_pairs',
        'distances',
        'robot_w2e',
        'robot_std'
    ]
)
