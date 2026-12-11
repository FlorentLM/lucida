from typing import Optional, Tuple, Union
import numpy as np
from lucida import DistortionModel
from lucida.core.commons import dist_coeffs_names
from lucida.core.intrinsics import Intrinsics


def covariance_to_correlation(cov: np.ndarray) -> np.ndarray:
    """Converts a covariance matrix to a correlation matrix."""

    d = np.sqrt(np.diag(cov))
    outer_d = np.outer(d, d)

    # Avoid div by zero for fixed parameters (variance=0)
    outer_d[outer_d == 0] = 1.0
    corr = cov / outer_d

    # Clip for numerical stability
    return np.clip(corr, -1.0, 1.0)


def synthetic_prior_covariances(
        nb_cameras: int,
        distortion_model: 'DistortionModel',
        fix_pixel_ratio: bool,
        shared_intrinsics: bool,
        sigma_f: Union[float, np.ndarray],
        sigma_c: Union[float, np.ndarray],
        sigma_d: float,
        sigma_r: float,
        sigma_t: float
    ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Diagonal covariance matrices from standard deviations, for BA runs without an actual prior covariance.

    Args:
        nb_cameras: Number of cameras
        distortion_model: Distortion model
        fix_pixel_ratio: Whether the fx/fy ratio is fixed (fx and fy then fully correlated)
        shared_intrinsics: Whether intrinsics are shared across cameras
        sigma_f: Focal length (px), scalar or one per intrinsics set
        sigma_c: Principal point (px), scalar or one per intrinsics set
        sigma_d: Distortion coefficients
        sigma_r: Rotation (radians)
        sigma_t: Translation (scene units)

    Returns:
        Extrinsics covariance (C-1, 6, 6) and intrinsics covariance (nb_sets, dim, dim) [fx, fy, cx, cy, d...]
    """

    nb_intr_sets = 1 if shared_intrinsics else nb_cameras
    eps = 1e-9

    extr_variances = np.array([sigma_r] * 3 + [sigma_t] * 3) ** 2 + eps
    extrinsics_cov = np.tile(np.diag(extr_variances), (nb_cameras - 1, 1, 1))

    sigma_f = np.broadcast_to(np.asarray(sigma_f, dtype=np.float64).reshape(-1, 1), (nb_intr_sets, 2))
    sigma_c = np.broadcast_to(np.asarray(sigma_c, dtype=np.float64).reshape(-1, 1), (nb_intr_sets, 2))
    sigma_d = np.full((nb_intr_sets, len(dist_coeffs_names(distortion_model))), sigma_d)
    intr_variances = np.concatenate([sigma_f, sigma_c, sigma_d], axis=1) ** 2 + eps
    intrinsics_cov = intr_variances[:, :, None] * np.eye(intr_variances.shape[1])

    if fix_pixel_ratio:
        intrinsics_cov[:, 0, 1] = intrinsics_cov[:, 1, 0] = intrinsics_cov[:, 0, 0]

    return extrinsics_cov, intrinsics_cov


def valid_prior(cov: np.ndarray) -> bool:
    """
    Whether intrinsics covariance(s) [fx, fy, cx, cy, d...] can be used as prior: fx, fy, cx and cy were estimated
    (not padded with the placeholder variance). Padded distortion coefficients carry almost no information anyway.
    """
    cov = np.asarray(cov, dtype=np.float64)[..., :4, :4]
    cov = cov.reshape((-1,) + cov.shape[-2:])

    diag = np.diagonal(cov, axis1=-2, axis2=-1)
    off_diag = np.abs(cov).sum(axis=-1) - np.abs(diag)

    return not bool(np.any((diag == Intrinsics.placeholder_variance) & (off_diag == 0.0)))


def intrinsics_covariance_from_opencv(
        std_devs: np.ndarray,
        K: Optional[np.ndarray] = None,
        inflation: float = 1.0
    ) -> np.ndarray:
    """
    Intrinsics covariance [fx, fy, cx, cy, d...] from OpenCV's std devs of a monocular calibration.

    Args:
        std_devs: Standard deviations [fx, fy, cx, cy, d...]
        K: Camera matrix. Needed with a fixed fx/fy ratio (fx is then fully correlated to fy)
        inflation: Factor applied to the standard deviations (OpenCV's are too optimistic)
    """
    std = np.asarray(std_devs, dtype=np.float64).ravel()
    estimated = ~np.isclose(std ** 2, Intrinsics.placeholder_variance)
    std = std * float(inflation)
    cov = np.diag(np.where(estimated, std ** 2, Intrinsics.placeholder_variance))

    if K is not None and len(std) >= 2 and std[0] == 0.0 and std[1] > 0.0:
        K = np.asarray(K, dtype=np.float64)
        ratio = K[0, 0] / K[1, 1]
        cov[0, 0] = (ratio * std[1]) ** 2
        cov[0, 1] = cov[1, 0] = ratio * std[1] ** 2

    return cov


def rescale_covariance(
        covariance: np.ndarray,
        nb_cameras: int,
        scale: float
    ) -> np.ndarray:
    """
    Joint covariance of the cameras after rescaling the scene (only affects the translations).
    """
    n = len(covariance) // nb_cameras
    S = np.ones((nb_cameras, n))
    S[:, 3:6] = scale
    S = S.ravel()

    return S[:, None] * covariance * S
