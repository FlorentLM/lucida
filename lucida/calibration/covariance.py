from typing import Tuple
import numpy as np
from scipy.linalg import cholesky
from lucida import DistortionModel
from lucida.core.commons import dist_coeffs_names


# TODO: Maybe make Covariance a class...

def covariance_to_correlation(cov: np.ndarray) -> np.ndarray:
    """Converts a covariance matrix to a correlation matrix."""

    d = np.sqrt(np.diag(cov))
    outer_d = np.outer(d, d)

    # Avoid div by zero for fixed parameters (variance=0)
    outer_d[outer_d == 0] = 1.0
    corr = cov / outer_d

    # Clip for numerical stability
    return np.clip(corr, -1.0, 1.0)


def covariance_to_infmat(covariance_matrix: np.ndarray, regularization: float = 1e-8) -> np.ndarray:
    """
    Converts covariance matrix to information matrix (inverse).

    Args:
        regularization: Small regularization added to diagonal for numerical stability.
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


def covariance_from_std(
        nb_cameras: int,
        distortion_model: 'DistortionModel',
        fix_aspect_ratio: bool,
        shared_intrinsics: bool,
        sigma_f: float = 100.0,  # TODO: tune these for our cameras + lenses combinations
        sigma_c: float = 10.0,
        sigma_d: float = 0.1,
        sigma_r: float = 0.1,
        sigma_t: float = 10.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Creates diagonal covariance matrices from scalar standard deviations.
    This is useful for the first BA run when no prior covariance is available.

    Args:
        nb_cameras: Number of cameras
        nb_dist_coeffs: Number of distortion coefficients
        fix_aspect_ratio: Whether aspect ratio is fixed (affects K size)
        shared_intrinsics: Whether intrinsics are shared across cameras
        sigma_f: Standard deviation for focal length (in pixels)
        sigma_c: Standard deviation for principal point (in pixels)
        sigma_d: Standard deviation for distortion coefficients
        sigma_r: Standard deviation for rotation (in radians)
        sigma_t: Standard deviation for translation (in scene units)

    Returns:
        Extrinsics covariance and Intrinsics covariance arrays
    """

    nb_optim_cams = nb_cameras - 1
    nb_intr_sets = 1 if shared_intrinsics else nb_cameras

    # Tiny epsilon to avoid singular matrices if any sigma passed is 0
    eps = 1e-9

    # Extrinsics: (C-1, 6, 6) diagonal (each camera has rvec, tvec)
    extr_variances = np.array([sigma_r ** 2 + eps] * 3 + [sigma_t ** 2 + eps] * 3)
    extrinsics_cov = np.zeros((nb_optim_cams, 6, 6))
    for i in range(nb_optim_cams):
        extrinsics_cov[i] = np.diag(extr_variances)

    # Intrinsics
    nb_K = 3 if fix_aspect_ratio else 4
    nb_dist_coeffs = len(dist_coeffs_names(distortion_model))
    intrinsics_dim = nb_K + nb_dist_coeffs

    # Build variance vector for one intrinsics set
    if fix_aspect_ratio:
        intr_variances = np.array([sigma_f ** 2 + eps, sigma_c ** 2 + eps, sigma_c ** 2 + eps])
    else:
        intr_variances = np.array([sigma_f ** 2 + eps, sigma_f ** 2 + eps, sigma_c ** 2 + eps, sigma_c ** 2 + eps])

    # Add distortion variances
    if nb_dist_coeffs > 0:
        intr_variances = np.concatenate([intr_variances, np.full(nb_dist_coeffs, sigma_d ** 2 + eps)])

    intrinsics_cov = np.zeros((nb_intr_sets, intrinsics_dim, intrinsics_dim))
    for i in range(nb_intr_sets):
        intrinsics_cov[i] = np.diag(intr_variances)

    return extrinsics_cov, intrinsics_cov

