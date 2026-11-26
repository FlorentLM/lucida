from typing import Optional, Tuple, Union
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


def synthetic_prior_covariances(
        nb_cameras: int,
        distortion_model: 'DistortionModel',
        fix_aspect_ratio: bool,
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
        fix_aspect_ratio: Whether fx == fy
        shared_intrinsics: Whether intrinsics are shared across cameras
        sigma_f: Focal length (px), scalar or one per intrinsics set
        sigma_c: Principal point (px), scalar or one per intrinsics set
        sigma_d: Distortion coefficients
        sigma_r: Rotation (radians)
        sigma_t: Translation (scene units)

    Returns:
        Extrinsics covariance (C-1, 6, 6) and intrinsics covariance (nb_sets, dim, dim)
    """

    nb_intr_sets = 1 if shared_intrinsics else nb_cameras
    eps = 1e-9

    extr_variances = np.array([sigma_r] * 3 + [sigma_t] * 3) ** 2 + eps
    extrinsics_cov = np.tile(np.diag(extr_variances), (nb_cameras - 1, 1, 1))

    nb_f = 1 if fix_aspect_ratio else 2
    sigma_f = np.broadcast_to(np.asarray(sigma_f, dtype=np.float64).reshape(-1, 1), (nb_intr_sets, nb_f))
    sigma_c = np.broadcast_to(np.asarray(sigma_c, dtype=np.float64).reshape(-1, 1), (nb_intr_sets, 2))
    sigma_d = np.full((nb_intr_sets, len(dist_coeffs_names(distortion_model))), sigma_d)
    intr_variances = np.concatenate([sigma_f, sigma_c, sigma_d], axis=1) ** 2 + eps
    intrinsics_cov = intr_variances[:, :, None] * np.eye(intr_variances.shape[1])

    return extrinsics_cov, intrinsics_cov


PLACEHOLDER_VARIANCE = 1000.0


def reduce_intrinsics_covariance(cov: np.ndarray) -> np.ndarray:
    """
    Convert intrinsics covariance(s) from the [fx, fy, ...] layout to the fx == fy
    layout [f, ...] (with f = (fx + fy) / 2).
    """
    cov = np.asarray(cov, dtype=np.float64)
    n = cov.shape[-1]

    A = np.zeros((n - 1, n))
    A[0, 0] = A[0, 1] = 0.5
    A[1:, 2:] = np.eye(n - 2)

    return A @ cov @ A.T


def expand_intrinsics_covariance(cov: np.ndarray) -> np.ndarray:
    """
    Convert intrinsics covariance(s) from the fx == fy layout [f, ...] to the [fx, fy, ...]
    layout (fx and fy fully correlated).
    """
    cov = np.asarray(cov, dtype=np.float64)
    n = cov.shape[-1]

    B = np.zeros((n + 1, n))
    B[0, 0] = B[1, 0] = 1.0
    B[2:, 1:] = np.eye(n - 1)

    return B @ cov @ B.T


def pad_intrinsics_covariance(cov: np.ndarray, extra: int) -> np.ndarray:
    """
    Append extra parameters that were not estimated to intrinsics covariance(s):
    placeholder on the diagonal, no correlation.
    """
    cov = np.asarray(cov, dtype=np.float64)
    n = cov.shape[-1]

    out = np.zeros(cov.shape[:-2] + (n + extra, n + extra))
    out[..., :n, :n] = cov
    for i in range(n, n + extra):
        out[..., i, i] = PLACEHOLDER_VARIANCE

    return out


def valid_prior(cov: np.ndarray) -> bool:
    """
    Whether intrinsics covariance(s) [fx, fy, cx, cy, d...] can be used as prior: fx, fy, cx and cy were estimated
    (not padded with PLACEHOLDER_VARIANCE)
    """
    cov = np.asarray(cov, dtype=np.float64)[..., :4, :4]
    cov = cov.reshape((-1,) + cov.shape[-2:])

    diag = np.diagonal(cov, axis1=-2, axis2=-1)
    off_diag = np.abs(cov).sum(axis=-1) - np.abs(diag)

    return not bool(np.any((diag == PLACEHOLDER_VARIANCE) & (off_diag == 0.0)))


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
    std = np.asarray(std_devs, dtype=np.float64).ravel() * float(inflation)
    cov = np.diag(std ** 2)

    if K is not None and len(std) >= 2 and std[0] == 0.0 and std[1] > 0.0:
        K = np.asarray(K, dtype=np.float64)
        ratio = K[0, 0] / K[1, 1]
        cov[0, 0] = (ratio * std[1]) ** 2
        cov[0, 1] = cov[1, 0] = ratio * std[1] ** 2

    return cov
