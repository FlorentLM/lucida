from typing import Optional, Tuple
import numpy as np

from .ops import skew_symmetric
from .projective import apply_distortion, project_to_views, _distortion_jacobian


def triangulation_jacobians(
        points3d: np.ndarray,
        T_w2c: np.ndarray,
        K: np.ndarray,
        D: np.ndarray,
        distortion_model: str = 'standard',
        weights: Optional[np.ndarray] = None,
        method: str = 'linear'
) -> Tuple[np.ndarray, np.ndarray]:
    """
    How triangulated points move with their observations and with the cameras (to first order).

    Cameras move in their own frame: a small rotation w and shift d take a point x to x + w x x + d
    (does not depend on the world's origin and orientation)

    Args:
        points3d: Triangulated points (N, 3)
        T_w2c: World-to-camera transforms (C, 4, 4)
        K: Camera intrinsics (C, 3, 3)
        D: Distortion coefficients (C, M)
        weights: Optional weights (C, N) of the observations, 0 where not seen
        method: Triangulation method ('linear', 'rays' or 'reprojection')

    Returns:
        (N, C, 3, 2) with respect to the pixels, (N, C, 3, 10 + M) with respect to the cameras' [w, d, fx, fy, cx, cy,
        distortion]. NaN for points seen by fewer than 2 cameras.
    """
    X, T, K, D = (np.asarray(a, dtype=np.float64) for a in (points3d, T_w2c, K, D))
    C, N, M = len(T), len(X), D.shape[-1]

    R = T[:, :3, :3]
    Xc = np.einsum('cij,nj->nci', R, X) + T[:, :3, 3]
    z = Xc[..., 2]
    w = np.ones((N, C)) if weights is None else np.nan_to_num(np.asarray(weights, dtype=np.float64).T)
    w = np.where(z > 0, w, 0.0)
    z = np.where(z > 0, z, 1.0)

    x = Xc[..., :2] / z[..., None]
    f = np.stack([K[:, 0, 0], K[:, 1, 1]], axis=-1)      # (C, 2)
    xd = apply_distortion(x.swapaxes(0, 1), D, distortion_model).swapaxes(0, 1)

    # Pixels / point in the camera's frame
    J_dist = _distortion_jacobian(x.swapaxes(0, 1), D, distortion_model).swapaxes(0, 1) * f[..., None]
    J_cam = J_dist @ np.concatenate([np.broadcast_to(np.eye(2), (N, C, 2, 2)), -x[..., None]], axis=-1) / z[..., None, None]
    J_world = J_cam @ R

    # Pixels / cameras
    J = np.zeros((N, C, 2, 10 + M))
    J[..., :3] = -J_cam @ skew_symmetric(Xc)
    J[..., 3:6] = J_cam
    J[..., [0, 1], [6, 7]] = xd
    J[..., [0, 1], [8, 9]] = 1.0
    if distortion_model != 'none':
        for k in range(M):
            h = np.zeros(M)
            h[k] = 1e-6
            J[..., 10 + k] = (apply_distortion(x.swapaxes(0, 1), D + h, distortion_model).swapaxes(0, 1) - xd) / 1e-6 * f

    # 'linear' and 'rays' methods minimise sizes in space, convert to px
    w2 = (w if method == 'reprojection' else w * z / f.mean(axis=-1)) ** 2

    H = np.einsum('nc,ncki,nckj->nij', w2, J_world, J_world)
    ok = ((w > 0).sum(axis=1) >= 2) & np.isfinite(H).all(axis=(-1, -2))
    ok &= np.linalg.cond(np.where(ok[:, None, None], H, np.eye(3))) < 1e12
    inv = np.linalg.inv(np.where(ok[:, None, None], H, np.eye(3)))

    J_uv = np.einsum('nij,ncki,nc->ncjk', inv, J_world, w2)
    J_uv[~ok] = np.nan
    return J_uv, -J_uv @ J


def point_covariance(
        points3d: np.ndarray,
        T_w2c: np.ndarray,
        K: np.ndarray,
        D: np.ndarray,
        distortion_model: str = 'standard',
        weights: Optional[np.ndarray] = None,
        noise: float = 1.0,
        factor: Optional[np.ndarray] = None,
        method: str = 'linear'
) -> np.ndarray:
    """
    Uncertainty of triangulated 3D points, from the noise of their observations and from the uncertainty of the cameras.

    Args:
        points3d: World points (N, 3)
        T_w2c: World-to-camera transforms (C, 4, 4)
        K: Camera intrinsics (C, 3, 3)
        D: Distortion coefficients (C, M)
        weights: Optional weights of the observations (C, N), taken as noise / std dev. 0 where not seen
        noise: std dev of observations with a weight of 1 (px per axis)
        factor: Uncertainty of the cameras, as L (C, n, r): their joint covariance is L @ L.T. None: omitted
        method: Triangulation method ('linear', 'rays' or 'reprojection')

    Returns:
        Covariances (N, 3, 3), in world units squared. NaN for points seen by fewer than 2 cameras
    """

    N = len(points3d)
    w = np.ones((len(T_w2c), N)) if weights is None else weights

    out = np.empty((N, 3, 3))
    for start in range(0, N, 10000):
        part = slice(start, start + 10000)

        J_uv, J_cam = triangulation_jacobians(
            points3d[part], T_w2c, K, D, distortion_model,
            weights=w[:, part], method=method
        )

        wp = w[:, part].T[..., None, None]
        S = J_uv * np.divide(noise, wp, out=np.zeros_like(wp), where=wp > 0)

        out[part] = np.einsum('ncik,ncjk->nij', S, S)

        if factor is not None:
            n = min(factor.shape[1], J_cam.shape[-1])
            A = np.einsum('ncip,cpr->nir', J_cam[..., :n], factor[:, :n])

            out[part] += A @ np.swapaxes(A, -1, -2)

    return out


def covariance_factor(
        covariance: np.ndarray,
        T_w2c: np.ndarray,
        K: np.ndarray,
        D: np.ndarray,
        distortion_model: str = 'standard',
        points3d: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Compact form L (C * n, r) of the uncertainty of the cameras: covariance = L @ L.T (rounded to 7 digits)

    Args:
        covariance: Covariance of the parameters of all the cameras (C * n, C * n).
                    n parameters per camera: rotation, translation (in the camera's frame), fx, fy, cx, cy, distortion
        T_w2c: World-to-camera transforms (C, 4, 4)
        K: Camera intrinsics (C, 3, 3)
        D: Distortion coefficients (C, M)
        points3d: Points of the scene (N, 3). If given, errors that only move, rotate or scale the whole scene
                  are ignored
    """

    C = len(T_w2c)
    cov = np.asarray(covariance, dtype=np.float64)
    n = len(cov) // C

    # cov = L @ L.T (units of their std devs)
    std = np.sqrt(np.diag(cov))
    unit = np.where(std > 0, std, 1.0)
    val, vec = np.linalg.eigh(cov / (unit[:, None] * unit))
    L = unit[:, None] * vec * np.sqrt(np.maximum(val, 0.0))

    if points3d is not None:
        X = np.asarray(points3d, dtype=np.float64).reshape(-1, 3)
        X = X[np.isfinite(X).all(axis=-1)]
        X = X[::max(1, len(X) // 1000)]

        uv = project_to_views(X, T_w2c, K, D, distortion_model)

        _, J = triangulation_jacobians(
            X, T_w2c, K, D, distortion_model,
            weights=np.isfinite(uv).all(axis=-1)
        )
        J = J[..., :n]

        keep = np.isfinite(J).all(axis=(1, 2, 3))
        J, X = J[keep].swapaxes(1, 2).reshape(-1, C * n), X[keep]

        # Motions of the whole scene around its centre: effect on the points (E) and on the cameras (G)
        centre = X.mean(axis=0)
        size = np.sqrt(np.mean((X - centre) ** 2))
        rel = (X - centre) / size
        E = np.concatenate([-skew_symmetric(rel), np.broadcast_to(np.eye(3), (len(X), 3, 3)), rel[..., None]], axis=-1)

        R = T_w2c[:, :3, :3]
        t = (T_w2c[:, :3, 3] + R @ centre) / size
        G = np.zeros((C, n, 7))
        G[:, :3, :3] = -R / size
        G[:, 3:6, :3] = -skew_symmetric(t) @ R
        G[:, 3:6, 3:6] = -R
        G[:, 3:6, 6] = t

        L = L - G.reshape(-1, 7) @ np.linalg.lstsq(E.reshape(-1, 7), J @ L, rcond=None)[0]

    # Compact: fewest columns
    unit = np.linalg.norm(L, axis=1)
    unit[unit == 0] = 1.0
    u, s, _ = np.linalg.svd(L / unit[:, None], full_matrices=False)

    L = (unit[:, None] * u * s)[:, s > 1e-5 * s.max(initial=0.0)]

    return np.char.mod('%.6e', L).astype(np.float64)


def pixel_noise(
        residuals: np.ndarray,
        weights: np.ndarray
) -> Optional[float]:
    """
    Standard deviation (px per axis) of observations of weight 1, from their reprojection errors (robust to outliers).
    None if there are too few.

    Args:
        residuals: Reprojection errors (C, N, 2)
        weights: Weights of the observations (C, N), 0 or NaN where not seen
    """

    w = np.nan_to_num(np.asarray(weights, dtype=np.float64))[..., None]
    r = np.where(w > 0, w * residuals, np.nan)

    ok = np.isfinite(r).all(axis=-1)
    ok &= ok.sum(axis=0) >= 2

    dof = 2 * ok.sum() - 3 * ok.any(axis=0).sum()
    if dof < 100:
        return None

    return float(1.4826 * np.median(np.abs(r[ok])) * np.sqrt(2 * ok.sum() / dof))


def largest_std(covariance: np.ndarray) -> np.ndarray:
    """
    Standard deviation in the worst direction of covariances (..., 3, 3).
    NaN where not known.
    """

    out = np.full(covariance.shape[:-2], np.nan)

    known = np.isfinite(covariance).all(axis=(-1, -2))
    out[known] = np.sqrt(np.linalg.eigvalsh(covariance[known])[..., -1])

    return out
