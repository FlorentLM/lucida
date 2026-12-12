from typing import TYPE_CHECKING, Tuple, Optional, Literal, Union, Sequence
from dataclasses import dataclass, field
import warnings
import cv2
import numpy as np
from numpy.typing import ArrayLike
from lucida.geometry import (
    project_full, project_object_to_views, reprojection_metrics, compose_transform_matrix, transform_points, undistort_points
)
from lucida.calibration.covariance import intrinsics_covariance_from_opencv
from lucida.core.commons import dist_coeffs_names
from lucida.core.intrinsics import Intrinsics

if TYPE_CHECKING:
    from lucida.core.commons import DistortionModel


@dataclass
class Detection:
    image_points: np.ndarray  # (N, 2) with NaN for undetected points
    valid: bool = True
    blur: Optional[np.ndarray] = None   # (N, 2) blur of the two edges through each point (Gaussian sigma in px)

    @property
    def detected_mask(self) -> np.ndarray:
        """Boolean mask of which points were detected."""
        return ~np.isnan(self.image_points).any(axis=1)

    @property
    def detected_points(self) -> np.ndarray:
        """Only the points that were actually detected."""
        return self.image_points[self.detected_mask]

    @property
    def detected_ids(self) -> np.ndarray:
        """Indices of detected points."""
        return np.where(self.detected_mask)[0]

    @property
    def nb_detected(self) -> int:
        """Count of valid (non-NaN) points."""
        if self.image_points is None:
            return 0
        return np.sum(self.detected_mask)

    def get_correspondences(self, object_points_3d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Helper to get matching (3D, 2D) pairs for PnP/Calibration.

        Args:
            object_points_3d: The full set of board 3D points (N, 3)

        Returns:
            (points3d_subset, points2d_subset): Arrays of shape (M, 3) and (M, 2)
        """
        if len(object_points_3d) != len(self.image_points):
            raise ValueError(f"Shape mismatch: Board has {len(object_points_3d)} pts, "
                             f"Detection has {len(self.image_points)}")

        ids = self.detected_ids
        return object_points_3d[ids], self.detected_points


@dataclass
class CalibrateCameraResult:
    """A container for the results of an intrinsic camera calibration."""

    success: bool

    intrinsics: Optional[Intrinsics] = None     # including covariance (except from OpenCV's fisheye)
    poses: Optional[np.ndarray] = None  # Transform matrices (N, 4, 4)
    board_points: Optional[np.ndarray] = None   # (N, 3), refined or as given

    rms_euclidean: float = np.inf
    rms_per_view: Optional[np.ndarray] = field(default=None, repr=False)

    error_message: str = ""


def _in_front(points3d, rvec, tvec) -> bool:
    """
    Whether the median depth of the points is positive.
    (PnP solutions behind the camera are mirrors)
    Fastest version I think
    """
    R = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))[0]
    depths = np.sort(points3d.reshape(-1, 3) @ R[2] + float(np.ravel(tvec)[2]))

    n = len(depths)
    return bool((depths[n // 2] if n % 2 else 0.5 * (depths[n // 2 - 1] + depths[n // 2])) > 0)


def _opencv_PnP(
        points3d: np.ndarray,
        points2d: np.ndarray,
        K: np.ndarray,
        D: np.ndarray,
        mode: Literal['IPPE', 'SQPNP', 'Iterative']
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
    """
    Wrapper for OpenCV PnP solvers.
    Returns:
        (rvec, tvec, ambiguity), or (None, None, nan).
    """
    flags = {
        'sqpnp': cv2.SOLVEPNP_SQPNP,
        'iterative': cv2.SOLVEPNP_ITERATIVE,
        'ippe': cv2.SOLVEPNP_IPPE
    }
    m = mode.lower()

    if m == 'iterative':
        try:
            success, r, t, _ = cv2.solvePnPGeneric(
                objectPoints=points3d,
                imagePoints=points2d,
                cameraMatrix=K,
                distCoeffs=D,
                flags=flags[m]
            )

            if success and len(t) > 0:
                if _in_front(points3d, r[0], t[0]):
                    return r[0], t[0], np.nan

        except cv2.error:
            pass

    if m in ['sqpnp', 'ippe']:
        try:
            # IPPE refuses boards that are not exactly flat: solved for the flat one then refined
            z = np.abs(points3d[:, 2]).max()
            extent = np.ptp(points3d[:, :2], axis=0).max()
            bent = m == 'ippe' and 0 < z < PNP_MAX_BEND * extent

            nb, rvecs, tvecs, errs = cv2.solvePnPGeneric(
                objectPoints=points3d * (1.0, 1.0, 0.0) if bent else points3d,
                imagePoints=points2d,
                cameraMatrix=K,
                distCoeffs=D,
                flags=flags[m]
            )

            if bent:
                for r, t in zip(rvecs, tvecs):
                    cv2.solvePnPRefineLM(points3d, points2d, K, D, r, t)    # in place

                errs = [
                    np.sqrt(np.mean((cv2.projectPoints(points3d, r, t, K, D)[0].reshape(-1, 2) - points2d) ** 2, keepdims=True))[0]
                        for r, t in zip(rvecs, tvecs)
                ]

            if nb > 0:
                solutions = [
                    {'rvec': r, 'tvec': t, 'error': e[0]}
                        for r, t, e in zip(rvecs, tvecs, errs) if _in_front(points3d, r, t)
                ]
                if solutions:
                    solutions.sort(key=lambda x: x['error'])
                    ambiguity = 0.0

                    if len(solutions) > 1:
                        e0, e1 = solutions[0]['error'], solutions[1]['error']
                        ambiguity = e0 / e1 if e1 > 0 else 1.0

                    return solutions[0]['rvec'], solutions[0]['tvec'], float(ambiguity)

        except cv2.error:
            pass

    return None, None, np.nan


FOCUS_MIN_POINTS = 200      # Points needed by fit_focus
FOCUS_MIN_CHANGE = 1.2      # Smallest change of blur over their depths

BLUR_NOISE_MIN_POINTS = 1000    # Points needed by fit_blur_noise
BLUR_NOISE_MIN_CHANGE = 1.5     # Smallest ratio between largest and smallest blurs

PNP_MAX_BEND = 0.05     # Boards with points further from their plane (relative to their size) are not planar

# solve_pnp outliers = reproj error above both:
PNP_OUTLIER_MIN_PX = 5.0        #  this many px
PNP_OUTLIER_MEDIAN_FACTOR = 5.0 # this x mdeian
PNP_OUTLIER_MAX_ROUNDS = 3


def _solve_pnp_once(points3d, points2d, K, D):
    """
    IPPE, then SQPNP, then iterative.
    """
    for mode in ('IPPE', 'SQPNP', 'Iterative'):
        rvec, tvec, ambiguity = _opencv_PnP(points3d, points2d, K, D, mode)
        if rvec is not None:
            return rvec, tvec, ambiguity
    return None


def solve_pnp(
        points3d: ArrayLike,
        points2d: ArrayLike,
        K: Optional[ArrayLike],
        D: Optional[ArrayLike],
        refine_method: Optional[Literal['VVS', 'LM', 'none']] = None,
        reject_outliers: bool = True,
        distortion_model: Union['DistortionModel', str] = 'standard'
    ) -> Tuple[bool, Optional[np.ndarray], Optional[dict]]:
    """
    A robust wrapper for solvePnP.

    Args:
        reject_outliers: True: Points too incorrect are excluded and pose is solved again
                                (keeps at least half the points)

    Returns: Plausible 4x4 pose matrix, metrics over the inliers ('inliers' mask, 'nb_outliers', and 'ambiguity').
    """

    # OpenCV needs these as numpy arrays, no matter what's the math backend
    points3d = np.asarray(points3d, dtype=np.float64)
    points2d = np.asarray(points2d, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64) if K is not None else None
    D = np.asarray(D, dtype=np.float64) if D is not None else None

    # Shape validation
    if points3d.ndim == 3 and points3d.shape[0] == 1:
        n_points_3d = points3d.shape[1]
    elif points3d.ndim == 2:
        n_points_3d = points3d.shape[0]
    else:
        raise ValueError(f"Object points must have shape (N, 3) or (1, N, 3), but got {points3d.shape}")

    if points2d.ndim == 3 and points2d.shape[0] == 1:
        n_points_2d = points2d.shape[1]
    elif points2d.ndim == 2:
        n_points_2d = points2d.shape[0]
    else:
        raise ValueError(f"Image points must have shape (N, 2) or (1, N, 2), but got {points2d.shape}")

    if points3d.shape[-1] != 3:
        raise ValueError(f"Object points last dim must be 3, got {points3d.shape[-1]}")
    if points2d.shape[-1] != 2:
        raise ValueError(f"Image points last dim must be 2, got {points2d.shape[-1]}")

    if n_points_3d != n_points_2d:
        raise ValueError(f"Mismatch in number of object ({n_points_3d}) and image points ({n_points_2d}).")

    if n_points_3d < 4:
        return False, None, None

    if K.shape != (3, 3):
        raise ValueError(f"Camera matrix must have shape (3, 3), but got {K.shape}")

    points3d = points3d.reshape(-1, 3)
    points2d = points2d.reshape(-1, 2)

    obj_all, img_all, D_all = points3d, points2d, D
    usable = np.ones(len(points3d), dtype=bool)

    model = distortion_model
    if distortion_model == 'fisheye':
        # For fisheye undistort to pinhole view first (cv PnP only works for polynomial models)
        points2d = np.asarray(undistort_points(np.asarray(points2d, dtype=np.float64), np.asarray(K, dtype=np.float64),
                                               np.asarray(D, dtype=np.float64), 'fisheye'), dtype=np.float64)
        usable = np.isfinite(points2d).all(axis=1)
        if usable.sum() < 4:
            return False, None, None

        points3d, points2d, D, model = points3d[usable], points2d[usable], np.zeros(5, dtype=np.float64), 'standard'

    n = len(points3d)

    solution = _solve_pnp_once(points3d, points2d, K, D)
    if solution is None:
        return False, None, None
    best_rvec, best_tvec, ambiguity = solution

    # Outlier rejection
    inliers = np.ones(n, dtype=bool)
    if reject_outliers:
        min_inliers = max(4, int(np.ceil(0.5 * n)))
        for _ in range(PNP_OUTLIER_MAX_ROUNDS):

            # per-point reprojection error (px), NaN for points that do not project
            T = compose_transform_matrix(best_rvec.squeeze(), best_tvec.squeeze())
            reproj = np.asarray(project_full(points3d, T, K, D, model))
            errors = np.linalg.norm(reproj - points2d, axis=-1)

            reference = errors[inliers & np.isfinite(errors)]
            if reference.size == 0:
                break

            new_inliers = errors <= max(PNP_OUTLIER_MIN_PX, PNP_OUTLIER_MEDIAN_FACTOR * float(np.median(reference)))
            if new_inliers.sum() < min_inliers or np.array_equal(new_inliers, inliers):
                break

            solution = _solve_pnp_once(points3d[new_inliers], points2d[new_inliers], K, D)
            if solution is None:
                break

            best_rvec, best_tvec, ambiguity = solution
            inliers = new_inliers

    if refine_method and refine_method.lower() != 'none':
        try:
            refine_func_map = {'vvs': cv2.solvePnPRefineVVS, 'lm': cv2.solvePnPRefineLM}
            refine_func = refine_func_map[refine_method.lower()]

            best_rvec, best_tvec = refine_func(
                objectPoints=points3d[inliers],
                imagePoints=points2d[inliers],
                cameraMatrix=K,
                distCoeffs=D,
                rvec=best_rvec,
                tvec=best_tvec
            )
        except (cv2.error, AttributeError, KeyError):
            pass

    inliers_all = np.zeros(len(obj_all), dtype=bool)
    inliers_all[usable] = inliers

    T_final = compose_transform_matrix(best_rvec.squeeze(), best_tvec.squeeze())
    final_reproj = project_full(obj_all[inliers_all], T_final, K, D_all, distortion_model)

    metrics_dict_final = reprojection_metrics(img_all[inliers_all], final_reproj)
    metrics_dict_final['inliers'] = inliers_all
    metrics_dict_final['nb_outliers'] = int(len(obj_all) - inliers_all.sum())
    metrics_dict_final['ambiguity'] = ambiguity

    return True, T_final, metrics_dict_final


def focal_px(
        object_points: Sequence[ArrayLike],
        image_points: Sequence[ArrayLike],
        focal_mm: float,
        pixel_pitch: float
    ) -> Optional[float]:
    """
    Convert a lens focal from mm to px: focal_mm * (1 + M) / pixel_pitch, M being the magnification of the board.

    Args:
        object_points: Board points of each view (N, 2 or 3), flat board in mm
        image_points: Their pixels (N, 2), NaN where unseen
        focal_mm: Focal length written on the lens
        pixel_pitch: Pixel pitch in micrometres

    Returns None if no view can be used.
    """

    scales = []
    for obj, img in zip(object_points, image_points):
        img = np.asarray(img, dtype=np.float64)
        seen = np.isfinite(img).all(axis=-1)
        if seen.sum() < 6:
            continue

        # Tilting the board shortens only 1 direction: the other should have the true scale (px / mm)
        A = np.column_stack([np.asarray(obj, dtype=np.float64)[seen, :2], np.ones(seen.sum())])
        affine = np.linalg.lstsq(A, img[seen], rcond=None)[0]
        scales.append(np.linalg.svd(affine[:2], compute_uv=False)[0])

    if not scales:
        return None

    pitch = pixel_pitch / 1000.0
    return float(focal_mm * (1.0 + np.median(scales) * pitch) / pitch)


def fit_focus(depth: ArrayLike, blur: ArrayLike, focal: float) -> Optional[dict]:
    """
    Focus of a thin lens from the blur at various depths:
        blur ** 2 = sharpest ** 2 + (aperture * focal / 4 * (1 / depth - 1 / distance)) ** 2

    Args:
        depth: Distances of the points along the optical axis
        blur: Their blur (Gaussian sigma, px), NaN where unknown
        focal: Focal length in px

    Returns a dict (lengths in units of depth) or None:
        board:      [5th percentile, median, 95th percentile] of the depths
        sharpest:   Blur at the focus distance (px)
        distance:   Focus distance
        sharp:      [nearest, farthest] depths at which blur < sqrt(2) x sharpest
        aperture:   Diameter of the aperture

        (If sharpest depth was not reached, only 'board', and 'beyond': 'nearer' or 'farther')
    """

    depth = np.ravel(np.asarray(depth, np.float64))
    blur = np.ravel(np.asarray(blur, np.float64))

    ok = np.isfinite(depth) & np.isfinite(blur) & (depth > 0) & (blur > 0.1)    # (0.05 = failed fits)
    if ok.sum() < FOCUS_MIN_POINTS:
        return None

    depth, inv, y = depth[ok], 1.0 / depth[ok], blur[ok] ** 2
    centre, spread = np.median(inv), inv.std()
    if not spread > 1e-9 * centre:
        return None

    # Parabola in 1 / depth, errors relative to blur ** 2
    x = (inv - centre) / spread
    w = 1.0 / y
    for _ in range(30):
        coeffs = np.polyfit(x, y, 2, w=w)
        model = np.maximum(np.polyval(coeffs, x), 0.1)
        res = (y - model) / model
        w = 1.0 / (model * np.sqrt(1.0 + (res / (1.5 * np.median(np.abs(res)) + 1e-9)) ** 2))

    # Depths must change the blur
    lo, hi = np.percentile(x, (2, 98))
    blurs = np.sqrt(np.maximum(np.polyval(coeffs, np.linspace(lo, hi, 50)), 0.01))
    if blurs.max() < FOCUS_MIN_CHANGE * blurs.min():
        return None

    board = np.percentile(depth, (5, 50, 95)).tolist()
    best = -coeffs[1] / (2 * coeffs[0]) if coeffs[0] > 0 else np.inf

    if not lo <= best <= hi:
        return {'board': board, 'beyond': 'nearer' if blurs[-1] < blurs[0] else 'farther'}

    least = max(np.polyval(coeffs, best), 0.01)
    inv_focus = centre + spread * best
    slope = np.sqrt(coeffs[0]) / spread     # blur per 1 / depth
    reach = np.sqrt(least) / slope

    return {
        'board': board,
        'sharpest': float(np.sqrt(least)),
        'distance': float(1.0 / inv_focus),
        'sharp': [float(1.0 / (inv_focus + reach)), float(1.0 / max(inv_focus - reach, 1e-12))],
        'aperture': float(4.0 * slope / focal)
    }


def fit_blur_noise(blur: ArrayLike, error: ArrayLike) -> Optional[float]:
    """
    How fast the errors of points grow with blur:
        error ~ sqrt(1 + (blur / noise) ** 4)

    Args:
        blur: Expected blur of the points (px), NaN where unknown
        error: Points reprojection errors (px), NaN where unseen
    """

    blur = np.ravel(np.asarray(blur, np.float64))
    error = np.ravel(np.asarray(error, np.float64))

    ok = np.isfinite(blur) & np.isfinite(error)
    if ok.sum() < BLUR_NOISE_MIN_POINTS:
        return None

    blur, error = blur[ok], error[ok]
    lo, hi = np.percentile(blur, (2, 98))
    if hi < BLUR_NOISE_MIN_CHANGE * lo:
        return None

    tried = np.geomspace(0.5 * lo, 2.0 * hi, 60)
    costs = []
    for noise in tried:
        growth = np.sqrt(1.0 + (blur / noise) ** 4)

        # Student-t errors (4 degrees of freedom, 2 axes), scale at no blur fitted
        sq = (error / growth) ** 2
        s2 = np.median(sq) + 1e-12

        for _ in range(15):
            s2 = np.mean(6.0 / (4.0 + sq / s2) * sq) / 2.0 + 1e-12

        costs.append(np.mean(np.log(s2) + 2.0 * np.log(growth) + 3.0 * np.log1p(sq / (4.0 * s2))))

    return float(tried[int(np.argmin(costs))])


CALIB_CRITERIA = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-10)

FOCAL_SEARCH_FOVS = np.geomspace(0.5, 170.0, 60)   # horizontal FOVs tried (degrees)
FOCAL_SEARCH_CENTRAL = 0.5                         # keep points within this fraction of the half diagonal
FOCAL_SEARCH_TOLERANCE = 0.1                       # relative RMS slack defining 'f_range'
FOCAL_SEARCH_ABS_SLACK = 0.05                      # absolute RMS slack (px) added on top


def search_focal(
        board_points: ArrayLike,
        views: Sequence[Detection],
        image_size_wh: Sequence[int],
        pixel_ratio: float = 1.0,
        max_views: int = 50,
        fovs_deg: Optional[ArrayLike] = None,
        central: float = FOCAL_SEARCH_CENTRAL,
    ) -> Optional[dict]:
    """
    Estimate the focal length from board views by scanning several FOVs.

    Solve views poses for each candidate focal and measure the reprojection RMS.
    Only central points are used and no distortion (to limit the bias from the unknown distortion).
    Near-orthographic views only bound the focal from below.

    Returns None or a dict:
        f, rms:         best focal (mean of fx and fy, px) and its RMS
        K:              Camera matrix with this focal (and fx / fy = pixel_ratio)
        f_range:        (min, max) focals within tolerance of the best
        bounded_above:  False if f_range reaches the longest focal tried
        informative:    False if the minimum sits at an end of the grid (-> don't trust 'f')
        curve:          (n, 2) array of (f, rms)
    """

    w, h = int(image_size_wh[0]), int(image_size_wh[1])
    cx, cy = (w - 1) / 2.0, pixel_ratio * (h - 1) / 2.0     # (y in units of fx)
    radius = central * np.hypot(w / 2.0, pixel_ratio * h / 2.0)

    central_views = []
    full_views = []

    for view in views:

        obj = np.asarray(board_points, dtype=np.float64)
        img = np.asarray(view.image_points, dtype=np.float64) * (1.0, pixel_ratio)

        valid = np.isfinite(img).all(axis=1) & np.isfinite(obj).all(axis=1)

        obj, img = obj[valid], img[valid]
        if len(img) < 6:
            continue

        full_views.append((obj, img))

        near = np.hypot(img[:, 0] - cx, img[:, 1] - cy) <= radius
        if near.sum() >= 6:
            central_views.append((obj[near], img[near]))

    # Drop off-centre views (distortion would bias the focal)
    views = central_views or full_views
    if not views:
        return None
    if len(views) > max_views:
        views = [views[i] for i in np.linspace(0, len(views) - 1, max_views).astype(int)]

    no_dist = np.zeros(5)

    def rms_at(f: float) -> float:
        """
        Quick and rough solve pnp without overhead.
        No outlier rejection: at a wrong focal everything fits badly, rejecting would flatten the curve
        """
        K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])
        sq_sum, n_pts = 0.0, 0

        for obj, img in views:

            if len(obj) < 4:
                continue

            solution = _solve_pnp_once(obj, img, K, no_dist)
            if solution is None:
                continue

            rvec, tvec, _ = solution
            try:
                rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, no_dist, rvec, tvec)
            except cv2.error:
                pass

            cam = obj @ cv2.Rodrigues(rvec)[0].T + tvec.ravel()

            front = cam[:, 2] > 1e-4
            if not front.any():
                continue

            sq = np.square(f * cam[front, :2] / cam[front, 2:] + (cx, cy) - img[front]).sum()
            sq_sum += sq * len(img) / front.sum()      # the RMS over the projected points, weighted by all points
            n_pts += len(img)

        return float(np.sqrt(sq_sum / n_pts)) if n_pts else np.inf

    fovs = np.asarray(FOCAL_SEARCH_FOVS if fovs_deg is None else fovs_deg, dtype=np.float64)
    focals = np.sort((w / 2.0) / np.tan(np.radians(fovs) / 2.0))

    rms = np.array([rms_at(f) for f in focals])
    if not np.isfinite(rms).any():
        return None

    # Refine between the grid point's neighbours on log f
    i = int(np.argmin(rms))
    lo, hi = np.log(focals[max(i - 1, 0)]), np.log(focals[min(i + 1, len(focals) - 1)])
    g = (np.sqrt(5.0) - 1.0) / 2.0   # golden section
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    rms_a, rms_b = rms_at(np.exp(a)), rms_at(np.exp(b))

    for _ in range(12):
        if rms_a < rms_b:
            hi, b, rms_b = b, a, rms_a
            a = hi - g * (hi - lo)
            rms_a = rms_at(np.exp(a))
        else:
            lo, a, rms_a = a, b, rms_b
            b = lo + g * (hi - lo)
            rms_b = rms_at(np.exp(b))

    log_f, rms_best = min((a, rms_a), (b, rms_b), key=lambda t: t[1])
    f_best = float(np.exp(log_f))
    if rms[i] < rms_best:
        f_best, rms_best = float(focals[i]), float(rms[i])

    within = focals[rms <= (1.0 + FOCAL_SEARCH_TOLERANCE) * rms_best + FOCAL_SEARCH_ABS_SLACK]
    if within.size == 0:    # minimum sharper than the grid's spacing
        within = np.array([f_best])

    mean = (1.0 + 1.0 / pixel_ratio) / 2.0

    return {
        'f': mean * f_best,
        'K': np.array([[f_best, 0.0, cx], [0.0, f_best / pixel_ratio, cy / pixel_ratio], [0.0, 0.0, 1.0]]),
        'rms': rms_best,
        'f_range': (mean * float(within.min()), mean * float(within.max())),
        'bounded_above': bool(within.max() < focals[-1]),
        'informative': 0 < i < len(focals) - 1,
        'curve': np.column_stack([mean * focals, rms]),
    }


# OpenCV fixes these together
_FIXED_TOGETHER = (('f',), ('cx', 'cy'), ('p1', 'p2'), ('s1', 's2', 's3', 's4'), ('tx', 'ty'))


def fixed_intrinsics(fixed: Sequence[str], distortion_model: str) -> set:
    """
    Names of the parameters fixed by calibrate_camera.
    """
    coeffs = dist_coeffs_names(distortion_model)

    names = set(fixed)
    if 'K' in names:
        names |= {'f', 'cx', 'cy'}
    if 'D' in names:
        names |= set(coeffs)
    for group in _FIXED_TOGETHER:
        if distortion_model != 'fisheye' and names & set(group):
            names |= set(group)

    return names & {'pixel_ratio', 'f', 'cx', 'cy', *coeffs}


def refine_camera(
        intrinsics: Intrinsics,
        board_points: ArrayLike,
        views: Sequence[Detection],
        poses: ArrayLike,
        rms: float,
        fixed: Sequence[str] = (),
        points_std: ArrayLike = 0.0
    ) -> CalibrateCameraResult:
    """
    Bundle adjustment of a single camera.
    Refines board points and fixes fx / fy with any distortion model.

    Args:
        intrinsics: Starting intrinsics
        poses: Starting board poses (one per view)
        rms: RMS of the starting point (px), which gives the noise
        fixed: Parameters to skip estimation for
        points_std: Standard dev of the board's points (scalar or one per axis, 0 = exact)
    """
    from lucida.calibration.bundle_adjustment import run_bundle_adjustment, SolverSettings
    from lucida.calibration.profiles import DistortionBounds

    board_points = np.asarray(board_points)
    points_std = np.asarray(points_std, dtype=np.float64)

    fixed = fixed_intrinsics(fixed, intrinsics.distortion_model)
    fixed.add('extrinsics')
    if not points_std.any():
        fixed.add('points')

    P = len(views)
    N = len(board_points)

    observed = np.zeros((1, P, N, 2), dtype=np.float32)
    visible = np.zeros((1, P, N), dtype=bool)

    for p, view in enumerate(views):
        visible[0, p] = view.detected_mask
        observed[0, p, visible[0, p]] = view.detected_points

    noise = max(rms / np.sqrt(2.0), 1e-3)     # px per axis

    _, ba = run_bundle_adjustment(
        K=intrinsics.K[None],
        D=intrinsics.D[None],
        cameras_poses=np.eye(4)[None],
        object_poses=np.asarray(poses),
        object_points=board_points,
        object_points_std=points_std / noise if points_std.any() else None,
        images_sizes_wh=np.array([intrinsics.image_size], dtype=np.int32),
        points2d_observed=observed,
        visibility_mask=visible,
        distortion_model=intrinsics.distortion_model, fixed=fixed,
        settings=SolverSettings(edge_weight=1.0, outlier_scale=5.0 * noise),
        bounds=DistortionBounds(k_radial=10.0, k_higher=10.0, p_tangential=1.0, s_prism=1.0, tilt=1.0),
        silent=True
    )

    names = ['f', 'f', 'cx', 'cy', *dist_coeffs_names(intrinsics.distortion_model)]
    cov = ba.get('covariance_intrinsics')
    if cov is None and fixed >= set(names):
        cov = np.eye(len(names))[None] * Intrinsics.placeholder_variance    # Nothing to estimate

    K, D, poses, points = (
        np.asarray(ba[k], dtype=np.float64)
            for k in ('K_opt', 'D_opt', 'object_poses_opt', 'object_points_opt')
    )

    if cov is None or not all(np.isfinite(a).all() for a in (K, D, poses, cov)):
        return CalibrateCameraResult(success=False, error_message="The bundle adjustment did not converge.")

    reprojected = project_object_to_views(
        object_points=points,
        T_w2c=np.eye(4)[None],
        T_o2w=poses,
        K=K,
        D=D,
        distortion_model=intrinsics.distortion_model
    )

    sq = np.sum((observed - np.asarray(reprojected))[0] ** 2, axis=-1) * visible[0]

    return CalibrateCameraResult(
        success=True,
        intrinsics=Intrinsics(K[0], D[0], intrinsics.image_size, intrinsics.distortion_model, cov[0]),
        poses=poses,
        board_points=points,
        rms_euclidean=float(np.sqrt(sq.sum() / visible.sum())),
        rms_per_view=np.sqrt(sq.sum(axis=1) / visible[0].sum(axis=1))
    )


def calibrate_camera(
        intrinsics: Intrinsics,
        board_points: ArrayLike,
        views: Sequence[Detection],
        fixed: Sequence[str] = ()
    ) -> CalibrateCameraResult:
    """
    A convenience wrapper for OpenCV's camera calibration functions.

    Args:
        intrinsics: Optional starting intrinsics (only image size and distortion model are used).
        board_points: Points of the board (N, 3)
        views: Detections of the board
        fixed: Parameters to skip estimation for (focal length and pixel ratio: only with a guess).
               Note: OpenCV fixes cx and cy together, and tangential coefficients at 0
    """

    d_model = intrinsics.distortion_model
    img_wh = intrinsics.image_size

    K, D = (intrinsics.K, intrinsics.D) if intrinsics.is_set else (None, None)

    # Highest radial orders: fixed too when the fit diverges
    high_orders = {'standard': {'k3'}}.get(d_model, {'k4', 'k5', 'k6'})
    fixed = fixed_intrinsics(fixed, d_model)

    # OpenCV can't fix these
    ignored = set()
    if K is None:
        ignored |= fixed & {'pixel_ratio', 'f'}
    if d_model == 'fisheye':
        ignored |= fixed & {'pixel_ratio'}
        if 'cx' not in fixed:
            ignored |= fixed & {'cy'}

    if ignored:
        reason = 'without starting intrinsics' if K is None else 'with the fisheye model'
        warnings.warn(f"OpenCV can't fix {', '.join(sorted(ignored))} {reason}: will be estimated.")
        fixed -= ignored

    # Build calibration flags
    calib_flags = 0
    if K is not None:
        calib_flags |= cv2.CALIB_USE_INTRINSIC_GUESS
    if d_model == 'none':
        calib_flags |= (cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 |
                        cv2.CALIB_FIX_K4 | cv2.CALIB_FIX_K5 | cv2.CALIB_FIX_K6 |
                        cv2.CALIB_FIX_TANGENT_DIST)
    elif d_model == 'simple':
        calib_flags |= (cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_K4 | cv2.CALIB_FIX_K5 | cv2.CALIB_FIX_K6)
    elif d_model in ('rational', 'thinprism', 'tilted'):
        calib_flags |= cv2.CALIB_RATIONAL_MODEL
        if d_model in ('thinprism', 'tilted'):
            calib_flags |= cv2.CALIB_THIN_PRISM_MODEL
        if d_model == 'tilted':
            calib_flags |= cv2.CALIB_TILTED_MODEL

    if d_model != 'fisheye':
        fix_flags = {
            'pixel_ratio': cv2.CALIB_FIX_ASPECT_RATIO, 'f': cv2.CALIB_FIX_FOCAL_LENGTH, 'cx': cv2.CALIB_FIX_PRINCIPAL_POINT,
            'k1': cv2.CALIB_FIX_K1, 'k2': cv2.CALIB_FIX_K2, 'k3': cv2.CALIB_FIX_K3,
            'k4': cv2.CALIB_FIX_K4, 'k5': cv2.CALIB_FIX_K5, 'k6': cv2.CALIB_FIX_K6,
            'p1': cv2.CALIB_FIX_TANGENT_DIST, 's1': cv2.CALIB_FIX_S1_S2_S3_S4, 'tx': cv2.CALIB_FIX_TAUX_TAUY
        }
        for name in fixed & fix_flags.keys():
            calib_flags |= fix_flags[name]

    try:
        # calibrateCamera only takes float32
        board_points = np.asarray(board_points, dtype=np.float32)

        obj_pts_stack = []
        img_pts_stack = []

        for view in views:
            obj, img = view.get_correspondences(board_points)
            obj_pts_stack.append(obj)
            img_pts_stack.append(np.asarray(img, dtype=np.float32).reshape(-1, 1, 2))

        if d_model == 'fisheye':
            # cv2.fisheye has no aspect ratio flag and no std devs
            flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW

            if K is not None:
                flags |= cv2.fisheye.CALIB_USE_INTRINSIC_GUESS

            fix_flags = {
                'f': cv2.fisheye.CALIB_FIX_FOCAL_LENGTH, 'cx': cv2.fisheye.CALIB_FIX_PRINCIPAL_POINT,
                'k1': cv2.fisheye.CALIB_FIX_K1, 'k2': cv2.fisheye.CALIB_FIX_K2,
                'k3': cv2.fisheye.CALIB_FIX_K3, 'k4': cv2.fisheye.CALIB_FIX_K4
            }
            for name in fixed & fix_flags.keys():
                flags |= fix_flags[name]

            _, K_new, D_new, rvecs, tvecs = cv2.fisheye.calibrate(
                objectPoints=[o.reshape(-1, 1, 3).astype(np.float64) for o in obj_pts_stack],
                imagePoints=[i.astype(np.float64) for i in img_pts_stack],
                image_size=tuple(int(v) for v in img_wh),
                K=K.copy() if K is not None else None,
                D=D.reshape(4, 1).copy() if D is not None else None,
                flags=flags,
                criteria=CALIB_CRITERIA
            )

            std_intr = None

            errors = []
            for obj, img, r, t in zip(obj_pts_stack, img_pts_stack, rvecs, tvecs):
                T = compose_transform_matrix(np.asarray(r.ravel()), np.asarray(t.ravel()))

                reproj = project_full(
                    points_world=np.asarray(obj, dtype=np.float64),
                    T_w2c=T,
                    K=np.asarray(K_new),
                    D=np.asarray(D_new.ravel()),
                    distortion_model='fisheye'
                    )

                errors.append(np.linalg.norm(np.asarray(reproj) - img.reshape(-1, 2), axis=-1))

            rms_per_view = np.array([np.sqrt(np.mean(e ** 2)) for e in errors])
            rms = np.sqrt(np.mean(np.concatenate(errors) ** 2))

        else:
            # Without a guess OpenCV refuses boards that are not exactly flat so we give it a flat guess
            if K is None and board_points[:, 2].any():
                flat = [np.array(o * (1, 1, 0), dtype=np.float32) for o in obj_pts_stack]

                K = cv2.calibrateCamera(
                    objectPoints=flat,
                    imagePoints=img_pts_stack,
                    imageSize=img_wh,
                    cameraMatrix=None,
                    distCoeffs=None,
                    flags=calib_flags
                )[1]

                D = np.zeros(len(dist_coeffs_names(d_model)))

                calib_flags |= cv2.CALIB_USE_INTRINSIC_GUESS

            (rms, K_new, D_new, rvecs, tvecs,
             std_intr, _, rms_per_view) = cv2.calibrateCameraExtended(
                objectPoints=obj_pts_stack,
                imagePoints=img_pts_stack,
                imageSize=img_wh,
                cameraMatrix=K.copy() if K is not None else None,
                distCoeffs=D.copy() if D is not None else None,
                flags=calib_flags,
                criteria=CALIB_CRITERIA
            )

        # OpenCV's output shapes can vary
        D_new = np.asarray(D_new, dtype=np.float64).ravel()
        if d_model != 'fisheye':
            D_new = D_new[:len(dist_coeffs_names(d_model))]

        std_intr = np.asarray(std_intr, dtype=np.float64).ravel() if std_intr is not None else None

        # Check for invalid results
        invalid_vals = not (np.isfinite(K_new).all() and np.isfinite(D_new).all())
        negative_K_vals = (K_new < 0).any()
        invalid_central_point = (K_new[:2, 2] >= np.array(img_wh)).any()  # TODO: This can be legit if roi is a crop

        if invalid_vals or negative_K_vals or invalid_central_point:
            return CalibrateCameraResult(
                success=False, error_message="Calibration resulted in an invalid camera matrix.")

        # Sanity checks for lens distortion (fisheye: k1, k2 only)
        absurd_distortion = False
        reason = ''
        d_abs = np.abs(D_new)

        # TODO: Use DistortionModel and act accordingly

        if d_model != 'fisheye' and len(d_abs) >= 4 and (d_abs[2] > 0.5 or d_abs[3] > 0.5):
            # Tangential distortion should always be small for a well-centered lens
            # so |p1| > 0.5 or |p2| > 0.5 is almost certainly wrong
            # TODO: This is not true if the image has been cropped...
            absurd_distortion = True
            reason = "Unplausible tangential distortion (p1, p2)"

        if not absurd_distortion and len(d_abs) >= 2:
            # A k1 or k2 value with an absolute magnitude > 2.0 is extremely rare for non-fisheye lenses
            if d_abs[0] > 1.5 or d_abs[1] > 2.0:
                absurd_distortion = True
                reason = "Unplausible radial distortion (k1, k2)"

        if not absurd_distortion and d_model in ('rational', 'thinprism', 'tilted'):
            # Check higher-order terms for full or rational models
            if len(d_abs) >= 5 and np.any(d_abs[4:8] > 1.5):
                absurd_distortion = True
                reason = "Unplausible higher-order distortion (k3-k6)"

        if (absurd_distortion and d_model in ('standard', 'rational', 'thinprism', 'tilted')
                and not high_orders <= fixed):
            # Retried without the highest radial orders when the fit diverges: k4-k6 for rational, thinprism and
            # tilted (k1-k3 and k4-k6 are numerator and denominator and can cancel out), k3 for standard (views
            # that cover little of the image do not determine it)
            return calibrate_camera(intrinsics, board_points, views, fixed=fixed | high_orders)

        if absurd_distortion:
            error_message = f"Calibration resulted in invalid distortion: {reason}. Values: {D_new.round(4)}"
            return CalibrateCameraResult(success=False, error_message=error_message)

        # looks like some OpenCV versions return std vectors of a different size? idk
        covariance = None

        if std_intr is not None:
            nb_intr_coeffs = 4 + len(D_new)  # 4 K coeffs + number of D coeffs
            std_clean = np.zeros(nb_intr_coeffs, dtype=np.float64)
            std_clean[:min(len(std_intr), nb_intr_coeffs)] = std_intr[:min(len(std_intr), nb_intr_coeffs)]

            # Not estimated (OpenCV says 0)
            names = ['f', 'f', 'cx', 'cy'] + dist_coeffs_names(d_model)
            std_clean[[n in fixed for n in names]] = np.sqrt(Intrinsics.placeholder_variance)

            covariance = intrinsics_covariance_from_opencv(std_clean, K_new)

        # Package results
        rvecs_xp = np.asarray([r.squeeze() for r in rvecs])
        tvecs_xp = np.asarray([t.squeeze() for t in tvecs])

        poses_stack = compose_transform_matrix(rvecs_xp, tvecs_xp)

        return CalibrateCameraResult(
            success=True,
            intrinsics=Intrinsics(K_new, D_new, img_wh, d_model, covariance),
            poses=poses_stack,
            board_points=board_points,
            rms_euclidean=float(rms),
            rms_per_view=np.asarray(rms_per_view, dtype=np.float64).ravel()
        )

    except cv2.error as e:
        error_msg = f"OpenCV Error in calibrateCamera: {e}"
        # logger.warning(error_msg)
        return CalibrateCameraResult(success=False, error_message=error_msg)


def plausible_intrinsics(
        K: np.ndarray,
        K_ref: np.ndarray,
        image_size_wh: np.ndarray,
        max_focal_ratio: float = 2.0,
        max_pp_drift: float = 50.0,
    ) -> Union[bool, np.ndarray]:
    """
    Check an estimated camera matrix/matrices against a reference

    Args:
        - K: Newly estimated camera matrix/matrices, (3, 3) or (C, 3, 3)
        - K_ref: Reference camera matrix/matrices, same shape as K
        - image_size_wh: (width, height), or (C, 2) for a stack of cameras
        - max_focal_ratio: Max allowed ratio between new and reference focal length (in both direction)
        - max_pp_drift: Max allowed principal point drift, in % of the (largest) image side

    Returns:
        True/False, or (C,) bool array for a stack of cameras.
    """

    K = np.asarray(K)
    K_ref = np.asarray(K_ref)
    image_size_wh = np.asarray(image_size_wh)

    single_cam = (K.ndim == 2)

    if single_cam:
        K = K[None]
        K_ref = K_ref[None]
        image_size_wh = image_size_wh[None]

    f_new = (K[:, 0, 0] + K[:, 1, 1]) / 2.0
    f_ref = (K_ref[:, 0, 0] + K_ref[:, 1, 1]) / 2.0

    ratio = f_new / f_ref
    focal_ok = (ratio <= max_focal_ratio) & (ratio >= 1.0 / max_focal_ratio)

    pp_drift = 100 * np.abs(K[:, :2, 2] - K_ref[:, :2, 2]).max(axis=-1) / image_size_wh.max(axis=-1)
    pp_ok = pp_drift <= max_pp_drift

    ok = focal_ok & pp_ok
    return bool(ok[0]) if single_cam else ok


class CoverageMonitor:
    """
    Tracks distribution of detected points.
    Uses an integer grid to track how many frames in the current buffer contribute to a specific region.
    """

    # TODO: Reimplement the old area (non-grid) based monitor, which would still be useful for well behaved lenses

    def __init__(self, image_size: Tuple[int, int], grid_cells: int = 20, gamma: float = 1.0):
        """
        Args:
            image_size: Fixed (width, height) of the images being monitored.
            grid_cells: Number of cells along the larger dimension.
            gamma: Weighting factor for radial distribution.
        """
        self._nb_grid_cells = grid_cells
        self._cells_gamma = gamma
        self._img_size = image_size

        self._grid_shape: Optional[np.ndarray] = None
        self._grid_counts: Optional[np.ndarray] = None
        self._grid_weights: Optional[np.ndarray] = None
        self._reset_grid(self._img_size)

    def __repr__(self) -> str:
        shape = f"{self._grid_shape[0]}x{self._grid_shape[1]}"
        return f"<{self.__class__.__name__} (grid={shape}, coverage={self.coverage_percentage:.1f}%)>"

    def _get_active_cells(self, points2d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Maps (N, 2) points to unique grid cell indices (rows, cols).
        """
        if len(points2d) == 0:
            return np.array([], dtype=int), np.array([], dtype=int)

        # Flatten if batch dim is present
        if points2d.ndim == 3 and points2d.shape[0] == 1:
            points2d = points2d[0]

        valid_mask = ~np.isnan(points2d).any(axis=1)
        detected_points = points2d[valid_mask]

        if len(detected_points) == 0:
            return np.array([], dtype=int), np.array([], dtype=int)

        w, h = self._img_size

        # Grid shape is (h_cells, w_cells)
        grid_h, grid_w = self._grid_shape[0], self._grid_shape[1]

        scale_x = grid_w / w
        scale_y = grid_h / h

        # Convert to integer cell coordinates
        col_indices = (detected_points[:, 0] * scale_x).astype(np.int32).clip(0, grid_w - 1)
        row_indices = (detected_points[:, 1] * scale_y).astype(np.int32).clip(0, grid_h - 1)

        flat_indices = np.ravel_multi_index((row_indices, col_indices), self._grid_shape)
        unique_flat = np.unique(flat_indices)

        rows, cols = np.unravel_index(unique_flat, self._grid_shape)

        return rows, cols

    def cells(self, points: np.ndarray) -> np.ndarray:
        """Flat indices of the grid cells these points fall in."""
        return np.ravel_multi_index(self._get_active_cells(points), self._grid_shape)

    def predict_gain(self, points: np.ndarray) -> float:
        """
        Calculates percentage of weighted area that is currently empty
        (but would be filled by these points).
        """
        rows, cols = self._get_active_cells(points)
        if len(rows) == 0:
            return 0.0

        # Cells that currently have 0 count
        empty_mask = (self._grid_counts[rows, cols] == 0)

        # Sum weights of those cells
        novel_weight = self._grid_weights[rows[empty_mask], cols[empty_mask]].sum()
        total_weight = self._grid_weights.sum()

        return float(novel_weight / total_weight) * 100.0

    def covers_alone(self, points: np.ndarray) -> bool:
        """True if these (already counted) points are the only ones in some cell."""
        rows, cols = self._get_active_cells(points)
        return bool(len(rows) and np.any(self._grid_counts[rows, cols] <= 1))

    def update(self, points: np.ndarray, remove: bool = False):
        """
        Increments or decrements the grid counts based on the points.
        """
        rows, cols = self._get_active_cells(points)
        if len(rows) == 0:
            return

        if not remove:
            self._grid_counts[rows, cols] += 1
        else:
            # Prevent going below zero
            current = self._grid_counts[rows, cols]
            self._grid_counts[rows, cols] = np.maximum(0, current - 1)

    @property
    def coverage_percentage(self) -> float:
        if self._grid_counts is None:
            return 0.0

        # Covered if count > 0
        covered_mask = self._grid_counts > 0
        current_weight = self._grid_weights[covered_mask].sum()
        total_weight = self._grid_weights.sum()

        return float(current_weight / total_weight) * 100.0

    @property
    def grid(self):
        return self._grid_counts

    def _reset_grid(self, image_size):

        w, h = image_size

        self._grid_shape = np.array(
            [self._nb_grid_cells, int(np.round((w / h) * self._nb_grid_cells))],
            dtype=np.int32
        )
        self._grid_counts = np.zeros(self._grid_shape, dtype=np.int32)

        # Precompute radial weights (center is less valuable than corners)
        grid_h, grid_w = self._grid_shape
        ys, xs = np.meshgrid(
            (np.arange(grid_h) + 0.5) / grid_h,
            (np.arange(grid_w) + 0.5) / grid_w,
            indexing='ij'
        )

        # Distance from center
        dist = np.sqrt((xs - 0.5) ** 2 + (ys - 0.5) ** 2)
        max_dist = np.sqrt(0.5 ** 2 + 0.5 ** 2)
        norm_dist = dist / max_dist

        # Simple weighting
        min_weight = 0.5
        self._grid_weights = min_weight + (1 - min_weight) * (norm_dist ** self._cells_gamma)

    def reset(self):
        if self._grid_counts is not None:
            self._grid_counts.fill(0)