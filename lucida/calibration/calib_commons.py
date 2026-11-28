from typing import TYPE_CHECKING, Tuple, Optional, Literal, Union, Sequence
from dataclasses import dataclass, field
import cv2
import numpy as np
from lucida.geometry.backend import xp, ArrayLike
from lucida.geometry import (
    project_full, reprojection_metrics, compose_transform_matrix, transform_points, rotation_matrix,
    rotation_vector, flip_rotation_180, undistort_points
)
from lucida.calibration.boards import ChessBoard, CharucoBoard
from lucida.core.commons import dist_coeffs_names
from lucida.core.intrinsics import Intrinsics

if TYPE_CHECKING:
    from lucida.core.commons import DistortionModel


@dataclass
class Detection:
    image_points: np.ndarray  # (N, 2) with NaN for undetected points
    valid: bool = True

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

    K: Optional[np.ndarray] = None
    D: Optional[np.ndarray] = None
    poses: Optional[np.ndarray] = None  # Transform matrices (N, 4, 4)

    rms_euclidean: float = np.inf
    rms_per_view: Optional[np.ndarray] = field(default=None, repr=False)

    std_devs_intrinsics: Optional[np.ndarray] = None

    error_message: str = ""


def _opencv_PnP(
        points3d: np.ndarray,
        points2d: np.ndarray,
        K: np.ndarray,
        D: np.ndarray,
        mode: Literal['IPPE', 'SQPNP', 'Iterative']
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Wrapper for OpenCV PnP solvers.
    Returns:
        Tuple of (rvec, tvec) as numpy arrays, or (None, None).
    """
    flags = {
        'sqpnp': cv2.SOLVEPNP_SQPNP,
        'iterative': cv2.SOLVEPNP_ITERATIVE,
        'ippe': cv2.SOLVEPNP_IPPE
    }

    def _in_front(points3d, rvec, tvec):
        T = compose_transform_matrix(xp.asarray(rvec).ravel(), xp.asarray(tvec).ravel())
        depths = transform_points(xp.asarray(points3d).reshape(-1, 3), T)[:, 2]
        return bool(xp.median(depths) > 0)

    if mode.lower() == 'iterative':
        try:
            success, r, t, _ = cv2.solvePnPGeneric(points3d, points2d, K, D, flags=flags[mode.lower()])
            if success and len(t) > 0:
                if _in_front(points3d, r[0], t[0]):
                    return r[0], t[0]
        except cv2.error:
            pass

    if mode.lower() in ['sqpnp', 'ippe']:
        try:
            nb, rvecs, tvecs, errs = cv2.solvePnPGeneric(points3d, points2d, K, D, flags=flags[mode.lower()])
            if nb > 0:
                solutions = [{'rvec': r, 'tvec': t, 'error': e[0]} for r, t, e in zip(rvecs, tvecs, errs)
                             if _in_front(points3d, r, t)]
                if solutions:
                    best_solution = min(solutions, key=lambda x: x['error'])
                    return best_solution['rvec'], best_solution['tvec']
        except cv2.error:
            pass

    return None, None


# solve_pnp outliers = reproj error above both:
PNP_OUTLIER_MIN_PX = 5.0        #  this many px
PNP_OUTLIER_MEDIAN_FACTOR = 5.0 # this x mdeian
PNP_OUTLIER_MAX_ROUNDS = 3


def _pnp_point_errors(points3d, points2d, rvec, tvec, K, D, model) -> np.ndarray:
    """
    Per-point reprojection error (px), inf for points that do not project.
    """
    T = compose_transform_matrix(xp.asarray(rvec).squeeze(), xp.asarray(tvec).squeeze())
    reproj = np.asarray(project_full(xp.asarray(points3d), T, xp.asarray(K), xp.asarray(D), model), dtype=np.float64)
    errors = np.linalg.norm(reproj - points2d, axis=-1)
    return np.where(np.isfinite(errors), errors, np.inf)


def _solve_pnp_once(points3d, points2d, K, D, model, test_planar_ambiguity: bool):
    """
    IPPE, then SQPNP, then iterative, + planar flip test.
    """

    rvec, tvec = _opencv_PnP(points3d, points2d, K, D, 'IPPE')
    if rvec is None:
        rvec, tvec = _opencv_PnP(points3d, points2d, K, D, 'SQPNP')
        if rvec is None:
            rvec, tvec = _opencv_PnP(points3d, points2d, K, D, 'Iterative')
    if rvec is None:
        return None

    if test_planar_ambiguity:
        # tvec doesn't change during the flip (rotation around object origin)
        rvec_xp = xp.asarray(rvec).squeeze()
        rvec_flip = np.asarray(rotation_vector(flip_rotation_180(rotation_matrix(rvec_xp))))

        err_init = _pnp_point_errors(points3d, points2d, rvec, tvec, K, D, model)
        err_flip = _pnp_point_errors(points3d, points2d, rvec_flip, tvec, K, D, model)

        # Flipped pose must keep as many points in view
        valid_init, valid_flip = np.isfinite(err_init), np.isfinite(err_flip)
        if valid_flip.sum() >= valid_init.sum() and valid_flip.any():

            rms_init = np.sqrt(np.mean(err_init[valid_init] ** 2)) if valid_init.any() else np.inf
            rms_flip = np.sqrt(np.mean(err_flip[valid_flip] ** 2))

            if rms_flip < rms_init:
                rvec = rvec_flip.reshape(np.shape(rvec))

    return rvec, tvec


def solve_pnp(
        points3d: ArrayLike,
        points2d: ArrayLike,
        K: Optional[ArrayLike],
        D: Optional[ArrayLike],
        refine_method: Optional[Literal['VVS', 'LM', 'none']] = None,
        test_planar_ambiguity: bool = True,
        reject_outliers: bool = True,
        distortion_model: Union['DistortionModel', str] = 'standard'
    ) -> Tuple[bool, Optional[xp.ndarray], Optional[dict]]:
    """
    A robust wrapper for solvePnP.

    Args:
        test_planar_ambiguity: True: Test a 180-degree flipped rotation (for planar targets ambiguity)
        reject_outliers: True: Points too incorrect are excluded and pose is solved again
                                (keeps at least half the points)

    Returns: Plausible 4x4 pose matrix, metrics over the inliers ('inliers' mask and 'nb_outliers').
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
        points2d = np.asarray(undistort_points(xp.asarray(points2d, dtype=xp.float64), xp.asarray(K, dtype=xp.float64),
                                               xp.asarray(D, dtype=xp.float64), 'fisheye'), dtype=np.float64)
        usable = np.isfinite(points2d).all(axis=1)
        if usable.sum() < 4:
            return False, None, None

        points3d, points2d, D, model = points3d[usable], points2d[usable], np.zeros(5, dtype=np.float64), 'standard'

    n = len(points3d)

    solution = _solve_pnp_once(points3d, points2d, K, D, model, test_planar_ambiguity)
    if solution is None:
        return False, None, None
    best_rvec, best_tvec = solution

    # Outlier rejection
    inliers = np.ones(n, dtype=bool)
    if reject_outliers:
        min_inliers = max(4, int(np.ceil(0.5 * n)))
        for _ in range(PNP_OUTLIER_MAX_ROUNDS):
            errors = _pnp_point_errors(points3d, points2d, best_rvec, best_tvec, K, D, model)
            reference = errors[inliers & np.isfinite(errors)]
            if reference.size == 0:
                break
            new_inliers = errors <= max(PNP_OUTLIER_MIN_PX, PNP_OUTLIER_MEDIAN_FACTOR * float(np.median(reference)))
            if new_inliers.sum() < min_inliers or np.array_equal(new_inliers, inliers):
                break
            solution = _solve_pnp_once(points3d[new_inliers], points2d[new_inliers], K, D, model, test_planar_ambiguity)
            if solution is None:
                break
            best_rvec, best_tvec = solution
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

    T_final = compose_transform_matrix(xp.asarray(best_rvec).squeeze(), xp.asarray(best_tvec).squeeze())
    final_reproj = project_full(xp.asarray(obj_all[inliers_all]), T_final, xp.asarray(K), xp.asarray(D_all),
                                distortion_model)

    metrics_dict_final = reprojection_metrics(xp.asarray(img_all[inliers_all]), final_reproj)
    metrics_dict_final['inliers'] = inliers_all
    metrics_dict_final['nb_outliers'] = int(len(obj_all) - inliers_all.sum())

    return True, T_final, metrics_dict_final


CALIB_CRITERIA = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-10)

FOCAL_SEARCH_FOVS = np.geomspace(0.5, 170.0, 60)   # horizontal FOVs tried (degrees)
FOCAL_SEARCH_CENTRAL = 0.5                         # keep points within this fraction of the half diagonal
FOCAL_SEARCH_TOLERANCE = 0.1                       # relative RMS slack defining 'f_range'
FOCAL_SEARCH_ABS_SLACK = 0.05                      # absolute RMS slack (px) added on top


def search_focal(
        object_points: Sequence[ArrayLike],
        image_points: Sequence[ArrayLike],
        image_size_wh: Sequence[int],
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
        f, rms:         best focal (px) and its RMS
        f_range:        (min, max) focals within tolerance of the best
        bounded_above:  False if f_range reaches the longest focal tried
        informative:    False if the minimum sits at an end of the grid (-> don't trust 'f')
        curve:          (n, 2) array of (f, rms)
    """

    w, h = int(image_size_wh[0]), int(image_size_wh[1])
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    radius = central * np.hypot(w / 2.0, h / 2.0)

    central_views = []
    full_views = []

    for obj, img in zip(object_points, image_points):

        obj = np.asarray(obj, dtype=np.float64).reshape(-1, 3)
        img = np.asarray(img, dtype=np.float64).reshape(-1, 2)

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
        K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])
        sq_sum, n_pts = 0.0, 0

        for obj, img in views:
            # No outlier rejection: at a wrong focal everything should fit badly, rejecting would flatten the curve
            ok, _, m = solve_pnp(obj, img, K, no_dist, refine_method='LM', reject_outliers=False)
            if ok:
                sq_sum += float(m['rms']) ** 2 * len(img)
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

    return {
        'f': f_best,
        'rms': rms_best,
        'f_range': (float(within.min()), float(within.max())),
        'bounded_above': bool(within.max() < focals[-1]),
        'informative': 0 < i < len(focals) - 1,
        'curve': np.column_stack([focals, rms]),
    }


def calibrate_camera(
        board: Union['ChessBoard', 'CharucoBoard'],
        image_points_samples: Sequence[np.ndarray],
        image_points_ids_samples: Sequence[np.ndarray],
        image_size_wh: Sequence[int],
        K: Optional[ArrayLike] = None,
        D: Optional[ArrayLike] = None,
        distortion_model: Union['DistortionModel', str] = 'standard',
        fix_aspect_ratio: bool = False,
        fix_highorder_k: bool = False
    ) -> CalibrateCameraResult:
    """
    A convenience wrapper for OpenCV's camera calibration functions.

    fix_highorder_k: keep the highest radial orders at their starting values (0 without a guess): k3 for the
                     standard model, k4-k6 for the rational family. A fit with implausible distortion is retried
    """

    # OpenCV needs numpy no matter what
    K = np.asarray(K) if K is not None else None
    D = np.asarray(D) if D is not None else None

    # Sanitize inputs for calibrateCamera:
    # Unlike solvePnP, calibrateCamera strictly expects a list of (N, 2) or (N, 1, 2)
    # The inputs here are assumed to be "cleaned" (no NaNs) based on the ids passed in.
    clean_points = []
    clean_ids = []

    for pts in image_points_samples:
        p = np.asarray(pts)
        # If it's a batch of 1, squeeze to valid OpenCV view format
        if p.ndim == 3 and p.shape[0] == 1:
            p = p[0]
        clean_points.append(p)

    for ids in image_points_ids_samples:
        i = np.asarray(ids)
        if i.ndim == 2 and i.shape[0] == 1:
            i = i[0]
        clean_ids.append(i)

    # Build calibration flags
    calib_flags = 0
    if K is not None and D is not None:
        calib_flags |= cv2.CALIB_USE_INTRINSIC_GUESS
        if fix_aspect_ratio:
            calib_flags |= cv2.CALIB_FIX_ASPECT_RATIO
    if distortion_model == 'none':
        calib_flags |= (cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 |
                        cv2.CALIB_FIX_K4 | cv2.CALIB_FIX_K5 | cv2.CALIB_FIX_K6 |
                        cv2.CALIB_FIX_TANGENT_DIST)
    elif distortion_model == 'simple' or (distortion_model == 'standard' and fix_highorder_k):
        calib_flags |= (cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_K4 | cv2.CALIB_FIX_K5 | cv2.CALIB_FIX_K6)
    elif distortion_model in ('rational', 'thinprism', 'tilted'):
        calib_flags |= cv2.CALIB_RATIONAL_MODEL
        if distortion_model in ('thinprism', 'tilted'):
            calib_flags |= cv2.CALIB_THIN_PRISM_MODEL
        if distortion_model == 'tilted':
            calib_flags |= cv2.CALIB_TILTED_MODEL
        if fix_highorder_k:
            calib_flags |= cv2.CALIB_FIX_K4 | cv2.CALIB_FIX_K5 | cv2.CALIB_FIX_K6

    if D is not None and distortion_model != 'fisheye':
        D = np.pad(D.ravel(), (0, max(0, len(dist_coeffs_names(distortion_model)) - D.size)))

    try:
        # calibrateCamera only takes float32
        board_points = np.asarray(board.object_points, dtype=np.float32)
        object_points_stack = [board_points[np.asarray(ids, dtype=np.int64).ravel()] for ids in clean_ids]
        image_points_stack = [np.asarray(p, dtype=np.float32).reshape(-1, 1, 2) for p in clean_points]

        for obj, img in zip(object_points_stack, image_points_stack):
            if len(obj) != len(img):
                return CalibrateCameraResult(
                    success=False,
                    error_message=f"A view has {len(img)} image points for {len(obj)} point ids."
                )

        if distortion_model == 'fisheye':
            # cv2.fisheye has no aspect ratio flag and no std devs
            guess = K is not None and D is not None

            flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW

            if guess:
                flags |= cv2.fisheye.CALIB_USE_INTRINSIC_GUESS

            _, K_new, D_new, rvecs, tvecs = cv2.fisheye.calibrate(
                objectPoints=[o.reshape(-1, 1, 3).astype(np.float64) for o in object_points_stack],
                imagePoints=[i.astype(np.float64) for i in image_points_stack],
                image_size=tuple(int(v) for v in image_size_wh),
                K=K.astype(np.float64).copy() if guess else None,
                D=np.resize(D.astype(np.float64).ravel(), 4).reshape(4, 1) if guess else None,
                flags=flags,
                criteria=CALIB_CRITERIA
            )

            std_intr = None

            errors = []
            for obj, img, r, t in zip(object_points_stack, image_points_stack, rvecs, tvecs):
                T = compose_transform_matrix(xp.asarray(r.ravel()), xp.asarray(t.ravel()))

                reproj = project_full(
                    points_world=xp.asarray(obj, dtype=xp.float64),
                    T_w2c=T,
                    K=xp.asarray(K_new),
                    D=xp.asarray(D_new.ravel()),
                    distortion_model='fisheye'
                    )

                errors.append(np.linalg.norm(np.asarray(reproj) - img.reshape(-1, 2), axis=-1))

            pve_opencv = np.array([np.sqrt(np.mean(e ** 2)) for e in errors]) / np.sqrt(2.0)
            component_rms = np.sqrt(np.mean(np.concatenate(errors) ** 2)) / np.sqrt(2.0)

        else:
            (component_rms, K_new, D_new, rvecs, tvecs,
             std_intr, _, pve_opencv) = cv2.calibrateCameraExtended(
                objectPoints=object_points_stack,
                imagePoints=image_points_stack,
                imageSize=image_size_wh,
                cameraMatrix=K.copy() if K is not None else None,
                distCoeffs=D.copy() if D is not None else None,
                flags=calib_flags,
                criteria=CALIB_CRITERIA
            )

        # OpenCV's output shapes can vary
        D_new = np.asarray(D_new, dtype=np.float64).ravel()
        if distortion_model != 'fisheye':
            D_new = D_new[:len(dist_coeffs_names(distortion_model))]

        std_intr = np.asarray(std_intr, dtype=np.float64).ravel() if std_intr is not None else None

        # Check for invalid results
        invalid_vals = not (np.isfinite(K_new).all() and np.isfinite(D_new).all())
        negative_K_vals = (K_new < 0).any()
        invalid_central_point = (K_new[:2, 2] >= np.array(image_size_wh)).any()  # TODO: This can be legit if roi is a crop

        if invalid_vals or negative_K_vals or invalid_central_point:
            return CalibrateCameraResult(
                success=False, error_message="Calibration resulted in an invalid camera matrix.")

        # Sanity checks for lens distortion (fisheye: k1, k2 only)
        absurd_distortion = False
        reason = ''
        d_abs = np.abs(D_new)

        # TODO: Use DistortionModel and act accordingly

        if distortion_model != 'fisheye' and len(d_abs) >= 4 and (d_abs[2] > 0.5 or d_abs[3] > 0.5):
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

        if not absurd_distortion and distortion_model in ('rational', 'thinprism', 'tilted'):
            # Check higher-order terms for full or rational models
            if len(d_abs) >= 5 and np.any(d_abs[4:8] > 1.5):
                absurd_distortion = True
                reason = "Unplausible higher-order distortion (k3-k6)"

        if (absurd_distortion and distortion_model in ('standard', 'rational', 'thinprism', 'tilted')
                and not fix_highorder_k):
            # Retried without the highest radial orders when the fit diverges: k4-k6 for rational, thinprism and
            # tilted (k1-k3 and k4-k6 are numerator and denominator and can cancel out), k3 for standard (views
            # that cover little of the image do not determine it)
            return calibrate_camera(
                board=board,
                image_points_samples=image_points_samples,
                image_points_ids_samples=image_points_ids_samples,
                image_size_wh=image_size_wh,
                K=K, D=D,
                distortion_model=distortion_model,
                fix_aspect_ratio=fix_aspect_ratio,
                fix_highorder_k=True
            )

        if absurd_distortion:
            error_message = f"Calibration resulted in invalid distortion: {reason}. Values: {D_new.round(4)}"
            return CalibrateCameraResult(success=False, error_message=error_message)

        # looks like some OpenCV versions return std vectors of a different size? idk
        std_clean = None

        if std_intr is not None:
            nb_intr_coeffs = 4 + len(D_new)  # 4 K coeffs + number of D coeffs
            std_clean = np.zeros(nb_intr_coeffs, dtype=np.float64)
            std_clean[:min(len(std_intr), nb_intr_coeffs)] = std_intr[:min(len(std_intr), nb_intr_coeffs)]

            if fix_highorder_k:
                # not estimated
                fixed = slice(8, 9) if distortion_model == 'standard' else slice(9, 12)     # k3, or k4-k6
                std_clean[fixed] = np.sqrt(Intrinsics.placeholder_variance)

            std_clean = xp.asarray(std_clean)

        # Error conversion:
        # OpenCV returns the Component RMS (divides by 2N), but we want the Euclidean RMS (divides by N)
        # So: RMS_euclidean = RMS_component * sqrt(2)

        rms_euclidean = component_rms * np.sqrt(2.0)
        rms_euclidean_per_view = np.asarray(pve_opencv).ravel() * np.sqrt(2.0)

        # Package results
        rvecs_xp = xp.asarray([r.squeeze() for r in rvecs])
        tvecs_xp = xp.asarray([t.squeeze() for t in tvecs])

        poses_stack = compose_transform_matrix(rvecs_xp, tvecs_xp)

        return CalibrateCameraResult(
            success=True,
            K=K_new.squeeze(),
            D=D_new,
            poses=poses_stack,
            rms_euclidean=rms_euclidean,
            rms_per_view=rms_euclidean_per_view,
            std_devs_intrinsics=std_clean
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