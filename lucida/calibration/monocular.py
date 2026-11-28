import logging
from collections import deque
from typing import Union, Optional, Sequence
import cv2
import numpy as np
from scipy import stats
from lucida.geometry.backend import xp
from lucida.core.camera_model import CameraModel
from lucida.calibration.boards import ChessBoard, CharucoBoard
from lucida.calibration.profiles import Profile
from lucida.calibration.calib_commons import (
    solve_pnp, calibrate_camera, plausible_intrinsics, CoverageMonitor, Detection, search_focal
)
from lucida.calibration.covariance import intrinsics_covariance_from_opencv
from lucida.calibration.bundle_adjustment import MAX_UNINVERTIBLE_OBSERVED
from lucida.geometry.projective import undistort_to_norm


DEFAULT_FOV_DEG = 60.0   # if nothing can be estimated
MAX_HFOV_UNREFERENCED_DEG = 150.0   # for non-fisheye models
K3_MIN_SIGMAS = 5.0     # k3 fitted only if it ends that many std devs from zero (standard model)

logger = logging.getLogger(__name__)


class MonocularCalibrationTool:

    def __init__(self,
                 camera: CameraModel,
                 calibration_board: Union['ChessBoard', 'CharucoBoard'],
                 min_samples: Optional[int] = None,
                 max_samples: Optional[int] = None,
                 profile: Optional[Profile] = None
                 ):
        """
        Args:
            camera: The CameraModel instance to be optimised (it is modified in-place)
            calibration_board: The target board definition
            min_samples: Minimum number of frames required to run intrinsics optimisation
            max_samples: Maximum size of the rolling buffer for samples
            profile: Calibration profile (defaults for the above). Defaults to 'generic'
        """

        self.profile = profile if profile is not None else Profile.load('generic')

        self.camera = camera
        self.calibration_board = calibration_board

        self.detector = self.calibration_board.get_detector()

        self.coverage_monitor = CoverageMonitor(grid_cells=20, image_size=self.camera.image_size)

        self._min_new_area = -1.0

        self._min_pts = 6
        self._min_samples = min_samples if min_samples is not None else self.profile.monocular.min_samples
        self._max_samples = max_samples if max_samples is not None else self.profile.monocular.max_samples

        # Snapshot for resetting
        self._initial_intrinsics = self.camera.intrinsics.copy()

        # Object points kept here to reproject quickly
        self._points3d = xp.asarray(self.calibration_board.object_points)

        # Current frame state
        self._current_detection: Optional[Detection] = None
        self._pose_valid: bool = False

        self.last_result_accepted: bool = False
        self.last_focal_search: Optional[dict] = None
        self._seed_K: Optional[np.ndarray] = None

        # Deques to store all samples
        self._image_points_stack: deque = deque(maxlen=self._max_samples)
        self._points_ids_stack: deque = deque(maxlen=self._max_samples)

    def __repr__(self) -> str:
        status = 'Init' if np.isinf(self.intrinsics_rmse_per_view).any() else f'RMS={self.camera.intrinsics.rms:.3f}'
        return (f"<{self.__class__.__name__} "
                f"(cam='{self.camera.name}', samples={self.sample_count}/{self.max_samples}, {status})>")

    def _check_new_rmse(self, rmse_per_view: Sequence[float], p_thresh: float = 0.05, ci_thresh: float = 0.95) -> bool:
        """
        Tests if the new calibration errors are significantly better.
        """
        rmse_new = np.atleast_1d(rmse_per_view)
        rmse_curr = self.intrinsics_rmse_per_view

        # if current is infinite (uninitialised), new is for sure better
        if np.isinf(rmse_curr).any():
            return True

        mean_new, se_new, l_new = np.mean(rmse_new), stats.sem(rmse_new), len(rmse_new)
        mean_prev, se_prev, l_prev = np.mean(rmse_curr), stats.sem(rmse_curr), len(rmse_curr)

        # Cumulative scores: index 0 = new, index 1 = current
        scores = np.zeros(2, dtype=np.uint8)

        # T-test to compare means (accuracy)
        t_stat, p_value = stats.ttest_ind(rmse_new, rmse_curr, equal_var=False)

        if mean_new < mean_prev:
            scores[0] += 1
        else:
            scores[1] += 1

        # If means are significantly different (p < 0.05), take smallest, done
        if p_value < p_thresh:
            return scores[0] > scores[1]

        # Standard error (stability)
        if se_new < se_prev:
            scores[0] += 1
        else:
            scores[1] += 1

        # Confidence interval (consistency)
        ci_new = stats.t.interval(ci_thresh, l_new - 1, loc=mean_new, scale=se_new)
        ci_prev = stats.t.interval(ci_thresh, l_prev - 1, loc=mean_prev, scale=se_prev)

        ci_new_spread = ci_new[1] - ci_new[0]
        ci_prev_spread = ci_prev[1] - ci_prev[0]

        # Check overlap
        overlapping = not (ci_new[1] < ci_prev[0] or ci_prev[1] < ci_new[0])

        if overlapping:
            # If they overlap, pick the tighter spread
            if ci_new_spread < ci_prev_spread:
                scores[0] += 1
            else:
                scores[1] += 1
        else:
            # If they don't overlap, pick the lower upper-bound
            if ci_new[1] < ci_prev[0]:
                scores[0] += 1
            else:
                scores[1] += 1

        return scores[0] > scores[1]

    def register_detection(
            self,
            detection: Union[Detection, np.ndarray],
            min_area: float = 0.1   # % of weighted image area
    ) -> bool:
        """
       Attempts to add a new detection to the calibration stack.

       Returns:
           bool: True if the detection was *accepted* into the calibration stack (improved coverage).
       """

        if isinstance(detection, np.ndarray):
            detection = Detection(detection)

        self._min_new_area = min_area

        if detection.nb_detected < self._min_pts:
            self._pose_valid = False
            return False

        detected_points = detection.detected_points
        detected_ids = detection.detected_ids

        self._current_detection = detection
        self._current_points_ids = detected_ids[np.newaxis, ...]
        self._current_image_points = detected_points[np.newaxis, ...]

        predicted_gain = self.coverage_monitor.predict_gain(detected_points)

        should_add = (self._min_new_area < 0) or (predicted_gain >= self._min_new_area)

        if should_add:

            if len(self._image_points_stack) == self._max_samples:
                oldest_points = self._image_points_stack.popleft()
                self._points_ids_stack.popleft()
                self.coverage_monitor.update(oldest_points[0], remove=True)

            self._image_points_stack.append(self._current_image_points)
            self._points_ids_stack.append(self._current_points_ids)

            self.coverage_monitor.update(detected_points, remove=False)

            return True

        return False

    def compute_intrinsics(self, fix_aspect_ratio: Optional[bool] = None, keep_samples: bool = False) -> bool:
        """
        Runs the calibration optimisation using accumulated samples.

        Args:
            fix_aspect_ratio: Keep fx/fy ratio of current intrinsics (if any)
            keep_samples: Keep accumulated samples afterwards

        Returns True if optimisation ran (even if teh result was rejected),
        last_result_accepted tells whether the camera was updated.
        """

        self.last_result_accepted = False

        if fix_aspect_ratio is None:
            fix_aspect_ratio = self.profile.monocular.fix_aspect_ratio

        if len(self._image_points_stack) < self._min_samples:
            return False

        # Starting points: current intrinsics (if any), focal search (if nothing known).
        # A guess (lens specs, never calibrated) is not necessarily in the right basin, so focal search
        # is tried too and the fit with the lowest RMS is kept (same views so the two RMS compare)
        intr = self.camera.intrinsics
        has_guess = intr.is_set
        bare_guess = has_guess and intr.covariance is None and intr.rms is None
        seed_K = self._search_seed() if bare_guess or not (has_guess or self._initial_intrinsics.is_set) else None

        starts = []
        if has_guess:
            starts.append(dict(K=self.camera.K, D=self.camera.D, fix_aspect_ratio=fix_aspect_ratio))

        if seed_K is not None:
            no_distortion = np.zeros_like(np.asarray(self.camera.D, dtype=np.float64).ravel())
            if has_guess:
                # the guess at f of the search (fx/fy ratio is kept)
                K = np.array(self.camera.K, dtype=np.float64)
                K[[0, 1], [0, 1]] *= 2.0 * seed_K[0, 0] / (K[0, 0] + K[1, 1])
                starts.append(dict(K=K, D=no_distortion, fix_aspect_ratio=fix_aspect_ratio))
            else:
                starts.append(dict(K=seed_K, D=no_distortion))      # fx == fy in the search: ratio left free

        if not starts:
            starts.append({})

        views = dict(
            board=self.calibration_board,
            image_points_samples=self._image_points_stack,
            image_points_ids_samples=self._points_ids_stack,
            image_size_wh=self.camera.image_size,
            distortion_model=self.camera.distortion_model
        )

        calib_results = None
        for start in starts:
            res = calibrate_camera(**views, **start)

            # k3 only kept if the views can determine it. Within a few std devs of zero it fits mostly noise
            # so solve again without it.
            # (Note: OpenCV's std devs assume independent pixel noise, hence the high bar)
            std = res.std_devs_intrinsics
            if (res.success and self.camera.distortion_model == 'standard' and std is not None
                    and 0 < abs(res.D[4]) < K3_MIN_SIGMAS * float(std[8])):

                logger.info(
                    f"[{self.camera.name}] k3 = {res.D[4]:.2f} +- {float(std[8]):.2f} is not determined by "
                    f"the views: solved again without it."
                    )
                res = calibrate_camera(**views, **start, fix_highorder_k=True)

            if calib_results is None or res.rms_euclidean < calib_results.rms_euclidean:
                calib_results = res

        if not calib_results.success:
            logger.warning(f"[{self.camera.name}] Intrinsics calibration failed: {calib_results.error_message}")
            return False

        new_rms_per_view = calib_results.rms_per_view

        update = False

        # if we don't have a valid calibration yet, take it
        if not self.camera.intrinsics.is_set or np.isinf(self.intrinsics_rmse_per_view).any():
            update = True
            logger.info(f"[{self.camera.name}] Computed initial intrinsics.")

        # or if the new result is better
        elif self._check_new_rmse(new_rms_per_view):
            update = True
            logger.info(f"[{self.camera.name}] Updated intrinsics (Better RMSE/Stability).")

        checks = self.profile.sanity_checks

        K_ref = self._initial_intrinsics.K if self._initial_intrinsics.is_set else seed_K

        if update and K_ref is None and self.camera.distortion_model != 'fisheye':
            # Nothing to compare with -> use at least a FOV that the polynomial models can represent
            hfov = float(np.degrees(2 * np.arctan(self.camera.image_size[0] / 2.0 / float(calib_results.K[0, 0]))))

            if not hfov <= MAX_HFOV_UNREFERENCED_DEG:
                logger.warning(
                    f"[{self.camera.name}] Rejected new intrinsics: horizontal FOV {hfov:.0f}° "
                    f"(f = {float(calib_results.K[0, 0]):.0f} px) is beyond what the "
                    f"'{self.camera.distortion_model}' model represents."
                )
                update = False

        if update and K_ref is not None:

            is_plausible = plausible_intrinsics(
                K=calib_results.K,
                K_ref=K_ref,
                image_size_wh=self.camera.image_size,
                max_focal_ratio=checks.max_focal_ratio,
                max_pp_drift=checks.max_pp_drift
            )

            if not is_plausible:
                ref_name = 'reference' if self._initial_intrinsics.is_set else 'focal search'

                logger.warning(
                    f"[{self.camera.name}] Rejected new intrinsics: implausible vs. {ref_name} "
                    f"(f = {float(calib_results.K[0, 0]):.0f} vs {float(np.asarray(K_ref)[0, 0]):.0f} px, "
                    f"max_focal_ratio = {checks.max_focal_ratio}, max_pp_drift = {checks.max_pp_drift}%)."
                )
                update = False

        # Views cant determine the focal length (board too small, not tilted enough?): large std dev
        std_devs = calib_results.std_devs_intrinsics
        if update and checks.max_focal_std > 0 and std_devs is not None and len(std_devs) >= 2:
            focal_std = 100 * float(np.max(std_devs[:2] / np.diag(calib_results.K)[:2]))

            if not focal_std <= checks.max_focal_std:
                logger.warning(
                    f"[{self.camera.name}] Rejected new intrinsics: undetermined focal length "
                    f"(std dev {focal_std:.0f}% > max_focal_std = {checks.max_focal_std}%)."
                )
                update = False

        if update:
            self.last_result_accepted = True

            with self.camera.intrinsics.locked():

                self.camera.intrinsics.K = calib_results.K
                self.camera.intrinsics.D = calib_results.D
                self.camera.intrinsics.rms = float(np.mean(new_rms_per_view))
                self.camera.intrinsics.stats['rms_per_view'] = new_rms_per_view.tolist()

                # Overall calibration quality
                self.camera.intrinsics.rms = float(np.mean(new_rms_per_view))

                if self.profile.monocular.std_inflation > 0 and std_devs is not None:

                    self.camera.intrinsics.covariance = intrinsics_covariance_from_opencv(
                        std_devs=std_devs,
                        K=calib_results.K,
                        inflation=self.profile.monocular.std_inflation
                    )
                    _ = self.camera.intrinsics.std_err  # trigger std update

        # Only in final solve: warning if the model folds over observations (these points cant be undistorted)
        #   Note: folding in corners without observations is generally fine
        if update and not keep_samples:
            pts = np.concatenate([np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in self._image_points_stack])
            pts = pts[np.isfinite(pts).all(axis=1)]

            if len(pts):
                norm = np.asarray(
                    undistort_to_norm(
                        points_dist=pts,
                        K=np.asarray(calib_results.K),
                        D=np.asarray(calib_results.D),
                        distortion_model=self.camera.distortion_model
                    )
                )

                folded = float(np.mean(~np.isfinite(norm).all(axis=-1)))

                if folded > MAX_UNINVERTIBLE_OBSERVED:
                    logger.warning(
                        f"[{self.camera.name}] The distortion model folds over some observations "
                        f"({100 * folded:.1f}% of detected points can't be undistorted). "
                        f"This model is probably not adapted for the lens."
                    )

        if not keep_samples:
            self.clear_samples()

        return True

    def estimate_pose(self) -> bool:
        """Estimates camera pose for the current frame."""

        if self._current_detection is None or not self.camera.intrinsics.is_set:
            self._pose_valid = False
            return False

        points2d_clean = self._current_detection.detected_points
        ids_clean = self._current_detection.detected_ids

        if isinstance(self.calibration_board, CharucoBoard):
            if self.calibration_board.to_opencv().checkCharucoCornersCollinear(ids_clean):
                self._pose_valid = False
                return False

        object_points_subset, _ = self._current_detection.get_correspondences(
            self.calibration_board.object_points
        )

        # Points are (1, N, 2) for solve_pnp's internal CV call
        success, T_b2c, metrics_dict = solve_pnp(
            points3d=object_points_subset,
            points2d=points2d_clean,
            K=self.camera.K,
            D=self.camera.D,
            refine_method='VVS',
            distortion_model=self.camera.distortion_model
        )

        if success:
            with self.camera.extrinsics.locked():
                self.camera.extrinsics.T = T_b2c
                # specific quality for *this* frame's pose
                self.camera.extrinsics.rms = metrics_dict.get('rms_euclidean')
            self._pose_valid = True
            return True

        else:
            self._pose_valid = False
            return False

    def clear_intrinsics(self):
        """Resets intrinsics to the initial state."""
        self.camera.intrinsics = self._initial_intrinsics.copy()

    def reproject(self, *args, **kwargs) -> Optional[xp.ndarray]:
        """
        Reprojects the calibration board points onto the current frame.
        """
        if not self.camera.intrinsics.is_set or not self._pose_valid:
            return None

        # CameraModel.project takes world points, but in monocular pose estimation world frame = board frame
        proj_points = self.camera.project(self._points3d)   # so these are just the object points

        return proj_points

    def _buffered_views(self):

        board_points = np.asarray(self.calibration_board.object_points, dtype=np.float64)
        obj = []
        img = []

        for pts, ids in zip(self._image_points_stack, self._points_ids_stack):
            p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
            i = np.asarray(ids).ravel().astype(np.int64)

            keep = np.isfinite(p).all(axis=1)

            if keep.sum() >= self._min_pts:
                obj.append(board_points[i[keep]])
                img.append(p[keep])

        return obj, img

    def _search_seed(self) -> Optional[np.ndarray]:
        """
        Starting K, from the focal search.
        """

        if self._seed_K is None:
            obj, img = self._buffered_views()
            r = search_focal(obj, img, self.camera.image_size) if obj else None

            if r is None or not r['informative']:
                return None

            w, h = self.camera.image_size
            f = r['f']

            self._seed_K = np.array([[f, 0.0, (w - 1) / 2.0], [0.0, f, (h - 1) / 2.0], [0.0, 0.0, 1.0]])

            logger.info(f"[{self.camera.name}] No starting intrinsics: starting from the focal search, f = {f:.0f} px.")

        return self._seed_K

    def check_focal_guess(self) -> Optional[str]:
        """
        For a camera that keeps a starting guess (e.g. from lens specs: no covariance, no rms),
        compare the focal length with the focal search on the buffered views.

        Returns 'kept', 'replaced', or None (no usable search).
        """

        obj, img = self._buffered_views()

        r = search_focal(obj, img, self.camera.image_size) if obj else None
        self.last_focal_search = r

        if r is None or not r['informative']:
            return None

        K = np.array(self.camera.K, dtype=np.float64)
        f_guess = 0.5 * (K[0, 0] + K[1, 1])
        lo, hi = r['f_range'][0], (r['f_range'][1] if r['bounded_above'] else np.inf)

        verdict = 'kept'
        if not lo <= f_guess <= hi:
            logger.warning(
                f"[{self.camera.name}] The starting focal length ({f_guess:.0f} px) does not fit the board "
                f"views (they fit {lo:.0f} to " + (f"{hi:.0f} px" if np.isfinite(hi) else "any longer focal")
                + f", best {r['f']:.0f} px): check the lens specs (focal length, pixel pitch, extension). "
                f"Starting from {r['f']:.0f} px instead."
            )

            K[0, 0] *= r['f'] / f_guess
            K[1, 1] *= r['f'] / f_guess

            verdict = 'replaced'

        with self.camera.intrinsics.locked():
            self.camera.intrinsics.K = K
            self.camera.intrinsics.stats['focal_range_min'] = float(r['f_range'][0])

            if r['bounded_above']:
                self.camera.intrinsics.stats['focal_range_max'] = float(r['f_range'][1])

        return verdict

    def fallback_intrinsics(self, allow_default: bool = True) -> Optional[str]:
        """
        A rough untrusted estimate from the buffered views, for when compute_intrinsics() gives nothing usable:

            - Focal length that best reprojects the board, principal point at image centre, no distortion.
                With near-orthographic views (long lenses) the views only bound the focal from below,
                so the minimum of a flat curve is used.

            - Otherwise, if no view can be used or the search has no usable minimum (and allow_default = True),
                returns a 60° horizontal FOV, no distortion.

        This estimate has no covariance, so the extrinsics pass re-estimates the intrinsics instead
        of using them as a prior. Samples are kept. The search result is kept in last_focal_search.

        Returns which was used ('focal_search', 'default_fov') or None (camera unchanged).
        """

        w, h = self.camera.image_size
        centre = ((w - 1) / 2.0, (h - 1) / 2.0)
        f_default = (w / 2.0) / np.tan(np.radians(DEFAULT_FOV_DEG / 2.0))

        obj, img = self._buffered_views()

        chosen = None
        self.last_focal_search = search_focal(obj, img, (w, h)) if obj else None

        if self.last_focal_search is not None and self.last_focal_search['informative']:

            r = self.last_focal_search
            f = r['f']

            chosen = (
                'focal_search',
                np.array([[f, 0.0, centre[0]], [0.0, f, centre[1]], [0.0, 0.0, 1.0]]),
                np.zeros(5)
            )

            hfov = np.degrees(2 * np.arctan(w / 2.0 / f))
            lo_fov = np.degrees(2 * np.arctan(w / 2.0 / r['f_range'][0]))

            logger.info(
                f"[{self.camera.name}] Focal search: f = {f:.0f} px ({hfov:.1f}°), "
                + (f"between {r['f_range'][0]:.0f} and {r['f_range'][1]:.0f} px" if r['bounded_above']
                   else f"at least {r['f_range'][0]:.0f} px (field of view {lo_fov:.1f}° or less): "
                        f"near-orthographic views: focal length only bounded from below")
                + f" ({r['rms']:.2f} px)."
            )

        if chosen is None and allow_default:
            chosen = ('default_fov', np.array([[f_default, 0.0, centre[0]], [0.0, f_default, centre[1]],
                                               [0.0, 0.0, 1.0]]), np.zeros(5))
        if chosen is None:
            return None

        name, K, D = chosen
        n_coeffs = len(np.asarray(self.camera.D).ravel()) if self.camera.intrinsics.is_set else None

        if n_coeffs is not None and n_coeffs != 5:
            D = np.pad(D, (0, max(0, n_coeffs - 5)))[:n_coeffs]

        with self.camera.intrinsics.locked():
            self.camera.intrinsics.K = K
            self.camera.intrinsics.D = D
            self.camera.intrinsics.covariance = None
            self.camera.intrinsics.stats.clear()    # No rms or std devs (they would describe a rejected solve)

            if name == 'focal_search':
                # All focals that work with the views:
                #   - The multiview plausibility guard will measure against this range (rather than the single value)
                #   - Removed once the extrinsics pass has refined the intrinsics
                r = self.last_focal_search
                self.camera.intrinsics.stats['focal_range_min'] = float(r['f_range'][0])
                if r['bounded_above']:
                    self.camera.intrinsics.stats['focal_range_max'] = float(r['f_range'][1])

        logger.warning(
            f"[{self.camera.name}] Using fallback intrinsics ({name}): f = {K[0, 0]:.0f} px, "
            f"k = {np.round(D[:2], 3).tolist()}. Not trusted. Extrinsics pass will re-estimate them."
        )

        return name

    def clear_samples(self):
        self.coverage_monitor.reset()
        self._image_points_stack.clear()
        self._points_ids_stack.clear()

    @property
    def sample_count(self) -> int:
        """Number of frames accepted for calibration."""
        return len(self._image_points_stack)

    @property
    def initial_intrinsics(self):
        """
        Intrinsics as when this tool was instantiated
        (reference for the plausibility guard)
        """
        return self._initial_intrinsics

    @property
    def min_samples(self):
        return self._min_samples

    @property
    def max_samples(self):
        return self._max_samples

    @property
    def current_coverage(self) -> float:
        """Percentage of the view covered by calibration samples (0 - 100)."""
        return self.coverage_monitor.coverage_percentage

    @property
    def coverage_grid(self) -> np.ndarray:
        """
        The raw accumulation grid for visualisation.
        Returns: (height, width) integer array
        """
        return self.coverage_monitor.grid

    ## TODO: Decide whether these are needed

    @property
    def pose_valid(self) -> bool:
        return self._pose_valid

    @property
    def pose_rmse(self) -> float:
        """RMSE for the pose estimation in the current frame."""
        if not self._pose_valid:
            return np.nan
        return self.camera.extrinsics.rms or np.nan

    @property
    def intrinsics_rmse_per_view(self) -> np.ndarray:
        """RMSE per view from the last intrinsics optimisation."""
        val = self.camera.intrinsics.stats.get('rms_per_view')
        if val is None:
            return np.atleast_1d([np.inf])
        return np.atleast_1d(val)