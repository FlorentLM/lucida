import logging
from collections import deque
from typing import Union, Optional, Sequence
import cv2
import numpy as np
from scipy import stats
from lucida.geometry.backend import xp
from lucida.core.camera_model import CameraModel
from lucida.calibration.boards import ChessBoard, CharucoBoard
from lucida.calibration.detectors import ChessboardDetector, CharucoDetector
from lucida.calibration.calib_commons import solve_pnp, calibrate_camera, plausible_intrinsics, CoverageMonitor, Detection
from lucida.calibration.profiles import Profile
from lucida.calibration.covariance import intrinsics_covariance_from_opencv
from lucida.calibration.bundle_adjustment import MAX_UNINVERTIBLE_OBSERVED
from lucida.geometry.projective import undistort_to_norm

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

        if type(self.calibration_board) == CharucoBoard:
            self.detector = CharucoDetector(self.calibration_board)
        elif type(self.calibration_board) == ChessBoard:
            self.detector = ChessboardDetector(self.calibration_board)
        else:
            raise AttributeError('Unknown board type!')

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
            min_area=0.1  # 10% of a grid cell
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
        """

        if fix_aspect_ratio is None:
            fix_aspect_ratio = self.profile.monocular.fix_aspect_ratio

        if len(self._image_points_stack) < self._min_samples:
            return False

        calib_results = calibrate_camera(
            board=self.calibration_board,
            image_points_samples=self._image_points_stack,
            image_points_ids_samples=self._points_ids_stack,
            image_size_wh=self.camera.image_size,
            K=self.camera.K if self.camera.intrinsics.is_set else None,
            D=self.camera.D if self.camera.intrinsics.is_set else None,
            distortion_model=self.camera.distortion_model,
            fix_aspect_ratio=fix_aspect_ratio and self.camera.intrinsics.is_set
        )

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

        if update and self._initial_intrinsics.is_set:
        checks = self.profile.sanity_checks


            is_plausible = plausible_intrinsics(
                K=calib_results.K,
                K_ref=self._initial_intrinsics.K,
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

        if type(self.calibration_board) == CharucoBoard:
            if cv2.aruco.testCharucoCornersCollinear(self.calibration_board.to_opencv(), ids_clean):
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
            refine_method='VVS'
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

    def clear_samples(self):
        self.coverage_monitor.reset()
        self._image_points_stack.clear()
        self._points_ids_stack.clear()

    @property
    def sample_count(self) -> int:
        """Number of frames accepted for calibration."""
        return len(self._image_points_stack)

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