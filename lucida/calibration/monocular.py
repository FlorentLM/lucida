import logging
from collections import deque
from typing import Union, Optional, Tuple, Sequence
import cv2
import numpy as np
from scipy import stats
from lucida.geometry.backend import xp, ArrayLike
from lucida.core.model import CameraModel
from lucida.calibration.boards import ChessBoard, CharucoBoard
from lucida.calibration.detectors import ChessboardDetector, CharucoDetector, CoverageMonitor
from lucida.calibration.solvers import solve_pnp, calibrate_camera


logger = logging.getLogger(__name__)


class MonocularCalibrationTool:

    def __init__(self,
                 camera: CameraModel,
                 calibration_board: Union['ChessBoard', 'CharucoBoard'],
                 min_samples: int = 15,
                 max_samples: int = 100
                 ):
        """
        Args:
            camera: The CameraModel instance to be optimised (it is modified in-place)
            calibration_board: The target board definition
            min_samples: Minimum number of frames required to run intrinsics optimisation
            max_samples: Maximum size of the rolling buffer for samples
        """

        self.camera = camera
        self.calibration_board = calibration_board

        if isinstance(calibration_board, ChessBoard) and not isinstance(calibration_board, CharucoBoard):
            self.detector = ChessboardDetector(self.calibration_board)
        else:
            self.detector = CharucoDetector(self.calibration_board)

        self.coverage_monitor = CoverageMonitor(grid_cells=20)
        self._min_new_area = -1.0

        self._min_pts = 6
        self._min_samples = min_samples
        self._max_samples = max_samples

        # Snapshot for resetting (deep copy to ensure we don't modify this backup)
        self._initial_intrinsics = self.camera.intrinsics.copy()

        # Keep the object points here to reproject quickly
        self._points3d = xp.concatenate([np.asarray(self.calibration_board.object_points),
                                         np.asarray(self.calibration_board.corner_points)])

        # Current frame state
        self._points2d: Optional[np.ndarray] = None
        self._points_ids: Optional[np.ndarray] = None
        self._pose_valid: bool = False

        # Deques to store all samples
        self._points2d_stack: deque = deque(maxlen=self._max_samples)
        self._points_ids_stack: deque = deque(maxlen=self._max_samples)

    def __repr__(self) -> str:
        cam_name = self.camera.name
        samples = len(self._points2d_stack)
        status = "Init" if np.isinf(
            self.intrinsics_rmse_per_view).any() else f"RMS={self.camera.intrinsics.rms:.3f}"
        return f"<{self.__class__.__name__} (cam='{cam_name}', samples={samples}/{self._max_samples}, {status})>"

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

    @property
    def _has_initial_guess(self) -> bool:
        # Simple heuristic: if fx > 1.0 it is probably initialised
        return self.camera.fx > 1.0

    @property
    def detection(self) -> Tuple[np.ndarray, np.ndarray]:
        """Returns the raw points and IDs from the detector for the current frame."""
        return self._points2d, self._points_ids # TODO: Maybe always return the fixed shape array with nans for undetected

    @property
    def has_detection(self) -> bool:
        return self._points2d is not None and len(self._points2d) >= self._min_pts

    @property
    def pose_valid(self) -> bool:
        return self._pose_valid

    @property
    def points_count(self) -> int:
        return self._points2d.shape[0] if self._points2d is not None else 0

    @property
    def current_coverage(self) -> float:
        return self.coverage_monitor.coverage_percentage

    @property
    def sample_count(self) -> int:
        return len(self._points2d_stack)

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

    def process_frame(
            self,
            frame: ArrayLike,
            min_area = 0.1 # 10% of a grid cell
        ) -> bool:
        """
        Runs the detector on the frame and updates internal state.
        """

        frame = np.asarray(frame)
        h, w = frame.shape[:2]

        # passing K and D (if we have them) helps Charuco refinement (ignored for Chessboards)
        self._points2d, self._points_ids = self.detector.detect(
            frame=frame,
            K=self.camera.K if self._has_initial_guess else None,
            D=self.camera.D if self._has_initial_guess else None,
            refine_markers=True,
            refine_points=True
        )

        # Invalidate pose until recomputed
        self._pose_valid = False

        if self._points2d is None:
            return False

        self._min_new_area = min_area

        # Check if this frame brings new coverage
        predicted_gain = self.coverage_monitor.predict_gain(self._points2d, (h, w))

        # Decide if we keep it
        should_add = (self._min_new_area < 0) or (predicted_gain >= self._min_new_area)

        if should_add:

            # Handle rolling buffer drop-out
            if len(self._points2d_stack) == self._max_samples:
                # we're about to drop the oldest sample
                oldest_points = self._points2d_stack.popleft()
                self._points_ids_stack.popleft()  # pop ids too

                # Remove old points from coverage grid
                self.coverage_monitor.update(oldest_points[0], (h, w), remove=True)

            # Add new sample
            self._points2d_stack.append(self._points2d[np.newaxis, ...])
            self._points_ids_stack.append(self._points_ids[np.newaxis, ...])

            # Add new points to coverage grid
            self.coverage_monitor.update(self._points2d, (h, w), remove=False)

            return True

        return False

    def compute_intrinsics(self, fix_aspect_ratio: bool = True, keep_samples: bool = False) -> bool:
        """
        Runs the calibration optimisation using accumulated samples.
        """

        if len(self._points2d_stack) < self._min_samples:
            return False

        calib_results = calibrate_camera(
            board=self.calibration_board,
            image_points_samples=self._points2d_stack,
            image_points_ids_samples=self._points_ids_stack,
            image_size_wh=self.camera.image_size,
            K=self.camera.K if self._has_initial_guess else None,
            D=self.camera.D if self._has_initial_guess else None,
            distortion_model=self.camera.distortion_model,
            fix_aspect_ratio=fix_aspect_ratio and self._has_initial_guess
        )

        if not calib_results.success:
            return False

        new_rms_per_view = calib_results.rms_per_view

        update = False

        # if we don't have a valid calibration yet, take it
        if not self._has_initial_guess or np.isinf(self.intrinsics_rmse_per_view).any():
            update = True
            logger.info(f"[{self.camera.name}] Computed initial intrinsics.")

        # or if the new result is better
        elif self._check_new_rmse(new_rms_per_view):
            update = True
            logger.info(f"[{self.camera.name}] Updated intrinsics (Better RMSE/Stability).")

        if update:
            with self.camera.intrinsics.locked():
                self.camera.intrinsics.K = calib_results.K
                self.camera.intrinsics.D = calib_results.D
                self.camera.intrinsics.rms = float(np.mean(new_rms_per_view))
                self.camera.intrinsics.stats['rms_per_view'] = new_rms_per_view.tolist()

        if not keep_samples:
            self.clear_samples()

        return True

    def estimate_pose(self, refine: bool = True) -> bool:
        """Estimates camera pose for the current frame."""

        if not self.has_detection or not self._has_initial_guess:
            self._pose_valid = False
            return False

        if isinstance(self.calibration_board, CharucoBoard):
            if cv2.aruco.testCharucoCornersCollinear(self.calibration_board.to_opencv(), self._points_ids):
                self._pose_valid = False
                return False

        object_points_subset = self.calibration_board.object_points[self._points_ids]

        success, T_b2c, errors_dict = solve_pnp(
            points3d=object_points_subset,
            points2d=self._points2d,
            K=self.camera.K,
            D=self.camera.D,
            refine_method='VVS' if refine else None
        )

        if success:
            with self.camera.extrinsics.locked():
                self.camera.extrinsics.T = T_b2c
                self.camera.extrinsics.rms = errors_dict.get('rms_euclidean')
            self._pose_valid = True
            return True
        else:
            self._pose_valid = False
            return False

    def reproject(self) -> Optional[ArrayLike]:
        """
        Reprojects the calibration board points onto the current frame
        using the current CameraModel state.
        """

        if not self._has_initial_guess or not self._pose_valid:
            return None

        proj_points, valid_mask = self.camera.project(self._points3d)
        return proj_points  # TODO: Maybe apply mask to nan-ify points?

    def clear_intrinsics(self):
        """Resets intrinsics to the initial state (e.g. estimated from specs)."""
        self.camera.intrinsics = self._initial_intrinsics.copy()

    def clear_samples(self):
        self.coverage_monitor.reset()
        self._points2d_stack.clear()
        self._points_ids_stack.clear()