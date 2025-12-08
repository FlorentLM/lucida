import logging
from collections import deque
from typing import Union, Optional, Tuple, Sequence
import cv2
import numpy as np

from mokap.geometry.backend import xp, ArrayLike

from scipy import stats

from lucida.core.model import CameraModel
from lucida.calibration.utils import ChessBoard, CharucoBoard
from lucida.calibration.detectors import ChessboardDetector, CharucoDetector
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

        self._min_pts = 6
        self._min_samples = min_samples
        self._max_samples = max_samples

        # Grid settings
        self._nb_grid_cells: int = 15
        self._cells_gamma: float = 2.0
        self._min_cells_weight: float = 0.25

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

        # Grid coverage logic
        self._grid_shape = None
        self._cumul_grid = None
        self._temp_grid = None
        self._grid_weights = None

        # Initialise grid if the camera already has a resolution
        if self.camera.width > 0 and self.camera.height > 0:
            self._update_grid((self.camera.height, self.camera.width))

    def _update_grid(self, imsize_hw):
        """Internal method to update grid coverage arrays."""
        h, w = imsize_hw

        if self.camera.height != h or self.camera.width != w:
            self.camera.image_size = (w, h)

        self._grid_shape = np.array(
            [self._nb_grid_cells, int(np.round((w / h) * self._nb_grid_cells))],
            dtype=np.uint32)

        self._cumul_grid = np.zeros(self._grid_shape, dtype=bool)
        self._temp_grid = np.zeros(self._grid_shape, dtype=bool)

        # Weight based on distance from center
        grid_h, grid_w = self._grid_shape
        cell_h = h / grid_h
        cell_w = w / grid_w

        xs = (np.arange(grid_w) + 0.5) * cell_w
        ys = (np.arange(grid_h) + 0.5) * cell_h
        grid_x, grid_y = np.meshgrid(xs, ys)

        center_x, center_y = w / 2, h / 2
        distances = np.sqrt((grid_x - center_x) ** 2 + (grid_y - center_y) ** 2)
        max_distance = np.sqrt(center_x ** 2 + center_y ** 2)
        norm_dist = distances / max_distance

        self._grid_weights = self._min_cells_weight + (1 - self._min_cells_weight) * (norm_dist ** self._cells_gamma)

    def _compute_new_area(self) -> float:
        """Calculates the percentage of new area covered by the current sample."""
        if not self.has_detection or self._grid_shape is None:
            return 0.0

        scale = self._grid_shape / (self.camera.height, self.camera.width)

        # Convert and clip pixel coords to grid coords
        cells_indices = (self._points2d * np.flip(scale)).astype(np.int32)
        cells_indices = np.clip(cells_indices, [0, 0], self._grid_shape - 1)

        rows = cells_indices[:, 1]
        cols = cells_indices[:, 0]

        self._temp_grid[rows, cols] = True

        novel_cells = self._temp_grid & (~self._cumul_grid)
        novel_weight = self._grid_weights[novel_cells].sum()
        total_weight = self._grid_weights.sum()

        self._cumul_grid |= self._temp_grid
        self._temp_grid.fill(False)

        return float(novel_weight / total_weight) * 100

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
    def sample_count(self) -> int:
        return len(self._points2d_stack)

    @property
    def grid(self) -> np.ndarray:
        return self._cumul_grid

    @property
    def coverage(self) -> float:
        if self._cumul_grid is None:
            return 0.0
        return float(np.sum(self._cumul_grid) / self._cumul_grid.size) * 100.0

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

    def detect(self, frame: ArrayLike) -> bool:
        """
        Runs the detector on the frame and updates internal state.
        """

        frame = np.asarray(frame)
        h, w = frame.shape[:2]

        # Update resolution if changed
        if self.camera.width != w or self.camera.height != h or self._grid_shape is None:
            self._update_grid((h, w))

        # passing K and D (if we have them) helps Charuco refinement (ignored for Chessboards)
        self._points2d, self._points_ids = self.detector.detect(
            frame,
            K=self.camera.K if self._has_initial_guess else None,
            D=self.camera.D if self._has_initial_guess else None,
            refine_markers=True,
            refine_points=True
        )
        success = self._points2d is not None

        # Invalidate pose until recomputed
        self._pose_valid = False

        return success

    def register_sample(self, min_area: float = 2.0) -> bool:
        """
        Adds the current detection to the calibration stack if it adds enough coverage.
        """

        if not self.has_detection:
            return False

        if min_area <= 0 or self._compute_new_area() > min_area:
            self._points2d_stack.append(self._points2d[np.newaxis, ...])
            self._points_ids_stack.append(self._points_ids[np.newaxis, ...])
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

        # If we don't have a valid calibration yet, take it
        if not self._has_initial_guess or np.isinf(self.intrinsics_rmse_per_view).any():
            update = True
            logger.info("[MonocularCalibrationTool] Computed initial intrinsics.")

        # Or if the new result is better
        elif self._check_new_rmse(new_rms_per_view):
            update = True
            logger.info("[MonocularCalibrationTool] Updated intrinsics.")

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

    def clear_grid(self):
        if self._cumul_grid is not None:
            self._cumul_grid.fill(False)
        if self._temp_grid is not None:
            self._temp_grid.fill(False)

    def clear_samples(self):
        self.clear_grid()
        self._points2d_stack.clear()
        self._points_ids_stack.clear()