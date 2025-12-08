import logging
from typing import TYPE_CHECKING, Tuple, Union, Optional
import cv2
import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from lucida.calibration.utils import CharucoBoard, ChessBoard

logger = logging.getLogger(__name__)


class CoverageMonitor:
    """
    Tracks distribution of detected points across the image plane using a grid.
    # TODO: Reimplement the old area (non-grid) based monitor, which would still be useful for well behaved lenses
    """

    def __init__(self, grid_cells: int = 15, gamma: float = 2.0):

        self._nb_grid_cells = grid_cells
        self._cells_gamma = gamma

        self._img_size: Optional[np.ndarray] = None

        self._grid_shape: Optional[np.ndarray] = None
        self._cumul_grid: Optional[np.ndarray] = None
        self._temp_grid: Optional[np.ndarray] = None
        self._grid_weights: Optional[np.ndarray] = None

    def update(self, points: np.ndarray, image_size: Tuple[int, int]) -> float:
        """
        Updates the coverage grid with new points.
        Returns the percentage of *new* weighted area covered by this frame.
        """
        h, w = image_size

        # Initialise or resize grid if resolution changes
        if self._img_size != image_size:
            self._reset_grid(image_size)

        if len(points) == 0:
            return 0.0

        # Map points to grid coordinates
        scale = self._grid_shape / (h, w)  # (grid_h/h, grid_w/w)
        cells_indices = (points * np.flip(scale)).astype(np.int32)
        cells_indices = np.clip(cells_indices, [0, 0], self._grid_shape - 1)

        # Mark transient grid
        rows, cols = cells_indices[:, 1], cells_indices[:, 0]
        self._temp_grid.fill(False)
        self._temp_grid[rows, cols] = True

        # Calculate weight of NEW cells only
        novel_cells = self._temp_grid & (~self._cumul_grid)
        novel_weight = self._grid_weights[novel_cells].sum()
        total_weight = self._grid_weights.sum()

        # Update cumulative state
        self._cumul_grid |= self._temp_grid

        return float(novel_weight / total_weight) * 100.0

    @property
    def coverage_percentage(self) -> float:

        if self._cumul_grid is None:
            return 0.0

        return float(np.sum(self._cumul_grid) / self._cumul_grid.size) * 100.0

    def _reset_grid(self, image_size):
        h, w = image_size
        self._img_size = image_size

        # Aspect ratio aware grid
        self._grid_shape = np.array(
            [self._nb_grid_cells, int(np.round((w / h) * self._nb_grid_cells))],
            dtype=np.int32
        )

        self._cumul_grid = np.zeros(self._grid_shape, dtype=bool)
        self._temp_grid = np.zeros(self._grid_shape, dtype=bool)

        # Precompute radial weights (center is less valuable than corners)
        grid_h, grid_w = self._grid_shape

        ys, xs = np.meshgrid(
            (np.arange(grid_h) + 0.5) / grid_h,
            (np.arange(grid_w) + 0.5) / grid_w,
            indexing='ij'
        )

        # Distance from center (0.5, 0.5)
        dist = np.sqrt((xs - 0.5) ** 2 + (ys - 0.5) ** 2)
        max_dist = np.sqrt(0.5 ** 2 + 0.5 ** 2)
        norm_dist = dist / max_dist

        # Simple weighting
        min_weight = 0.25
        self._grid_weights = min_weight + (1 - min_weight) * (norm_dist ** self._cells_gamma)

    def clear_grid(self):
        if self._cumul_grid is not None:
            self._cumul_grid.fill(False)
        if self._temp_grid is not None:
            self._temp_grid.fill(False)



class ChessboardDetector:

    def __init__(self,
                 board: 'ChessBoard',
                 downsample_size: int = 480,
                 track_coverage: bool = False
                 ):

        self._board = board

        self._n_inner_size: Tuple[int, int] = (board.cols - 1, board.rows - 1)

        # chessboard detections always returns either all, or no points, so we fix the ids once
        self._points2d_ids = np.arange(np.prod(self._n_inner_size), dtype=np.int32)

        # classic chessboard detection is much slower than charuco so we kinda have to downsample
        self._downsample_size = downsample_size

        # Detection flags
        self._detection_flags = (
                cv2.CALIB_CB_ADAPTIVE_THRESH |
                cv2.CALIB_CB_NORMALIZE_IMAGE |
                cv2.CALIB_CB_FAST_CHECK |   # quickly dismisses frames with no board in view
                cv2.CALIB_CB_FILTER_QUADS   # pre‐filters candidate quads before full points grouping
        )

        # Criteria for subpixel refinement
        self._win_size: Tuple[int, int] = (11, 11)
        self._zero_zone: Tuple[int, int] = (-1, -1)
        self._subpix_criteria: Tuple[int, int, float] = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
            20,  # max iterations
            0.1  # epsilon is the minimum allowed movement (in pixels) of a point from one iteration to the next
        )

        self.coverage_monitor = CoverageMonitor() if track_coverage else None
        self._last_frame_coverage_gain = 0.0


    def detect(
            self,
            frame: ArrayLike,
            refine_points: bool = False,
            **kwargs
        ) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[None, None]]:

        frame = np.asarray(frame)

        if frame.ndim == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

        # Downsample image if needed, otherwise chessboard detection is way too slow
        h_full, w_full = frame.shape[:2]
        max_dim = max(h_full, w_full)
        scale = self._downsample_size / float(max_dim) if max_dim > self._downsample_size else 1.0

        if scale < 1.0:
            new_w = int(w_full * scale)
            new_h = int(h_full * scale)
            frame_small = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        else:
            frame_small = frame

        found, chessboard_points = cv2.findChessboardCorners(
            frame_small if scale < 1.0 else frame,
            self._n_inner_size,
            flags=self._detection_flags
        )

        if not found:
            return None, None

        chessboard_points = chessboard_points.astype(np.float32) / scale

        if refine_points:
            try:
                chessboard_points = cv2.cornerSubPix(frame,
                                                     chessboard_points,
                                                     winSize=self._win_size,
                                                     zeroZone=self._zero_zone,
                                                     criteria=self._subpix_criteria)
            except cv2.error as e:
                logger.error(e)

        # we want (N, 2)
        points2d_coords = chessboard_points.reshape(-1, 2).astype(np.float32)

        if self.coverage_monitor and points2d_coords is not None:
            self._last_frame_coverage_gain = self.coverage_monitor.update(
                points=points2d_coords,
                image_size=(h_full, w_full)
            )

        return points2d_coords, self._points2d_ids

    @property
    def board(self) -> 'ChessBoard':
        return self._board

    @property
    def current_coverage(self) -> float:
        return self.coverage_monitor.coverage_percentage if self.coverage_monitor else 0.0

    @property
    def last_gain(self) -> float:
        return self._last_frame_coverage_gain


class CharucoDetector(ChessboardDetector):

    def __init__(self,
                 board: 'CharucoBoard',
                 track_coverage: bool = False
                 ):
        super().__init__(board, track_coverage=track_coverage)

        self._board = board

        self._board_opencv = board.to_opencv()
        self._detector_parameters = cv2.aruco.DetectorParameters()
        self._detector_parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

        self._detector = cv2.aruco.ArucoDetector(
            self._board_opencv.getDictionary(),
            detectorParams=self._detector_parameters
        )

        # Criteria for subpixel refinement
        self._win_size: Tuple[int, int] = (11, 11)
        self._zero_zone: Tuple[int, int] = (-1, -1)

        self._subpix_criteria: Tuple[int, int, float] = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
            20,  # max iterations
            0.1  # epsilon is the minimum allowed movement (in pixels) of a point from one iteration to the next
        )

    def detect(
            self,
            frame: ArrayLike,
            K: Optional[ArrayLike] = None,
            D: Optional[ArrayLike] = None,
            refine_markers: bool = True,
            refine_points: bool = False
        ) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[None, None]]:

        frame = np.asarray(frame)
        K = np.asarray(K) if K is not None else None
        D = np.asarray(D) if D is not None else None

        if frame.ndim == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

        # Detect and refine aruco markers
        markers_coords, marker_ids, rejected = self._detector.detectMarkers(frame)

        if marker_ids is None or len(marker_ids) == 0:
            return None, None

        if refine_markers:
            markers_coords, marker_ids, rejected, recovered = cv2.aruco.refineDetectedMarkers(
                image=frame,
                board=self._board_opencv,
                detectedCorners=markers_coords,     # input / output /!\
                detectedIds=marker_ids,             # input / output /!\
                rejectedCorners=rejected,           # input / output /!\
                parameters=self._detector_parameters,
                # Known bug with refineDetectedMarkers, fixed in OpenCV 4.9: https://github.com/opencv/opencv/pull/24139
                cameraMatrix=K if cv2.getVersionMajor() >= 4 and cv2.getVersionMinor() >= 9 else None,
                distCoeffs=D
            )

        if marker_ids is None or len(marker_ids) == 0:
            return None, None

        # If any marker has been detected, try to detect the chessboard points
        nb_chessboard_points, chessboard_points, chessboard_points_ids = cv2.aruco.interpolateCornersCharuco(
            markerCorners=markers_coords,
            markerIds=marker_ids,
            image=frame,
            board=self._board_opencv,
            cameraMatrix=K,
            distCoeffs=D,
            minMarkers=1
        )

        if chessboard_points is None or nb_chessboard_points <= 1:
            return None, None

        if refine_points and chessboard_points is not None:
            try:
                # Refine the chessboard corners
                chessboard_points = cv2.cornerSubPix(
                    frame,
                    chessboard_points,
                    winSize=self._win_size,
                    zeroZone=self._zero_zone,
                    criteria=self._subpix_criteria
                )

            except cv2.error as e:
                logger.error(e)

        if self.coverage_monitor and chessboard_points is not None:
            h, w = frame.shape[:2]
            self._last_frame_coverage_gain = self.coverage_monitor.update(
                points=chessboard_points[:, 0, :],
                image_size=(h, w)
            )

        return chessboard_points[:, 0, :], chessboard_points_ids[:, 0]

    @property
    def board(self) -> 'CharucoBoard':
        return self._board