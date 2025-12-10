import logging
from typing import TYPE_CHECKING, Tuple, Optional
import cv2
import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from lucida.calibration.boards import CharucoBoard, ChessBoard

logger = logging.getLogger(__name__)


class CoverageMonitor:
    """
    Tracks distribution of detected points.
    Uses an integer grid to track how many frames in the current buffer contribute to a specific region.
    """
    # TODO: Reimplement the old area (non-grid) based monitor, which would still be useful for well behaved lenses

    def __init__(self, grid_cells: int = 20, gamma: float = 1.0):

        self._nb_grid_cells = grid_cells
        self._cells_gamma = gamma
        self._img_size: Optional[Tuple[int, int]] = None
        self._grid_shape: Optional[np.ndarray] = None

        # This tracks the count of frames covering each cell
        self._grid_counts: Optional[np.ndarray] = None
        self._grid_weights: Optional[np.ndarray] = None

    def __repr__(self) -> str:
        shape = f"{self._grid_shape[0]}x{self._grid_shape[1]}" if self._grid_shape is not None else "Init"
        return f"<{self.__class__.__name__} (grid={shape}, coverage={self.coverage_percentage:.1f}%)>"

    def _ensure_grid(self, image_size: Tuple[int, int]):
        if self._img_size != image_size:
            self._reset_grid(image_size)

    def _get_active_cells(self, points: np.ndarray, image_size: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Maps (N, 2) points to unique grid cell indices (rows, cols). Assumes image_size is (width, height).
        """
        self._ensure_grid(image_size)

        if len(points) == 0:
            return np.array([], dtype=int), np.array([], dtype=int)

        w, h = image_size

        # Grid shape is (h_cells, w_cells)
        grid_h, grid_w = self._grid_shape[0], self._grid_shape[1]

        scale_x = grid_w / w
        scale_y = grid_h / h

        col_indices = (points[:, 0] * scale_x).astype(np.int32)
        row_indices = (points[:, 1] * scale_y).astype(np.int32)

        # Explicit clipping to bounds
        col_indices = np.clip(col_indices, 0, grid_w - 1)
        row_indices = np.clip(row_indices, 0, grid_h - 1)

        # Stack to find unique (row, col) pairs
        # We only care that a frame covers a cell, not how many points are in it
        cells = np.stack([row_indices, col_indices], axis=1)
        unique_cells = np.unique(cells, axis=0)

        return unique_cells[:, 0], unique_cells[:, 1]  # rows, cols

    def predict_gain(self, points: np.ndarray, image_size: Tuple[int, int]) -> float:
        """
        Calculates percentage of weighted area that is currently empty
        (but would be filled by these points).
        """
        rows, cols = self._get_active_cells(points, image_size)
        if len(rows) == 0:
            return 0.0

        # Cells that currently have 0 count
        empty_mask = (self._grid_counts[rows, cols] == 0)

        # Sum weights of those cells
        novel_weight = self._grid_weights[rows[empty_mask], cols[empty_mask]].sum()
        total_weight = self._grid_weights.sum()

        return float(novel_weight / total_weight) * 100.0

    def update(self, points: np.ndarray, image_size: Tuple[int, int], remove: bool = False):
        """
        Increments or decrements the grid counts based on the points.
        """
        rows, cols = self._get_active_cells(points, image_size)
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
        h, w = image_size
        self._img_size = image_size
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


class ChessboardDetector:

    def __init__(self, board: 'ChessBoard', downsample_size: int = 480):
        self._board = board

        self._n_inner_size: Tuple[int, int] = (board.cols - 1, board.rows - 1)

        # chessboard detections always returns either all, or no points, so we fix the ids once
        self._points2d_ids = np.arange(np.prod(self._n_inner_size), dtype=np.int32)

        # classic chessboard detection is much slower than charuco so we kinda have to downsample
        self._downsample_size = downsample_size

        self._detection_flags = (
                cv2.CALIB_CB_ADAPTIVE_THRESH |
                cv2.CALIB_CB_NORMALIZE_IMAGE |
                cv2.CALIB_CB_FAST_CHECK |   # quickly dismisses frames with no board in view
                cv2.CALIB_CB_FILTER_QUADS   # pre‐filters candidate quads before full points grouping
        )
        self._win_size = (11, 11)
        self._zero_zone = (-1, -1)
        self._subpix_criteria: Tuple[int, int, float] = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
            20,  # max iterations
            0.1  # epsilon is the minimum allowed movement (in pixels) of a point from one iteration to the next
        )

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} target={self.board!r}>"

    def detect(
            self,
            frame: ArrayLike,
            refine_points: bool = False,
            **kwargs
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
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
                chessboard_points = cv2.cornerSubPix(
                    frame,
                    chessboard_points,
                    winSize=self._win_size,
                    zeroZone=self._zero_zone,
                    criteria=self._subpix_criteria
                )
            except cv2.error as e:
                logger.error(e)

        # we want (N, 2)
        points2d_coords = chessboard_points.reshape(-1, 2).astype(np.float32)
        return points2d_coords, self._points2d_ids

    @property
    def board(self) -> 'ChessBoard':
        return self._board


class CharucoDetector(ChessboardDetector):

    def __init__(self, board: 'CharucoBoard'):
        super().__init__(board)
        self._board = board

        self._board_opencv = board.to_opencv()
        self._detector_parameters = cv2.aruco.DetectorParameters()
        self._detector_parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

        self._detector = cv2.aruco.ArucoDetector(
            self._board_opencv.getDictionary(),
            detectorParams=self._detector_parameters
        )

    def detect(
            self,
            frame: ArrayLike,
            K: Optional[ArrayLike] = None,
            D: Optional[ArrayLike] = None,
            refine_markers: bool = True,
            refine_points: bool = False
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:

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
        nb_pts, points, ids = cv2.aruco.interpolateCornersCharuco(
            markerCorners=markers_coords,
            markerIds=marker_ids,
            image=frame,
            board=self._board_opencv,
            cameraMatrix=K,
            distCoeffs=D,
            minMarkers=1
        )

        if points is None or nb_pts <= 1:
            return None, None

        if refine_points:
            try:
                points = cv2.cornerSubPix(
                    frame,
                    points,
                    winSize=self._win_size,
                    zeroZone=self._zero_zone,
                    criteria=self._subpix_criteria
                )
            except cv2.error as e:
                logger.error(e)

        return points[:, 0, :], ids[:, 0]

    @property
    def board(self) -> 'CharucoBoard':
        return self._board