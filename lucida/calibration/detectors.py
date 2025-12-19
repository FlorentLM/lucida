import logging
from typing import TYPE_CHECKING, Tuple, Optional
import cv2
import numpy as np
from numpy.typing import ArrayLike
from lucida.calibration.calib_commons import Detection

if TYPE_CHECKING:
    from lucida.calibration.boards import CharucoBoard, ChessBoard

logger = logging.getLogger(__name__)


class ChessboardDetector:
    """
    Detects standard chessboard corners in images.
    This class is stateless.
    """
    def __init__(self, board: 'ChessBoard', downsample_size: int = 480):
        self._board = board

        self._n_inner_size: Tuple[int, int] = (board.cols - 1, board.rows - 1)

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
        return f"<{self.__class__.__name__} target={self._board!r}>"

    def detect(
            self,
            frame: ArrayLike,
            refine_points: bool = False,
            **kwargs
    ) -> Detection:
        """
        Returns:
            success (bool): True if the board was found.
            points (np.ndarray): (N, 2) array. Unseen points are NaN.
        """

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
            image_points = np.full((self._board.points_count, 2), np.nan, dtype=np.float32)
            return Detection(image_points=image_points, valid=False)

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

        # For standard chessboard, if found, all points are present
        image_points = chessboard_points.reshape(-1, 2).astype(np.float32)

        return Detection(image_points=image_points, valid=True)


class CharucoDetector(ChessboardDetector):
    """
    Detects ChArUco board corners in images.
    This class is stateless.
    """
    def __init__(self, board: 'CharucoBoard'):
        super().__init__(board)
        self._board = board

        self._board_opencv = board.to_opencv()
        self._detector_parameters = cv2.aruco.DetectorParameters()
        self._detector_parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

        self._cv_detector = cv2.aruco.ArucoDetector(
            self._board_opencv.getDictionary(),
            detectorParams=self._detector_parameters
        )

        # Safe ID mapping (in case of false positive Aruco marker detections):

        # Maximum possible ID we might encounter (with a big safety)
        max_id = (board.rows * board.cols) + 100
        self._id_lookup_map = np.full(max_id, -1, dtype=np.int32)

        valid_ids = np.arange(self._board.points_count)
        self._id_lookup_map[valid_ids] = valid_ids

    def detect(
            self,
            frame: ArrayLike,
            K: Optional[ArrayLike] = None,
            D: Optional[ArrayLike] = None,
            refine_markers: bool = True,
            refine_points: bool = False
    ) -> Detection:
        """
        Returns:
            success (bool): True if enough points were found to form a board
            points (np.ndarray): (N, 2) array. Unseen points are NaN
        """

        image_points = np.full((self._board.points_count, 2), np.nan, dtype=np.float32)

        frame = np.asarray(frame)

        K = np.asarray(K) if K is not None else None
        D = np.asarray(D) if D is not None else None

        # One more sanity check
        if K is not None and K[0, 0] <= 1.0:  # invalid K means we should not trust K or D
            K = None
            D = None

        if frame.ndim == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

        # Detect and refine aruco markers
        markers_coords, marker_ids, rejected = self._cv_detector.detectMarkers(frame)

        if marker_ids is None or len(marker_ids) == 0:
            return Detection(image_points=image_points, valid=False)

        if refine_markers:
            markers_coords, marker_ids, rejected, recovered = cv2.aruco.refineDetectedMarkers(
                image=frame,
                board=self._board_opencv,
                detectedCorners=markers_coords, # input / output /!\
                detectedIds=marker_ids,         # input / output /!\
                rejectedCorners=rejected,       # input / output /!\
                parameters=self._detector_parameters,
                # Known bug with refineDetectedMarkers, fixed in OpenCV 4.9: https://github.com/opencv/opencv/pull/24139
                cameraMatrix=K if cv2.getVersionMajor() >= 4 and cv2.getVersionMinor() >= 9 else None,
                distCoeffs=D
            )

        if marker_ids is None or len(marker_ids) == 0:
            return Detection(image_points=image_points, valid=False)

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
            return Detection(image_points=image_points, valid=False)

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

        raw_ids = ids.flatten()

        # Filter IDs that are out of bounds of the map
        valid_range_mask = (raw_ids >= 0) & (raw_ids < len(self._id_lookup_map))
        safe_ids = raw_ids[valid_range_mask]
        safe_points = points.reshape(-1, 2)[valid_range_mask]
        mapped_indices = self._id_lookup_map[safe_ids]

        # Filter out IDs that map to -1 (not part of the board def)
        valid_map_mask = mapped_indices >= 0
        final_indices = mapped_indices[valid_map_mask]
        final_points = safe_points[valid_map_mask]

        image_points[final_indices] = final_points

        return Detection(image_points=image_points, valid=True)