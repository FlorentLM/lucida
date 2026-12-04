import logging
from typing import TYPE_CHECKING, Tuple, Optional, Union
import cv2
import numpy as np
from numpy.typing import ArrayLike
from lucida.calibration.calib_commons import Detection
from lucida.geometry import edges, align_homography, homogenize, dehomogenize

if TYPE_CHECKING:
    from lucida.calibration.boards import CharucoBoard, ChessBoard, AprilGrid

logger = logging.getLogger(__name__)


class ChessboardDetector:
    """
    Detects standard chessboard corners in images.
    """

    def __init__(self, board: 'ChessBoard', downsample_size: int = 480):
        self._board = board

        self._n_inner_size: Tuple[int, int] = (board.cols - 1, board.rows - 1)

        # classic chessboard detection is much slower than charuco so we kinda have to downsample
        self._downsample_size = downsample_size

        self._max_irregularity = 0.1    # board is redetected at full resolution if error > this  # TODO: time it online
        self._max_bend = 0.35           # px, refined boards further than this from smooth rows and columns are rejected

        # Residuals of a cubic fit along rows and columns (or None if too short to know)
        self._cubic_proj = []
        for n in self._n_inner_size:
            A = np.vander(np.arange(n), 4)
            self._cubic_proj.append((np.eye(n) - A @ np.linalg.pinv(A)) * np.sqrt(n / (n - 4)) if n >= 6 else None)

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

    def _find_corners(self, frame: np.ndarray, max_size: Optional[int], flags: int) -> Optional[np.ndarray]:
        """
        Find board points on the frame downsampled to max_size (None = full res)
        """
        h_full, w_full = frame.shape[:2]
        max_dim = max(h_full, w_full)
        scale = max_size / float(max_dim) if max_size is not None and max_dim > max_size else 1.0

        if scale < 1.0:
            new_w = int(w_full * scale)
            new_h = int(h_full * scale)
            frame_small = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        else:
            new_w, new_h = w_full, h_full
            frame_small = frame

        found, points = cv2.findChessboardCorners(frame_small, self._n_inner_size, flags=flags)
        if not found:
            return None

        points = points.reshape(-1, 2).astype(np.float32)
        if scale < 1.0:
            points[:, 0] = (points[:, 0] + 0.5) * (w_full / new_w) - 0.5
            points[:, 1] = (points[:, 1] + 0.5) * (h_full / new_h) - 0.5
        return points

    def _grid_irregularity(self, points: np.ndarray) -> float:
        """
        Largest 3rd difference of the points along rows and columns (relative to their spacing).
        (this should be small wrt perspective and distortion, but big on any misplaced point)
        """
        grid = points.reshape(self._n_inner_size[1], self._n_inner_size[0], 2).astype(np.float64)
        worst = 0.0
        for axis in (0, 1):
            if grid.shape[axis] < 4:
                continue
            spacing = np.median(np.linalg.norm(np.diff(grid, axis=axis), axis=2), axis=axis, keepdims=True)
            third = np.linalg.norm(np.diff(grid, n=3, axis=axis), axis=2)
            worst = max(worst, float((third / np.maximum(spacing, 1e-9)).max()))
        return worst

    def _bend(self, points: np.ndarray) -> float:
        """
        RMS distance (px) of the points to a cubic fitted along each row and column.
        (Absorbs perspective and lens distortion, but not motion blur or misplaced corners)
        """

        grid = points.reshape(self._n_inner_size[1], self._n_inner_size[0], 2).astype(np.float64)
        along_rows, along_cols = self._cubic_proj

        residuals = ([np.einsum('ij,rjk->rik', along_rows, grid)] if along_rows is not None else []) + \
                    ([np.einsum('ij,jck->ick', along_cols, grid)] if along_cols is not None else [])

        if not residuals:
            return 0.0

        return float(np.sqrt(np.mean(np.sum(np.stack(residuals) ** 2, axis=-1))))

    def _refine_corners(self, frame: np.ndarray, points: np.ndarray) -> np.ndarray:
        """
        Subpixel refinement (with a window adapted to the board size).
        """
        grid = points.reshape(self._n_inner_size[1], self._n_inner_size[0], 2).astype(np.float64)
        spacings = [np.linalg.norm(np.diff(grid, axis=axis), axis=2) for axis in (0, 1) if grid.shape[axis] > 1]
        min_spacing = min(float(s.min()) for s in spacings)

        # Corners can be a few px off in downsampled image so wide then tight
        wide = int(np.clip(0.4 * min_spacing, 3, 25))
        tight = min(wide, self._win_size[0])

        points = points.reshape(-1, 1, 2).astype(np.float32)
        for win in (wide, tight):
            points = cv2.cornerSubPix(
                frame,
                points,
                winSize=(win, win),
                zeroZone=self._zero_zone,
                criteria=self._subpix_criteria
            )
        return points.reshape(-1, 2)

    def detect(self,
        frame: ArrayLike,
        refine_points: Union[bool, str] = False,
        **kwargs
    ) -> Detection:
        """
        Args:
            frame: image data (grayscale or RGB)
            refine_points: False: fast detection on downsampled image.
                           'subpix': OpenCV's cornerSubPix, with retries at higher resolution if needed.
                           'edges' (or True): where the edges of the squares cross (most accurate refinement)

        Returns:
            success (bool): Board was found
            points (np.ndarray): (N, 2) array. Unseen points are NaN.
        """

        if refine_points not in (False, True, 'edges', 'subpix'):
            raise ValueError(f"refine_points: False, 'subpix' or 'edges', not {refine_points!r}")

        frame = np.asarray(frame)

        if frame.ndim == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

        # Downsample image if needed, otherwise chessboard detection is way too slow
        max_dim = max(frame.shape[:2])
        downsampled = max_dim > self._downsample_size

        chessboard_points = self._find_corners(frame, self._downsample_size, self._detection_flags)

        if chessboard_points is None and refine_points and downsampled:
            # Small or very tilted boards can be lost when downsampling (full resolution is too slow though)
            for max_size in (int(1.5 * self._downsample_size), 2 * self._downsample_size):
                if max_size >= max_dim:
                    break

                chessboard_points = self._find_corners(frame, max_size, self._detection_flags)
                if chessboard_points is not None:
                    break

        if chessboard_points is None:
            image_points = np.full((self._board.points_count, 2), np.nan, dtype=np.float32)
            return Detection(image_points=image_points, valid=False)

        if refine_points:
            try:
                refined = self._refine_corners(frame, chessboard_points)

                if downsampled and self._grid_irregularity(refined) > self._max_irregularity:
                    # A corner is misplaced (often on the outer rows at low res): try again at full res
                    full_res = self._find_corners(frame, None, self._detection_flags & ~cv2.CALIB_CB_FAST_CHECK)
                    if full_res is not None:
                        full_res = self._refine_corners(frame, full_res)
                        if self._grid_irregularity(full_res) < self._grid_irregularity(refined):
                            refined = full_res

                chessboard_points = refined
            except cv2.error as e:
                logger.error(e)

            bend = self._bend(chessboard_points)
            if bend > self._max_bend:
                # Blurred or inconsistent corners: worse than no sample
                logger.debug(f'[ChessboardDetector] Board rejected: {bend:.2f} px off smooth rows and columns')
                image_points = np.full((self._board.points_count, 2), np.nan, dtype=np.float32)
                return Detection(image_points=image_points, valid=False)

            if refine_points in (True, 'edges'):
                rows, cols = self._n_inner_size[::-1]
                chessboard_points = edges.refine(frame, chessboard_points, lambda p: edges.grid(p, rows, cols))

        image_points = chessboard_points.reshape(-1, 2).astype(np.float32)

        return Detection(image_points=image_points, valid=True)


class CharucoDetector(ChessboardDetector):
    """
    Detects ChArUco board corners in images.
    """

    def __init__(self, board: 'CharucoBoard'):
        super().__init__(board)

        self._board = board
        self._board_opencv = board.to_opencv()

        # White margin between a square edge and the marker (fraction of the square)
        self._margin = (1 - self._board_opencv.getMarkerLength() / self._board_opencv.getSquareLength()) / 2

        # Corners and markers on the board (for corners with unseen neighbours)
        self._square = self._board_opencv.getSquareLength()
        self._corners_xy = np.asarray(self._board_opencv.getChessboardCorners(), np.float64)[:, :2]
        self._markers_xy = {
            int(i): np.asarray(m, np.float64)[:, :2]
                for i, m in zip(np.ravel(self._board_opencv.getIds()), self._board_opencv.getObjPoints())
        }

        self._detector_parameters = cv2.aruco.DetectorParameters()
        self._detector_parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

        self._cv_detector = cv2.aruco.ArucoDetector(
            dictionary=self._board_opencv.getDictionary(),
            detectorParams=self._detector_parameters
        )

        # Safe ID mapping (in case of false positive Aruco marker detections) with a big safety on the largest ID
        self._id_lookup_map = np.full((board.rows * board.cols) + 100, -1, dtype=np.int32)
        self._id_lookup_map[:self._board.points_count] = np.arange(self._board.points_count)

    def _subpix(self, frame: np.ndarray, points: np.ndarray, markers: np.ndarray) -> np.ndarray:
        """
        cornerSubPix with windows as large as the markers allow (blurred edges need it)
        """

        points = points.copy()

        seen = np.isfinite(points).all(-1)

        pts = points[seen]
        room = np.linalg.norm(pts[:, None] - markers.reshape(-1, 2)[None], axis=-1).min(axis=1) - 2.0
        wins = np.minimum(room.astype(int), 13)

        for win in np.unique(wins[wins > 10]):
            pts[wins == win] = cv2.cornerSubPix(frame, pts[wins == win], (int(win), int(win)), self._zero_zone,
                                                self._subpix_criteria)
        points[seen] = pts
        return points

    def _axes(self, points: np.ndarray, markers: np.ndarray, ids: np.ndarray) -> np.ndarray:
        """
        Square along the board's rows and columns at each seen corner (px, (N, 2, 2)), from a
        homography of the markers within 2 squares of it
        """
        axes = np.full((len(points), 2, 2), np.nan)

        known = [(self._markers_xy[i], c.reshape(4, 2)) for c, i in zip(markers, np.ravel(ids)) if i in self._markers_xy]
        seen = np.flatnonzero(np.isfinite(points).all(-1))
        if not known or not len(seen):
            return axes

        board_xy = np.stack([m for m, _ in known])      # (M, 4, 2)
        image_xy = np.stack([c for _, c in known]).reshape(-1, 2)

        corners = self._corners_xy[seen]

        # One homography per corner (from marker points near it)
        near = np.linalg.norm(board_xy.mean(1)[None] - corners[:, None], axis=-1) < 2 * self._square
        H = align_homography(board_xy.reshape(-1, 2), image_xy, np.repeat(near, 4, axis=1))

        steps = self._square * np.array([[-1, 0], [1, 0], [0, -1], [0, 1]])
        ends = dehomogenize(homogenize(corners[:, None] + steps) @ H.swapaxes(-1, -2))   # (K, 4, 2)

        axes[seen] = np.stack([ends[:, 1] - ends[:, 0], ends[:, 3] - ends[:, 2]], 1) / 2

        return axes

    def detect(
            self,
            frame: ArrayLike,
            K: Optional[ArrayLike] = None,
            D: Optional[ArrayLike] = None,
            refine_markers: bool = True,
            refine_points: Union[bool, str] = 'edges'
    ) -> Detection:
        """
        Returns:
            Detection with (N, 2) image points, NaN for unseen corners
        """
        if refine_points not in (False, True, 'edges', 'subpix'):
            raise ValueError(f"refine_points: False, 'subpix' or 'edges', not {refine_points!r}")

        image_points = np.full((self._board.points_count, 2), np.nan, dtype=np.float32)
        frame = np.asarray(frame)
        if frame.ndim == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

        # Invalid K: neither K nor D can be trusted
        K = np.asarray(K) if K is not None and np.asarray(K)[0, 0] > 1.0 else None
        D = np.asarray(D) if K is not None and D is not None else None

        markers, marker_ids, rejected = self._cv_detector.detectMarkers(frame)

        if marker_ids is not None and len(marker_ids) and refine_markers:
            # Camera parameters only from OpenCV 4.9 (known bug before: https://github.com/opencv/opencv/pull/24139)
            camera = dict(cameraMatrix=K, distCoeffs=D) if K is not None and \
                (cv2.getVersionMajor(), cv2.getVersionMinor()) >= (4, 9) else {}

            markers, marker_ids, rejected, _ = self._cv_detector.refineDetectedMarkers(
                frame, self._board_opencv, markers, marker_ids, rejected, **camera)

        if marker_ids is None or len(marker_ids) == 0:
            return Detection(image_points=image_points, valid=False)

        # Chessboard corners interpolated from the markers (OpenCV 5+ is worse when using K here, so no K)
        params = cv2.aruco.CharucoParameters()

        params.minMarkers = 1
        points, ids, _, _ = cv2.aruco.CharucoDetector(board=self._board_opencv, charucoParams=params).detectBoard(
            image=frame, markerCorners=markers, markerIds=marker_ids)

        if points is None or len(points) <= 1:
            return Detection(image_points=image_points, valid=False)

        # IDs out of the map or not on the board (-1) dropped
        ids = ids.ravel()
        keep = (ids >= 0) & (ids < len(self._id_lookup_map))
        idx = self._id_lookup_map[ids[keep]]
        image_points[idx[idx >= 0]] = points.reshape(-1, 2)[keep][idx >= 0]

        if refine_points == 'subpix':
            image_points = self._subpix(frame, image_points, np.concatenate(markers))

        elif refine_points:
            axes = self._axes(image_points, markers, marker_ids)
            image_points = edges.refine(frame, image_points, lambda p: edges.grid(p, self._board.rows - 1,
                                                                                  self._board.cols - 1, axes),
                                        clear=self._margin)

        return Detection(image_points=image_points, valid=True)


class AprilGridDetector:
    """
    Detects the tag corners of an AprilGrid.

    OpenCV ArUco detector finds and identifies the tags, but corners are rough so refinement is almost unavoidable.
    Corners that can't be refined are dropped.
    """

    def __init__(self,
            board: 'AprilGrid',
            min_tags: int = 2
        ):

        self._board = board
        self._min_tags = min_tags

        self._max_win = 11      # Largest subpixel window (half-size, px)
        self._subpix_criteria: Tuple[int, int, float] = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)

        params = cv2.aruco.DetectorParameters()
        params.markerBorderBits = board.border_bits
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

        self._cv_detector = cv2.aruco.ArucoDetector(board.aruco_dict, detectorParams=params)

        # Clean area around a corner (as fraction of tag side)
        self._room = 0.8 * min(board.border_bits / board.tag_bits, board.tag_spacing)

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} target={self._board!r}>"

    def _subpix(self, frame: np.ndarray, corners: np.ndarray) -> np.ndarray:
        """
        Runs cornerSubPix on the tags corners (T, 4, 2).
        """

        side = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=-1).min(axis=1)
        wins = np.repeat(np.minimum((self._room * side).astype(int), self._max_win), 4)
        pts = corners.reshape(-1, 2).astype(np.float32)

        h, w = frame.shape[:2]
        inside = (pts >= wins[:, None] + 1).all(axis=1) & (pts <= [w - 2, h - 2] - wins[:, None]).all(axis=1)
        ok = (wins >= 2) & inside

        refined = np.full_like(pts, np.nan)

        for win in np.unique(wins[ok]):
            sel = ok & (wins == win)

            refined[sel] = cv2.cornerSubPix(
                image=frame,
                corners=pts[sel].reshape(-1, 1, 2),
                winSize=(int(win), int(win)),
                zeroZone=(-1, -1),
                criteria=self._subpix_criteria
            ).reshape(-1, 2)

        moved = np.linalg.norm(refined - pts, axis=1)
        refined[~((moved > 1e-3) & (moved <= wins))] = np.nan

        return refined.reshape(-1, 4, 2)

    def _edges(self, points: np.ndarray):
        """
        Edges through each tag corner along its tag's sides
        """

        ids = self._board.tag_corner_ids
        q = points[ids]

        out = []
        for d in (np.roll(q, -1, axis=1) - q, np.roll(q, 1, axis=1) - q):
            length = np.linalg.norm(d, axis=-1)

            e, side = np.full((len(points), 2), np.nan), np.full(len(points), np.nan)

            with np.errstate(divide='ignore', invalid='ignore'):
                e[ids] = d / length[..., None]

            side[ids] = self._board.tag_spacing * length
            out += [e, side]

        u, su, v, sv = out

        return u, v, su, sv

    def detect(self,
        frame: ArrayLike,
        K: Optional[ArrayLike] = None,
        D: Optional[ArrayLike] = None,
        refine_points: Union[bool, str] = 'edges',
        **kwargs
    ) -> Detection:
        """
        Args:
            frame: image data (grayscale or RGB)
            K, D: unused (same interface as the other detectors)
            refine_points: False: ArUco's corners (usually 0.5 to 2 px off: for previews only)
                           'subpix': OpenCV's cornerSubPix (dropping corners that can't be refined).
                           'edges' (or True): where the edges of the squares cross (most accurate refinement)

        Returns:
            Detection with (N, 2) image points, NaN for unseen corners. Valid with at least min_tags tags
        """
        board = self._board

        if refine_points not in (False, True, 'edges', 'subpix'):
            raise ValueError(f"refine_points: False, 'subpix' or 'edges', not {refine_points!r}")

        if refine_points == 'edges' and not board.corner_squares:
            raise ValueError("refine_points='edges' needs an AprilGrid with corner squares")

        image_points = np.full((board.points_count, 2), np.nan, dtype=np.float32)

        frame = np.asarray(frame)
        if frame.ndim == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

        corners, ids, _ = self._cv_detector.detectMarkers(frame)
        if ids is None or len(corners) == 0:
            return Detection(image_points=image_points, valid=False)

        corners = np.concatenate(corners).reshape(-1, 4, 2)
        tags = ids.ravel() - board.first_id

        # Tags seen only once (a tag seen twice is incorrect)
        seen, counts = np.unique(tags, return_counts=True)
        keep = (tags >= 0) & (tags < board.rows * board.cols) & np.isin(tags, seen[counts == 1])
        if keep.sum() < self._min_tags:
            return Detection(image_points=image_points, valid=False)

        corners, tags = corners[keep], tags[keep]
        refined = self._subpix(frame, corners) if refine_points else corners
        image_points[board.tag_corner_ids[tags].ravel()] = refined.reshape(-1, 2)

        if refine_points in (True, 'edges') and board.corner_squares:
            start = image_points.copy()
            start[board.tag_corner_ids[tags].ravel()] = np.where(np.isfinite(refined), refined, corners).reshape(-1, 2)

            fitted = edges.refine(frame, start, self._edges)
            image_points = np.where(np.isfinite(fitted), fitted, image_points)

        kept = np.isfinite(image_points[board.tag_corner_ids]).all(-1).any(-1).sum()

        return Detection(image_points=image_points, valid=bool(kept >= self._min_tags))
