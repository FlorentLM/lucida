import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Tuple, Optional, Union
import cv2
import numpy as np
from numpy.typing import ArrayLike
from lucida.geometry import (
    edges, align_homography, homogenize, dehomogenize, undistort_points, norm_to_px, px_to_norm, apply_distortion
)

if TYPE_CHECKING:
    from lucida.calibration.boards import CharucoBoard, ChessBoard, AprilGrid, Markers

logger = logging.getLogger(__name__)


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
        Get matching (3D, 2D) pairs for PnP/Calibration.
        """
        if len(object_points_3d) != len(self.image_points):
            raise ValueError(
                f"Shape mismatch: Board has {len(object_points_3d)} pts, "
                f"Detection has {len(self.image_points)}"
            )
        ids = self.detected_ids
        return object_points_3d[ids], self.detected_points


def saddle(image: np.ndarray, x: float, y: float, radius: int, iters: int = 5) -> Optional[Tuple[float, float]]:
    """
    Subpixel X-junction near (x, y):
        Stationary point of a Gaussian-weighted quadratic fitted to the pixel intensities (image as float32)

    None if the surface isn't a saddle, or the point moves more than 'radius'.
    """

    grid = np.meshgrid(
        np.arange(-radius, radius + 1.0),
        np.arange(-radius, radius + 1.0)
    )
    u, v = (a.ravel() for a in grid)

    w = np.exp(-(u ** 2 + v ** 2) / (2.0 * max(1.0, 0.5 * radius) ** 2))
    fit = np.linalg.pinv(np.column_stack([np.ones_like(u), u, v, u ** 2, u * v, v ** 2]) * w[:, None]) * w

    x0, y0 = x, y
    for _ in range(iters):
        z = cv2.getRectSubPix(image, (2 * radius + 1, 2 * radius + 1), (x, y)).ravel().astype(np.float64)
        _, c1, c2, c3, c4, c5 = fit @ z

        H = np.array([[2 * c3, c4], [c4, 2 * c5]])
        if np.linalg.det(H) >= -1e-6 * (np.abs(H).max() ** 2 + 1e-12):
            return None

        dx, dy = np.linalg.solve(H, [-c1, -c2])
        x, y = x + dx, y + dy

        if np.hypot(x - x0, y - y0) > radius:
            return None

        if np.hypot(dx, dy) < 1e-3:
            break

    return x, y


def square_corners(
        image: np.ndarray,              # Linear intensities (float32)
        quad: np.ndarray,               # (4, 2) first guess of the corners, px
        bits: int,                      # Nb of cells along one side
        border: int,                    # Black cells inside each side
        flat: Optional[Callable] = None,    # image px -> undistorted px (None = no distortion)
        bend: Optional[Callable] = None,    # undistorted px -> image px (None = no distortion)
        iters: int = 2,
        step: float = 0.25
    ) -> Optional[np.ndarray]:
    """
    Corners of a black square on paper where lines fitted to its sides (in undistorted px) intersect.

    None if a side can't be fitted, or a corner moves more than half a cell.
    """

    flat = flat or (lambda p: p)
    bend = bend or (lambda p: p)

    start = quad = flat(quad)
    cell = cv2.arcLength(quad.astype(np.float32), True) / (4 * bits)
    d = np.arange(-0.8 * border * cell, 0.8 * cell + 1e-9, step)    # across, outwards
    ends = max(2, len(d) // 4)    # samples averaged for the black and white levels

    for _ in range(iters):
        lines = []

        for a, b in zip(quad, np.roll(quad, -1, axis=0)):
            length = np.linalg.norm(b - a)
            t = (b - a) / length
            n = np.array([t[1], -t[0]])
            n = n if np.dot(n, a - quad.mean(axis=0)) > 0 else -n

            s = np.arange(cell, length - cell, 1.0)
            if len(s) < 3:
                return None

            P = bend(a + s[:, None, None] * t + d[None, :, None] * n).astype(np.float32)
            profile = cv2.remap(image, P[..., 0], P[..., 1], cv2.INTER_LINEAR, borderValue=np.nan)

            lo, hi = profile[:, :ends].mean(axis=1), profile[:, -ends:].mean(axis=1)
            x = (profile - lo[:, None]) / np.maximum(hi - lo, 1e-6)[:, None]

            above = x >= 0.5
            j = np.clip(np.argmax(above, axis=1), 1, len(d) - 1)
            x0, x1 = np.take_along_axis(x, (j - 1)[:, None], 1)[:, 0], np.take_along_axis(x, j[:, None], 1)[:, 0]
            across = d[j - 1] + step * (0.5 - x0) / np.maximum(x1 - x0, 1e-6)

            ok = above.any(axis=1) & ~above[:, 0] & (hi - lo > 0.1 * hi) & np.isfinite(across)
            if ok.sum() < 3:
                return None

            pts = (a + s[:, None] * t + across[:, None] * n)[ok]
            c = pts.mean(axis=0)
            direction = np.linalg.svd(pts - c)[2][0]
            lines.append(np.cross([*c, 1.0], [*(c + direction), 1.0]))

        # Side k - 1 ends at corner k, side k starts there
        crossings = np.array([np.cross(lines[k - 1], lines[k]) for k in range(4)])
        quad = crossings[:, :2] / crossings[:, 2:]

    if not np.isfinite(quad).all() or np.linalg.norm(quad - start, axis=1).max() > 0.5 * cell:
        return None

    return bend(quad)


class Detector:
    """
    Finds a target's points in images.
    """

    modes: tuple = (True, False)    # refine_points values accepted, first is the default

    def __init__(self, target):
        self.target = target

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} target={self.target!r}>"

    def _empty(self) -> np.ndarray:
        return np.full((self.target.points_count, 2), np.nan, dtype=np.float32)

    def detect(self,
        frame: ArrayLike,
        K: Optional[ArrayLike] = None,
        D: Optional[ArrayLike] = None,
        refine_points: Union[bool, str, None] = None,
        **kwargs
    ) -> Detection:
        """
        Args:
            frame: image data (grayscale or RGB)
            K, D: intrinsics and distortion, if known (a K with fx <= 1 is a placeholder: neither is used)
            refine_points: one of the detector's 'modes' (None: the default)
            kwargs: detector-specific options

        Returns:
            Detection with (N, 2) image points, NaN for unseen ones
        """

        refine_points = self.modes[0] if refine_points is None else refine_points
        if refine_points not in self.modes:
            raise ValueError(f"refine_points: one of {self.modes}, not {refine_points!r}")

        frame = np.asarray(frame)
        if frame.ndim == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

        K = np.asarray(K) if K is not None and np.asarray(K)[0, 0] > 1.0 else None
        D = np.asarray(D) if K is not None and D is not None else None

        return self._detect(frame, K, D, refine_points, **kwargs)

    def _detect(self, frame: np.ndarray, K, D, refine_points, **kwargs) -> Detection:
        raise NotImplementedError


class ChessboardDetector(Detector):
    """
    Detects standard chessboard corners in images.

    refine_points: False: downsampled detection only, 'subpix': cornerSubPix, 'edges' (or True): edge crossings
    """

    modes = (False, True, 'edges', 'subpix')

    def __init__(self, board: 'ChessBoard', downsample_size: int = 480):
        super().__init__(board)

        self._n_inner_size: Tuple[int, int] = (board.cols - 1, board.rows - 1)

        # Classic chessboard detection is much slower than charuco so we kinda have to downsample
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

    def _detect(self, frame, K, D, refine_points, **kwargs) -> Detection:

        # Downsample image if needed, otherwise chessboard detection is way too slow
        blur = None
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
            return Detection(image_points=self._empty(), valid=False)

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
                return Detection(image_points=self._empty(), valid=False)

            if refine_points in (True, 'edges'):
                rows, cols = self._n_inner_size[::-1]
                chessboard_points, blur = edges.refine(frame, chessboard_points, lambda p: edges.grid(p, rows, cols))

        image_points = chessboard_points.reshape(-1, 2).astype(np.float32)

        return Detection(image_points=image_points, valid=True, blur=blur)


class TagDetector(Detector):
    """
    Targets made of ArUco markers or AprilTags.
    """

    def __init__(self, target, dictionary: cv2.aruco.Dictionary, border_bits: int = 1):
        super().__init__(target)

        params = cv2.aruco.DetectorParameters()
        params.markerBorderBits = border_bits
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

        self._cv_detector = cv2.aruco.ArucoDetector(dictionary, detectorParams=params)

    def _tags(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Tags in view: corners (T, 4, 2) and ids (T,).
        IDs seen more than once are dropped.
        """

        corners, ids, _ = self._cv_detector.detectMarkers(frame)

        if ids is None or len(corners) == 0:
            return np.empty((0, 4, 2), np.float32), np.empty(0, int)

        corners, ids = np.concatenate(corners).reshape(-1, 4, 2), ids.ravel()
        seen, counts = np.unique(ids, return_counts=True)
        keep = np.isin(ids, seen[counts == 1])

        return corners[keep], ids[keep]


class CharucoDetector(TagDetector):
    """
    Detects ChArUco board corners in images.

    refine_markers: finds missed markers from the board's layout (refineDetectedMarkers)
    refine_points: 'edges' (or True): edge crossings, 'subpix': cornerSubPix, False: interpolated from the markers
    """

    modes = ('edges', True, 'subpix', False)

    def __init__(self, board: 'CharucoBoard'):
        super().__init__(board, board.aruco_dict, board.padding)

        self._board_opencv = board.to_opencv()

        self._zero_zone = (-1, -1)
        self._subpix_criteria: Tuple[int, int, float] = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 20, 0.1)

        # White margin between a square edge and the marker (fraction of the square)
        self._margin = (1 - self._board_opencv.getMarkerLength() / self._board_opencv.getSquareLength()) / 2

        # Corners and markers on the board (for corners with unseen neighbours)
        self._square = self._board_opencv.getSquareLength()
        self._corners_xy = np.asarray(self._board_opencv.getChessboardCorners(), np.float64)[:, :2]
        self._markers_xy = {
            int(i): np.asarray(m, np.float64)[:, :2]
                for i, m in zip(np.ravel(self._board_opencv.getIds()), self._board_opencv.getObjPoints())
        }

        # Safe ID mapping (in case of false positive Aruco marker detections) with a big safety on the largest ID
        self._id_lookup_map = np.full((board.rows * board.cols) + 100, -1, dtype=np.int32)
        self._id_lookup_map[:board.points_count] = np.arange(board.points_count)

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

    def _detect(self,
            frame,
            K,
            D,
            refine_points,
            refine_markers: bool = True,
            distortion_model: str = 'standard',
            **kwargs
        ) -> Detection:

        image_points = self._empty()

        markers, marker_ids, rejected = self._cv_detector.detectMarkers(frame)

        if marker_ids is not None and len(marker_ids) and refine_markers:
            # Camera parameters only from OpenCV 4.9 (known bug before: https://github.com/opencv/opencv/pull/24139)
            # (and OpenCV can't use a fisheye's)
            camera = dict(cameraMatrix=K, distCoeffs=D) if K is not None and distortion_model != 'fisheye' and \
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

        blur = None

        if refine_points == 'subpix':
            image_points = self._subpix(frame, image_points, np.concatenate(markers))

        elif refine_points:
            axes = self._axes(image_points, markers, marker_ids)
            rows, cols = self.target.rows - 1, self.target.cols - 1
            image_points, blur = edges.refine(frame, image_points, lambda p: edges.grid(p, rows, cols, axes),
                                              clear=self._margin)

        return Detection(image_points=image_points, valid=True, blur=blur)


class AprilGridDetector(TagDetector):
    """
    Detects the tag corners of an AprilGrid (corners that can't be refined are dropped).

    refine_points: 'edges' (or True): edge crossings (needs corner squares), 'subpix': cornerSubPix,
                   False: ArUco's corners (0.5-2 px off, for previews only)
    """

    modes = ('edges', True, 'subpix', False)

    def __init__(self,
            board: 'AprilGrid',
            min_tags: int = 2
        ):
        super().__init__(board, board.aruco_dict, board.border_bits)

        self._min_tags = min_tags

        self._max_win = 11      # Largest subpixel window (half-size, px)
        self._subpix_criteria: Tuple[int, int, float] = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)

        # Clean area around a corner (as fraction of tag side)
        self._room = 0.8 * min(board.border_bits / board.tag_bits, board.tag_spacing)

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

        ids = self.target.tag_corner_ids
        q = points[ids]

        out = []
        for d in (np.roll(q, -1, axis=1) - q, np.roll(q, 1, axis=1) - q):
            length = np.linalg.norm(d, axis=-1)

            e, side = np.full((len(points), 2), np.nan), np.full(len(points), np.nan)

            with np.errstate(divide='ignore', invalid='ignore'):
                e[ids] = d / length[..., None]

            side[ids] = self.target.tag_spacing * length
            out += [e, side]

        u, su, v, sv = out

        return u, v, su, sv

    def _detect(self, frame, K, D, refine_points, **kwargs) -> Detection:
        board = self.target

        if refine_points == 'edges' and not board.corner_squares:
            raise ValueError("refine_points='edges' needs an AprilGrid with corner squares")

        image_points = self._empty()

        corners, tags = self._tags(frame)
        tags = tags - board.first_id

        keep = (tags >= 0) & (tags < board.rows * board.cols)
        if keep.sum() < self._min_tags:
            return Detection(image_points=image_points, valid=False)

        corners, tags = corners[keep], tags[keep]
        refined = self._subpix(frame, corners) if refine_points else corners
        image_points[board.tag_corner_ids[tags].ravel()] = refined.reshape(-1, 2)

        blur = None
        if refine_points in (True, 'edges') and board.corner_squares:
            start = image_points.copy()
            start[board.tag_corner_ids[tags].ravel()] = np.where(np.isfinite(refined), refined, corners).reshape(-1, 2)

            fitted, blur = edges.refine(frame, start, self._edges)
            image_points = np.where(np.isfinite(fitted), fitted, image_points)

        kept = np.isfinite(image_points[board.tag_corner_ids]).all(-1).any(-1).sum()

        return Detection(image_points=image_points, valid=bool(kept >= self._min_tags), blur=blur)


class MarkerDetector(TagDetector):
    """
    Detects single markers.
    """

    def __init__(self,
            markers: 'Markers',
            gamma: float = 1.0,                 # (2.2: sRGB, 1.0: linear)
            min_cell: float = 6.0,              # in px
            max_shift: float = 0.25,            # Largest move of an interior point from its prediction (cells)
            max_residual: float = 1.0,          # px, largest distance to the homography of the marker's points
            distortion_model: str = 'standard'
        ):
        super().__init__(markers, markers.aruco_dict, markers.border_bits)

        self.gamma = gamma
        self.distortion_model = distortion_model

        self.min_cell = min_cell
        self.max_shift = max_shift
        self.max_residual = max_residual

    def _inside(self, image: np.ndarray, quad: np.ndarray, grid: np.ndarray) -> np.ndarray:
        """
        Interior points of one marker (NaN if not found or off the homography).
        """
        out = np.full((len(grid) - 4, 2), np.nan)

        cell = cv2.arcLength(quad.astype(np.float32), True) / (4 * self.target.tag_bits)
        if cell < self.min_cell:
            return out

        H = cv2.getPerspectiveTransform(grid[:4].astype(np.float32), quad.astype(np.float32))
        guess = cv2.perspectiveTransform(grid[None, 4:], H)[0]

        radius = max(2, int(0.4 * cell))    # stay within the 4 cells around the vertex

        for k, (x0, y0) in enumerate(guess):
            p = saddle(image, x0, y0, radius)
            if p is not None and np.hypot(p[0] - x0, p[1] - y0) <= self.max_shift * cell:
                out[k] = p

        # Outlier removal: fit a homography to all the marker's points, drop the interior point furthest from it, refit
        # (outer corners never dropped)
        while (ok := np.flatnonzero(np.isfinite(out[:, 0]))).size:
            H, _ = cv2.findHomography(np.vstack([grid[:4], grid[4:][ok]]), np.vstack([quad, out[ok]]))
            res = np.linalg.norm(cv2.perspectiveTransform(grid[None, 4:][:, ok], H)[0] - out[ok], axis=1)

            worst = int(np.argmax(res))
            if res[worst] <= self.max_residual:
                break

            out[ok[worst]] = np.nan

        return out

    def _detect(self, frame, K, D, refine_points, **kwargs) -> Detection:

        markers = self.target
        image_points = self._empty()

        corners, ids = self._tags(frame)
        keep = np.isin(ids, markers.ids)

        corners = corners[keep].astype(np.float64)
        ids = ids[keep]

        if refine_points and len(ids):
            top = np.iinfo(frame.dtype).max if np.issubdtype(frame.dtype, np.integer) else 1.0

            image = (top * (frame.astype(np.float32) / top) ** self.gamma).astype(np.float32)

            flat = None
            bend = None
            if K is not None and D is not None:
                K = K.astype(np.float64)
                D = D.astype(np.float64)
                model = self.distortion_model

                flat = lambda p: undistort_points(p, K, D, model)
                bend = lambda p: norm_to_px(apply_distortion(px_to_norm(p, K), D, model), K)

        for quad, i in zip(corners, ids):
            a, b = markers.slices[int(i)]

            if refine_points:
                quad = square_corners(image, quad, markers.tag_bits, markers.border_bits, flat, bend)
                if quad is None:
                    continue

            image_points[a:a + 4] = quad
            if refine_points and b > a + 4:
                image_points[a + 4:b] = self._inside(image, quad, markers.grid[a:b])

        return Detection(image_points=image_points, valid=bool(np.isfinite(image_points[:, 0]).any()))
