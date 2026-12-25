import warnings
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Union, Any, Tuple, Dict, Type
import cv2
import numpy as np
import rtoml
from numpy.typing import ArrayLike
from lucida.core.mixins import Versioned, mutates
from lucida.geometry import transform_points


class CalibrationTarget(ABC):
    """Anything with known points that can be detected for calibration."""

    _types: Dict[str, Type['CalibrationTarget']] = {}

    def __init_subclass__(cls, type_name: Optional[str] = None, **kwargs):
        """type_name: the 'type' written in the TOML files."""
        super().__init_subclass__(**kwargs)
        if type_name is not None:
            CalibrationTarget._types[type_name] = cls

    @property
    @abstractmethod
    def points_count(self) -> int: ...

    @abstractmethod
    def get_detector(self): ...

    @abstractmethod
    def to_dict(self) -> dict: ...

    @classmethod
    @abstractmethod
    def from_dict(cls, data: dict) -> 'CalibrationTarget': ...

    def copy(self):
        return self.from_dict(self.to_dict())

    @property
    def ambiguities(self) -> int:
        """
        In-plane turns that the detector can't tell apart:
        0: none, 1: half turn, 2: half turn + quarter turns
        """
        return 0

    @property
    def turns(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        In-plane turns that the detector can't tell apart (R, 4, 4), and for each, the points order (R, N).
        """

        points = np.asarray(self.object_points, dtype=np.float64)
        if not self.ambiguities:
            return np.eye(4)[None], np.arange(len(points))[None]

        cx, cy, _ = points.mean(axis=0)
        quarter = np.array([
            [0.0, -1.0,  0.0, cx + cy],
            [1.0,  0.0,  0.0, cy - cx],
            [0.0,  0.0,  1.0, 0.0],
            [0.0,  0.0,  0.0, 1.0]
        ])
        turns = np.stack([np.linalg.matrix_power(quarter, k) for k in ((0, 2), (0, 1, 2, 3))[self.ambiguities - 1]])

        turned = transform_points(points, turns)
        orders = np.argmin(np.linalg.norm(turned[:, :, None] - points, axis=-1), axis=-1)

        return turns, orders

    def same_pattern(self, other: 'CalibrationTarget') -> bool:
        """Whether it is the same target (apart from measured or refined points)."""
        mine, theirs = self.to_dict(), other.to_dict()
        mine.pop('points', None)
        theirs.pop('points', None)
        return mine == theirs

    def save(self, path: Union[Path, str]):
        """Saves the target definition to a TOML file."""
        Path(path).write_text(rtoml.dumps(self.to_dict()), encoding='utf-8')

    @staticmethod
    def load(path: Union[Path, str]) -> 'CalibrationTarget':
        """Loads any target from a TOML file (the class is given by the file's 'type', even if called on a subclass)."""

        data = rtoml.load(Path(path))
        type_name = data.get('type', 'chess')

        if type_name not in CalibrationTarget._types:
            raise ValueError(f"Unknown board type '{type_name}'")

        return CalibrationTarget._types[type_name].from_dict(data)


class ChessBoard(CalibrationTarget, Versioned, type_name='chess'):

    def __init__(self,
        rows: int,
        cols: int,
        square_length: float,                  # in real-life units (e.g. mm)
        points: Optional[ArrayLike] = None     # measured or refined inner points, instead of the ideal grid
    ):

        if rows < 2 or cols < 2:
            raise ValueError(f"{type(self).__name__} must be least 2x2 squares.")

        self.rows = rows
        self.cols = cols

        if self.ambiguities:
            warnings.warn(f"{rows}x{cols} chessboard looks the same upside down: prefer odd rows + cols, or ChArUco.")

        self.square_length = square_length

        # Object points in 3D (the ones that are detected)
        xs = np.arange(1, self.cols) * self.square_length
        ys = np.arange(1, self.rows) * self.square_length
        xx, yy = np.meshgrid(xs, ys)
        self._object_points = np.stack((xx, yy, np.zeros_like(xx)), axis=-1).reshape(-1, 3).astype(np.float32)

        # Compute dimensions in real-life units
        self._width_world = float(self.cols * self.square_length)
        self._height_world = float(self.rows * self.square_length)
        self._diagonal_world = float(np.linalg.norm([self._width_world, self._height_world]))

        self._N = self._object_points.shape[0]
        self._grid_points = self._object_points
        if points is not None:
            self.object_points = np.array(points)

        # Board outer corners in 3D (these ones aren't detected)
        self._corners = np.array([
            [0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]
        ], dtype=np.float32) * [self.cols, self.rows, 0] * self.square_length

        self._touch()

    def _repr_char(self, is_black: bool) -> str:
        return '\u2590' + '\u2588' + '\u2589' if is_black else '   '

    @property
    def ambiguities(self) -> int:
        if type(self) is not ChessBoard or (self.rows + self.cols) % 2:
            return 0
        return 2 if self.rows == self.cols else 1

    @property
    def black_parity(self) -> int:
        """Square (r, c) is black when (r + c) % 2 == black_parity (0: the top-left square is black)"""
        return 0

    def __repr__(self) -> str:
        return (f"<{self.__class__.__name__} {self.rows}x{self.cols}"
                f" (dims=[{self.width:.2f}, {self.height:.2f}], squares={self.square_length:.2f})>")

    def __str__(self) -> str:

        header = f"{self.__repr__()}\n"

        max_r, max_c = 20, 40
        display_rows = min(self.rows, max_r)
        display_cols = min(self.cols, max_c)
        truncated_c = self.cols > max_c
        truncated_r = self.rows > max_r

        grid_lines = []
        for r in range(display_rows):
            line_content = ""
            for c in range(display_cols):
                is_black = (r + c) % 2 == self.black_parity
                line_content += self._repr_char(is_black)

            if truncated_c:
                line_content += ".."
            grid_lines.append(line_content)

        inner_width = len(grid_lines[0])

        label = f"  {self.rows}x{self.cols} "
        if len(label) + 2 <= inner_width:
            dash_count = inner_width - len(label)
            left_dashes = '─' * (dash_count // 2)
            right_dashes = '─' * (dash_count - len(left_dashes))
            top_border = f" ╭{left_dashes}{label}{right_dashes}╮"
        else:
            top_border = f"  {label}\n╭{'─' * inner_width}╮"

        bot_border = f" ╰{'─' * inner_width}╯"

        res = [top_border]
        for line in grid_lines:
            res.append(f" │{line}│")

        if truncated_r:
            res.append(f" │{': ' * (inner_width // 2)}│")
            res.append(bot_border)
        else:
            res.append(bot_border)
        return header + "\n".join(res)

    @property
    def shape(self):
        return self.rows, self.cols

    @property
    def dimensions(self) -> Tuple[float, float]:
        return self.width, self.height

    @property
    def object_points(self) -> np.ndarray:
        """
        Returns the 3D locations in object-local space of the inner points: the ideal grid (X, Y, Z=0), unless
        measured or refined points were set (a printed board is rarely exactly the ideal grid).
        """
        return self._object_points

    @object_points.setter
    @mutates
    def object_points(self, points: Optional[ArrayLike]):
        """None: restore ideal grid."""
        if points is None:
            self._object_points = self._grid_points
            return

        points = np.asarray(points, dtype=np.float32)
        if points.shape != (self._N, 3) or not np.isfinite(points).all():
            raise ValueError(f"{type(self).__name__} has {self._N} inner points, expected finite ({self._N}, 3) points.")

        self._object_points = points

    @property
    def is_grid(self) -> bool:
        """False if the inner points were measured or refined (i.e. not the ideal grid)."""
        return self._object_points is self._grid_points

    @property
    def corner_points(self) -> np.ndarray:
        """Returns the 3D locations in object-local space (X, Y, Z=0) of the outer corners."""
        return self._corners

    @property
    def points_count(self) -> int:
        return self._N

    @property
    def width(self) -> float:
        return self._width_world

    @property
    def height(self) -> float:
        return self._height_world

    @property
    def diagonal(self) -> float:
        return self._diagonal_world

    def to_opencv(self):
        raise NotImplementedError()

    def get_detector(self):
        from lucida.calibration.detectors import ChessboardDetector
        return ChessboardDetector(self)

    def to_array(self, square_size_px: Optional[int] = None) -> np.ndarray:
        s = square_size_px if square_size_px else 1
        return ((np.indices((self.rows * s, self.cols * s)) // s).sum(axis=0) % 2).astype(np.uint8) * 255

    def to_svg(self, multi_size=False, factor=2.0, dpi=1200) -> str:
        return generate_board_svg(self, multi_size=multi_size, sizes_factor=factor, dpi=dpi)

    def to_dict(self) -> dict:
        d = {
            'type': 'chess',
            'rows': self.rows,
            'cols': self.cols,
            'square_length': self.square_length,
        }
        if not self.is_grid:
            d['points'] = [[round(float(v), 6) for v in p] for p in self._object_points]
        return d

    @classmethod
    def from_dict(cls, data: dict) -> 'ChessBoard':
        return cls(rows=data['rows'], cols=data['cols'], square_length=data['square_length'],
                   points=data.get('points'))


class CharucoBoard(ChessBoard, type_name='charuco'):

    def __init__(self,
        rows: int,
        cols: int,
        square_length: float,  # in real-life units (e.g. mm)
        marker_size: int = 4,
        margin: int = 1,
        padding: int = 1,  # black margin inside the markers (i.e. OpenCV's borderBits)
        marker_length: Optional[float] = None,  # override the derived marker length
        legacy: bool = False,   # old OpenCV layout (pre-4.6)
        first_id: int = 0,      # id of first marker (e.g. several boards from one dictionary)
        points: Optional[ArrayLike] = None   # measured or refined inner points (not the ideal grid)
    ):
        super().__init__(rows, cols, square_length, points)

        self.legacy = legacy
        self.first_id = first_id

        self.markers_size = max(1, marker_size)
        self.margin = max(0, margin)

        self.all_dict_sizes = [50, 100, 250, 1000]
        self.padding = padding

        mk_l_bits = self.markers_size + padding * 2
        sq_l_bits = mk_l_bits + self.margin * 2

        self._given_marker_length = marker_length is not None
        self.marker_length = marker_length if self._given_marker_length else mk_l_bits / sq_l_bits * self.square_length

        dict_size = next(s for s in self.all_dict_sizes if s >= self.first_id + self.rows * self.cols)
        self.dict_name = f'DICT_{self.markers_size}X{self.markers_size}_{dict_size}'

        self.aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dict_name))

    def __repr__(self) -> str:
        return (f"<{self.__class__.__name__} {self.rows}x{self.cols}"
                f" (dims=[{self.width:.2f}, {self.height:.2f}],"
                f" squares={self.square_length:.2f},"
                f" markers={self.marker_length:.3f}"
                f"{', legacy' if self.legacy else ''}{f', first_id={self.first_id}' if self.first_id else ''})>")

    @property
    def black_parity(self) -> int:
        return int(self.legacy and self.rows % 2 == 0)

    def _repr_char(self, is_black: bool) -> str:
        return '\u2590' + '\u2588' + '\u2589' if is_black else ' ' + '□' + ' '

    def get_detector(self):
        from lucida.calibration.detectors import CharucoDetector
        return CharucoDetector(self)

    def to_opencv(self) -> cv2.aruco.CharucoBoard:
        board = cv2.aruco.CharucoBoard(
            (self.cols, self.rows),   # number of chessboard squares in x and y directions
            self.square_length,       # chessboard square side length (real world units)
            self.marker_length,       # marker side length (same unit as square_length)
            self.aruco_dict,
            np.arange(self.first_id, self.first_id + self.rows * self.cols // 2)
        )
        board.setLegacyPattern(self.legacy)

        return board

    def to_array(self, square_size_px: Optional[int] = None) -> np.ndarray:
        side_pixels = self.markers_size + 2 * self.padding + 2 * self.margin
        w = self.cols * side_pixels + 2 * self.margin
        h = self.rows * side_pixels + 2 * self.margin
        s = square_size_px if square_size_px else 1
        return self.to_opencv().generateImage((w * s, h * s), marginSize=self.margin * s, borderBits=self.padding)

    def to_dict(self) -> dict:
        d = super().to_dict()
        d['type'] = 'charuco'
        d['marker_size'] = self.markers_size
        d['margin'] = self.margin
        d['padding'] = self.padding
        if self._given_marker_length:
            d['marker_length'] = self.marker_length
        d['legacy'] = self.legacy
        d['first_id'] = self.first_id
        d['points'] = d.pop('points', None)
        return {k: v for k, v in d.items() if v is not None}

    @classmethod
    def from_dict(cls, data: dict) -> 'CharucoBoard':
        return cls(
            rows=data['rows'], cols=data['cols'], square_length=data['square_length'],
            marker_size=data.get('marker_size', 4),
            margin=data.get('margin', 1),
            padding=data.get('padding', 1),
            marker_length=data.get('marker_length'),
            legacy=data.get('legacy', False),
            first_id=data.get('first_id', 0),
            points=data.get('points'),
        )


class AprilGrid(CalibrationTarget, Versioned, type_name='aprilgrid'):
    """
    A grid of AprilTags (tag_spacing x tag_size apart), with small black squares at each junction of
    tag corners.

    Grid is numbered row-major from the bottom-left, with tag 0 at the bottom-left and ids row-major:

        12-----13  14-----15
        | tag 2 |  | tag 3 |
        8-------9  10-----11
        4-------5  6-------7
        | tag 0 |  | tag 1 |
        0-------1  2-------3
    """

    def __init__(self,
        rows: int,      # tags
        cols: int,
        tag_size: float,            # edge to edge of the black border, in real-life units (e.g. mm)
        tag_spacing: float = 0.3,   # gap between tags, as ratio of tag size
        family: str = '36h11',
        first_id: int = 0,
        corner_squares: bool = True,          # Whether there are black squares at the junctions
        points: Optional[ArrayLike] = None    # Measured or refined points, instead of the ideal grid
    ):

        if rows < 1 or cols < 1 or rows * cols < 2:
            raise ValueError(f'{type(self).__name__} needs at least 2 tags.')

        if tag_size <= 0 or tag_spacing <= 0:
            raise ValueError('tag_size and tag_spacing must be positive.')

        self.rows = rows
        self.cols = cols

        self.tag_size = tag_size
        self.tag_spacing = tag_spacing

        self.family = family.lower().lstrip('t')    # 't36h11' or '36h11'

        self.first_id = first_id
        self.corner_squares = corner_squares

        self.dict_name = f'DICT_APRILTAG_{self.family}'

        if not hasattr(cv2.aruco, self.dict_name):
            raise ValueError(f"Unknown AprilTag family '{family}'.")

        self.aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dict_name))

        if first_id + rows * cols > len(self.aruco_dict.bytesList):
            raise ValueError(f"{self.dict_name} has {len(self.aruco_dict.bytesList)} tags, the grid needs ids "
                             f"{first_id}-{first_id + rows * cols - 1}.")

        self.border_bits = 2    # black border around the tag's bits
        self.tag_bits = self.aruco_dict.markerSize + 2 * self.border_bits

        # Tag corners, from the bottom-left, with y down
        step = (1 + tag_spacing) * tag_size

        c = np.arange(2 * cols)
        r = np.arange(2 * rows)

        xx = c // 2 * step + c % 2 * tag_size
        yy = (rows - 1) * step + tag_size - (r // 2 * step + r % 2 * tag_size)
        xx, yy = np.meshgrid(xx, yy)

        self._grid_points = np.stack((xx, yy, np.zeros_like(xx)), axis=-1).reshape(-1, 3).astype(np.float32)
        self._object_points = self._grid_points
        self._N = len(self._grid_points)

        if points is not None:
            self.object_points = np.array(points)

        # Point indices of each tag's corners in OpenCV order (top-left, top-right, bottom-right,
        # bottom-left of its marker image, which is the printed tag turned by 180 degrees)
        tags = np.arange(rows * cols)
        base = tags // cols * 4 * cols + tags % cols * 2

        self.tag_corner_ids = np.stack([base + 1, base, base + 2 * cols, base + 2 * cols + 1], axis=1)

        self._width_world = float(cols * tag_size + (cols - 1) * tag_spacing * tag_size)
        self._height_world = float(rows * tag_size + (rows - 1) * tag_spacing * tag_size)
        self._diagonal_world = float(np.hypot(self._width_world, self._height_world))

        self._touch()

    def __repr__(self) -> str:
        return (
            f"<{self.__class__.__name__} {self.rows}x{self.cols} tags {self.family}"
            f" (dims=[{self.width:.2f}, {self.height:.2f}], tags={self.tag_size:.2f},"
            f" spacing={self.tag_spacing:g}{f', first_id={self.first_id}' if self.first_id else ''})>"
        )

    @property
    def shape(self):
        return self.rows, self.cols

    @property
    def dimensions(self) -> Tuple[float, float]:
        return self.width, self.height

    @property
    def object_points(self) -> np.ndarray:
        """
        Tag corners in object-local space (X, Y, Z=0): ideal grid, unless measured or refined.
        """
        return self._object_points

    @object_points.setter
    @mutates
    def object_points(self, points: Optional[ArrayLike]):
        """None: restore ideal grid."""
        if points is None:
            self._object_points = self._grid_points
            return

        points = np.asarray(points, dtype=np.float32)
        if points.shape != (self._N, 3) or not np.isfinite(points).all():
            raise ValueError(f"{type(self).__name__} has {self._N} points, expected finite ({self._N}, 3) points.")

        self._object_points = points

    @property
    def is_grid(self) -> bool:
        return self._object_points is self._grid_points

    @property
    def corner_points(self) -> np.ndarray:
        """Outer corners of the tag area (X, Y, Z=0)."""
        return np.array([[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]], dtype=np.float32) * [self.width, self.height, 0]

    @property
    def points_count(self) -> int:
        return self._N

    @property
    def square_length(self) -> float:
        """Board's scale for tolerances expressed per square."""
        return self.tag_size

    @property
    def width(self) -> float:
        return self._width_world

    @property
    def height(self) -> float:
        return self._height_world

    @property
    def diagonal(self) -> float:
        return self._diagonal_world

    def get_detector(self):
        from lucida.calibration.detectors import AprilGridDetector
        return AprilGridDetector(self)

    def tag_image(self, i: int, bit_px: int = 1) -> np.ndarray:
        """
        Tag i as printed (with its black border).
        """
        side = self.tag_bits * bit_px
        img = self.aruco_dict.generateImageMarker(self.first_id + i, side, borderBits=self.border_bits)
        return np.ascontiguousarray(np.rot90(img, 2))

    def _layout(self) -> Tuple[list, list, float]:
        """
        Black tag and corner square rectangles (x, y of the top-left, side) in a y-down page frame, and the margin
        """
        t, s = self.tag_size, self.tag_spacing * self.tag_size
        margin = s if self.corner_squares else 0.0
        step = t + s

        tags, squares = [], []
        for i in range(self.rows * self.cols):
            x = margin + i % self.cols * step
            y = margin + (self.rows - 1 - i // self.cols) * step    # tag 0 at the bottom
            tags.append((x, y, t))

            if self.corner_squares:
                squares += [(x - s, y - s, s), (x + t, y - s, s), (x + t, y + t, s), (x - s, y + t, s)]

        return tags, list(dict.fromkeys(squares)), margin

    def to_array(self, bit_px: int = 10, quiet_zone: Optional[float] = None) -> np.ndarray:
        """
        Renders the board with bit_px pixels per tag bit.
            quiet_zone: white margin around the board, in tag sizes (default: one tag spacing)
        """

        unit = self.tag_bits * bit_px / self.tag_size     # px per world unit
        quiet = (self.tag_spacing if quiet_zone is None else quiet_zone) * self.tag_size

        tags, squares, margin = self._layout()

        w = int(round((self.width + 2 * (margin + quiet)) * unit))
        h = int(round((self.height + 2 * (margin + quiet)) * unit))

        img = np.full((h, w), 255, dtype=np.uint8)

        def px(v):
            return int(round((v + quiet) * unit))

        for x, y, side in squares:
            img[px(y):px(y + side), px(x):px(x + side)] = 0

        for i, (x, y, side) in enumerate(tags):
            tag = self.tag_image(i, bit_px)
            img[px(y):px(y) + tag.shape[0], px(x):px(x) + tag.shape[1]] = tag

        return img

    def to_svg(self, multi_size=False, factor=2.0, dpi=1200) -> str:
        """
        Printable SVG, world units = mm, on an A4 page (or larger if board doesn't fit).
        """
        if multi_size:
            raise NotImplementedError(f"multi_size is not implemented for {type(self).__name__}.")

        tags, squares, margin = self._layout()
        board_w, board_h = self.width + 2 * margin, self.height + 2 * margin
        page = np.maximum([210.0, 297.0], [board_w + 40, board_h + 60])
        ox, oy = (page[0] - board_w) / 2, (page[1] - board_h) / 2
        bit = self.tag_size / self.tag_bits

        out = [
            f'<svg version="1.1" width="{page[0]}mm" height="{page[1]}mm" viewBox="0 0 {page[0]} {page[1]}"'
            f' xmlns="http://www.w3.org/2000/svg">',
            svg_rect(0, 0, page[0], page[1], fill='#ffffff', indent=2, label='page'),
            f'  <g id="aprilgrid" transform="translate({ox}, {oy})">'
        ]

        out += [svg_rect(x, y, side, side, fill='#000000', indent=4) for x, y, side in squares]

        for i, (x, y, side) in enumerate(tags):
            out.append(f'    <g id="tag{self.first_id + i}">')
            out.append(svg_rect(x, y, side, side, fill='#000000', indent=6))

            for r, c in zip(*np.nonzero(self.tag_image(i))):
                out.append(svg_rect(x + c * bit, y + r * bit, bit, bit, fill='#ffffff', indent=6))

            out.append('    </g>')

        out.append('  </g>')

        lines = [
            f'{self.rows} x {self.cols} tags {self.family}, {self.width:.1f} x {self.height:.1f} mm',
            f'(tags: {self.tag_size:.3f} mm, spacing: {self.tag_spacing:g})'
        ]

        for k, line in enumerate(lines):
            out.append(svg_text(line, ox, oy + board_h + 8 + 5 * k, size=3.5, weight='bold', color='#000000', indent=2))

        out.append('</svg>')
        return '\n'.join(out)

    def to_dict(self) -> dict:
        d = {
            'type': 'aprilgrid',
            'rows': self.rows,
            'cols': self.cols,
            'tag_size': self.tag_size,
            'tag_spacing': self.tag_spacing,
            'family': self.family,
            'first_id': self.first_id,
            'corner_squares': self.corner_squares,
        }
        if not self.is_grid:
            d['points'] = [[round(float(v), 6) for v in p] for p in self._object_points]
        return d

    @classmethod
    def from_dict(cls, data: dict) -> 'AprilGrid':
        return cls(
            rows=data['rows'],
            cols=data['cols'],
            tag_size=data['tag_size'],
            tag_spacing=data.get('tag_spacing', 0.3),
            family=data.get('family', '36h11'),
            first_id=data.get('first_id', 0),
            corner_squares=data.get('corner_squares', True),
            points=data.get('points')
        )

    @classmethod
    def from_kalibr(cls, path: Union[Path, str], scale: float = 1000.0) -> 'AprilGrid':
        """
        Reads a Kalibr target yaml
        """
        data = {}

        for line in Path(path).read_text(encoding='utf-8').splitlines():
            key, sep, value = line.split('#', 1)[0].partition(':')
            if sep:
                data[key.strip()] = value.strip().strip('\'"')

        if data.get('target_type') != 'aprilgrid':
            raise ValueError(f"{path} is not a Kalibr AprilGrid target (target type: {data.get('target_type')}).")

        return cls(
            rows=int(data['tagRows']),
            cols=int(data['tagCols']),
            tag_size=float(data['tagSize']) * scale,
            tag_spacing=float(data['tagSpacing']),
            family=data.get('tagFamily', '36h11'),
            first_id=int(data.get('codeOffset', 0))
        )

    def to_kalibr(self, path: Union[Path, str], scale: float = 1000.0):
        """
        Writes a Kalibr target yaml
        """
        Path(path).write_text(
            f"target_type: 'aprilgrid'\ntagCols: {self.cols}\ntagRows: {self.rows}\n"
            f"tagSize: {self.tag_size / scale:g}\ntagSpacing: {self.tag_spacing:g}\n", encoding='utf-8'
        )


class Markers(CalibrationTarget, type_name='markers'):
    """
    Single markers (ArUco or AprilTag) with no layout between them.

    Each ID has a slice of the points: 4 outer corners (ArUco order), and the X-junctions if 'interior'.
    Object points are in each marker's frame.
    """

    def __init__(self,
        dictionary: str = 'DICT_4X4_50',
        length: float = 1.0,                    # Outer side of the black border, in real life units
        ids: Optional[ArrayLike] = None,        # Marker IDs used (None: the whole dictionary)
        border_bits: int = 1,                   # (AprilTags from AprilGrid / Kalibr: 2)
        interior: bool = False
    ):
        if not hasattr(cv2.aruco, dictionary):
            raise ValueError(f"Unknown ArUco dictionary '{dictionary}'.")

        self.dict_name = dictionary
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))

        size = len(self.aruco_dict.bytesList)

        self._all = ids is None

        self.ids = np.arange(size) if ids is None else np.unique(np.asarray(ids, dtype=int))
        if len(self.ids) == 0 or self.ids.min() < 0 or self.ids.max() >= size:
            raise ValueError(f"{dictionary} has ids 0-{size - 1}.")

        self.length, self.border_bits, self.interior = length, border_bits, interior

        n = self.aruco_dict.markerSize + 2 * border_bits
        self.tag_bits = n

        # Grid coordinates (bits from marker image top-left, y down)
        outer = np.array([[0, 0], [n, 0], [n, n], [0, n]], np.float64)
        grid, self.slices = [], {}

        for i in self.ids:
            xy = [outer]

            if interior:
                g = self.aruco_dict.generateImageMarker(int(i), n, borderBits=border_bits) > 127

                tl, tr, bl, br = g[:-1, :-1], g[:-1, 1:], g[1:, :-1], g[1:, 1:]
                r, c = np.nonzero((tl == br) & (tr == bl) & (tl != tr))

                xy.append(np.column_stack([c + 1, r + 1]).astype(np.float64))

            start = sum(map(len, grid))
            grid += xy
            self.slices[int(i)] = (start, start + sum(map(len, xy)))

        self.grid = np.concatenate(grid)
        self.marker_ids = np.concatenate([np.full(b - a, i) for i, (a, b) in self.slices.items()])

        s = length / n

        self.object_points = np.column_stack([
            self.grid[:, 0] * s - length / 2,
            length / 2 - self.grid[:, 1] * s,
            np.zeros(len(self.grid))
        ]).astype(np.float32)

    def __repr__(self) -> str:
        return (f"<{self.__class__.__name__} {self.dict_name} {len(self.ids)} ids, length={self.length:g}"
                f"{', interior' if self.interior else ''}>")

    @property
    def points_count(self) -> int:
        return len(self.grid)

    def get_detector(self, **kwargs):
        from lucida.calibration.detectors import MarkerDetector
        return MarkerDetector(self, **kwargs)

    def to_dict(self) -> dict:
        d = {
            'type': 'markers',
            'dictionary': self.dict_name,
            'length': self.length,
            'border_bits': self.border_bits,
            'interior': self.interior,
        }
        if not self._all:
            d['ids'] = [int(i) for i in self.ids]
        return d

    @classmethod
    def from_dict(cls, data: dict) -> 'Markers':
        return cls(
            dictionary=data['dictionary'],
            length=data['length'],
            ids=data.get('ids'),
            border_bits=data.get('border_bits', 1),
            interior=data.get('interior', False)
        )


##


def svg_rect(
        x: float, y: float,
        w: float, h: float,
        contour: Optional[str] = None,
        fill: Optional[str] = None,
        contour_width: float = 0.0,
        indent: int = 0,
        label: Optional[Any] = None
) -> str:
    spaces = ' ' * indent
    id_str = f'id="{label}" ' if label else ''
    contour = 'none' if contour is None else contour
    fill = 'none' if fill is None else fill
    return (f'{spaces}<rect {id_str}x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"'
            f' stroke="{contour}" stroke-width="{contour_width}"/>')


def svg_line(
        x1: float, x2: float,
        y1: float, y2: float,
        color: str = '#000000',
        width: float = 0.0,
        indent: int = 0,
        label: Optional[Any] = None
) -> str:
    spaces = ' ' * indent
    id_str = f'id="{label}" ' if label else ''
    return (f'{spaces}<line {id_str}x1="{x1}" x2="{x2}" y1="{y1}" y2="{y2}" stroke="{color}"'
            f' stroke-width="{width}"/>')


def svg_text(
        text: Any,
        x: float, y: float,
        font: str = 'monospace',
        size: float = 1.0,
        weight: Optional[Union[float, str]] = None,
        color: Optional[str] = None,
        contour: Optional[str] = None,
        contour_width: float = 0.0,
        indent: int = 0,
        label: Optional[Any] = None
) -> str:
    spaces = ' ' * indent
    id_str = f'id="{label}" ' if label else ''
    contour = 'none' if contour is None else contour
    fill = 'none' if color is None else color
    weight = 'normal' if weight is None else weight
    return (f'{spaces}<text {id_str}x="{x}" y="{y}" font-family="{font}" fill="{fill}"'
            f' stroke="{contour}" stroke-width="{contour_width}" font-size="{size}" font-weight="{weight}">{text}</text>')


def generate_board_svg(
        board: Union['ChessBoard', 'CharucoBoard'],
        multi_size: bool = False,
        sizes_factor: float = 2.0,
        dpi: int = 1200
) -> str:

    board_rows = board.rows
    board_cols = board.cols
    sq_l_w = board.square_length

    is_charuco = isinstance(board, CharucoBoard)

    if is_charuco:
        marker_bits = board.markers_size
        marker_length_mm = board.marker_length
        markers_dictionary = board.aruco_dict

        mk_l_bits = marker_bits + 2 * board.padding
        # Markers are whole bits, the square needn't be (a given marker_length): the white margin takes the rest
        sq_l_bits = sq_l_w / marker_length_mm * mk_l_bits
        if np.isclose(sq_l_bits, round(sq_l_bits), rtol=0, atol=1e-6):     # float rounding (0.05 / 0.04 * 8)
            sq_l_bits = round(sq_l_bits)

        # Ratios to convert between world units and bits
        w2bits = sq_l_bits / sq_l_w
        margin = (sq_l_bits - mk_l_bits) / 2

    else:
        # For classic chessboard, no markers so 1 'bit' = 1 entire square
        # 1 bit = 1 square = the square length in world units
        sq_l_bits = 1
        w2bits = 1.0 / sq_l_w  # 1 mm = 1 / sq_l_w bits
        margin = 0

    chessboard_arr = np.indices((board_rows, board_cols)).sum(axis=0) % 2 == board.black_parity

    A4_mm = np.array([210, 297])
    A4_size_bits = A4_mm * w2bits

    text_h_bits = 3.0 * w2bits
    board_s_bits = np.array([sq_l_bits * board_cols, sq_l_bits * board_rows])

    if multi_size:

        bleed = 15.0 * w2bits
        spacing = 25.0 * w2bits
        text_width = 30.0 * w2bits

        # Scales to generate: square_length x powers of the factor, from at most 1/8 of the page height, to the
        # theoretical smallest with current dpi
        min_scale = 1 / dpi * 25.4 * w2bits  # Theoretical smallest marker size with visible bits
        max_scale = A4_size_bits[1] / 8 / board_s_bits[1]
        max_scale = sizes_factor ** np.floor(np.log(max_scale) / np.log(sizes_factor) + 1e-9)

        nb_scales = int(np.ceil(np.log(max_scale / min_scale) / np.log(sizes_factor)) + 1)

        scales = np.array([max_scale / (sizes_factor ** i) for i in range(nb_scales)])

        # Position the boards on the page
        positions = [np.array([bleed, bleed])]

        # These are used when one page width is full
        x_ref, y_ref = positions[0]
        scale_ref = scales[0]

        for i in range(1, nb_scales):
            x, y = positions[i - 1]
            next_x = max(x + text_width + spacing, x + board_s_bits[0] * scales[i - 1] + spacing)
            if max(next_x + text_width, next_x + board_s_bits[0] * scales[i]) < A4_size_bits[0] - bleed:
                next_pos = np.array([next_x, y_ref])
            else:
                next_y = y_ref + board_s_bits[1] * scale_ref + text_h_bits * 4 + spacing
                next_pos = np.array([x_ref, next_y])
                x_ref, y_ref = next_pos
                scale_ref = scales[i]
            positions.append(next_pos)
    else:
        scales = [1.0]
        positions = [A4_size_bits / 2.0 - board_s_bits / 2.0]  # page centre

    # Start svg content
    svg_content = [
        f'<svg version="1.1" width="{A4_mm[0]}mm" height="{A4_mm[1]}mm"'
        f' viewBox="0 0 {A4_size_bits[0]} {A4_size_bits[1]}" xmlns="http://www.w3.org/2000/svg">',
    ]

    bg_rect = svg_rect(
        indent=2,
        label='page',
        x=0,
        y=0,
        w=A4_size_bits[0],
        h=A4_size_bits[1],
        contour='#000000',
        contour_width=0.1
    )
    svg_content.append(bg_rect)

    for board_pos, board_scale in zip(positions, scales):

        # Container group with charuco board, cutting guides and info text
        svg_content.append(f'  <g id="container" transform="translate({board_pos[0]}, {board_pos[1]})">')

        # Add cutting guides
        line_indent = 4
        cutting_line_c = 'black'
        cutting_line_w = 0.1 * w2bits

        svg_content.append(
            svg_line(
                indent=line_indent,
                x1=-2 * w2bits,
                x2=-2 * w2bits,
                y1=-2 * w2bits,
                y2=-7 * w2bits,
                color=cutting_line_c,
                width=cutting_line_w
            )
        )
        svg_content.append(
            svg_line(
                indent=line_indent,
                x1=-7 * w2bits,
                x2=-2 * w2bits,
                y1=-2 * w2bits,
                y2=-2 * w2bits,
                color=cutting_line_c,
                width=cutting_line_w
            )
        )
        svg_content.append(
            svg_line(
                indent=line_indent,
                x1=board_s_bits[0] * board_scale + 2 * w2bits,
                x2=board_s_bits[0] * board_scale + 2 * w2bits,
                y1=-2 * w2bits,
                y2=-7 * w2bits,
                color=cutting_line_c,
                width=cutting_line_w
            )
        )
        svg_content.append(
            svg_line(
                indent=line_indent,
                x1=board_s_bits[0] * board_scale + 2 * w2bits,
                x2=board_s_bits[0] * board_scale + 7 * w2bits,
                y1=-2 * w2bits,
                y2=-2 * w2bits,
                color=cutting_line_c,
                width=cutting_line_w
            )
        )
        svg_content.append(
            svg_line(
                indent=line_indent,
                x1=-2 * w2bits,
                x2=-2 * w2bits,
                y1=board_s_bits[1] * board_scale + 2 * w2bits,
                y2=board_s_bits[1] * board_scale + 7 * w2bits,
                color=cutting_line_c,
                width=cutting_line_w
            )
        )
        svg_content.append(
            svg_line(
                indent=line_indent,
                x1=-7 * w2bits,
                x2=-2 * w2bits,
                y1=board_s_bits[1] * board_scale + 2 * w2bits,
                y2=board_s_bits[1] * board_scale + 2 * w2bits,
                color=cutting_line_c,
                width=cutting_line_w
            )
        )
        svg_content.append(
            svg_line(
                indent=line_indent,
                x1=board_s_bits[0] * board_scale + 2 * w2bits,
                x2=board_s_bits[0] * board_scale + 2 * w2bits,
                y1=board_s_bits[1] * board_scale + 2 * w2bits,
                y2=board_s_bits[1] * board_scale + 7 * w2bits,
                color=cutting_line_c,
                width=cutting_line_w
            )
        )
        svg_content.append(
            svg_line(
                indent=line_indent,
                x1=board_s_bits[0] * board_scale + 2 * w2bits,
                x2=board_s_bits[0] * board_scale + 7 * w2bits,
                y1=board_s_bits[1] * board_scale + 2 * w2bits,
                y2=board_s_bits[1] * board_scale + 2 * w2bits,
                color=cutting_line_c,
                width=cutting_line_w
            )
        )

        # subcontainer group with white background
        svg_content.append(f'    <g id="subcontainer" transform="scale({board_scale})">')
        board_bg = svg_rect(
            indent=6,
            x=0,
            y=0,
            w=board_s_bits[0],
            h=board_s_bits[1],
            fill="#ffffff",
            label='background'
        )
        svg_content.append(board_bg)

        # Chessboard group
        svg_content.append('      <g id="chessboard">')

        # Add black squares
        cc, rr = np.where(chessboard_arr)
        for i, rc in enumerate(zip(rr, cc)):
            black_sq = svg_rect(
                indent=8,
                x=rc[0] * sq_l_bits,
                y=rc[1] * sq_l_bits,
                w=sq_l_bits,
                h=sq_l_bits,
                fill="#000000",
                label=i
            )
            svg_content.append(black_sq)
        svg_content.append('      </g>')

        if is_charuco:
            # Aruco markers group
            svg_content.append('      <g id="aruco_markers">')

            # Add Aruco markers
            cc, rr = np.where(~chessboard_arr)
            for i, rc in enumerate(zip(rr, cc)):
                marker = markers_dictionary.generateImageMarker(board.first_id + i, mk_l_bits, mk_l_bits,
                                                                borderBits=board.padding).astype(bool)
                py, px = np.where(marker)
                svg_content.append(f'        <g id="{i}">')

                marker_bg = svg_rect(
                    indent=10,
                    x=rc[0] * sq_l_bits + margin,
                    y=rc[1] * sq_l_bits + margin,
                    w=mk_l_bits,
                    h=mk_l_bits,
                    fill="#000000"
                )
                svg_content.append(marker_bg)

                for x, y in zip(px, py):
                    marker_white_px = svg_rect(
                        indent=10,
                        x=rc[0] * sq_l_bits + x + margin,
                        y=rc[1] * sq_l_bits + y + margin,
                        w=1,
                        h=1,
                        fill="#ffffff"
                    )
                    svg_content.append(marker_white_px)
                svg_content.append('        </g>')
            svg_content.append('      </g>')
        svg_content.append('    </g>')

        # Add text with sizes
        board_size_txt = svg_text(
            text=f'{board_scale * sq_l_w * board_rows:.1f} x {board_scale * sq_l_w * board_cols:.1f} mm',
            x=0,
            y=board_s_bits[1] * board_scale + text_h_bits * 4,
            font='monospace',
            size=text_h_bits,
            weight='bold',
            color='#000000',
            indent=4,
            )
        svg_content.append(board_size_txt)

        square_size_txt = svg_text(
            text=f'(squares: {board_scale * sq_l_w:.3f} mm)',
            x=0,
            y=board_s_bits[1] * board_scale + text_h_bits * 5,
            font='monospace',
            size=text_h_bits,
            weight='bold',
            color='#000000',
            indent=4,
        )
        svg_content.append(square_size_txt)

        if is_charuco:
            marker_size_txt = svg_text(
                text=f'(markers: {board_scale * marker_length_mm:.3f} mm)',
                x=0,
                y=board_s_bits[1] * board_scale + text_h_bits * 6,
                font='monospace',
                size=text_h_bits,
                weight='bold',
                color='#000000',
                indent=4,
            )
            svg_content.append(marker_size_txt)

        svg_content.append('  </g>')

    svg_content.append('</svg>')

    return '\n'.join(svg_content)