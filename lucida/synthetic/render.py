from typing import Union, Tuple, List, Optional, Sequence, Iterator, Iterable
from pathlib import Path
import cv2
import numpy as np
from lucida.calibration.boards import ChessBoard, CharucoBoard, AprilGrid
from lucida.core.camera_model import CameraModel
from lucida.geometry import (
    undistort_to_norm, undistort_grid, norm_to_ray, cam_to_norm, transform_points, invert_transform,
    matrix_from_axis_angle, normalize_vector
)
from lucida.synthetic.scene import Plane
from lucida.synthetic.dirt import Dirt
from lucida.synthetic.textures import Pyramid, load_grey, load_normals
from lucida.synthetic.sensor import Sensor
from lucida.synthetic.motion import Trajectory


class Pattern:
    """
    Virtual printed board, evaluated exactly anywhere on its plane (x right, y down, facing -z).
    White paper with layers of bits painted over: checker, markers, tags, corner squares.
    """

    def __init__(self, board: Union[ChessBoard, AprilGrid], border: float = 1.0):

        pad = border * board.square_length
        self.layers = []    # (x0, y0, pitch_x, pitch_y, w, h, bits (R, C, n, m), present (R, C))

        if isinstance(board, AprilGrid):
            t, s = board.tag_size, board.tag_spacing * board.tag_size
            step = t + s
            R, C = board.rows, board.cols
            margin = s if board.corner_squares else 0.0

            if board.corner_squares:
                self.layers.append(
                    (-s, -s, step, step, s, s, np.zeros((R + 1, C + 1, 1, 1), np.uint8), np.ones((R + 1, C + 1), bool))
                )

            bits = np.stack([board.tag_image(i) for i in range(R * C)]).reshape(R, C, board.tag_bits, board.tag_bits)
            self.layers.append((0.0, 0.0, step, step, t, t, bits[::-1], np.ones((R, C), bool)))   # tag 0 at the bottom

            lo, hi = (-margin, -margin), (board.width + margin, board.height + margin)

        else:
            sq, R, C = board.square_length, board.rows, board.cols
            white = np.zeros((R, C), bool)

            if isinstance(board, CharucoBoard):
                cv_board = board.to_opencv()

                quads = np.array(cv_board.getObjPoints())[..., :2]    # (M, 4, 2), from the marker's top-left, y down
                lo, hi = quads.min(axis=1), quads.max(axis=1)

                cells = np.floor((lo + hi) / 2 / sq).astype(int)      # (M, 2) as (c, r)

                n = board.markers_size + 2 * board.padding
                bits = np.zeros((R, C, n, n), np.uint8)

                for (c, r), i in zip(cells, cv_board.getIds().ravel()):
                    bits[r, c] = board.aruco_dict.generateImageMarker(int(i), n, borderBits=board.padding)

                white[cells[:, 1], cells[:, 0]] = True
                du, dv = lo[0] - cells[0] * sq
                w, h = hi[0] - lo[0]
                self.layers.append((du, dv, sq, sq, w, h, bits, white.copy()))

            else:
                r, c = np.indices((R, C))
                white = (r + c) % 2 != board.black_parity

            checker = np.zeros((R, C, 1, 1), np.uint8)
            self.layers.insert(0, (0.0, 0.0, sq, sq, sq, sq, checker, ~white))
            lo, hi = (0.0, 0.0), (C * sq, R * sq)

        self.extent = (lo[0] - pad, lo[1] - pad, hi[0] + pad, hi[1] + pad)

        # Narrowest strip of one value (bit, gap, border)
        sizes = [pad] if pad > 0 else []
        for ox, oy, px, py, w, h, bits, _ in self.layers:
            sizes += [w / bits.shape[3], h / bits.shape[2], px - w, py - h, ox % px, oy % py]
        self.feature = min(s for s in sizes if s > 1e-9)

    def sample(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Reflectance at board points: 1 paper, 0 ink, NaN off the paper.
        """
        x0, y0, x1, y1 = self.extent
        out = np.where((x >= x0) & (x < x1) & (y >= y0) & (y < y1), 1.0, np.nan)

        for ox, oy, px, py, w, h, bits, present in self.layers:

            R, C, n, m = bits.shape

            c = np.floor((x - ox) / px).astype(np.int64)
            r = np.floor((y - oy) / py).astype(np.int64)

            dx, dy = x - ox - c * px, y - oy - r * py    # Within the cell

            hit = (r >= 0) & (r < R) & (c >= 0) & (c < C) & (dx >= 0) & (dx < w) & (dy >= 0) & (dy < h)
            hit[hit] = present[r[hit], c[hit]]

            i = np.minimum((dy[hit] / h * n).astype(np.int64), n - 1)
            j = np.minimum((dx[hit] / w * m).astype(np.int64), m - 1)

            out[hit] = bits[r[hit], c[hit], i, j] / 255.0

        return out

    def corner_free(self, x0: np.ndarray, y0: np.ndarray, x1: np.ndarray, y1: np.ndarray) -> np.ndarray:
        """
        Whether no corner of the pattern can be in the boxes [x0, x1] x [y0, y1].
        """

        def lines(v, o, p, s, n):    # cell and bit edges up to v
            c = np.floor((v - o) / p)
            return c * (n + 1) + np.minimum(np.floor((v - o - c * p) / s * n), n)

        ex0, ey0, ex1, ey1 = self.extent

        cross_x = ((x0 < ex0) & (x1 >= ex0)) | ((x0 < ex1) & (x1 >= ex1))
        cross_y = ((y0 < ey0) & (y1 >= ey0)) | ((y0 < ey1) & (y1 >= ey1))

        for ox, oy, px, py, w, h, bits, _ in self.layers:
            cross_x |= lines(x0, ox, px, w, bits.shape[3]) != lines(x1, ox, px, w, bits.shape[3])
            cross_y |= lines(y0, oy, py, h, bits.shape[2]) != lines(y1, oy, py, h, bits.shape[2])

        return ~(cross_x & cross_y)


class Renderer:
    """
    Images of a board through a synthesised lens model and the true image positions of its points.
    Board pixels are supersampled, the rest of the scene gets one ray per pixel.
    """

    def __init__(self,
        camera: CameraModel,
        board: Union[ChessBoard, AprilGrid],
        supersample: int = 4,
        border: float = 1.0,     # White paper around the pattern, in squares
        ink: float = 0.06,       # Reflectance of the print
        paper: float = 0.9,
        texture: Union[np.ndarray, str, Path, None] = None,    # Image of blank paper: the board's is as uneven
        normals: Union[np.ndarray, str, Path, None] = None,
        light: Optional[Sequence[float]] = None,    # Towards the light (world), length: strength (ambient light: 1.0)
        dirt: float = 0.0,       # Stains, specks and fibres over the board (0.0 to 1.0)
        background: float = 0.4,        # Where no plane of the scene is
        scene: Sequence[Plane] = (),
        sensor: Optional[Sensor] = None,
        rng: Union[int, np.random.Generator, None] = None    # Dirt, sensor noise
    ):

        self.camera = camera
        self.board = board

        self.pattern = Pattern(board, border)

        self.ink, self.paper, self.background = ink, paper, background
        self.scene, self.sensor, self.rng = list(scene), sensor, np.random.default_rng(rng)
        self._backdrop = None   # (key, values, depths)

        x0, y0, x1, y1 = self.pattern.extent
        self.dirt = Dirt(dirt, (x1 - x0, y1 - y0), self.rng) if dirt else None
        self.texture = None
        if texture is not None:
            grey = load_grey(texture)
            self.texture = Pyramid(grey / np.median(grey))     # `paper` sets the level

        if (normals is None) != (light is None):
            raise ValueError("Both `normals` and `light` must be passed")

        self.normals = None if normals is None else Pyramid(load_normals(normals))
        self.light = None if light is None else np.asarray(light, dtype=np.float64)

        steps = (np.arange(supersample) + 0.5) / supersample - 0.5
        self.steps = [(a, b) for b in steps for a in steps]

        self._lens = None       # (intrinsics, version) the rays were traced for

    def _trace_pixels(self):
        """
        Normalised ray of each pixel's centre and corners (NaN: none), and the centres' derivatives along u and v.
        """

        intr = self.camera.intrinsics

        with intr.lock:
            if self._lens is not None and self._lens[0] is intr and self._lens[1] == intr.version:
                return

            w, h = intr.image_size

            lens = intr.K, intr.D, intr.distortion_model
            rays = undistort_grid(np.arange(w), np.arange(h), *lens)
            corners = undistort_grid(np.arange(w + 1) - 0.5, np.arange(h + 1) - 0.5, *lens)

            self.du = np.gradient(rays, axis=1, edge_order=2).reshape(-1, 2)
            self.dv = np.gradient(rays, axis=0, edge_order=2).reshape(-1, 2)

            self.rays = rays.reshape(-1, 2)
            self.corners = corners.reshape(-1, 2)

            self._rays32 = self.rays[:, 0].astype(np.float32), self.rays[:, 1].astype(np.float32)
            self._lens = (intr, intr.version)

    def _pose(self, T_board: np.ndarray):
        """
        Board-to-camera transform, and whether the printed side (-z) is seen.
        """
        T = self.camera.T @ np.asarray(T_board, dtype=np.float64)
        return T, invert_transform(T)[2, 3] < 0

    def _scene(self):
        """
        Value and depth (camera z) of the scene's nearest plane along each pixel's ray (background, inf: none)
        """

        self._trace_pixels()

        T = np.asarray(self.camera.T, dtype=np.float64)

        key = (self._lens[1], T.tobytes(), self.background, tuple(map(id, self.scene)))

        if self._backdrop is None or self._backdrop[0] != key:
            values = np.where(np.isfinite(self.rays).all(axis=1), self.background, 0.0)
            depths = np.full(len(values), np.inf)

            for plane in self.scene:
                v, z = plane.trace(self.rays, self.du, self.dv, T)
                nearer = z < depths
                values[nearer] = v[nearer]
                depths[nearer] = z[nearer]

            self._backdrop = (key, values, depths)

        return self._backdrop[1:]

    def _levels(self, idx: np.ndarray, H: np.ndarray, light: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Reflectance of the board's ink and paper at each pixel (flat indices).
        light: x right, y up, z out of the visible side
        """

        ink, paper = np.full(len(idx), self.ink), np.full(len(idx), self.paper)
        if len(idx) == 0 or (self.texture is None and self.normals is None and self.dirt is None):
            return ink, paper

        x0, y0, x1, y1 = self.pattern.extent
        size = np.array([x1 - x0, y1 - y0])

        around = []
        for rays in (self.rays[idx], self.rays[idx] + self.du[idx], self.rays[idx] + self.dv[idx]):
            q = rays @ H[:, :2].T + H[:, 2]

            with np.errstate(divide='ignore', invalid='ignore'):
                xy = (q[:, :2] / q[:, 2:] - (x0, y0)) / size

            around.append(np.clip(np.nan_to_num(xy), -1, 2))    # (pixels around the paper can be anywhere)

        def sample(image):
            wh = np.array(image.levels[0].shape[1::-1])
            fit = size * (wh / size).min() / wh
            return image.sample(*(p * fit for p in around))

        if self.texture is not None:
            shade = sample(self.texture)
            ink, paper = ink * shade, paper * shade

        if self.dirt is not None:
            keep, add = sample(self.dirt).T
            ink, paper = keep * ink + add, keep * paper + add

        if self.normals is not None:
            shade = (1 + np.maximum(sample(self.normals) @ light, 0)) / (1 + max(light[2], 0))
            ink, paper = ink * shade, paper * shade

        return ink, paper

    def _radiance(self, T_board: np.ndarray, steps: Optional[Sequence[Tuple[float, float]]] = None):
        """
        Pixels the board may cover (flat indices), reflectance and depth (camera z).
        steps: fixed sample offsets (px) for every pixel, instead of adaptive supersampling (motion blur).
        """

        T, front = self._pose(T_board)
        self._trace_pixels()
        values, depths = self._scene()

        # Normalised image plane -> board plane (X, Y, 1) / z
        H = np.linalg.inv(T[:3, [0, 1, 3]])
        w, h = self.camera.image_size

        # Only trace pixels near the paper (the dilation covers float32 rounding)
        rx, ry = self._rays32
        H32 = H.astype(np.float32)

        a, b, c = (H32[i, 0] * rx + H32[i, 1] * ry + H32[i, 2] for i in range(3))
        x0, y0, x1, y1 = np.float32(self.pattern.extent)

        on = (c > 0) & (a >= x0 * c) & (a < x1 * c) & (b >= y0 * c) & (b < y1 * c)
        on = cv2.dilate(on.reshape(h, w).view(np.uint8), np.ones((5, 5), np.uint8)).view(bool)
        idx = np.flatnonzero(on)

        behind, scene = depths[idx], values[idx]
        light = None
        if self.light is not None:      # y down, printed side towards -z
            light = np.asarray(T_board)[:3, :3].T @ self.light * (1, -1, -1 if front else 1)
        ink, paper = self._levels(idx, H, light)

        def sample(q, hidden=None):
            """Reflectance r at board points q, depth z, board point x,y"""

            with np.errstate(divide='ignore', invalid='ignore'):
                z = 1 / q[:, 2]
                x, y = q[:, 0] * z, q[:, 1] * z

            ok = q[:, 2] > 0

            if hidden is not None:
                ok &= z < hidden      # no occluder

            r = np.full(len(q), np.nan)
            r[ok] = self.pattern.sample(x[ok], y[ok])
            if not front:
                r[~np.isnan(r)] = 1.0   # Back of paper

            return r, z, x, y

        if steps is not None:
            p0 = self.rays[idx] @ H[:, :2].T + H[:, 2]
            pu, pv = self.du[idx] @ H[:, :2].T, self.dv[idx] @ H[:, :2].T
            acc, seen, z_acc = np.zeros(len(idx)), np.zeros(len(idx)), np.zeros(len(idx))

            for a, b in steps:
                r, z = sample(p0 + a * pu + b * pv, behind)[:2]
                board = ~np.isnan(r)
                acc += np.where(board, ink + (paper - ink) * r, scene)
                seen += board
                z_acc += np.where(board, z, 0.0)

            with np.errstate(invalid='ignore', divide='ignore'):
                return idx, acc / len(steps), np.where(seen > 0, z_acc / seen, behind)

        # Pixel corners shared between neighbours: sampled once
        need = np.zeros((h + 1, w + 1), bool)
        for dv, du in ((0, 0), (0, 1), (1, 0), (1, 1)):
            need[dv:dv + h, du:du + w] |= on

        at = np.cumsum(need.ravel(), dtype=np.int32) - 1
        need = np.flatnonzero(need)
        c00 = idx + idx // w                    # pixel (v, u) -> its top left corner v * (w + 1) + u
        quad = at[np.stack([c00, c00 + 1, c00 + w + 1, c00 + w + 2])]      # (4, n)

        Q = self.corners[need] @ H[:, :2].T + H[:, 2]
        rq, zq, xq, yq = sample(Q)
        r = np.where(zq[quad] < behind, rq[quad], np.nan)       # (4, n)

        # Uniform pixel: same value at all corners. The rest is supersampled.
        x, y = xq[quad], yq[quad]
        with np.errstate(invalid='ignore'):
            lo = (x.min(0), y.min(0))
            hi = (x.max(0), y.max(0))

            uniform = ((np.maximum(hi[0] - lo[0], hi[1] - lo[1]) < self.pattern.feature)
                       & self.pattern.corner_free(*lo, *hi))

            for k in (1, 2, 3):
                uniform &= (r[k] == r[0]) | (np.isnan(r[k]) & np.isnan(r[0]))

        board = uniform & ~np.isnan(r[0])
        img, depth = scene.copy(), behind.copy()
        img[board] = ink[board] + (paper - ink)[board] * r[0, board]
        with np.errstate(divide='ignore'):
            depth[board] = 1 / (self.rays[idx[board]] @ H[2, :2] + H[2, 2])

        mixed = np.flatnonzero(~uniform)
        q00, q10, q01, q11 = Q[quad[:, mixed]]
        acc, seen, z_acc = np.zeros(len(mixed)), np.zeros(len(mixed)), np.zeros(len(mixed))

        for a, b in self.steps:
            s, t = a + 0.5, b + 0.5
            r, z = sample((1 - s) * (1 - t) * q00 + s * (1 - t) * q10 + (1 - s) * t * q01 + s * t * q11,
                          behind[mixed])[:2]

            board = ~np.isnan(r)
            acc += np.where(board, ink[mixed] + (paper - ink)[mixed] * r, scene[mixed])
            seen += board
            z_acc += np.where(board, z, 0.0)

        img[mixed] = acc / len(self.steps)
        with np.errstate(invalid='ignore', divide='ignore'):
            depth[mixed] = np.where(seen > 0, z_acc / seen, behind[mixed])

        return idx, img, depth

    def render(self, T_board: Union[np.ndarray, Sequence[np.ndarray]]) -> np.ndarray:
        """
        Grayscale image of the board posed by T_board (4x4 board-to-world).
        A sequence of poses is averaged over (motion blur).
        """

        poses = [T_board] if np.ndim(T_board) == 2 else list(T_board)

        S = len(self.steps)
        n = len(poses)

        self._trace_pixels()
        values, depths = self._scene()
        w, h = self.camera.image_size

        change = np.zeros(len(values))
        depth = depths.copy()      # from the scene's values

        for k, T in enumerate(poses):

            idx, v, d = self._radiance(T, None if n == 1 else self.steps[k % S::n])
            change[idx] += v - values[idx]
            if k == n // 2:
                depth[idx] = d

        img = (values + change / n).reshape(h, w)
        depth = depth.reshape(h, w)

        if self.sensor is None:
            return np.clip(np.round(255.0 * img), 0, 255).astype(np.uint8)

        return self.sensor.apply(img, depth, self.rays.reshape(h, w, 2), float(self.camera.intrinsics.K[0, 0]),
                                 self.rng)

    def video(self,
        trajectory: Trajectory,
        fps: float,
        exposure: float = 0.0,
        blur_step: float = 0.5      # Max motion between averaged poses (px)
    ) -> Iterator[Tuple[float, np.ndarray, np.ndarray]]:
        """
        (time, image, truth) for each frame of the board along a trajectory.
        Truth (N, 2, NaN: not seen) is at mid-exposure; fast motion costs more renders per frame.
        """

        for t in trajectory.frames(fps):
            truth = self.truth(trajectory(t))
            n = 1
            if exposure > 0:
                ends = [self.truth(trajectory(t + s * exposure / 2)) for s in (-1, 1)]
                moved = np.linalg.norm(ends[1] - ends[0], axis=1)

                if np.isfinite(moved).any():
                    n = int(np.ceil(np.nanmax(moved) / blur_step)) + 1

                n = max(n, 2)

            times = t + exposure * (np.arange(n) / max(n - 1, 1) - 0.5) if n > 1 else [t]
            yield float(t), self.render(trajectory(times)), truth

    def poses(self,
        n: int,
        rng: Union[int, np.random.Generator, None] = None,
        size: Tuple[float, float] = (0.3, 0.8),     # Board diagonal, as a fraction of the image w
        tilt: float = 45.0,                         # Max angles in degrees
        roll: float = 30.0,
        visible: Optional[float] = None             # Min fraction of points seen (chessboards: all)
    ) -> List[np.ndarray]:
        """
        n board poses (4x4 board-to-world) facing the camera, centred all over the image.
        """

        rng = np.random.default_rng(rng)
        if visible is None:
            visible = 1.0 if type(self.board) is ChessBoard else 0.8

        intr = self.camera.intrinsics
        w, h = intr.image_size
        centre = np.array([self.board.width / 2, self.board.height / 2, 0.0])

        # Board centres spread over a shuffled grid of cells
        cols = int(np.ceil(np.sqrt(n * w / h)))
        rows = int(np.ceil(n / cols))
        cells = [(c * w / cols, r * h / rows) for r in range(rows) for c in range(cols)]

        out = []
        while len(out) < n:
            before = len(out)
            for i in rng.permutation(len(cells)):
                for _ in range(10):
                    uv = rng.uniform(cells[i], (cells[i][0] + w / cols, cells[i][1] + h / rows))
                    xy = np.asarray(undistort_to_norm(uv[None], intr.K, intr.D, intr.distortion_model))[0]

                    if not np.isfinite(xy).all():
                        continue

                    # Print facing the camera, then rolled and tilted
                    z = norm_to_ray(xy)
                    x = normalize_vector(np.array([1.0, 0, 0]) - z[0] * z)
                    a = np.deg2rad(rng.uniform(0, 360))

                    R = (np.column_stack([x, np.cross(z, x), z])
                         @ matrix_from_axis_angle(rng.uniform(-roll, roll), [0, 0, 1])
                         @ matrix_from_axis_angle(rng.uniform(0, tilt), [np.cos(a), np.sin(a), 0]))

                    dist = float(intr.K[0, 0]) * self.board.diagonal / (rng.uniform(*size) * w)
                    T = np.eye(4)
                    T[:3, :3], T[:3, 3] = R, dist * z - R @ centre
                    T = self.camera.T_c2w @ T

                    if np.isfinite(self.truth(T)).all(axis=1).mean() >= visible:
                        out.append(T)
                        break

                if len(out) == n:
                    break

            if len(out) == before:
                raise ValueError(
                    f"Found only {len(out)} of {n} poses: the board can't be seen enough "
                    f"(try smaller sizes or a lower `visible`)."
                )
        return out

    def truth(self, T_board: np.ndarray) -> np.ndarray:
        """
        True image positions (N, 2) of the board's points (NaN: not in the image, or hidden).
        """

        T, front = self._pose(T_board)
        obj = self.board.object_points.astype(np.float64)

        cam = transform_points(obj, T)
        xy = cam_to_norm(cam)

        uv = np.asarray(self.camera.project(transform_points(obj, np.asarray(T_board))))

        w, h = self.camera.image_size

        seen = front & (cam[:, 2] > 0) & np.isfinite(uv).all(axis=1)
        seen &= (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1)

        # Beyond a fold the pixel shows another ray
        intr = self.camera.intrinsics
        back = np.asarray(undistort_to_norm(np.where(seen[:, None], uv, 0.0), intr.K, intr.D, intr.distortion_model))
        seen &= np.linalg.norm(back - xy, axis=1) < 1e-6

        for plane in self.scene:
            z, hit = plane.locate(np.where(seen[:, None], xy, 0.0), self.camera.T)[2:]
            seen &= ~(hit & (z < cam[:, 2]))

        return np.where(seen[:, None], uv, np.nan)


def write_video(path: Union[str, Path], frames: Iterable[np.ndarray], fps: float, codec: str = 'FFV1') -> int:
    """
    Grayscale frames to a video file.
    """
    out, n = None, 0
    try:
        for img in frames:
            if out is None:
                out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, img.shape[1::-1], isColor=True)
                if not out.isOpened():
                    raise IOError(f"Can't write {path} with codec {codec!r}")
            out.write(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
            n += 1

    finally:
        if out is not None:
            out.release()

    return n
