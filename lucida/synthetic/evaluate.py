from dataclasses import dataclass
from typing import Sequence, List, Tuple
import numpy as np
from lucida.core.intrinsics import Intrinsics
from lucida.geometry import undistort_grid, norm_to_ray, cam_to_norm, norm_to_px, align_rotation
from .render import Renderer


@dataclass
class Evaluation:
    """
    A detector's results vs. ground truth.
    """
    views: int
    detected: int           # Views where the board was found
    expected: int           # Board points visible in the images
    found: int              # Visible points detected (good or wrong)
    spurious: int           # Points detected where none is visible
    wrong: int              # Detected too far from truth
    errors: np.ndarray      # (M, 2)
    radius: np.ndarray      # (M,) distance from the principal point (1 = image corner)

    @property
    def bias(self) -> np.ndarray:
        return self.errors.mean(axis=0) if len(self.errors) else np.full(2, np.nan)

    def percentile(self, q: float) -> float:
        return float(np.percentile(np.linalg.norm(self.errors, axis=1), q)) if len(self.errors) else np.nan

    def by_radius(self, bands: int = 4) -> List[Tuple[float, float, int, float]]:
        """
        (from, to, count, median error) per band of distance from the principal point.
        """

        edges = np.linspace(0.0, 1.0, bands + 1)
        e = np.linalg.norm(self.errors, axis=1)

        out = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (self.radius >= lo) & ((self.radius < hi) | (hi == 1.0))
            out.append((lo, hi, int(sel.sum()), float(np.median(e[sel])) if sel.any() else np.nan))

        return out

    def __str__(self) -> str:
        bands = ', '.join(f'{lo:.2f}-{hi:.2f}: {m:.3f} ({n})' for lo, hi, n, m in self.by_radius())

        return (
            f'views {self.detected}/{self.views} detected, points {self.found}/{self.expected} found, '
            f'{self.wrong} wrong, {self.spurious} spurious\n'
            f'error (px): bias [{self.bias[0]:+.3f} {self.bias[1]:+.3f}], median {self.percentile(50):.3f}, '
            f'p95 {self.percentile(95):.3f}, max {self.percentile(100):.3f}\n'
            f'median by radius: {bands}'
        )


def evaluate(
        renderer: Renderer,
        poses: Sequence[np.ndarray],
        detector=None,
        outlier: float = 1.0,
        **detect_kwargs     # Default: the true K and D, refine_points=True
    ) -> Evaluation:
    """
    Renders the board in each pose, detects, and compares with ground truth.
    """
    cam = renderer.camera

    detector = detector or renderer.board.get_detector()
    kwargs = dict(K=cam.K, D=cam.D, refine_points=True) | detect_kwargs

    w, h = cam.image_size
    c = np.array([cam.intrinsics.cx, cam.intrinsics.cy])
    far = max(np.linalg.norm(np.array(corner) - c) for corner in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)))

    detected = expected = found = spurious = wrong = 0
    errors, positions = [], []

    for T in poses:
        truth = renderer.truth(T)
        result = detector.detect(renderer.render(T), **kwargs)

        seen = np.isfinite(truth).all(axis=1)
        expected += int(seen.sum())
        if not result.valid:
            continue

        detected += 1
        got = np.isfinite(result.image_points).all(axis=1)
        spurious += int((got & ~seen).sum())

        both = got & seen
        e = np.asarray(result.image_points, dtype=np.float64)[both] - truth[both]
        good = np.linalg.norm(e, axis=1) <= outlier

        found += int(both.sum())
        wrong += int((~good).sum())

        errors.append(e[good])
        positions.append(truth[both][good])

    errors = np.concatenate(errors) if errors else np.zeros((0, 2))
    radius = np.linalg.norm(np.concatenate(positions) - c, axis=1) / far if positions else np.zeros(0)

    return Evaluation(len(poses), detected, expected, found, spurious, wrong, errors, radius)


def lens_error(true: Intrinsics, estimate: Intrinsics, step: int = 4, align: bool = False) -> np.ndarray:
    """
    Pixels between where the true lens and the estimate image each ray, on a grid of the true image (NaN: no ray).
    align: first remove the best-fit rotation (absorbed by the extrinsics).
    """
    w, h = true.image_size
    us, vs = np.arange(0, w, step, dtype=np.float64), np.arange(0, h, step, dtype=np.float64)

    xy = undistort_grid(us, vs, true.K, true.D, true.distortion_model)

    if align:
        rays = norm_to_ray(xy)
        R = align_rotation(
            rays.reshape(-1, 3),
            norm_to_ray(undistort_grid(us, vs, estimate.K, estimate.D, estimate.distortion_model)).reshape(-1, 3)
        )
        xy = cam_to_norm(rays @ R.T)

    uv = np.asarray(estimate.distort(norm_to_px(xy, estimate.K)))

    return np.linalg.norm(uv - np.stack(np.meshgrid(us, vs), axis=-1), axis=-1)
