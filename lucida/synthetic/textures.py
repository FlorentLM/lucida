from typing import Union, Tuple
from pathlib import Path
import cv2
import numpy as np


def texture(kind: str = 'blocks', size: Tuple[int, int] = (1024, 768), rng=None) -> np.ndarray:
    """
    Procedural grey texture (uint8) for backdrops without image files.

        'noise' (clouds over several scales),
        'stripes' (gratings),
        'blocks' (b&w rectangles, some as small checkers, to look like a board's squares)
    """

    rng = np.random.default_rng(rng)
    w, h = size

    if kind == 'noise':
        img = np.zeros((h, w))
        for s in (4, 16, 64, 256):
            img += s ** 0.5 * cv2.resize(rng.standard_normal((h // s + 2, w // s + 2)), (w, h),
                                         interpolation=cv2.INTER_CUBIC)

    elif kind == 'stripes':
        v, u = np.indices((h, w), dtype=np.float64)
        img = np.zeros((h, w))

        for _ in range(3):
            a, period = rng.uniform(0, np.pi), rng.uniform(8, 80)
            img += np.sin(2 * np.pi * (u * np.cos(a) + v * np.sin(a)) / period + rng.uniform(0, 2 * np.pi))

    elif kind == 'blocks':

        img = np.full((h, w), rng.uniform(0.3, 0.7))

        for _ in range(int(w * h / 4000)):
            c, s = rng.uniform((0, 0), (w, h)), rng.uniform(10, 150, 2)
            box = cv2.boxPoints((tuple(c), tuple(s), rng.uniform(0, 90))).astype(np.int32)

            if rng.uniform() < 0.2:     # 2x2 checker
                q = (box + box.mean(0)) / 2
                cv2.fillPoly(img, [box], 1.0)

                for a, b in ((0, 2), (2, 0)):
                    tri = np.array([q[a], box[a], (box[a] + box[(a + 1) % 4]) / 2, box.mean(0),
                                    (box[a] + box[(a + 3) % 4]) / 2]).astype(np.int32)

                    cv2.fillPoly(img, [tri], 0.0)
            else:
                cv2.fillPoly(img, [box], float(rng.integers(0, 2)))

        img = cv2.GaussianBlur(img, (0, 0), 0.7)

    else:
        raise ValueError(f"Unknown texture {kind!r}: 'noise', 'stripes' or 'blocks'")

    img = (img - img.min()) / max(np.ptp(img), 1e-12)

    return np.round(255 * (0.05 + 0.9 * img)).astype(np.uint8)


def load_grey(image: Union[np.ndarray, str, Path]) -> np.ndarray:
    """
    Image (uint8 or float in [0, 1], grey or BGR) or image file
    """
    if isinstance(image, (str, Path)):
        img = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(image)
    else:
        img = np.asarray(image)
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    return img.astype(np.float32) / (255.0 if img.dtype == np.uint8 else 1.0)


def load_normals(image: Union[np.ndarray, str, Path]) -> np.ndarray:
    """
    Normal map (BGR, uint8 or float in [0, 1] or image file, OpenGL's: y up) as x, y, z, flat on average
    """
    if isinstance(image, (str, Path)):
        img = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(image)
    else:
        img = np.asarray(image)

    normals = img[..., ::-1].astype(np.float32) * (2 / 255.0 if img.dtype == np.uint8 else 2.0) - 1
    normals[..., :2] -= normals[..., :2].mean((0, 1))

    return normals / normals[..., 2].mean()


class Pyramid:

    def __init__(self, image: np.ndarray):
        self.levels = [image]

        while min(self.levels[-1].shape[:2]) > 8:
            self.levels.append(cv2.pyrDown(self.levels[-1]))

    def sample(self, uv: np.ndarray, right: np.ndarray, down: np.ndarray) -> np.ndarray:
        """
        Values at positions uv (N, 2), as fractions of the image's size (mirrored outside of it).
        right, down: positions of the next pixels of the view
        """

        h, w = self.levels[0].shape[:2]
        step = np.nanmedian(np.maximum(*(np.hypot(*((p - uv) * (w, h)).T) for p in (right, down))))
        level = self.levels[int(np.clip(np.round(np.log2(max(step, 1.0))), 0, len(self.levels) - 1))]

        # OpenCV limits the size of maps
        h, w = level.shape[:2]
        n, row = len(uv), 1024
        maps = np.zeros((2, -(-n // row) * row), np.float32)
        maps[:, :n] = (uv * (w, h) - 0.5).T

        out = cv2.remap(level, *maps.reshape(2, -1, row), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return out.reshape(-1, *level.shape[2:])[:n]
