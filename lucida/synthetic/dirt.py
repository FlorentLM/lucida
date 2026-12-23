from typing import Union, Tuple
import cv2
import numpy as np
from numpy.typing import ArrayLike
from scipy.special import erfc
from lucida.synthetic.textures import Pyramid, texture


class Dirt(Pyramid):
    """
    Procedural stains, specks and fibres on a surface (amount: 0 clean, 1 filthy).
    Samples are (keep, add): the surface's reflectance becomes keep * reflectance + add.
    """

    def __init__(self,
            amount: float,
            size: Tuple[float, float],      # w, h of the surface (any unit: for the aspect ratio)
            rng: Union[int, np.random.Generator, None] = None,
            resolution: int = 2048          # Length (px) of longest side
        ):

        rng = np.random.default_rng(rng)
        w, h = (max(int(round(resolution * s / max(size))), 1) for s in size)
        unit = resolution / 2048
        sub = 16    # Subpixel positions

        # Stains
        clouds = cv2.GaussianBlur(texture('noise', (w, h), rng).astype(np.float32), (0, 0), 20 * unit)
        clouds = (clouds - clouds.mean()) / max(clouds.std(), 1e-6)
        opacity = 0.12 * amount * np.clip(clouds, 0, 2)
        grey = np.full((h, w), 0.35, np.float32)

        # Specks
        for _ in range(rng.poisson(800 * amount)):
            c = (rng.uniform((0, 0), (w, h)) * sub).astype(int).tolist()
            r = np.maximum(unit * rng.lognormal(0.3, 0.5) * rng.uniform(0.6, 1.4, 2) * sub, 1).astype(int).tolist()
            angle = rng.uniform(0, 180)

            for layer, value in ((opacity, rng.uniform(0.2, 0.8)), (grey, rng.uniform(0.1, 0.6))):
                cv2.ellipse(layer, c, r, angle, 0, 360, value, -1, cv2.LINE_8, 4)

        # Fibres
        for _ in range(rng.poisson(150 * amount)):
            angles = rng.uniform(0, 2 * np.pi) + np.cumsum(rng.normal(rng.normal(0, 0.15), 0.25, 12))
            steps = unit * rng.uniform(1, 5) * np.stack([np.cos(angles), np.sin(angles)], axis=1)
            line = ((rng.uniform((0, 0), (w, h)) + np.cumsum(steps, axis=0)) * sub).astype(np.int32)

            for layer, value in ((opacity, rng.uniform(0.15, 0.5)), (grey, rng.uniform(0.3, 0.7))):
                cv2.polylines(layer, [line], False, value, max(1, round(unit)), cv2.LINE_8, 4)

        opacity, add = (cv2.GaussianBlur(a, (0, 0), 0.7) for a in (opacity, opacity * grey))

        super().__init__(np.stack([1 - opacity, add], axis=-1))


def dust(
        image_size: Tuple[int, int],            # Width, height (px)
        specks: Union[int, ArrayLike] = 10,     # Count, or (N, 3): u, v, opacity
        diameter: float = 32.0,                 # Of their shadows (px)
        rng: Union[int, np.random.Generator, None] = None
    ) -> np.ndarray:
    """
    Sensor dust: light reaching each pixel (h, w), for Sensor.dust. Specks are soft aperture-shaped shadows.
    """

    w, h = image_size

    if np.ndim(specks) == 0:
        rng = np.random.default_rng(rng)
        uv = rng.uniform((0, 0), (w, h), (specks, 2))
        specks = np.column_stack([uv, np.minimum(rng.lognormal(np.log(0.03), 0.7, specks), 0.5)])

    light = np.ones((h, w), np.float32)
    edge = diameter / 9     # Softness of the edge (Gaussian sigma)

    for u, v, depth in np.reshape(specks, (-1, 3)):
        r = np.hypot(np.arange(w) - u, (np.arange(h) - v)[:, None])
        light *= (1 - depth * erfc((r - diameter / 2) / (edge * np.sqrt(2))) / 2).astype(np.float32)

    return light
