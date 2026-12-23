from typing import Union, Tuple
from pathlib import Path
import numpy as np
from lucida.core.camera_model import CameraModel
from lucida.geometry import undistort_to_norm
from lucida.synthetic.dirt import Dirt
from lucida.synthetic.textures import Pyramid, load_grey


class Plane:
    """
    Flat textured surface of the scene (floor, wall, poster, an occluder in front of the board etc), seen from both sides.
    Texture top-left corner at the origin, stretched over `size`.
    """

    def __init__(self,
        texture: Union[np.ndarray, str, Path],   # image (uint8 or float in [0, 1], grey or BGR) or image file
        size: Tuple[float, float],               # width, height, in world units
        pose: np.ndarray,                        # 4x4 plane-to-world
        dirt: float = 0.0,                       # Stains, specks and fibres over it (0 to 1)
        rng: Union[int, np.random.Generator, None] = None    # Where the dirt is
    ):

        self.size = (float(size[0]), float(size[1]))
        self.texture = Pyramid(load_grey(texture))
        self.dirt = Dirt(dirt, self.size, rng) if dirt else None
        self.pose = np.asarray(pose, dtype=np.float64)

    @classmethod
    def facing(cls,
            camera: CameraModel,
            distance: float,
            texture: Union[np.ndarray, str, Path],
            cover: float = 1.2,
            **kwargs
        ) -> 'Plane':
        """
        Wall facing a camera at `distance` and covering its FOV (`cover` times).
        """

        intr = camera.intrinsics

        w, h = intr.image_size
        u, v = np.linspace(0, w - 1, 33), np.linspace(0, h - 1, 33)

        edge = np.concatenate([
            np.stack([u, np.zeros_like(u)], 1),
            np.stack([u, np.full_like(u, h - 1)], 1),
            np.stack([np.zeros_like(v), v], 1),
            np.stack([np.full_like(v, w - 1), v], 1)
        ])

        xy = np.asarray(undistort_to_norm(edge, intr.K, intr.D, intr.distortion_model))
        x, y = np.nanmax(np.abs(xy), axis=0) if np.isfinite(xy).any() else (1.0, 1.0)

        half = cover * distance * np.minimum([x, y], 4.0)    # wider than ~150 deg: a plane can't cover it

        T = np.eye(4)
        T[:3, 3] = [-half[0], -half[1], distance]

        return cls(texture, tuple(2 * half), camera.T_c2w @ T, **kwargs)

    def locate(self, rays: np.ndarray, T_w2c: np.ndarray):
        """
        Where (normalised) rays (N, 2) meet the plane: plane X, Y, depth (camera z), and whether they hit
        """

        H = np.linalg.inv((T_w2c @ self.pose)[:3, [0, 1, 3]])     # normalised plane -> this plane
        p = rays @ H[:, :2].T + H[:, 2]

        with np.errstate(divide='ignore', invalid='ignore'):
            X, Y, z = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2], 1 / p[:, 2]

        return X, Y, z, (z > 0) & (X >= 0) & (X < self.size[0]) & (Y >= 0) & (Y < self.size[1])

    def trace(self, rays: np.ndarray, du: np.ndarray, dv: np.ndarray, T_w2c: np.ndarray):
        """
        Value and depth (camera z) along each pixel's normalised ray (N, 2) (NaN, inf: missed)
        """

        X, Y, z, hit = self.locate(rays, T_w2c)

        value, depth = np.full(len(rays), np.nan), np.full(len(rays), np.inf)
        if not hit.any():
            return value, depth

        around = [np.stack(xy, axis=1) / self.size
                  for xy in ((X[hit], Y[hit]), *(self.locate(rays[hit] + d[hit], T_w2c)[:2] for d in (du, dv)))]

        value[hit], depth[hit] = self.texture.sample(*around), z[hit]
        if self.dirt is not None:
            keep, add = self.dirt.sample(*around).T
            value[hit] = keep * value[hit] + add

        return value, depth
