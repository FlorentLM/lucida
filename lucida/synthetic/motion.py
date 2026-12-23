from typing import Optional, Sequence, Union
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline
from lucida.geometry import transform_points, angular_distance


class Trajectory:
    """
    Smooth board motion through key poses: position on a cubic spline, orientation on
    a rotation spline (continuous angular acceleration).
    """

    def __init__(self, poses: Sequence[np.ndarray], times: Optional[Sequence[float]] = None):

        poses = np.asarray(poses, dtype=np.float64)
        if len(poses) < 2:
            raise ValueError("A trajectory needs at least 2 key poses")

        self.times = np.arange(len(poses), dtype=np.float64) if times is None else np.asarray(times, np.float64)
        if len(self.times) != len(poses) or np.any(np.diff(self.times) <= 0):
            raise ValueError("times: one per key pose, increasing")

        self.poses = poses
        self._position = CubicSpline(self.times, poses[:, :3, 3], bc_type='natural')
        self._rotation = RotationSpline(self.times, Rotation.from_matrix(poses[:, :3, :3]))

    @property
    def duration(self) -> float:
        return float(self.times[-1] - self.times[0])

    def __call__(self, t: Union[float, Sequence[float]]) -> np.ndarray:
        """
        Pose(s) at time(s) t: (4, 4), or (N, 4, 4) for a sequence. Clipped to key times.
        """
        t_arr = np.clip(np.atleast_1d(np.asarray(t, np.float64)), self.times[0], self.times[-1])

        T = np.tile(np.eye(4), (len(t_arr), 1, 1))
        T[:, :3, :3] = self._rotation(t_arr).as_matrix()
        T[:, :3, 3] = self._position(t_arr)

        return T[0] if np.ndim(t) == 0 else T

    def frames(self, fps: float) -> np.ndarray:
        """
        Frame times at fps (first key time to last).
        """
        return self.times[0] + np.arange(int(np.floor(self.duration * fps + 1e-9)) + 1) / fps

    @classmethod
    def random(cls,
            renderer,
            keys: int,
            duration: float,
            rng: Union[int, np.random.Generator, None] = None,
            **poses
        ) -> 'Trajectory':

        """
        Through `keys` random poses from renderer.poses (kwargs passed on), nearest next, constant speed.
        """

        rng = np.random.default_rng(rng)
        P = np.asarray(renderer.poses(keys, rng=rng, **poses))

        centre = np.array([renderer.board.width / 2, renderer.board.height / 2, 0.0])
        uv = np.asarray(renderer.camera.project(transform_points(centre[None], P)[:, 0]))

        order, left = [0], list(range(1, len(P)))
        while left:
            k = left.pop(int(np.argmin(np.linalg.norm(uv[left] - uv[order[-1]], axis=1))))
            order.append(k)

        P = P[order]

        moved = np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1)
        turned = angular_distance(P[1:, :3, :3], P[:-1, :3, :3])
        steps = moved + turned * renderer.board.diagonal / 2

        return cls(P, np.concatenate([[0.0], np.cumsum(steps)]) / max(steps.sum(), 1e-12) * duration)
