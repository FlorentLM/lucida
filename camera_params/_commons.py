import functools
import threading
from contextlib import contextmanager
from typing import Literal, Dict, Tuple
import numpy as np


DistortionModel = Literal['none', 'simple', 'standard', 'rational', 'thinprism', 'tilted', 'fisheye']

ExtrinsicsConvention = Literal['w2c', 'world-to-cam', 'world-to-camera', 'c2w', 'cam-to-world', 'camera-to-world']


common_resolutions: np.ndarray = np.array([
        (320, 240), (640, 480), (720, 540), (800, 600), (1024, 768),
        (1280, 720), (1280, 960), (1280, 1024), (1440, 1080), (1600, 1200),
        (1920, 1080), (1920, 1200), (2048, 1080), (2048, 1536), (2448, 2048),
        (2560, 1440), (2590, 2048), (3088, 2064), (3840, 2160), (4024, 3036),
        (4096, 2160), (5472, 3648)
    ])

# Values from https://www.digicamdb.com/sensor-sizes/
# TODO: Add online lookup
sensors: Dict[str, Tuple[float, float]] = {
    '1/4"': (3.20, 2.40),
    '1/3.6"': (4, 3),
    '1/3.4"': (4.23, 3.17),
    '1/3.2"': (4.5, 3.37),
    '1/3"': (4.8, 3.6),
    '1/2.9"': (4.96, 3.72),
    '1/2.7"': (5.33, 4),
    '1/2.5"': (5.75, 4.32),
    '1/2.4"': (5.90, 4.43),
    '1/2.35"': (6.03, 4.52),
    '1/2.33"': (6.08, 4.56),
    '1/2.3"': (6.16, 4.62),
    '1/2"': (6.4, 4.8),
    '1/1.9"': (6.74, 5.05),
    '1/1.8"': (7.11, 5.33),
    '1/1.76"': (7.27, 5.46),
    '1/1.75"': (7.31, 5.49),
    '1/1.72"': (7.44, 5.58),
    '1/1.7"': (7.53, 5.64),
    '1/1.65"': (7.76, 5.81),
    '1/1.63"': (7.85, 5.89),
    '1/1.6"': (8, 6),
    '8.64 x 6 mm': (8.64, 6),
    '2/3"': (8.8, 6.6),
    '10.82 x 7.52 mm': (10.82, 7.52),
    '1"': (13.2, 8.8),
    '14 x 9.3 mm': (14, 9.3),
    'Four Thirds': (17.3, 13),
    '18.1 x 13.5 mm': (18.1, 13.5),
    '1.5"': (18.7, 14),
    '20.7 x 13.8 mm': (20.7, 13.8),
    '21.5 x 14.4 mm': (21.5, 14.4),
    '22.2 x 14.8 mm': (22.2, 14.8),
    '22.3 x 14.9 mm': (22.3, 14.9),
    '22.4 x 15 mm': (22.4, 15),
    '22.5 x 15 mm': (22.5, 15),
    '22.7 x 15.1 mm': (22.7, 15.1),
    '22.8 x 15.5 mm': (22.8, 15.5),
    '23.1 x 15.4 mm': (23.1, 15.4),
    '23 x 15.5 mm': (23, 15.5),
    '23.2 x 15.4 mm': (23.2, 15.4),
    '23.3 x 15.5 mm': (23.3, 15.5),
    '23.4 x 15.6 mm': (23.4, 15.6),
    '23.5 x 15.6 mm': (23.5, 15.6),
    '23.7 x 15.5 mm': (23.7, 15.5),
    '23.6 x 15.6 mm': (23.6, 15.6),
    '23.5 x 15.7 mm': (23.5, 15.7),
    '23.7 x 15.6 mm': (23.7, 15.6),
    '23.6 x 15.7 mm': (23.6, 15.7),
    '23.7 x 15.7 mm': (23.7, 15.7),
    '23.6 x 15.8 mm': (23.6, 15.8),
    '24 x 16 mm': (24, 16),
    '27 x 18 mm': (27, 18),
    '27.65 x 18.43 mm': (27.65, 18.43),
    '27.9 x 18.6 mm': (27.9, 18.6),
    '28.7 x 18.7 mm': (28.7, 18.7),
    '28.7 x 19.1 mm': (28.7, 19.1),
    '35.6 x 23.8 mm': (35.6, 23.8),
    '35.7 x 23.8 mm': (35.7, 23.8),
    '35.8 x 23.8 mm': (35.8, 23.8),
    '35.8 x 23.9 mm': (35.8, 23.9),
    '35.9 x 23.9 mm': (35.9, 23.9),
    '36 x 23.9 mm': (36, 23.9),
    '35.9 x 24 mm': (35.9, 24),
    '36 x 24 mm': (36, 24),
    '45 x 30 mm': (45, 30),
    '44 x 33 mm': (44, 33),

    'APS-C': (23.60, 15.60),
    'APS-C (Canon)': (22.30, 14.90),
    'Full frame': (36.00, 24.00),
    '35 mm': (36.00, 24.00),
    'Medium Format': (44.00, 33.00),
}


class Versioned:
    """Mixin to track state changes with thread-safe access."""

    _version: int = 0
    _lock: threading.RLock

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)

    def _init_lock(self):
        """Initialize the lock. Call this in subclass __init__."""
        object.__setattr__(self, '_lock', threading.RLock())

    def _touch(self):
        self._version += 1

    @property
    def version(self) -> int:
        lock = getattr(self, '_lock', None)
        if lock:
            with lock:
                return self._version
        return self._version

    @property
    def lock(self) -> threading.RLock:
        """Expose the lock for external synchronization if needed."""
        return self._lock

    @contextmanager
    def locked(self):
        """
        Context manager for batch operations requiring exclusive access.

        Usage:
            with camera.locked():
                camera.fx = 1000
                camera.fy = 1000
                camera.cx = 960
        """
        with self._lock:
            yield self


def mutates(func):
    """
    Decorator for methods/setters that modify state.
    Acquires lock and triggers _touch().
    """

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            result = func(self, *args, **kwargs)
            if isinstance(self, Versioned):
                self._touch()
            return result

    return wrapper


def synchronized(func):
    """
    Decorator for methods that read shared state.
    Acquires lock for thread-safe reads.
    """

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return func(self, *args, **kwargs)

    return wrapper