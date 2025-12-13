import datetime
import functools
import threading
from contextlib import contextmanager
from pathlib import Path
from abc import ABC, abstractmethod
from typing import Literal, Dict, Tuple, Union, TypeVar, Any, Type
import numpy as np
import rtoml

from lucida.geometry.backend import xp, xp_float


DistortionModel = Literal['none', 'simple', 'standard', 'rational', 'thinprism', 'tilted', 'fisheye']

ExtrinsicsConvention = Literal['w2c', 'world-to-cam', 'world-to-camera', 'c2w', 'cam-to-world', 'camera-to-world']

CoordinateSystem = Literal['opencv', 'colmap', 'opengl', 'blender', 'nerf']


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
    'Four thirds': (17.3, 13),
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
    'Medium format': (44.00, 33.00),
}


class Versioned:
    """Mixin to track state changes with thread-safe access."""

    _version: int = 0

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)

    def _touch(self):
        self._version += 1

    @property
    def version(self) -> int:
        with self.lock: # using property to ensure creation
            return self._version

    @property
    def lock(self) -> threading.RLock:
        """Expose the lock, creating it lazily if it doesn't exist."""
        if not hasattr(self, '_lock'):
            object.__setattr__(self, '_lock', threading.RLock())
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
        with self.lock:
            yield self


def mutates(func):
    """
    Decorator for methods/setters that modify state.
    Acquires lock and triggers _touch().
    """

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        with self.lock:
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
        with self.lock:
            return func(self, *args, **kwargs)

    return wrapper


T = TypeVar('T', bound='IOMixin')


class IOMixin(ABC):
    """Adds toml save/load capabilities to camera objects."""

    @abstractmethod
    def to_dict(self) -> Dict[str, Any]:
        """Serialize object to dictionary."""
        pass

    @classmethod
    @abstractmethod
    def from_dict(cls: Type[T], data: Dict[str, Any]) -> T:
        """Deserialize dictionary to object."""
        pass

    def save(self, path: Union[Path, str], precision: int = 6):
        """
        Saves the object to a TOML file.

        Args:
            path: Output file path
            precision: Number of decimal places for floating point values
        """
        data = self.to_dict()

        special_precisions = {
            'covariance': 12
        }

        # Ensure metadata exists and update timestamp
        if 'metadata' not in data:
            data['metadata'] = {}
        data['metadata']['last_modified'] = datetime.datetime.now().isoformat()

        clean_data = self._sanitize_for_toml(data, precision, special_precisions)
        toml_str = self._dump_formatted_toml(clean_data)

        Path(path).write_text(toml_str, encoding="utf-8")

    @classmethod
    def load(cls: Type[T], path: Union[Path, str], camera_name: str = None):
        """
        Loads object from TOML.
        Automatically detects structure based on keys present.
        """
        data = rtoml.loads(Path(path).read_text(encoding="utf-8"))

        # Loading a Rig
        if cls.__name__ == 'CameraRig':
            if 'cameras' in data:
                return cls.from_dict(data)
            raise ValueError(f"File {path} does not look like a CameraRig (missing 'cameras' array).")

        # Loading a CameraModel
        if cls.__name__ == 'CameraModel':
            # Case: it's a Rig file, find specific camera
            if 'cameras' in data:
                if camera_name is None:
                    # If only one camera exists return it, otherwise error
                    if len(data['cameras']) == 1:
                        return cls.from_dict(data['cameras'][0])
                    raise ValueError("File contains multiple cameras. Specify 'camera_name'.")

                match = next((c for c in data['cameras'] if c.get('name') == camera_name), None)
                if match:
                    return cls.from_dict(match)
                raise KeyError(f"Camera '{camera_name}' not found in file.")

            # Case: it's a single Camera file (look for child components)
            target_data = data.get('camera', data)

            if 'intrinsics' in target_data and 'extrinsics' in target_data:
                return cls.from_dict(target_data)

            raise ValueError(f"File {path} does not look like a CameraModel.")

        # Loading Intrinsics
        if cls.__name__ == 'Intrinsics':
            # Case: Flat file (K, D at root) or wrapped [intrinsics]
            target_data = data.get('intrinsics', data)
            if 'K' in target_data and 'D' in target_data:
                return cls.from_dict(target_data)

            # Case: Inside a CameraModel file
            if 'camera' in data:
                return cls.from_dict(data['camera']['intrinsics'])
            if 'intrinsics' in data:
                return cls.from_dict(data['intrinsics'])

            # Case: inside a Rig file
            if 'cameras' in data:
                if camera_name is None and len(data['cameras']) > 1:
                    raise ValueError("Specify 'camera_name' to load intrinsics from a rig file.")

                target = data['cameras'][0]
                if camera_name:
                    target = next((c for c in data['cameras'] if c.get('name') == camera_name), None)
                    if not target: raise KeyError(f"Camera '{camera_name}' not found.")

                return cls.from_dict(target['intrinsics'])

        # Loading Extrinsics
        if cls.__name__ == 'Extrinsics':
            # Similar to Intrinsics, look for 'T' or 'R'/'tvec'
            target_data = data.get('extrinsics', data)
            if 'T' in target_data or ('R' in target_data and 'tvec' in target_data):
                return cls.from_dict(target_data)

        raise ValueError(f"Could not parse {cls.__name__} from {path}")

    @staticmethod
    def _dump_formatted_toml(data: dict) -> str:
        """
        Dumps dict to TOML and pretty-prints matrices (2D arrays).
        """

        raw_toml = rtoml.dumps(data)
        lines = []

        # Context helpers
        current_dist_model = data.get('distortion_model', 'standard')
        if 'intrinsics' in data:
            current_dist_model = data['intrinsics'].get('distortion_model', 'standard')

        dist_coeff_names = {
            'simple': '# [k1, k2, p1, p2]',
            'standard': '# [k1, k2, p1, p2, k3]',
            'rational': '# [k1, k2, p1, p2, k3, k4, k5, k6]',
            'fisheye': '# [k1, k2, k3, k4] (Kannala-Brandt)',
            'thinprism': '# [k1, k2, p1, p2, k3... s1, s2, s3, s4]'
        }

        for line in raw_toml.splitlines():
            # Detect 2D arrays: key = [[...]]
            if " = [[" in line and "]]" in line:
                try:
                    key_part, val_part = line.split(" = ", 1)
                    clean_key = key_part.strip()

                    # indent aligns with the second '['
                    indent = " " * (len(key_part) + 4)

                    # val_part is "[[1, 2], [3, 4]]", strip outer brackets
                    content = val_part.strip()[1:-1]
                    rows_raw = content.replace("], [", "],[").split("],[")

                    grid = []
                    for r in rows_raw:
                        # Clean individual row string "[1, 2" or "3, 4]"
                        r_clean = r.strip().lstrip("[").rstrip("]")
                        cells = [c.strip() for c in r_clean.split(',')]
                        grid.append(cells)

                    if not grid:
                        lines.append(line)
                        continue

                    num_cols = len(grid[0])
                    col_widths = [0] * num_cols
                    for row in grid:
                        for i, cell in enumerate(row):
                            if i < num_cols:
                                col_widths[i] = max(col_widths[i], len(cell))

                    formatted_rows = []
                    for row in grid:
                        padded = []
                        for i, cell in enumerate(row):
                            if i < num_cols:
                                padded.append(cell.rjust(col_widths[i]))
                        formatted_rows.append(f"[{', '.join(padded)}]")

                    # Comments
                    row_comments = []
                    if clean_key == 'K':
                        row_comments = [" # [fx,  s, cx]", " # [ 0, fy, cy]", " # [ 0,  0,  1]"]
                    elif clean_key == 'T':
                        row_comments = [" # w2c", "", "", ""]

                    final_parts = []
                    for i, row_str in enumerate(formatted_rows):
                        # Determine separator/closer
                        is_last = (i == len(formatted_rows) - 1)
                        suffix = "]" if is_last else ","

                        # Add Comment
                        comment = ""
                        if row_comments and i < len(row_comments):
                            comment = row_comments[i]

                        if i == 0:
                            # first line: "Key = [row,"
                            final_parts.append(f"{key_part} = [{row_str}{suffix}{comment}")
                        else:
                            # other lines: "       row,"
                            final_parts.append(f"{indent}{row_str}{suffix}{comment}")

                    lines.append("\n".join(final_parts))
                    continue

                except Exception:
                    lines.append(line)
                    continue

            # Vector comments
            key = line.split(" = ")[0].strip() if " = " in line else ""

            if key == 'distortion_model':
                val = line.split(" = ")[1].strip().strip("'").strip('"')
                current_dist_model = val

            if key in ('D', 'dist_coeffs'):
                comment = dist_coeff_names.get(current_dist_model, "")
                if comment:
                    lines.append(f"{line} {comment}")
                    continue

            if key == 'image_size':
                lines.append(f"{line} # [width, height]")
                continue

            if key == 'sensor_size':
                lines.append(f"{line} # in mm")
                continue

            if key == 'pixel_pitch':
                lines.append(f"{line} # in μm")
                continue

            if key in ('rvec', 'tvec'):
                lines.append(f"{line} # w2c")
                continue

            if key == 'center':
                lines.append(f"{line} # c2w")
                continue

            lines.append(line)

        return "\n".join(lines)

    @staticmethod
    def _sanitize_for_toml(data, precision=6, special_precisions=None):
        """
        Recursively converts numpy types to python types.
        Rounds floats to avoid 16-decimal pollution.
        """
        if special_precisions is None:
            special_precisions = {}

        if isinstance(data, dict):
            return {
                k: IOMixin._sanitize_for_toml(
                    v,
                    precision=special_precisions.get(k, precision),  # switch precision if key matches
                    special_precisions=special_precisions
                )
                for k, v in data.items()
            }

        elif isinstance(data, list):
            return [IOMixin._sanitize_for_toml(v, precision, special_precisions) for v in data]

        elif isinstance(data, (np.ndarray, np.generic)):
            if np.issubdtype(data.dtype, np.floating):

                # Convert to float and round
                data_rounded = np.round(data, precision)

                # if scalar
                if data_rounded.ndim == 0:
                    return float(data_rounded)
                return data_rounded.tolist()

            elif np.issubdtype(data.dtype, np.integer):
                if data.ndim == 0:
                    return int(data)
                return data.tolist()

        elif isinstance(data, float):
            return round(data, precision)

        return data


# Matrices that convert *from* lucida (= OpenCV standard) *to* CoordinateSystems target

coordinate_systems: Dict['CoordinateSystem', xp.ndarray] = {

    # OpenCV / Colmap: X-Right, Y-Down, Z-Forward
  **dict.fromkeys(['opencv', 'colmap'],
                  xp.eye(4, dtype=xp_float)
                  ),

    # OpenGL / Blender / NeRF: X-Right, Y-Up, Z-Back
    # (= rotation of 180 deg around X-axis)
  **dict.fromkeys(['opengl', 'blender', 'nerf'],
                  xp.array([
                      [1, 0, 0, 0],
                      [0, -1, 0, 0],
                      [0, 0, -1, 0],
                      [0, 0, 0, 1]
                  ], dtype=xp_float)
                  )
}