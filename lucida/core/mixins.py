import datetime
import functools
import threading
from abc import ABC, abstractmethod
from contextlib import contextmanager
from pathlib import Path
from typing import Tuple, Union, cast, TypeVar, Dict, Any, Type, Optional
import numpy as np
import rtoml
from lucida.geometry.backend import xp, ArrayLike, xp_float
from lucida.geometry import invert_transform, rotation_vector, transform_points
from lucida.core.commons import CoordinateSystem, coordinate_systems, ExtrinsicsConvention, dist_coeffs_names


# Versioning mixin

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
        """Context manager for batch operations requiring exclusive access."""
        with self.lock:
            yield self

# Decorators

def mutates(func):
    """Decorator for methods/setters that modify state."""

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        with self.lock:
            result = func(self, *args, **kwargs)
            if isinstance(self, Versioned):
                self._touch()
            return result

    return wrapper


def synchronized(func):
    """Decorator for methods that read shared state."""

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        with self.lock:
            return func(self, *args, **kwargs)

    return wrapper


def not_settable(func):
    """Marker decorator to indicate a setter method is not implemented."""
    func._not_settable = True
    return func


# File I/O mixin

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

    def save(self, path: Union[Path, str], precision: int = 6, skip_comments: bool = False):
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
        toml_str = self._dump_formatted_toml(clean_data, skip_comments)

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
    def _dump_formatted_toml(data: dict, skip_comments: bool = False) -> str:
        """
        Dumps dict to TOML and pretty-prints matrices (2D arrays).
        """
        raw_toml = rtoml.dumps(data)
        lines = []

        # Context helpers
        current_dist_model = data.get('distortion_model', 'standard')
        if 'intrinsics' in data:
            current_dist_model = data['intrinsics'].get('distortion_model', 'standard')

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
                    if not skip_comments:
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
                        comment = ''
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

            if not skip_comments:
                # Vector comments
                key = line.split(" = ")[0].strip() if " = " in line else ""

                if key == 'distortion_model':
                    val = line.split(" = ")[1].strip().strip("'").strip('"')
                    current_dist_model = val

                if key in ('D', 'dist_coeffs'):
                    coeffs_names = dist_coeffs_names(current_dist_model)
                    if coeffs_names:
                        comment = f"# {', '.join(coeffs_names)}"
                        if current_dist_model == 'fisheye':
                            comment += ' (Kannala-Brandt model)'
                        if len(coeffs_names) > 8:
                            comment = comment.replace('k4, k5, k6', 'k4-k6')
                        if len(coeffs_names) > 12:
                            comment = comment.replace('s1, s2, s3, s4', 's1-s6')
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

                if key == 'refinement_anchor':
                    lines.append(f"{line} # camera that was used as world origin during bundle adjustment")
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


class AliasProperty:
    """A descriptor that for an alias to another property."""

    def __init__(self, target_name: str):
        self.target_name = target_name

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        return getattr(obj, self.target_name)

    def __set__(self, obj, value):
        setattr(obj, self.target_name, value)


class synced_property:
    """
    Descriptor for synchronised property access with lazy sync support.
    - Calls _before_read() before getting (for lazy sync in composite classes)
    - Acquires lock during read
    - Delegates setting to _set_<n>() method (enables subclass override)
    """

    __slots__ = ('getter', 'setter_name', 'prop_name', '_setter_cache')

    def __init__(self, getter_func):
        self.getter = getter_func
        self.prop_name = getter_func.__name__
        self.setter_name = f'_set_{self.prop_name}'
        self._setter_cache = {}  # {class: setter_method or None}

    def __set_name__(self, owner, name):
        self.prop_name = name
        self.setter_name = f'_set_{name}'

    @property
    def __doc__(self):
        return self.getter.__doc__

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        with obj.lock:
            obj._before_read()
            return self.getter(obj)

    def _get_setter(self, obj):
        """Cache setter lookup per class to avoid repeated getattr."""
        cls = type(obj)
        if cls not in self._setter_cache:
            setter = getattr(cls, self.setter_name, None)
            if setter is not None and getattr(setter, '_not_settable', False):
                setter = None
            self._setter_cache[cls] = setter
        return self._setter_cache[cls]

    def __set__(self, obj, value):
        setter = self._get_setter(obj)
        if setter is None:
            raise AttributeError(
                f"'{type(obj).__name__}' property '{self.prop_name}' is read-only. "
                f"Override '{self.setter_name}' to enable setting."
            )
        setter(obj, value)


class IntrinsicsAccessorMixin(ABC):
    """Mixin for classes that hold Intrinsic parameters."""

    _default_K = xp.eye(3, dtype=xp_float)

    def _before_read(self):
        """Override in composite classes to sync before reads."""
        pass

    # ──────────────── Abstract properties ────────────────

    @property
    @abstractmethod
    def K(self) -> xp.ndarray:
        """Returns Camera Matrix. Shape (3, 3) or (N, 3, 3)."""
        pass

    @property
    @abstractmethod
    def D(self) -> xp.ndarray:
        """Returns Distortion Coeffs. Shape (M,) or (N, M)."""
        pass

    @property
    @abstractmethod
    def image_size(self) -> Union[Tuple[int, int], xp.ndarray]:
        """Returns (width, height) or array of shape (N, 2)."""
        pass

    # ──────────────── Derived properties ────────────────

    @synced_property
    def fx(self) -> Union[float, xp.ndarray]:
        return self.K[..., 0, 0]

    @not_settable
    def _set_fx(self, value):
        raise AttributeError("fx is read-only on this object")

    @synced_property
    def fy(self) -> Union[float, xp.ndarray]:
        return self.K[..., 1, 1]

    @not_settable
    def _set_fy(self, value):
        raise AttributeError("fy is read-only on this object")

    @synced_property
    def f(self) -> Union[float, xp.ndarray]:
        return (self.fx + self.fy) / 2.0

    @not_settable
    def _set_f(self, value):
        raise AttributeError("f is read-only on this object")

    @synced_property
    def skew(self) -> Union[float, xp.ndarray]:
        return self.K[..., 0, 1]

    @not_settable
    def _set_skew(self, value):
        raise AttributeError("skew is read-only on this object")

    @synced_property
    def cx(self) -> Union[float, xp.ndarray]:
        return self.K[..., 0, 2]

    @not_settable
    def _set_cx(self, value):
        raise AttributeError("cx is read-only on this object")

    @synced_property
    def cy(self) -> Union[float, xp.ndarray]:
        return self.K[..., 1, 2]

    @not_settable
    def _set_cy(self, value):
        raise AttributeError("cy is read-only on this object")

    @synced_property
    def c(self) -> xp.ndarray:
        """Principal point (cx, cy). Shape (2,) or (N, 2)."""
        return self.K[..., :2, 2]

    @not_settable
    def _set_c(self, value):
        raise AttributeError("c is read-only on this object")

    @synced_property
    def width(self) -> Union[int, xp.ndarray]:
        if isinstance(self.image_size, tuple):
            return self.image_size[0]
        return self.image_size[..., 0]

    @not_settable
    def _set_width(self, value):
        raise AttributeError("width is read-only on this object")

    @synced_property
    def height(self) -> Union[int, xp.ndarray]:
        if isinstance(self.image_size, tuple):
            return self.image_size[1]
        return self.image_size[..., 1]

    @not_settable
    def _set_height(self, value):
        raise AttributeError("height is read-only on this object")

    # ──────────────── Computed (read-only) ────────────────

    @synced_property
    def fov(self) -> Union[Tuple[float, float], xp.ndarray]:
        """Returns (fov_x, fov_y) in degrees."""
        w = self.width
        h = self.height
        fov_x = xp.degrees(2 * xp.arctan(0.5 * w / self.fx))
        fov_y = xp.degrees(2 * xp.arctan(0.5 * h / self.fy))
        if isinstance(w, (int, float, xp.integer, xp.floating)):
            return float(fov_x), float(fov_y)
        return xp.stack([fov_x, fov_y], axis=-1)

    @synced_property
    def image_aspect_ratio(self) -> Union[float, xp.ndarray]:
        """Image aspect ratio (width / height)."""
        return self.width / self.height

    @synced_property
    def pixel_aspect_ratio(self) -> Union[float, xp.ndarray]:
        """Pixel aspect ratio (fx / fy). Square pixels == 1.0."""
        return self.fx / self.fy

    @synced_property
    def principal_point_offset(self) -> Union[float, xp.ndarray]:
        """Distance in pixels from the image centre to the principal point."""
        w, h = self.width, self.height
        cx_off = self.cx - w / 2.0
        cy_off = self.cy - h / 2.0
        offset = xp.sqrt(cx_off ** 2 + cy_off ** 2)
        if offset.ndim == 0:
            return float(offset)
        return xp.asarray(offset)

    @synced_property
    def image_corners(self) -> xp.ndarray:
        """Returns the 5 points of the image plane. Shape (5, 2) or (N, 5, 2)"""
        w = self.width
        h = self.height

        z_w = xp.zeros_like(w)
        z_h = xp.zeros_like(h)

        xs = xp.stack([z_w, w, w, z_w, w / 2.0], axis=-1)
        ys = xp.stack([z_h, z_h, h, h, h / 2.0], axis=-1)

        return xp.stack([xs, ys], axis=-1)

    # ──────────────── Aliases ────────────────

    central_point = AliasProperty('c')
    f_px = AliasProperty('f')
    focal_px = AliasProperty('f')
    field_of_view = AliasProperty('fov')

    # ──────────────── Metrics ────────────────

    @property
    def rms(self) -> Optional[float]:
        """Root Mean Square reprojection error (pixels)."""
        return self.stats.get('rms')

    @rms.setter
    @mutates
    def rms(self, value: Optional[float]):
        if value is not None:
            self.stats['rms'] = float(value)
        else:
            self.stats.pop('rms', None)

    @property
    def mre(self) -> Optional[float]:
        """Mean Reprojection Error (pixels)."""
        return self.stats.get('mre')

    @mre.setter
    @mutates
    def mre(self, value: Optional[float]):
        if value is not None:
            self.stats['mre'] = float(value)
        else:
            self.stats.pop('mre', None)

    # ──────────────── Validity checks ────────────────

    @property
    def _is_valid_intrinsics(self) -> bool:
        """Checks for finite numbers and non-zero focal length."""
        return bool(xp.all(xp.isfinite(self.K)) and xp.all(xp.isfinite(self.D)) and
                    xp.all(xp.abs(self.fx) > 1e-6) and xp.all(xp.abs(self.fy) > 1e-6) and
                    xp.all(self.width > 0) and xp.all(self.height > 0))

    @property
    def _is_set_intrinsics(self) -> bool:
        return self._is_valid_intrinsics and bool(xp.all(self.fx > 1)) and bool(xp.all(self.fy > 1))


class ExtrinsicsAccessorMixin(ABC):
    """
    Mixin for classes that hold Extrinsic parameters.

    Composite classes (CameraModel, CameraRig) should override _before_read()
    to trigger lazy synchronization.
    """

    _identity = xp.eye(4)

    def _before_read(self):
        """Overridden in composite classes to sync before reads."""
        pass

    # ──────────────── Abstract: T must be implemented ────────────────

    @property
    @abstractmethod
    def T(self) -> xp.ndarray:
        """World-to-Camera Matrix. Shape (4, 4) or (N, 4, 4)."""
        pass

    # ──────────────── Derived properties (world-to-camera) ────────────────

    @synced_property
    def R(self) -> xp.ndarray:
        return self.T[..., :3, :3]

    @not_settable
    def _set_R(self, value):
        raise AttributeError("R is read-only on this object")

    @synced_property
    def tvec(self) -> xp.ndarray:
        return self.T[..., :3, 3]

    @not_settable
    def _set_tvec(self, value):
        raise AttributeError("tvec is read-only on this object")

    @synced_property
    def rvec(self) -> xp.ndarray:
        return rotation_vector(self.R)

    @not_settable
    def _set_rvec(self, value):
        raise AttributeError("rvec is read-only on this object")

    # ──────────────── Derived properties (camera-to-world) ────────────────

    @synced_property
    def T_c2w(self) -> xp.ndarray:
        """
        Returns camera-to-world transform matrix.
        Uses internal cache if available, otherwise computes inverse.
        """
        if hasattr(self, '_T_c2w'):
            return self._T_c2w
        if hasattr(self, '_T_c2w_stack'):
            return self._T_c2w_stack
        return invert_transform(self.T)

    @not_settable
    def _set_T_c2w(self, value):
        raise AttributeError("T_c2w is read-only on this object")

    @synced_property
    def R_c2w(self) -> xp.ndarray:
        return self.T_c2w[..., :3, :3]

    @not_settable
    def _set_R_c2w(self, value):
        raise AttributeError("R_c2w is read-only on this object")

    @synced_property
    def center(self) -> xp.ndarray:
        """Camera center in world coordinates."""
        return self.T_c2w[..., :3, 3]

    @not_settable
    def _set_center(self, value):
        raise AttributeError("center is read-only on this object")

    @synced_property
    def tvec_c2w(self) -> xp.ndarray:
        """Alias for center."""
        return self.center

    # tvec_c2w setter delegates sync to center
    def _set_tvec_c2w(self, value):
        self._set_center(value)

    @synced_property
    def rvec_c2w(self) -> xp.ndarray:
        return rotation_vector(self.R_c2w)

    @not_settable
    def _set_rvec_c2w(self, value):
        raise AttributeError("rvec_c2w is read-only on this object")

    @synced_property
    def x(self) -> Union[float, xp.ndarray]:
        return self.T_c2w[..., 0, 3]

    @not_settable
    def _set_x(self, value):
        raise AttributeError("x is read-only on this object")

    @synced_property
    def y(self) -> Union[float, xp.ndarray]:
        return self.T_c2w[..., 1, 3]

    @not_settable
    def _set_y(self, value):
        raise AttributeError("y is read-only on this object")

    @synced_property
    def z(self) -> Union[float, xp.ndarray]:
        return self.T_c2w[..., 2, 3]

    @not_settable
    def _set_z(self, value):
        raise AttributeError("z is read-only on this object")

    @synced_property
    def forward(self) -> xp.ndarray:
        """The camera's forward optical axis (+Z) in world coordinates."""
        return self.T[..., 2, :3]

    @not_settable
    def _set_forward(self, value):
        raise AttributeError("forward is read-only on this object")

    @synced_property
    def right(self) -> xp.ndarray:
        """The camera's right axis (+X) in world coordinates."""
        return self.T[..., 0, :3]

    @not_settable
    def _set_right(self, value):
        raise AttributeError("right is read-only on this object")

    @synced_property
    def up(self) -> xp.ndarray:
        """The camera's up axis (negative local Y) in world coordinates."""
        return -self.T[..., 1, :3]

    @not_settable
    def _set_up(self, value):
        raise AttributeError("up is read-only on this object")

    # ──────────────── Methods ────────────────

    def world_to_cam(self, points3d: ArrayLike) -> xp.ndarray:
        self._before_read()
        return transform_points(xp.asarray(points3d), self.T)

    def cam_to_world(self, points3d: ArrayLike) -> xp.ndarray:
        self._before_read()
        return transform_points(xp.asarray(points3d), self.T_c2w)

    # ──────────────── Static helpers for coord systems ────────────────

    @staticmethod
    def _matrix_to_system(T: ArrayLike, target: CoordinateSystem) -> xp.ndarray:
        """Converts matrix to target coordinate system."""
        T_conversion = coordinate_systems.get(cast(CoordinateSystem, target.lower()))
        if T_conversion is None:
            raise ValueError(f"Unknown coordinate system: {target}")

        T_arr = xp.asarray(T, dtype=xp_float)

        if T_arr.ndim == 3:
            return T_conversion[None, ...] @ T_arr
        return T_conversion @ T_arr

    @staticmethod
    def _matrix_from_system(
            T: ArrayLike,
            source: CoordinateSystem,
            convention: ExtrinsicsConvention = 'w2c'
    ) -> xp.ndarray:
        """Converts matrix from source coordinate system to internal."""
        T_conversion = coordinate_systems.get(cast(CoordinateSystem, source.lower()))
        if T_conversion is None:
            raise ValueError(f"Unknown coordinate system: {source}")

        T_arr = xp.asarray(T, dtype=xp_float)

        if convention.lower() in ('c2w', 'cam-to-world', 'camera-to-world'):
            T_w2c_source = invert_transform(T_arr)
        else:
            T_w2c_source = T_arr

        if T_w2c_source.ndim == 3:
            return T_conversion[None, ...] @ T_w2c_source
        return T_conversion @ T_w2c_source

    # ──────────────── Aliases ────────────────

    t = AliasProperty('tvec')
    r = AliasProperty('rvec')
    T_w2c = AliasProperty('T')
    pos = AliasProperty('center')
    position = AliasProperty('center')
    centre = AliasProperty('center')
    w2c = world_to_cam
    c2w = cam_to_world

    # ──────────────── Metrics ────────────────

    @property
    def rms(self) -> Optional[float]:
        """Reprojection RMS error for this pose (pixels)."""
        return self.stats.get('rms')

    @rms.setter
    @mutates
    def rms(self, value: Optional[float]):
        if value is not None:
            self.stats['rms'] = float(value)
        else:
            self.stats.pop('rms', None)

    @property
    def mre(self) -> Optional[float]:
        """Mean Reprojection Error for this pose (pixels)."""
        return self.stats.get('mre')

    @mre.setter
    @mutates
    def mre(self, value: Optional[float]):
        if value is not None:
            self.stats['mre'] = float(value)
        else:
            self.stats.pop('mre', None)

    # ──────────────── Validity and state ────────────────

    @property
    def _is_valid_extrinsics(self) -> bool:
        return bool(xp.all(xp.isfinite(self.T)))

    @property
    def _is_set_extrinsics(self) -> bool:
        return self._is_valid_extrinsics and not bool(xp.allclose(self.T, self._identity, atol=1e-6))

    # ──────────────── Useful methods ────────────────

    def _vector_to(
            self,
            target: ArrayLike,
            source_override: Optional[ArrayLike] = None,
            normalize: bool = False
        ) -> xp.ndarray:
        """
        Computes the vector(s) from the camera center(s) to a target point.

        Args:
            target: 3D point (3,) or stack of points
            normalize: If True, returns unit vectors
        """
        self._before_read()

        source = xp.asarray(source_override) if source_override is not None else self.center
        vec = xp.asarray(target) - source

        if normalize:
            norm = xp.linalg.norm(vec, axis=-1, keepdims=True)
            return vec / (norm + 1e-9)
        return vec

    def _distance_to(self, target: ArrayLike, source_override: Optional[ArrayLike] = None) -> Union[float, xp.ndarray]:
        """Computes Euclidean distance from the camera(s) to a target point."""

        self._before_read()

        vec = self._vector_to(target=target, source_override=source_override, normalize=False)
        dist = xp.linalg.norm(vec, axis=-1)

        # Cast to float if it's a scalar
        if dist.ndim == 0:
            return float(dist)
        return dist


class CameraMixin(IntrinsicsAccessorMixin, ExtrinsicsAccessorMixin, ABC):
    """Mixin for full Camera objects (Model or Rig)."""

    @property
    def rms(self) -> Optional[float]:
        """
        Hierarchical lookup:
        1. Object's own local stats
        2. Extrinsics/Intrinsics (if it's a Model)
        3. Average of cameras (if it's a Rig)
        """
        # Local check
        val = self.stats.get('rms')
        if val is not None:
            return float(val)

        # CameraModel fallback
        extr = getattr(self, 'extrinsics', None)
        if extr is not None and extr.rms is not None:
            return extr.rms

        # Rig fallback (specialized in CameraRig class)
        intr = getattr(self, 'intrinsics', None)
        if intr is not None and intr.rms is not None:
            return intr.rms

        return None

    @property
    def mre(self) -> Optional[float]:
        """
        Hierarchical lookup:
        1. Object's own local stats
        2. Extrinsics/Intrinsics (if it's a Model)
        3. Average of cameras (if it's a Rig)
        """
        val = self.stats.get('mre')
        if val is not None:
            return float(val)

        extr = getattr(self, 'extrinsics', None)
        if extr is not None and extr.mre is not None:
            return extr.mre

        intr = getattr(self, 'intrinsics', None)
        if intr is not None and intr.mre is not None:
            return intr.mre

        return None

    @synced_property
    def P(self) -> xp.ndarray:
        """Returns the 3x4 Projection Matrix P = K @ [R|t]."""
        return self.K @ self.T[..., :3, :]