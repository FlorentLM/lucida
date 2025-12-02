from dataclasses import dataclass, field
from typing import cast, Literal, Optional, Tuple, ClassVar, Dict, Union, Sequence, Any, List, Iterator
from numpy.typing import ArrayLike
import numpy as np
import difflib
import functools
import threading
from contextlib import contextmanager

from utils import common_resolutions, sensors

from mokap.geometry.backend import xp, xp_float, set_at
from mokap.geometry import (
    rotation_matrix, rotation_vector, compose_transform_matrix,
    decompose_transform_matrix, invert_transform, transform_points,
    project, unproject, undistort, distort, normalize_pixel_coordinates,
    pixels_to_rays, transform_vectors, projection_matrix, triangulate_from_projections,
    fundamental_matrix
)

from mokap.geometry import (
    rotation_vector, projection_matrix, invert_transform, transform_vectors,
    pixels_to_rays, fundamental_matrix
)
from mokap.geometry.projective import (
    project_to_cameras, project_to_cameras_multi, triangulate, undistort,
    unproject, project_object_to_cameras, reprojection_errors
)
from mokap.geometry.fitting import intersect_rays

DistortionModel = Literal['none', 'simple', 'standard', 'rational', 'thinprism', 'tilted', 'fisheye']

ExtrinsicsConvention = Literal['w2c', 'world-to-cam', 'world-to-camera', 'c2w', 'cam-to-world', 'camera-to-world']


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


@dataclass
class Intrinsics(Versioned):
    """
    Intrinsic camera parameters.

    Attributes:
        K: 3x3 camera matrix | fx |  s | cx |
                             |  0 | fy | cy |
                             |  0 |  0 |  1 |
        D: Distortion coefficients vector (length depends on Distortion model)
        distortion_model: Distortion model
        image_size: Optional image dimensions (width, height) in pixels, inferred if not passed
        calibration_error: Optional RMS reprojection error from calibration
        metadata: Dictionary for extra info (serial number, date, sensor name, etc.)
    """

    _K: xp.ndarray = field(init=False, repr=False)
    _D: xp.ndarray = field(init=False, repr=False)
    _image_size: Tuple[int, int] = field(init=False, repr=False)
    _model: DistortionModel = field(init=False, repr=False)

    _K_version: int = field(init=False, repr=False, default=0)
    _D_version: int = field(init=False, repr=False, default=0)

    calibration_error: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __init__(
            self,
            K: ArrayLike,
            D: Optional[ArrayLike] = None,
            image_size: Optional[ArrayLike] = None,
            distortion_model: DistortionModel = 'standard',
            calibration_error: Optional[float] = None,
            metadata: Optional[Dict[str, Any]] = None
    ):
        self._init_lock()
        self.distortion_model = distortion_model
        self.K = K
        self.D = D
        self.image_size = image_size if image_size is not None else self._estimate_image_size()
        self.calibration_error = calibration_error
        self.metadata = metadata if metadata is not None else {}

        self._touch()

    @synchronized
    def __repr__(self) -> str:
        d_str = xp.array2string(self._D, precision=4, separator=', ', suppress_small=True)
        err_str = f", error={self.calibration_error:.3f}" if self.calibration_error else ""
        skew_str = f", s={self.skew:.2f}" if abs(self.skew) > 1e-9 else ""
        meta_str = f", meta={list(self.metadata.keys())}" if self.metadata else ""

        return (
            f"Intrinsics(v={self.version}, "  # TODO: get rid of the version from the repr
            f"fx={self.fx:.1f}, fy={self.fy:.1f}{skew_str}, "
            f"cx={self.cx:.1f}, cy={self.cy:.1f}, "
            f"dist={d_str} ({self.distortion_model}), "
            f"res={self.width}x{self.height}"
            f"{err_str}{meta_str})"
        )

    @classmethod
    def get_sensor_size(cls, name: str) -> Tuple[float, float]:
        """Finds sensor size by name using fuzzy matching."""
        if name in sensors:
            return sensors[name]
        matches = difflib.get_close_matches(name, sensors.keys(), n=1, cutoff=0.6)
        if matches:
            return sensors[matches[0]]
        raise ValueError(
            f"Sensor '{name}' not found. Closest matches: {difflib.get_close_matches(name, sensors.keys(), n=3)}")

    @classmethod
    def from_specs(
            cls,
            image_size: Tuple[int, int],
            focal: float,
            sensor: Union[str, Tuple[float, float], None] = None,
            pixel_pitch: Optional[float] = None,
            roi: Optional[Tuple[int, int, int, int]] = None,
            distortion_model: DistortionModel = 'none',
            D: Optional[ArrayLike] = None,
            skew: float = 0.0,
            strict_square_pixels: bool = True,
            metadata: Optional[Dict[str, Any]] = None
    ) -> 'Intrinsics':
        """
        Creates an Intrinsics object from physical camera specifications.

        Args:
            image_size: (width, height) in pixels
            focal: Focal length in millimetres
            sensor: Either a string key for the sensor type (e.g. '1/2.3"'),
                    or a tuple of (width, height) in millimetres
            pixel_pitch: Alternative to 'sensor'. Pixel pitch in micrometres
            roi: Optional region of interest crop (x, y, w, h). Adjusts principal point automatically
            distortion_model: Distortion model name
            D: Optional distortion coefficients
            skew: Skew coefficient
            strict_square_pixels: If True, enforces fx == fy based on image width
                                  if aspect ratios mismatch (common in video crops)
            metadata: Optional info dictionary to attach to the object
        """

        # Physical sensor dimensions
        original_size = np.asarray(image_size)

        if pixel_pitch is not None:
            sensor_mm = original_size * (pixel_pitch / 1000.0)
        elif isinstance(sensor, str):
            sensor_mm = np.asarray(cls.get_sensor_size(sensor))
        elif isinstance(sensor, Sequence) and len(sensor) == 2:
            sensor_mm = np.asarray(sensor)
        else:
            raise ValueError("Must provide either 'pixel_pitch' or valid 'sensor' argument.")

        # Focal length (pixels) is based on full sensor
        px_per_mm = original_size / sensor_mm

        if strict_square_pixels:
            # if the calculated pixel densities in x and y differ by more than 1%,
            # assume the image is a crop (e.g. 16:9 video on a 4:3 sensor), and trust the width
            if np.abs(np.diff(px_per_mm)) / px_per_mm[0] > 0.01:
                px_per_mm[1] = px_per_mm[0]

        f_px = focal * px_per_mm

        # Principal point (pixels) based on full original image
        c_px = original_size / 2.0

        # ROI
        if roi is not None:
            xywh = np.asarray(roi)
            c_px -= xywh[:2]  # shift principal point
            final_size = xywh[2:]  # update resolution to match the crop
        else:
            final_size = original_size

        K = xp.array([
            [f_px[0], skew, c_px[0]],
            [0, f_px[1], c_px[1]],
            [0, 0, 1]
        ], dtype=xp_float)

        if metadata is None:
            metadata = {}
        if isinstance(sensor, str) and 'sensor_name' not in metadata:
            metadata['sensor_name'] = sensor

        return cls(
            K=K,
            D=D,
            image_size=final_size,
            distortion_model=distortion_model,
            metadata=metadata
        )

    def _estimate_image_size(self) -> Tuple[int, int]:
        """
        Estimates image size based on principal point (cx, cy).
        """
        tolerance = 50.0  # in pixels

        centers = common_resolutions / 2.0
        principal_point = np.asarray(self.c)

        distances = np.linalg.norm(centers - principal_point, axis=1)

        best_match = np.argmin(distances)
        if distances[best_match] < tolerance:
            res = common_resolutions[best_match]
            return int(res[0]), int(res[1])

        rounded = np.round(principal_point).astype(int) * 2
        rounded[rounded % 2 != 0] += 1

        return int(rounded[0]), int(rounded[1])

    @staticmethod
    def _conform_dist_coeffs(model: DistortionModel, D: Optional[ArrayLike] = None) -> xp.ndarray:

        arr = xp.asarray(D, dtype=xp_float).flatten() if D is not None else xp.array([0.0], dtype=xp_float)

        known_models = {
            'none': 0,  # no distortion
            'simple': 4,  # k1, k2, p1, p2
            'standard': 5,  # k1, k2, p1, p2, k3
            'rational': 8,  # k1, k2, p1, p2, k3, k4, k5, k6
            'thinprism': 12,  # k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4
            'tilted': 14,  # k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4, tauX, tauY
            'fisheye': 4,  # k1, k2, k3, k4  (Kannala-Brandt model)
        }
        req_len = known_models.get(model, 5)

        if arr.size < req_len:
            pad_width = req_len - arr.size
            return xp.pad(arr, (0, pad_width), mode='constant')
        else:
            return xp.asarray(arr[:req_len])

    @property
    @synchronized
    def K(self) -> xp.ndarray:
        return self._K

    @K.setter
    @mutates
    def K(self, value: ArrayLike):
        arr = xp.asarray(value, dtype=xp_float)
        if arr.shape != (3, 3):
            if arr.size == 9:
                arr = arr.reshape(3, 3)
            else:
                raise ValueError(f"Camera matrix K must be 3x3, got {arr.shape}")
        self._K = arr
        self._K_version += 1

    @property
    @synchronized
    def D(self) -> xp.ndarray:
        return self._D

    @D.setter
    @mutates
    def D(self, value: ArrayLike):
        self._D = self._conform_dist_coeffs(self._model, value)
        self._D_version += 1

    @property
    @synchronized
    def image_size(self) -> Tuple[int, int]:
        return self._image_size

    @image_size.setter
    @mutates
    def image_size(self, value: ArrayLike):
        arr = np.array(value, dtype=np.int32).flatten()
        if arr.size < 2:
            raise ValueError("Image size must be at least (width, height)")
        self._image_size = (int(arr[0]), int(arr[1]))

    @property
    @synchronized
    def distortion_model(self) -> DistortionModel:
        return self._model

    @distortion_model.setter
    @mutates
    def distortion_model(self, value: DistortionModel):
        self._model = cast(DistortionModel, value.lower())
        if hasattr(self, '_D'):
            # re-conform D if necessary
            self._D = self._conform_dist_coeffs(self._model, self._D)
            self._D_version += 1

    @property
    @synchronized
    def skew(self) -> float:
        return float(self._K[0, 1])

    @skew.setter
    @mutates
    def skew(self, value: float):
        set_at(self.K, (0, 1), value)
        self._K_version += 1

    @property
    @synchronized
    def fx(self) -> float:
        return float(self._K[0, 0])

    @fx.setter
    @mutates
    def fx(self, value: float):
        set_at(self.K, (0, 0), value)
        self._K_version += 1

    @property
    @synchronized
    def fy(self) -> float:
        return float(self._K[1, 1])

    @fy.setter
    @mutates
    def fy(self, value: float):
        set_at(self.K, (1, 1), value)
        self._K_version += 1

    @property
    @synchronized
    def f(self) -> float:
        return float(self._K.diagonal()[:2].mean())

    @f.setter
    @mutates
    def f(self, value: Union[float, int, Sequence[float], ArrayLike]):
        val = np.array(value, dtype=np.float64).flatten()

        if val.size == 1:
            new_fx = new_fy = float(val[0])
        elif val.size == 2:
            new_fx = float(val[0])
            new_fy = float(val[1])
        else:
            raise ValueError(f"Focal length must be a single value or (fx, fy), got {val.size} elements.")
        self._K = set_at(self._K, (0, 0), new_fx)
        self._K = set_at(self._K, (1, 1), new_fy)
        self._K_version += 1

    f_px = focal_px = f

    @property
    @synchronized
    def fov(self) -> Tuple[float, float]:
        """Returns approximate (horizontal, vertical) field of view (in degrees)."""
        fov_hv = np.degrees(2 * np.arctan(0.5 * np.array(self._image_size) / (self._K[0, 0], self._K[1, 1])))
        return fov_hv[0], fov_hv[1]

    field_of_view = fov

    @property
    @synchronized
    def c(self) -> xp.ndarray:
        return xp.asarray(self._K[:2, 2])

    @c.setter
    @mutates
    def c(self, value: Sequence[float]):
        if len(value) != 2:
            raise ValueError("Central point must be (cx, cy)")
        self.cx = value[0]
        self.cy = value[1]
        self._K_version += 1

    central_point = c

    @property
    @synchronized
    def cx(self) -> float:
        return float(self._K[0, 2])

    @cx.setter
    @mutates
    def cx(self, value: float):
        set_at(self.K, (0, 2), value)
        self._K_version += 1

    @property
    @synchronized
    def cy(self) -> float:
        return float(self._K[1, 2])

    @cy.setter
    @mutates
    def cy(self, value: float):
        set_at(self.K, (1, 2), value)
        self._K_version += 1

    @property
    @synchronized
    def width(self) -> int:
        return self._image_size[0]

    @width.setter
    @mutates
    def width(self, value):
        self._image_size = (int(value), self._image_size[1])

    @property
    @synchronized
    def height(self) -> int:
        return self._image_size[1]

    @height.setter
    @mutates
    def height(self, value):
        self._image_size = (self._image_size[0], int(value))

    @synchronized
    def undistort(self, points2d: ArrayLike) -> xp.ndarray:
        """Removes lens distortion from 2D points."""
        return undistort(
            xp.asarray(points2d),
            self._K,
            self._D,
            distortion_model=self._model
        )

    @synchronized
    def distort(self, points2d: ArrayLike) -> xp.ndarray:
        """Applies lens distortion to a set of undistorted 2D pixel coordinates."""

        points2d_norm = normalize_pixel_coordinates(xp.asarray(points2d), self._K)

        radial, tangential = distort(
            points2d_normalised=points2d_norm,
            dist_coeffs=self._D,
            distortion_model=self._model
        )
        xy_distorted = points2d_norm * radial + tangential

        return xy_distorted * xp.stack([self._K[0, 0], self._K[1, 1]], axis=-1) + self._K[:2, 2]

    @synchronized
    def to_dict(self) -> dict:
        data = {
            'K': np.asarray(self._K).tolist(),
            'D': np.asarray(self._D).tolist(),
            'image_size': list(self._image_size),
            'distortion_model': self._model,
            'metadata': self.metadata
        }
        if self.calibration_error is not None:
            data['calibration_error'] = self.calibration_error  # TODO: Maybe should always save this key with a 'inf'?
        return data

    @classmethod
    def from_dict(cls, data: dict) -> 'Intrinsics':

        def _get_val(aliases):
            return next((data[k] for k in aliases if k in data), None)

        k_data = _get_val(['K', 'camera_matrix', 'cam_mat', 'intrinsics_matrix'])
        if k_data is None:
            raise ValueError(f"Camera matrix not found")

        d_data = _get_val(['D', 'dist_coeffs', 'distortion_coefficients', 'dist_coefficients', 'dist'])

        img_size = (_get_val(['image_size', 'resolution', 'img_size', 'dim']) or
                    (_get_val(['width', 'w']), _get_val(['height', 'h'])))

        if img_size is not None and None in img_size:
            img_size = None

        return cls(
            K=k_data,
            D=d_data,
            image_size=img_size,
            distortion_model=_get_val(['distortion_model', 'model', 'dist_model']) or 'standard',
            calibration_error=_get_val(['calibration_error', 'reprojection_error', 'rms', 'error']),
            metadata=data.get('metadata', {})
        )

    @synchronized
    def copy(self) -> 'Intrinsics':
        return Intrinsics(
            K=xp.copy(self._K),
            D=xp.copy(self._D),
            distortion_model=self._model,
            image_size=self._image_size,
            calibration_error=self.calibration_error,
            metadata=self.metadata.copy()
        )


@dataclass
class Extrinsics(Versioned):
    """
    Extrinsic camera parameters.
    Always stores the world-to-camera (w2c) transformation T internally.

    Attributes:
        T: 4x4 Homogeneous Transformation matrix (world-to-camera)
        R: 3x3 Rotation matrix (world-to-camera)
        tvec (or t): 3x1 Translation vector (world-to-camera)
        rvec (or r): 3x1 Rotation vector (world-to-camera)
        convention: Input convention used during initialization (default world-to-camera, like Opencv)
        metadata: Dictionary for extra info (serial number, date, sensor name, etc.)
    """

    _T: xp.ndarray = field(init=False, repr=False)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __init__(
            self,
            T: Optional[ArrayLike] = None,
            R: Optional[ArrayLike] = None,
            r: Optional[ArrayLike] = None,
            t: Optional[ArrayLike] = None,
            rvec: Optional[ArrayLike] = None,
            tvec: Optional[ArrayLike] = None,
            convention: ExtrinsicsConvention = 'w2c',
            metadata: Optional[Dict[str, Any]] = None
    ):
        self._init_lock()
        self.metadata = metadata if metadata is not None else {}

        r_input = r if r is not None else rvec
        t_input = t if t is not None else tvec

        if T is not None:
            T_arr = xp.asarray(T, dtype=xp_float)
            if T_arr.shape != (4, 4):
                raise ValueError(f"Transform matrix T must be 4x4, got {T_arr.shape}")
            T_mat = T_arr
        else:
            # Construct from components
            T_mat = xp.eye(4, dtype=xp_float)

            # Resolve Rotation
            if R is not None:
                # R was passed directly
                R_arr = xp.asarray(R, dtype=xp_float)
                T_mat = set_at(T_mat, (slice(3), slice(3)), R_arr)

            elif r_input is not None:
                # rvec was passed
                r_arr = xp.asarray(r_input, dtype=xp_float).flatten()
                R_from_vec = rotation_matrix(r_arr)
                T_mat = set_at(T_mat, (slice(3), slice(3)), R_from_vec)

            # Resolve Translation
            if t_input is not None:
                t_arr = xp.asarray(t_input, dtype=xp_float).flatten()
                T_mat = set_at(T_mat, (slice(3), 3), t_arr)

        # Handle convention
        if convention.lower() in ('c2w', 'cam-to-world', 'camera-to-world'):
            self._T = invert_transform(T_mat)
        else:
            self._T = T_mat

        self._touch()

    @synchronized
    def __repr__(self) -> str:
        pos = self.center.flatten()
        rvec = self.rvec.flatten()
        meta_str = f", meta={list(self.metadata.keys())}" if self.metadata else ""
        return (
            f"Extrinsics(v={self.version}, "  # TODO: remove version from repr
            f"pos=[{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}], "
            f"rot=[{rvec[0]:.3f}, {rvec[1]:.3f}, {rvec[2]:.2f}]"
            f"{meta_str})"
        )

    @property
    @synchronized
    def T(self) -> xp.ndarray:
        """4x4 Transformation matrix (world -> camera)."""
        return self._T

    @T.setter
    @mutates
    def T(self, value: ArrayLike):
        arr = xp.array(value, dtype=xp_float)
        if arr.shape != (4, 4):
            raise ValueError(f"Transformation matrix must be 4x4, got {arr.shape}")
        self._T = arr

    @property
    @synchronized
    def R(self) -> xp.ndarray:
        """3x3 Rotation matrix (world -> camera)."""
        return self._T[:3, :3]

    @R.setter
    @mutates
    def R(self, value: ArrayLike):
        arr = xp.array(value, dtype=xp_float)
        if arr.shape != (3, 3):
            if arr.size == 9:
                arr = arr.reshape(3, 3)
            else:
                raise ValueError(f"Rotation matrix must be 3x3, got {arr.shape}")
        self._T = set_at(self._T, (slice(3), slice(3)), arr)

    @property
    @synchronized
    def tvec(self) -> xp.ndarray:
        """Translation vector (world -> camera)."""
        return self._T[:3, 3]

    @tvec.setter
    @mutates
    def tvec(self, value: ArrayLike):
        arr = xp.array(value, dtype=xp_float).flatten()
        if arr.size != 3:
            raise ValueError(f"Translation vector must have 3 elements, got {arr.size}")
        self._T = set_at(self._T, (slice(3), 3), arr)

    @property
    @synchronized
    def rvec(self) -> xp.ndarray:
        """Rotation vector (world -> camera)."""
        return rotation_vector(self._T[:3, :3])

    @rvec.setter
    @mutates
    def rvec(self, value: ArrayLike):
        arr = xp.array(value, dtype=xp_float).flatten()
        if arr.size != 3:
            raise ValueError(f"Rotation vector must have 3 elements, got {arr.size}")
        self.R = rotation_matrix(arr)

    # Camera-to-world (camera pose) properties

    @property
    @synchronized
    def T_c2w(self) -> xp.ndarray:
        """4x4 Transformation matrix (camera -> world)."""
        return invert_transform(self._T)

    @T_c2w.setter
    @mutates
    def T_c2w(self, value: ArrayLike):
        arr = xp.array(value, dtype=xp_float)
        if arr.shape != (4, 4):
            raise ValueError(f"Transformation matrix must be 4x4, got {arr.shape}")
        self._T = invert_transform(arr)

    @property
    @synchronized
    def R_c2w(self) -> xp.ndarray:
        """3x3 Rotation matrix (camera -> world)."""
        return self._T[:3, :3].T

    @R_c2w.setter
    @mutates
    def R_c2w(self, value: ArrayLike):
        arr = xp.asarray(value, dtype=xp_float)
        if arr.shape != (3, 3):
            if arr.size == 9:
                arr = arr.reshape(3, 3)
            else:
                raise ValueError(f"Rotation matrix must be 3x3, got {arr.shape}")
        self.R = arr.T

    @property
    @synchronized
    def tvec_c2w(self) -> xp.ndarray:
        """
        Translation vector (camera -> world).
        This represents the XYZ position of the camera center.
        """
        return -self._T[:3, :3].T @ self._T[:3, 3]

    @tvec_c2w.setter
    @mutates
    def tvec_c2w(self, value: ArrayLike):
        C = xp.asarray(value, dtype=xp_float).flatten()
        if C.size != 3:
            raise ValueError(f"Camera center must have 3 elements, got {C.size}")
        self.tvec = -self.R @ C

    @property
    @synchronized
    def rvec_c2w(self) -> xp.ndarray:
        return rotation_vector(self._T[:3, :3].T)

    @rvec_c2w.setter
    @mutates
    def rvec_c2w(self, value: ArrayLike):
        arr = xp.array(value, dtype=xp_float).flatten()
        if arr.size != 3:
            raise ValueError(f"Rotation vector must have 3 elements, got {arr.size}")
        self.R = rotation_matrix(arr.T)

    @synchronized
    def world_to_cam(self, points3d: ArrayLike) -> xp.ndarray:
        """Transforms points from 'world' to 'camera' frame (3D to 3D)."""
        return transform_points(xp.asarray(points3d), self._T)

    @synchronized
    def cam_to_world(self, points3d: ArrayLike) -> xp.ndarray:
        """Transforms points from 'camera' to 'world' frame (3D to 3D)."""
        return transform_points(xp.asarray(points3d), invert_transform(self._T))

    # Aliases
    tvec_w2c = t = tvec
    rvec_w2c = r = rvec
    R_w2c = R
    T_w2c = T
    pos = position = centre = center = tvec_c2w
    w2c = world_to_cam
    c2w = cam_to_world

    @synchronized
    def copy(self) -> 'Extrinsics':
        return Extrinsics(
            T=xp.copy(self._T),
            metadata=self.metadata.copy()
        )

    @synchronized
    def inverse(self) -> 'Extrinsics':
        return Extrinsics(T=invert_transform(self._T), convention='w2c', metadata=self.metadata.copy())

    @synchronized
    def to_dict(self) -> dict:
        data = {
            'T': np.array(self._T).tolist(),
            'rvec': np.array(rotation_vector(self._T[:3, :3])).tolist(),
            'tvec': np.array(self._T[:3, 3]).tolist(),
            'center': np.array(-self._T[:3, :3].T @ self._T[:3, 3]).tolist(),  # helpful to save this too
            'metadata': self.metadata
        }
        return data

    @classmethod
    def from_dict(cls, data: dict) -> 'Extrinsics':

        def _get_val(aliases):
            return next((data[k] for k in aliases if k in data), None)

        convention = _get_val(['convention']) or 'w2c'
        meta = data.get('metadata', {})

        T_data = _get_val(['T', 'T_mat', 'transform'])
        if T_data is not None:
            return cls(T=T_data, convention=convention, metadata=meta)

        rvec = _get_val(['rvec', 'r', 'rotation_vector', 'axis_angle'])
        tvec = _get_val(['tvec', 't', 'translation_vector', 'position', 'location', 'pos'])
        R = _get_val(['R', 'R_mat', 'rotation', 'rotation_matrix'])

        if tvec is None:
            raise ValueError("Missing translation vector.")

        if rvec is None and R is None:
            raise ValueError("Missing rotation.")

        return cls(R=R, rvec=rvec, tvec=tvec, metadata=meta)


@dataclass
class CameraModel(Versioned):
    """
    Represents a fully defined camera.
    Provides convenience methods for projection, back-projection and many things related.

    Attributes:
        intrinsics: Camera intrinsics object
        extrinsics: Camera extrinsics object
        name: Identifier for the camera
        metadata: Optional dictionary for extra info
    """

    _intrinsics: Intrinsics = field(init=False, repr=False)
    _extrinsics: Extrinsics = field(init=False, repr=False)
    _P: xp.ndarray = field(init=False, repr=False)

    # Cache tracking
    _last_K_ver: int = field(init=False, repr=False, default=-1)
    _last_D_ver: int = field(init=False, repr=False, default=-1)
    _last_T_ver: int = field(init=False, repr=False, default=-1)

    name: str = 'unnamed'
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __init__(
            self,
            intrinsics: Intrinsics,
            extrinsics: Extrinsics,
            name: Optional[str] = 'unnamed',
            metadata: Optional[Dict[str, Any]] = None
    ):
        self._init_lock()
        self.name = name

        self._intrinsics = intrinsics
        self._extrinsics = extrinsics

        self.metadata = metadata if metadata is not None else {}

        self._touch()

    @synchronized
    def __repr__(self) -> str:
        pos = self.center.flatten()
        rvec = self.rvec.flatten()
        meta_str = f", meta={list(self.metadata.keys())}" if self.metadata else ""
        return (
            f"CameraModel(v={self.version}, name='{self.name}',"  # TODO: remove version from repr
            f" focal={self.intrinsics.f:.2f} px,"
            f" central point=({self.intrinsics.cx:.1f}, {self.intrinsics.cy:.1f}),"
            f" pos=[{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}],"
            f" rot=[{rvec[0]:.3f}, {rvec[1]:.3f}, {rvec[2]:.2f}]"
            f"{meta_str})"
        )

    def _check_updates(self) -> Tuple[bool, bool, bool]:
        """
        Checks if child objects have changed.

        Returns:
            (K_changed, D_changed, T_changed)
        """
        K_changed = self._intrinsics._K_version != self._last_K_ver
        D_changed = self._intrinsics._D_version != self._last_D_ver
        T_changed = self._extrinsics._version != self._last_T_ver

        if K_changed or T_changed:
            self._P = projection_matrix(self._intrinsics.K, self._extrinsics.T)

        if K_changed:
            self._last_K_ver = self._intrinsics._K_version
        if D_changed:
            self._last_D_ver = self._intrinsics._D_version
        if T_changed:
            self._last_T_ver = self._extrinsics._version

        if K_changed or D_changed or T_changed:
            self._touch()

        return K_changed, D_changed, T_changed

    @property
    @synchronized
    def P(self) -> xp.ndarray:
        """The 3x4 Projection Matrix P = K @ [R|t]."""
        self._check_updates()
        return self._P

    @property
    @synchronized
    def K(self) -> xp.ndarray:
        self._check_updates()
        return self._intrinsics.K

    @K.setter
    @synchronized
    def K(self, value: ArrayLike):
        self._intrinsics.K = value
        self._check_updates()

    @property
    @synchronized
    def D(self) -> xp.ndarray:
        self._check_updates()
        return self._intrinsics.D

    @D.setter
    @synchronized
    def D(self, value: ArrayLike):
        self._intrinsics.D = value
        self._check_updates()

    @property
    @synchronized
    def f(self) -> xp.ndarray:
        self._check_updates()
        return self._intrinsics.f

    @f.setter
    @synchronized
    def f(self, value: Union[float, int, Sequence[float], ArrayLike]):
        self._intrinsics.f = value
        self._check_updates()

    @property
    @synchronized
    def fx(self) -> xp.ndarray:
        self._check_updates()
        return self._intrinsics.fx

    @fx.setter
    @synchronized
    def fx(self, value: float):
        self._intrinsics.fx = value
        self._check_updates()

    @property
    @synchronized
    def fy(self) -> xp.ndarray:
        self._check_updates()
        return self._intrinsics.fy

    @fy.setter
    @synchronized
    def fy(self, value: float):
        self._intrinsics.fy = value
        self._check_updates()

    @property
    @synchronized
    def cx(self) -> xp.ndarray:
        self._check_updates()
        return self._intrinsics.cx

    @cx.setter
    @synchronized
    def cx(self, value: float):
        self._intrinsics.cx = value
        self._check_updates()

    @property
    @synchronized
    def cy(self) -> xp.ndarray:
        self._check_updates()
        return self._intrinsics.cy

    @cy.setter
    @synchronized
    def cy(self, value: float):
        self._intrinsics.cy = value
        self._check_updates()

    @property
    @synchronized
    def c(self) -> xp.ndarray:
        self._check_updates()
        return self._intrinsics.c

    @c.setter
    @synchronized
    def c(self, value: Sequence[float]):
        self._intrinsics.c = value
        self._check_updates()

    @property
    @synchronized
    def T(self) -> xp.ndarray:
        self._check_updates()
        return self._extrinsics.T

    @T.setter
    @synchronized
    def T(self, value: ArrayLike):
        self._extrinsics.T = value
        self._check_updates()

    @property
    @synchronized
    def T_c2w(self) -> xp.ndarray:
        self._check_updates()
        return self._extrinsics.T_c2w

    @T_c2w.setter
    @synchronized
    def T_c2w(self, value: ArrayLike):
        self._extrinsics.T_c2w = value
        self._check_updates()

    @property
    @synchronized
    def R(self) -> xp.ndarray:
        self._check_updates()
        return self._extrinsics.R

    @R.setter
    @synchronized
    def R(self, value: ArrayLike):
        self._extrinsics.R = value
        self._check_updates()

    @property
    @synchronized
    def tvec(self) -> xp.ndarray:
        self._check_updates()
        return self._extrinsics.tvec

    @tvec.setter
    @synchronized
    def tvec(self, value: ArrayLike):
        self._extrinsics.tvec = value
        self._check_updates()

    @property
    @synchronized
    def tvec_c2w(self) -> xp.ndarray:
        self._check_updates()
        return self._extrinsics.tvec_c2w

    @tvec_c2w.setter
    @synchronized
    def tvec_c2w(self, value: ArrayLike):
        self._extrinsics.tvec_c2w = value
        self._check_updates()

    @property
    @synchronized
    def rvec(self) -> xp.ndarray:
        self._check_updates()
        return self._extrinsics.rvec

    @rvec.setter
    @synchronized
    def rvec(self, value: ArrayLike):
        self._extrinsics.rvec = value
        self._check_updates()

    @property
    @synchronized
    def rvec_c2w(self) -> xp.ndarray:
        self._check_updates()
        return self._extrinsics.rvec_c2w

    @rvec_c2w.setter
    @synchronized
    def rvec_c2w(self, value: ArrayLike):
        self._extrinsics.rvec_c2w = value
        self._check_updates()

    @property
    @synchronized
    def intrinsics(self) -> Intrinsics:
        # Accessing the object directly might allow bypass of checks if it is modified
        # But the next time CameraModel is accessed, _check_updates will catch it.
        return self._intrinsics

    @intrinsics.setter
    @synchronized
    def intrinsics(self, value: Intrinsics):
        self._intrinsics = value
        self._check_updates()

    @property
    @synchronized
    def extrinsics(self) -> Extrinsics:
        return self._extrinsics

    @extrinsics.setter
    @synchronized
    def extrinsics(self, value: Extrinsics):
        self._extrinsics = value
        self._check_updates()

    @property
    @synchronized
    def image_size(self) -> Tuple[int, int]:
        self._check_updates()
        return self._intrinsics.image_size

    @image_size.setter
    @synchronized
    def image_size(self, value: ArrayLike):
        self._intrinsics.image_size = value
        self._check_updates()

    @property
    @synchronized
    def width(self) -> int:
        self._check_updates()
        return self._intrinsics.width

    @width.setter
    @synchronized
    def width(self, value: int):
        self._intrinsics.width = value
        self._check_updates()

    @property
    @synchronized
    def height(self) -> int:
        self._check_updates()
        return self._intrinsics.height

    @height.setter
    @synchronized
    def height(self, value: int):
        self._intrinsics.height = value
        self._check_updates()

    @property
    @synchronized
    def distortion_model(self) -> str:
        self._check_updates()
        return self._intrinsics.distortion_model

    @distortion_model.setter
    @synchronized
    def distortion_model(self, value: str):
        self._intrinsics.distortion_model = value
        self._check_updates()

    # TODO: Maybe expose the other properties, but that's probably not super important

    @synchronized
    def world_to_cam(self, points3d: ArrayLike) -> xp.ndarray:
        """Transforms points from 'world' to 'camera' frame (3D to 3D)."""
        return self._extrinsics.world_to_cam(points3d)

    @synchronized
    def cam_to_world(self, points3d: ArrayLike) -> xp.ndarray:
        """Transforms points from 'camera' to 'world' frame (3D to 3D)."""
        return self._extrinsics.cam_to_world(points3d)

    # Aliases to the aliases...
    tvec_w2c = t = tvec
    rvec_w2c = r = rvec
    R_w2c = R
    T_w2c = T
    pos = position = centre = center = tvec_c2w
    f_px = focal_px = f
    central_point = c
    w2c = world_to_cam
    c2w = cam_to_world

    @synchronized
    def undistort(self, points2d: ArrayLike) -> xp.ndarray:
        """Removes lens distortion from 2D points."""
        return self._intrinsics.undistort(points2d)

    @synchronized
    def distort(self, points2d: ArrayLike) -> xp.ndarray:
        """Applies lens distortion to a set of undistorted 2D pixel coordinates."""
        return self._intrinsics.distort(points2d)

    # CameraModel exclusive methods

    @synchronized
    def project(self, points3d: ArrayLike) -> Tuple[xp.ndarray, xp.ndarray]:
        """
        Projects world 3D points into this camera.
        """
        self._check_updates()

        return project(
            points3d=xp.asarray(points3d),
            T=self.T,
            K=self.K,
            D=self.D,
            distortion_model=self.intrinsics.distortion_model
        )

    @synchronized
    def unproject(self, points2d: ArrayLike, depth: Union[float, ArrayLike]) -> xp.ndarray:
        """
        Back-projects image points to 3D world space at specific depth.
        """
        self._check_updates()

        return unproject(
            points2d=xp.asarray(points2d),
            depth=depth,
            K=self.K,
            T_c2w=self.T_c2w,
            D=self.D,
            distortion_model=self.intrinsics.distortion_model
        )

    @synchronized
    def raycast(self, points2d: ArrayLike) -> Tuple[xp.ndarray, xp.ndarray]:
        """
        Converts 2D pixel coordinates into 3D rays in 'world' coordinates.

        Args:
            points2d: Pixel coordinates (..., N, 2) or (..., 2)

        Returns:
            origins: Ray origins in world coordinates (..., 3)
            directions: Normalised ray direction vectors in world coordinates (..., 3)
        """

        self._check_updates()

        # origins in 'world' coordinates is just the camera centre
        ray_origins = self.extrinsics.center

        # directions are normalised and in 'camera' coordinates (z-forward)
        ray_dirs = pixels_to_rays(xp.atleast_2d(points2d), self.K)

        ray_dirs_world = transform_vectors(ray_dirs, self.T_c2w)

        origins_tiled = xp.broadcast_to(ray_origins, ray_dirs_world.shape)
        return origins_tiled, ray_dirs_world

    @synchronized
    def triangulate_with(
            self,
            other: 'CameraModel',
            points2d_self: ArrayLike,
            points2d_other: ArrayLike,
            weights_self: Optional[ArrayLike] = None,
            weights_other: Optional[ArrayLike] = None
    ) -> xp.ndarray:
        """
        Triangulates 3D points from corresponding observations in this camera and another camera.

        Args:
            other: An other CameraModel instance
            points2d_self: 2D points in this camera (N, 2)
            points2d_other: 2D points in the other camera (N, 2)
            weights_self: Optional confidence weights for this camera (N,)
            weights_other: Optional confidence weights for the other camera (N,)

        Returns:
            points3d: Triangulated 3D points in world coordinates (N, 3)
        """

        self._check_updates()

        points2d_self_ud = undistort(
            xp.asarray(points2d_self),
            self.K,
            self.D,
            distortion_model=self.intrinsics.distortion_model
        )
        points2d_other_ud = undistort(
            xp.asarray(points2d_other),
            other.K,
            other.D,
            distortion_model=other.intrinsics.distortion_model
        )

        points2d_both = xp.stack([points2d_self_ud, points2d_other_ud], axis=0)
        P_both = xp.stack([self.P, other.P], axis=0)

        weights_both = None
        if weights_self is not None and weights_other is not None:
            weights_both = xp.stack([xp.asarray(weights_self), xp.asarray(weights_other)], axis=0)

        return triangulate_from_projections(points2d_both, P_both, weights=weights_both)

    @synchronized
    def F_with(self, other: 'CameraModel') -> xp.ndarray:
        """
        Computes the Fundamental Matrix F relating this camera to another.
        The resulting F satisfies the epipolar constraint: x_other^T @ F @ x_self = 0

        Args:
            other: An other CameraModel instance

        Returns:
            F: 3x3 Fundamental Matrix
        """
        self._check_updates()
        other._check_updates()

        return fundamental_matrix(
            K_pair=(self.K, other.K),
            T_w2c_pair=(self.extrinsics.T_w2c, other.extrinsics.T_w2c)
        )

    @synchronized
    def to_dict(self) -> dict:
        return {
            'intrinsics': self.intrinsics.to_dict(),
            'extrinsics': self.extrinsics.to_dict(),
            'name': self.name,
            'metadata': self.metadata
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'CameraModel':
        return cls(
            intrinsics=Intrinsics.from_dict(data['intrinsics']),
            extrinsics=Extrinsics.from_dict(data['extrinsics']),
            name=data.get('name', 'unnamed'),
            metadata=data.get('metadata', {})
        )


@dataclass
class CameraRig(Versioned):
    """
    A collection of CameraModel objects.
    Automatically synchronizes internal stacked arrays when cameras are modified.
    """

    _cameras: Tuple[CameraModel, ...] = field(init=False, repr=False)
    _nti: Dict[str, int] = field(init=False, repr=False)

    # Version tracking for lazy sync
    _camera_versions: List[Tuple[int, int, int]] = field(init=False, repr=False)  # (K_ver, D_ver, T_ver)

    _K_stack: xp.ndarray = field(init=False, repr=False)
    _T_stack: xp.ndarray = field(init=False, repr=False)
    _D_stack: xp.ndarray = field(init=False, repr=False)

    _F_matrix_cache: xp.ndarray = field(init=False, repr=False)

    metadata: Dict[str, Any] = field(default_factory=dict)

    def __init__(
            self,
            cameras: Union[CameraModel, Sequence[CameraModel]],
            metadata: Optional[Dict[str, Any]] = None
    ):
        self._init_lock()
        self.metadata = metadata if metadata is not None else {}

        if isinstance(cameras, CameraModel):
            input_cams = [cameras]
        else:
            input_cams = list(cameras)

        # Track names seen *so far* during init to prevent internal duplicates in input list
        seen_names = set()

        final_cams = []
        for i, cam in enumerate(input_cams):
            # Mutates cam.name in place if needed
            self._ensure_unique_name(cam, seen_names, default_idx=i)
            seen_names.add(cam.name)
            final_cams.append(cam)

        self._cameras = tuple(final_cams)

        self._initialise_cache()
        self._touch()

    def _ensure_unique_name(self, cam: CameraModel, existing_names: set, default_idx: int):
        """
        Guarantee unique names.
         - if 'unnamed', rename to 'camera_{index}'
         - if name exists, append '_1', '_2' until unique
         - mutate cam.name
        """

        original_name = cam.name

        if original_name == 'unnamed':
            candidate = f"camera_{default_idx}"
        else:
            candidate = original_name

        if candidate in existing_names:
            base = candidate
            k = 1
            while True:
                new_candidate = f"{base}_{k}"
                if new_candidate not in existing_names:
                    candidate = new_candidate
                    break
                k += 1

        if cam.name != candidate:
            cam.name = candidate

    @synchronized
    def __repr__(self) -> str:
        return f"CameraRig({len(self)} cameras: {[c.name for c in self._cameras]})"

    def __len__(self) -> int:
        # Reading len of a tuple is atomic, but for consistency:
        with self._lock:
            return len(self._cameras)

    @synchronized
    def __getitem__(self, key: Union[int, str]) -> CameraModel:
        """Access to the underlying CameraModel object."""

        if isinstance(key, int):
            return self._cameras[key]

        idx = self._nti.get(key)
        if idx is None:
            raise KeyError(f"Camera '{key}' not found.")
        return self._cameras[idx]

    @mutates
    def __setitem__(self, key: Union[int, str], camera: CameraModel):
        """
        Write a camera instance to a given index / key
        """

        idx = self._resolve_idx(key)
        old_cam = self._cameras[idx]

        # Respect the new camera's name but ensure uniqueness
        if camera.name != old_cam.name:
            if camera.name in self._nti:
                raise ValueError(f"Cannot rename camera to '{camera.name}': name already exists in rig.")

            del self._nti[old_cam.name]
            self._nti[camera.name] = idx

        lst = list(self._cameras)
        lst[idx] = camera
        self._cameras = tuple(lst)

        self._update_camera_index(idx, True, True, True)

    @synchronized
    def __iter__(self) -> Iterator[CameraModel]:
        # Return iterator over a snapshot to avoid issues if rig is modified during iteration
        return iter(self._cameras)

    def _ensure_synced(self):
        """
        Checks versions of all cameras and updates stack slices if needed.
        Note: Caller must hold self._lock.
        """
        for i, cam in enumerate(self._cameras):
            K_ver = cam.intrinsics._K_version
            D_ver = cam.intrinsics._D_version
            T_ver = cam.extrinsics._version

            old_K_ver, old_D_ver, old_T_ver = self._camera_versions[i]

            K_changed = K_ver != old_K_ver
            D_changed = D_ver != old_D_ver
            T_changed = T_ver != old_T_ver

            if K_changed or D_changed or T_changed:
                self._update_camera_index(i, K_changed, D_changed, T_changed)
                self._camera_versions[i] = (K_ver, D_ver, T_ver)

    def _update_camera_index(self, idx: int, K_changed: bool, D_changed: bool, T_changed: bool):
        """
        Updates internal stacks for a specific index.
        Note: Caller must hold self._lock.
        """
        camera = self._cameras[idx]

        if K_changed:
            self._K_stack = set_at(self._K_stack, (idx, slice(None), slice(None)), camera.K)

        if T_changed:
            self._T_stack = set_at(self._T_stack, (idx, slice(None), slice(None)), camera.T)

        if D_changed:
            d_flat = camera.D.flatten()
            if d_flat.size > self._D_stack.shape[1]:
                self._build_distortion_stack()
            else:
                if d_flat.size < self._D_stack.shape[1]:
                    d_flat = xp.pad(d_flat, (0, self._D_stack.shape[1] - d_flat.size), mode='constant')
                self._D_stack = set_at(self._D_stack, (idx, slice(None)), d_flat)

        if (K_changed or T_changed) and self._F_matrix_cache is not None:
            self._update_F_slices(idx, camera)

    def _initialise_cache(self):
        """
        Builds all internal caches.

        Note: Called from __init__ before object is shared, no lock needed.
        """

        self._nti = {cam.name: i for i, cam in enumerate(self._cameras)}

        # Safety: if external modification caused duplicates that weren't caught by add_camera
        if len(self._nti) != len(self._cameras):
            raise ValueError("Duplicate camera names detected. Names must be unique.")

        self._camera_versions = [
            (c.intrinsics._K_version, c.intrinsics._D_version, c.extrinsics._version)
            for c in self._cameras
        ]

        if not self._cameras:
            self._clear_caches()
            return

        # Build stacks

        # Accessing c.K/c.T triggers lazy updates in CameraModel, possibly bumping their versions
        self._K_stack = xp.stack([c.K for c in self._cameras], axis=0)
        self._T_stack = xp.stack([c.T for c in self._cameras], axis=0)
        self._build_distortion_stack()

        # Capture versions *after* stack building so they are up to date
        self._camera_versions = [
            (c.intrinsics._K_version, c.intrinsics._D_version, c.extrinsics._version)
            for c in self._cameras
        ]

        # Compute F matrices:
        # this calls self.rvec -> _ensure_synced but since versions now match, _ensure_synced does nothing
        self._recompute_all_F()

    def _clear_caches(self):
        """Note: Caller must hold self._lock (or be in __init__)."""
        self._K_stack = xp.zeros((0, 3, 3), dtype=xp_float)
        self._T_stack = xp.zeros((0, 4, 4), dtype=xp_float)
        self._D_stack = xp.zeros((0, 1), dtype=xp_float)
        self._F_matrix_cache = xp.zeros((0, 0, 3, 3), dtype=xp_float)

    def _build_distortion_stack(self):
        """
        Pads distortion coeffs to max length in rig.
        Note: Caller must hold self._lock.
        """

        d_arrays = [c.D.flatten() for c in self._cameras]

        if not d_arrays:
            self._D_stack = xp.zeros((0, 1), dtype=xp_float)
            return

        max_len = max(d.size for d in d_arrays)
        d_padded = []
        for d in d_arrays:
            if d.size < max_len:
                d_padded.append(xp.pad(d, (0, max_len - d.size), mode='constant'))
            else:
                d_padded.append(d)
        self._D_stack = xp.stack(d_padded, axis=0)

    def _recompute_all_F(self):
        """
        (Re)computes the NxN Fundamental matrices stack.
        Note: Caller must hold self._lock.
        """

        self._F_matrix_cache = fundamental_matrix(
            K_pair=(self._K_stack[:, None, :, :], self._K_stack[None, :, :, :]),
            T_w2c_pair=(self.T[:, None, :], self.T[:, None, :])
        )

    @mutates
    def add_camera(self, camera: CameraModel):
        """
        Adds a camera and updates stacks without full rebuild. Renames the camera objects in place.
        """

        # We pass the current set of names and the current length as the default index
        current_names = set(self._nti.keys())
        self._ensure_unique_name(camera, current_names, default_idx=len(self._cameras))

        self._cameras = self._cameras + (camera,)
        self._nti[camera.name] = len(self._cameras) - 1

        self._camera_versions.append(
            (camera.intrinsics._K_version, camera.intrinsics._D_version, camera.extrinsics._version)
        )

        self._K_stack = xp.concatenate([self._K_stack, camera.K[None, ...]], axis=0)
        self._T_stack = xp.concatenate([self._T_stack, camera.T[None, ...]], axis=0)

        # Check distortion size compatibility
        d_flat = camera.D.flatten()
        current_d_dim = self._D_stack.shape[1] if self._D_stack.ndim > 1 else 0

        if d_flat.size > current_d_dim:
            self._build_distortion_stack()
        else:
            if d_flat.size < current_d_dim:
                d_flat = xp.pad(d_flat, (0, current_d_dim - d_flat.size), mode='constant')
            self._D_stack = xp.concatenate([self._D_stack, d_flat[None, ...]], axis=0)

        self._expand_F_cache(camera)

    @mutates
    def remove_camera(self, key: Union[int, str]):
        """
        Removes a camera.
        """
        idx = self._resolve_idx(key)

        self._cameras = self._cameras[:idx] + self._cameras[idx + 1:]
        self._nti = {c.name: i for i, c in enumerate(self._cameras)}
        self._camera_versions.pop(idx)

        def _del(arr, axis=0):
            if arr is None:
                return None

            parts = [
                xp.take(arr, xp.arange(idx), axis=axis),
                xp.take(arr, xp.arange(idx + 1, arr.shape[axis]), axis=axis)
            ]
            return xp.concatenate(parts, axis=axis)

        self._K_stack = _del(self._K_stack)
        self._T_stack = _del(self._T_stack)
        self._D_stack = _del(self._D_stack)

        if self._F_matrix_cache is not None:
            temp = _del(self._F_matrix_cache, axis=0)
            self._F_matrix_cache = _del(temp, axis=1)

    def _resolve_idx(self, key: Union[int, str]) -> int:
        """Note: Caller must hold self._lock."""

        if isinstance(key, int):
            if key < 0 or key >= len(self._cameras):
                raise IndexError(f"Index {key} out of range.")
            return key

        idx = self._nti.get(key)

        if idx is None:
            raise KeyError(f"Camera '{key}' not found.")
        return idx

    def _expand_F_cache(self, new_cam: CameraModel):
        """
        Linearly appends new F-matrices to the cache.
        Note: Caller must hold self._lock.
        """

        if self._F_matrix_cache is None or self._F_matrix_cache.size == 0:
            self._F_matrix_cache = xp.zeros((1, 1, 3, 3), dtype=xp_float)
            return

        # Use raw stacks directly (excluding the just-added camera at the end)
        K_all = self._K_stack[:-1]
        T_all = self._T_stack[:-1]

        K_new = new_cam.K[None, ...]
        T_new = new_cam.T[None, ...]

        # F_row: src=new, dst=all (1, N, 3, 3)
        F_row = fundamental_matrix(
            (K_new[:, None, ...], K_all[None, :, ...]),
            (T_new[:, None, ...], T_all[None, :, ...])
        )

        # F_col: src=all, dst=new (N, 1, 3, 3)
        F_col = fundamental_matrix(
            (K_all[:, None, ...], K_new[None, :, ...]),
            (T_all[:, None, ...], T_new[None, :, ...])
        )

        F_self = xp.zeros((1, 1, 3, 3), dtype=xp_float)

        top = xp.concatenate([self._F_matrix_cache, F_col], axis=1)
        bot = xp.concatenate([F_row, F_self], axis=1)
        self._F_matrix_cache = xp.concatenate([top, bot], axis=0)

    def _update_F_slices(self, idx: int, cam: CameraModel):
        """
        Updates row `idx` and col `idx` of the F-matrix tensor.

        Note: Caller must hold self._lock.
        """

        # Update row (src=cam, dst=all)
        F_row = fundamental_matrix(
            (cam.K[None, None, ...], self._K_stack[None, :, ...]),
            (cam.T[None, None, ...], self._T_stack[None, :, ...])
        )

        # Update col (src=all, dst=cam)
        F_col = fundamental_matrix(
            (self._K_stack[:, None, ...], cam.K[None, None, ...]),
            (self._T_stack[:, None, ...], cam.T[None, None, ...])
        )

        self._F_matrix_cache = set_at(self._F_matrix_cache, (idx, slice(None)), F_row[0])
        self._F_matrix_cache = set_at(self._F_matrix_cache, (slice(None), idx), F_col[:, 0])

    @property
    @synchronized
    def K(self) -> xp.ndarray:
        self._ensure_synced()
        return self._K_stack

    @property
    @synchronized
    def T(self) -> xp.ndarray:
        self._ensure_synced()
        return self._T_stack

    @property
    @synchronized
    def D(self) -> xp.ndarray:
        self._ensure_synced()
        return self._D_stack

    @property
    @synchronized
    def F(self) -> Optional[xp.ndarray]:
        """
        Tensor of Fundamental matrices (N, N, 3, 3).
        """
        self._ensure_synced()
        return self._F_matrix_cache

    @property
    @synchronized
    def R(self) -> xp.ndarray:
        self._ensure_synced()
        return self._T_stack[:, :3, :3]

    @property
    @synchronized
    def tvec(self) -> xp.ndarray:
        self._ensure_synced()
        return self._T_stack[:, :3, 3]

    @property
    @synchronized
    def rvec(self) -> xp.ndarray:
        self._ensure_synced()
        return rotation_vector(self.R)

    @property
    @synchronized
    def centers(self) -> xp.ndarray:
        self._ensure_synced()
        R_t = xp.swapaxes(self.R, -1, -2)
        return -xp.einsum('nij,nj->ni', R_t, self.tvec)

    @property
    @synchronized
    def P(self) -> xp.ndarray:
        """Projection matrices (C, 3, 4)."""
        self._ensure_synced()
        return projection_matrix(self._K_stack, self._T_stack)

    @property
    @synchronized
    def T_c2w(self) -> xp.ndarray:
        """Camera-to-world transforms (C, 4, 4)."""
        self._ensure_synced()
        return invert_transform(self._T_stack)

    T_w2c = T

    @synchronized
    def project(
            self,
            points3d: ArrayLike,
            distortion_model: Optional[str] = None
    ) -> Tuple[xp.ndarray, xp.ndarray]:
        """
        Projects world 3D points into all cameras.

        Args:
            points3d: Points in world coordinates (N, 3) or (P, N, 3) for temporal sequences
            distortion_model: Override distortion model (default: uses 'standard')

        Returns:
            points2d: Projected 2D points (C, N, 2) or (C, P, N, 2)
            valid_mask: Boolean mask for points in front of cameras (C, N) or (C, P, N)
        """
        self._ensure_synced()

        points3d = xp.asarray(points3d)
        model = distortion_model or 'standard'

        if points3d.ndim == 2:
            # (N, 3) -> (C, N, 2)
            return project_to_cameras(
                points3d,
                T_w2c=self._T_stack,
                K=self._K_stack,
                D=self._D_stack,
                distortion_model=model
            )
        else:
            # (P, N, 3) -> (C, P, N, 2)
            return project_to_cameras_multi(
                points3d,
                T_w2c=self._T_stack,
                K=self._K_stack,
                D=self._D_stack,
                distortion_model=model
            )

    @synchronized
    def triangulate(
            self,
            points2d: ArrayLike,
            weights: Optional[ArrayLike] = None,
            distortion_model: Optional[str] = None
    ) -> xp.ndarray:
        """
        Triangulates 3D points from 2D observations across all cameras.

        Args:
            points2d: 2D observations (C, N, 2). Use NaN for missing observations.
            weights: Optional confidence weights (C, N)
            distortion_model: Override distortion model (default: 'standard')

        Returns:
            points3d: Triangulated 3D points in world coordinates (N, 3)
        """
        self._ensure_synced()

        points2d = xp.asarray(points2d)
        model = distortion_model or 'standard'

        return triangulate(
            points2d=points2d,
            T_w2c=self._T_stack,
            K=self._K_stack,
            D=self._D_stack,
            weights=weights,
            distortion_model=model
        )

    @synchronized
    def undistort(
            self,
            points2d: ArrayLike,
            distortion_model: Optional[str] = None
    ) -> xp.ndarray:
        """
        Removes lens distortion from 2D points for all cameras.

        Args:
            points2d: Distorted 2D points (C, ..., 2)
            distortion_model: Override distortion model (default: 'standard')

        Returns:
            Undistorted 2D points (C, ..., 2)
        """
        self._ensure_synced()

        points2d = xp.asarray(points2d)
        model = distortion_model or 'standard'

        return undistort(
            points2d=points2d,
            K=self._K_stack,
            D=self._D_stack,
            distortion_model=model
        )

    @synchronized
    def raycast(
            self,
            points2d: ArrayLike
    ) -> Tuple[xp.ndarray, xp.ndarray]:
        """
        Converts 2D pixel coordinates into 3D rays in world coordinates for all cameras.

        Args:
            points2d: Pixel coordinates (C, N, 2)

        Returns:
            origins: Ray origins in world coordinates (C, 3)
            directions: Normalised ray direction vectors in world coordinates (C, N, 3)
        """
        self._ensure_synced()

        points2d = xp.asarray(points2d)

        # Ray directions in camera frame
        ray_dirs_cam = pixels_to_rays(points2d, self._K_stack)  # (C, N, 3)

        # Transform directions to world frame
        T_c2w = invert_transform(self._T_stack)
        ray_dirs_world = transform_vectors(ray_dirs_cam, T_c2w)  # (C, N, 3)

        # Camera centers in world coordinates
        origins = self.centers  # (C, 3)

        return origins, ray_dirs_world

    @synchronized
    def F_between(
            self,
            cam_a: Union[int, str],
            cam_b: Union[int, str]
    ) -> xp.ndarray:
        """
        Returns the Fundamental matrix between two cameras.
        Satisfies the epipolar constraint: x_b^T @ F @ x_a = 0

        Args:
            cam_a: Index or name of source camera
            cam_b: Index or name of destination camera

        Returns:
            F: 3x3 Fundamental matrix
        """
        self._ensure_synced()

        idx_a = self._resolve_idx(cam_a)
        idx_b = self._resolve_idx(cam_b)

        return self._F_matrix_cache[idx_a, idx_b]

    @synchronized
    def reprojection_errors(
            self,
            points3d: ArrayLike,
            points2d_observed: ArrayLike,
            visibility_mask: Optional[ArrayLike] = None,
            distortion_model: Optional[str] = None,
            per_point: bool = False
    ) -> Dict[str, Union[float, xp.ndarray]]:
        """
        Computes reprojection errors between observed and projected points.

        Args:
            points3d: 3D points in world coordinates (N, 3)
            points2d_observed: Observed 2D points (C, N, 2)
            visibility_mask: Optional visibility mask (C, N)
            distortion_model: Override distortion model (default: 'standard')
            per_point: If True, include per-point errors in output

        Returns:
            Dictionary with 'rms', 'mre', 'opencv_rms', and optionally 'mre_per_point'
        """
        self._ensure_synced()

        points3d = xp.asarray(points3d)
        points2d_observed = xp.asarray(points2d_observed)
        model = distortion_model or 'standard'

        # Project 3D points to all cameras
        points2d_reprojected, valid_proj = self.project(points3d, distortion_model=model)

        # Combine projection validity with user-provided mask
        if visibility_mask is not None:
            visibility_mask = xp.asarray(visibility_mask) & valid_proj
        else:
            visibility_mask = valid_proj

        return reprojection_errors(
            points2d_observed=points2d_observed,
            points2d_reprojected=points2d_reprojected,
            visibility_mask=visibility_mask,
            per_point_errors=per_point
        )

    @synchronized
    def intersect_rays(
            self,
            points2d: ArrayLike
    ) -> xp.ndarray:
        """
        Finds the 3D point that minimizes the sum of squared distances to rays from all cameras.
        Useful for single-point triangulation from multiple views.

        Args:
            points2d: Single 2D observation per camera (C, 2)

        Returns:
            point3d: The optimal intersection point (3,)
        """
        self._ensure_synced()

        points2d = xp.asarray(points2d)

        # Get rays
        origins, directions = self.raycast(points2d[:, None, :])  # (C, 1, 2) -> origins (C, 3), dirs (C, 1, 3)
        directions = directions[:, 0, :]  # (C, 3)

        return intersect_rays(origins, directions)

    @synchronized
    def project_object(
            self,
            object_points3d: ArrayLike,
            T_o2w: ArrayLike,
            distortion_model: Optional[str] = None
    ) -> Tuple[xp.ndarray, xp.ndarray]:
        """
        Projects object points through object poses into all cameras.

        Args:
            object_points3d: 3D points in object coordinates (N, 3)
            T_o2w: Object-to-world transforms (P, 4, 4) for P poses
            distortion_model: Override distortion model (default: 'standard')

        Returns:
            points2d: Projected 2D points (C, P, N, 2)
            valid_mask: Boolean mask (C, P, N)
        """
        self._ensure_synced()

        object_points3d = xp.asarray(object_points3d)
        T_o2w = xp.asarray(T_o2w)
        model = distortion_model or 'standard'

        return project_object_to_cameras(
            object_points3d=object_points3d,
            T_w2c=self._T_stack,
            T_o2w=T_o2w,
            K=self._K_stack,
            D=self._D_stack,
            distortion_model=model
        )

    @synchronized
    def unproject(
            self,
            points2d: ArrayLike,
            depth: Union[float, ArrayLike],
            distortion_model: Optional[str] = None
    ) -> xp.ndarray:
        """
        Back-projects 2D points from all cameras into 3D world coordinates at given depths.

        Args:
            points2d: 2D points per camera (C, N, 2)
            depth: Depth values - scalar or (C, N) or (C,) per camera
            distortion_model: Override distortion model (default: 'standard')

        Returns:
            points3d: 3D points in world coordinates (C, N, 3)
        """
        self._ensure_synced()

        points2d = xp.asarray(points2d)
        model = distortion_model or 'standard'

        T_c2w = invert_transform(self._T_stack)

        return unproject(
            points2d=points2d,
            depth=depth,
            K=self._K_stack,
            T_c2w=T_c2w,
            D=self._D_stack,
            distortion_model=model
        )

    @synchronized
    def to_dict(self) -> dict:
        return {
            'cameras': [cam.to_dict() for cam in self._cameras],
            'metadata': self.metadata
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'CameraRig':
        cams = [CameraModel.from_dict(c) for c in data.get('cameras', [])]
        return cls(
            cameras=cams,
            metadata=data.get('metadata', {})
        )