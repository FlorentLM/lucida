import warnings
from dataclasses import dataclass, field
from typing import Tuple, Optional, Dict, Any, Union, Sequence, cast
import cv2
import numpy as np

from lucida.core.commons import DistortionModel, dist_coeffs_names, SensorConverter
from lucida.core.mixins import IntrinsicsAccessorMixin, Versioned, mutates, new_version, synchronized, IOMixin
from numpy.typing import ArrayLike
from lucida.geometry import (
    undistort_points,
    apply_distortion,
    px_to_norm,
    norm_to_px,
)


# Blur at which the error of a point is sqrt(2) x the error of a sharp point
# (for when calibration did not measure it)
BLUR_NOISE = 4.0
# TODO: this being in px is not ideal


@dataclass
class Intrinsics(Versioned, IOMixin, IntrinsicsAccessorMixin):
    """
    Intrinsic camera parameters.

    Attributes:
        K: 3x3 camera matrix | fx |  s | cx |
                             |  0 | fy | cy |
                             |  0 |  0 |  1 |
        D: Distortion coefficients vector (length depends on Distortion model)
        image_size: Optional image dimensions (width, height) in pixels, inferred if not passed
        distortion_model: Distortion model, defaults to 'standard'
        covariance: Covariance matrix for [fx, fy, cx, cy, k1, k2, p1, p2, ...]. Size depends on distortion_model.
        stats: Optional dictionary of pose intrinsics estimation stats
        metadata: Optional dictionary for extra info. Exemple: sensor name, sensor size, lens model,
                  calibration object used, calibration date, calibration method
        stats: Optional stats dictionary
    """

    _K: np.ndarray = field(init=False, repr=False)
    _D: np.ndarray = field(init=False, repr=False)
    _image_size: Tuple[int, int] = field(init=False, repr=False)
    _model: 'DistortionModel' = field(init=False, repr=False)

    _K_version: int = field(init=False, repr=False, default=0)
    _D_version: int = field(init=False, repr=False, default=0)
    _seen = None    # Content of K and D at last check

    # Covariance matrix for [fx, fy, cx, cy, k1, k2, p1, p2, ...]
    # (size depends on the distortion model)
    _covariance: Optional[np.ndarray] = field(init=False, repr=False, default=None)

    # Image undistortion tables
    _remap: Optional[tuple] = field(init=False, repr=False, compare=False, default=None)
    _remap_key: Optional[tuple] = field(init=False, repr=False, compare=False, default=None)

    placeholder_variance = 1000.0   # covariance padding: parameter never estimated

    stats: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __init__(
            self,
            K: Optional[ArrayLike] = None,
            D: Optional[ArrayLike] = None,
            image_size: Optional[ArrayLike] = None,
            distortion_model: 'DistortionModel' = 'standard',
            covariance: Optional[ArrayLike] = None,
            metadata: Optional[Dict[str, Any]] = None,
            stats: Optional[Dict[str, Any]] = None
    ):
        self.distortion_model = distortion_model
        self.K = K
        self.D = D

        if image_size is not None:
            self.image_size = image_size
        elif K is not None:
            self.image_size = self._estimate_image_size()
        else:
            self.image_size = (1920, 1080)  # dunno if that's the best default but there has to be one

        self.covariance = covariance

        self.stats = stats if stats is not None else {}
        self.metadata = metadata if metadata is not None else {}

        self._touch()

    def _find_edits(self):
        if self._seen is not None and self._seen != (self._K.tobytes(), self._D.tobytes()):
            self._mark_arrays()
            self._touch()

    def _mark_arrays(self):
        if not hasattr(self, '_D'):
            return  # still in __init__

        K, D = self._K.tobytes(), self._D.tobytes()
        K_seen, D_seen = self._seen or (None, None)

        if K != K_seen:
            self._K_version = new_version()
        if D != D_seen:
            self._D_version = new_version()

        self._seen = K, D

    @synchronized
    def __repr__(self) -> str:
        if not self.is_set:
            return f"<{self.__class__.__name__} (status=default)>"

        d_str = np.array2string(self._D, precision=4, separator=', ', suppress_small=True)
        meta_str = f", meta={list(self.metadata.keys())}" if self.metadata else ""
        rms_str = f", rms={self.rms:.3f}" if self.rms else ""
        return (
            f"<{self.__class__.__name__} (status=set, "
            f"res={self.width}x{self.height}, "
            f"fx={float(self.fx):.1f}, fy={float(self.fy):.1f}, "
            f"c=({float(self.cx):.1f}, {float(self.cy):.1f}), "
            f"dist={d_str} ({self.distortion_model})"
            f"{rms_str}{meta_str})>"
        )

    @classmethod
    def from_specs(
            cls,
            image_size: Tuple[int, int],
            focal: float,
            sensor: Union[str, Tuple[float, float], None] = None,
            pixel_pitch: Optional[float] = None,
            roi: Optional[Tuple[int, int, int, int]] = None,
            distortion_model: DistortionModel = 'standard',
            D: Optional[ArrayLike] = None,
            skew: float = 0.0,
            strict_square_pixels: bool = True,
            metadata: Optional[Dict[str, Any]] = None,
            stats: Optional[Dict[str, Any]] = None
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
            distortion_model: Distortion model name, defaults to standard
            D: Optional distortion coefficients
            skew: Skew coefficient
            strict_square_pixels: If True, enforces fx == fy based on image width
                                  if aspect ratios mismatch (common in video crops)
            metadata: Optional info dictionary to attach to the object
            stats: Optional stats dictionary to attach to the object
        """

        # Physical sensor dimensions
        original_size = np.asarray(image_size)

        if pixel_pitch is not None:
            sensor_mm = original_size * (pixel_pitch / 1000.0)
        elif isinstance(sensor, str):
            sensor_mm = np.asarray(SensorConverter.get_dims(sensor))[:2]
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

        K = np.array([
            [f_px[0], skew, c_px[0]],
            [0, f_px[1], c_px[1]],
            [0, 0, 1]
        ], dtype=np.float64)

        if metadata is None:
            metadata = {}

        if stats is None:
            stats = {}

        # Metadata injection
        if pixel_pitch is not None:
            metadata.setdefault('pixel_pitch', float(pixel_pitch))

        if isinstance(sensor, str):
            metadata.setdefault('sensor_name', sensor)

        # Always save the physical dimensions (calculated or passed)
        metadata.setdefault('sensor_size', sensor_mm.tolist())

        return cls(
            K=K,
            D=D,
            image_size=final_size,
            distortion_model=distortion_model,
            metadata=metadata,
            stats=stats
        )

    # ────────────────  Helper methods ────────────────

    def _estimate_image_size(self) -> Tuple[int, int]:
        """Estimates image size from principal point."""
        principal_point = np.asarray(self.c)

        rounded = np.round(principal_point).astype(int) * 2
        rounded[rounded % 2 != 0] += 1
        w, h = int(rounded[0]), int(rounded[1])
        warnings.warn(f'Image dimensions not passed. Estimated from (cx, cy): {w, h}.')
        return w, h

    @staticmethod
    def _conform_dist_coeffs(model: 'DistortionModel', D: Optional[ArrayLike] = None) -> np.ndarray:

        arr = np.asarray(D, dtype=np.float64).flatten() if D is not None else np.array([0.0], dtype=np.float64)

        req_len = len(dist_coeffs_names(model))

        if arr.size < req_len:
            return np.pad(arr, (0, req_len - arr.size), mode='constant')
        return np.asarray(arr[:req_len])

    def _conform_covariance(self, cov: ArrayLike) -> np.ndarray:
        """
        Crops or pads the covariance to the distortion model (e.g. from an optimisation that used another model).
        Padded parameters get a placeholder variance and no correlation.
        """
        cov = np.asarray(cov, dtype=np.float64)
        dim = 4 + len(dist_coeffs_names(self._model))
        n = cov.shape[-1]
        if n >= dim:
            return np.asarray(cov[:dim, :dim])

        out = np.zeros((dim, dim))
        out[:n, :n] = cov
        out[np.arange(n, dim), np.arange(n, dim)] = self.placeholder_variance
        return np.asarray(out)

    # ────────────────  Validity and state ────────────────

    @property
    @synchronized
    def is_valid(self) -> bool:
        """
        Returns True if the parameters are mathematically stable.
        Focal lengths must be non-zero (non-singular), image dimensions must be positive, and no NaNs.
        """
        return self._is_valid_intrinsics

    @property
    @synchronized
    def is_set(self) -> bool:
        """
        Returns True if the intrinsics are valid and not the default uninitialised values
        or has calibration data (covariance matrix, stats, etc.
        """
        if not self._is_valid_intrinsics:
            return False

        # Standard "not default" check: focal length is not 1.0
        has_real_focal = bool(np.all(self.fx > 1.001)) and bool(np.all(self.fy > 1.001))

        # It is 'set' if it has real values or calibration artifacts
        return has_real_focal or len(self.stats) > 0 or self.covariance is not None

    # ──────────────── Abstract property implementations (required by mixin) ────────────────

    @property
    @synchronized
    def K(self) -> np.ndarray:
        return self._K

    @K.setter
    @mutates
    def K(self, value: Optional[ArrayLike]):
        if value is None:
            value = self._default_K.copy()
        arr = np.array(value, dtype=np.float64)
        if arr.shape != (3, 3):
            if arr.size == 9:
                arr = arr.reshape(3, 3)
            else:
                raise ValueError(f"Camera matrix K must be 3x3, got {arr.shape}")
        self._K = arr

    @property
    @synchronized
    def D(self) -> np.ndarray:
        return self._D

    @D.setter
    @mutates
    def D(self, value: Optional[ArrayLike]):
        self._D = self._conform_dist_coeffs(self._model, value)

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
        self._image_size = int(arr[0]), int(arr[1])

    @property
    @synchronized
    def distortion_model(self) -> 'DistortionModel':
        return self._model

    @distortion_model.setter
    @mutates
    def distortion_model(self, value: 'DistortionModel'):
        new_model = cast(DistortionModel, value.lower())

        if not hasattr(self, '_model'):
            self._model = new_model
            return

        if new_model != self._model:
            self._model = new_model
            if hasattr(self, '_D'):
                # re-conform the coefficients
                self._D = self._conform_dist_coeffs(self._model, self._D)

                # Re-conform covariance to preserve overlap (fx, fy, cx, cy and common coeffs)
                if self._covariance is not None:
                    self._covariance = self._conform_covariance(self._covariance)

    @property
    @synchronized
    def covariance(self) -> Optional[np.ndarray]:
        return self._covariance

    @covariance.setter
    @mutates
    def covariance(self, value: Optional[ArrayLike]):
        if value is None:
            self._covariance = None
            return

        arr = np.asarray(value, dtype=np.float64)

        if hasattr(self, '_model'):
            arr = self._conform_covariance(arr)

        self._covariance = arr

    # ──────────────── Setter implementations ────────────────

    @mutates
    def _set_fx(self, value: float):
        """Set fx."""
        self._K[0, 0] = float(value)

    @mutates
    def _set_fy(self, value: float):
        """Set fy."""
        self._K[1, 1] = float(value)

    @mutates
    def _set_f(self, value: Union[float, int, Sequence[float], ArrayLike]):
        """
        Set focal length.
        Single value: scales fx/fy maintaining aspect ratio.
        Two values: sets fx, fy directly.
        """
        val = np.array(value, dtype=np.float64).flatten()

        if val.size == 1:
            # scales existing fx/fy
            current_f = float(self.f)
            scale = float(val[0]) / current_f
            new_fx = float(self.fx) * scale
            new_fy = float(self.fy) * scale
        elif val.size == 2:
            # overwrites fx/fy
            new_fx = float(val[0])
            new_fy = float(val[1])
        else:
            raise ValueError(f"Focal length must be 1 or 2 values, got {val.size}")
        self._K[0, 0] = new_fx
        self._K[1, 1] = new_fy

    @mutates
    def _set_pixel_ratio(self, value: float):
        """Set fx / fy with the same focal length."""
        fy = 2.0 * float(self.f) / (1.0 + float(value))
        self._set_f((float(value) * fy, fy))

    @mutates
    def _set_skew(self, value: float):
        """Set skew."""
        self._K[0, 1] = float(value)

    @mutates
    def _set_cx(self, value: float):
        """Set cx."""
        self._K[0, 2] = float(value)

    @mutates
    def _set_cy(self, value: float):
        """Set cy."""
        self._K[1, 2] = float(value)

    @mutates
    def _set_c(self, value: Sequence[float]):
        """Set principal point (cx, cy)."""
        if len(value) != 2:
            raise ValueError("Principal point must be (cx, cy)")
        self._set_cx(value[0])
        self._set_cy(value[1])

    @mutates
    def _set_width(self, value: int):
        """Set image width."""
        self._image_size = (int(value), self._image_size[1])

    @mutates
    def _set_height(self, value: int):
        """Set image height."""
        self._image_size = (self._image_size[0], int(value))

    # ──────────────── Stats and metrics ────────────────

    @property
    @synchronized
    def std_err(self) -> Optional[np.ndarray]:
        """
        Standard deviation of parameters (sqrt of covariance diagonal).

        Returns:
            A 1D array of floats matching the order of params in the covariance matrix:
            [fx, fy, cx, cy, k1, k2...]
        """
        if self.covariance is None:
            return None

        # Calculate from covariance diagonal
        errs = np.asarray(np.sqrt(np.abs(np.diag(self.covariance))))

        # Sync with stats dict
        self.stats['std_intr'] = errs.tolist()
        return errs

    # ──────────────── Methods ────────────────

    @property
    def has_focus(self) -> bool:
        """
        Whether the focus and aperture are known.
        """
        return 'aperture' in self.stats.get('focus', {})

    def _scaled_info(self, scale: float) -> Dict[str, Dict[str, Any]]:
        """
        Metadata and stats of a resized image: pixel pitch and focus (if any) in the new pixels.
        """
        metadata = self.metadata.copy()
        stats = {}

        if metadata.get('pixel_pitch'):
            metadata['pixel_pitch'] /= scale

        focus = self.stats.get('focus')
        if focus:
            stats['focus'] = {k: v * scale if k in ('sharpest', 'noise') else v for k, v in focus.items()}

        return {'metadata': metadata, 'stats': stats}

    @synchronized
    def blur(self, depth: ArrayLike) -> np.ndarray:
        """
        Expected defocus blur (Gaussian sigma, in px) at distances along the optical axis.
        NaN if unknown or behind the camera.
        """

        depth = np.asarray(depth, dtype=np.float64)
        if not self.has_focus:
            return np.full(depth.shape, np.nan)

        focus = self.stats['focus']

        with np.errstate(divide='ignore', invalid='ignore'):
            defocus = focus['aperture'] * self.f / 4 * (1 / depth - 1 / focus['distance'])
            return np.where(depth > 0, np.hypot(focus['sharpest'], defocus), np.nan)

    def blur_weights(self, blur: ArrayLike) -> np.ndarray:
        """
        Triangulation weights of points from their blur (px). 1 if unknown (NaN).
        """
        blur = np.asarray(blur, dtype=np.float64)
        noise = self.stats.get('focus', {}).get('noise', BLUR_NOISE)

        return np.where(np.isfinite(blur), 1.0 / np.sqrt(1.0 + (blur / noise) ** 4), 1.0)

    @synchronized
    def rescale(self, scale_factor: float) -> 'Intrinsics':
        """
        Returns a new Intrinsics scaled by the given factor.
        """

        if scale_factor == 1.0:
            return self.copy()

        # Scale K elements
        S = np.diag(np.array([scale_factor, scale_factor, 1.0], dtype=np.float64))
        new_K = S @ self.K

        # Scale resolution
        new_w = int(round(self.width * scale_factor))
        new_h = int(round(self.height * scale_factor))

        return Intrinsics(
            K=new_K,
            D=np.copy(self.D),
            image_size=(new_w, new_h),
            distortion_model=self.distortion_model,
            **self._scaled_info(scale_factor)
        )

    @synchronized
    def resize(self, new_size: Tuple[int, int]) -> 'Intrinsics':
        """
        Returns a new Intrinsics object adapted to a specific resolution (width, height).
        Calculates the scale factors based on the current and new resolution.
        """

        target_w, target_h = new_size
        scale_x = target_w / self.width
        scale_y = target_h / self.height

        # Note: If scale_x != scale_y, pixels become non-square (or aspect ratio changes)
        new_K = np.copy(self.K)
        new_K[0, :] = new_K[0, :] * scale_x
        new_K[1, :] = new_K[1, :] * scale_y

        return Intrinsics(
            K=new_K,
            D=np.copy(self.D),
            image_size=(target_w, target_h),
            distortion_model=self.distortion_model,
            **self._scaled_info(0.5 * (scale_x + scale_y))
        )

    @synchronized
    def undistort(self, points2d: ArrayLike) -> np.ndarray:
        """Removes lens distortion from 2D points. Returns undistorted pixels."""
        # CHANGED: undistort_pixels -> undistort_points
        return undistort_points(
            np.asarray(points2d),
            self._K,
            self._D,
            distortion_model=self._model
        )

    @synchronized
    def distort(self, points2d: ArrayLike) -> np.ndarray:
        """Applies lens distortion to undistorted 2D pixel coordinates."""

        points2d_norm = px_to_norm(np.asarray(points2d), self._K)

        points_distorted_norm = apply_distortion(
            points_norm=points2d_norm,
            D=self._D,
            distortion_model=self._model
        )

        # back to pixels
        return norm_to_px(points_distorted_norm, self._K)

    @synchronized
    def undistort_image(self, image: np.ndarray, interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
        """
        Removes lens distortion from an image.
        Remap tables (OpenCV fixed point, 1/32 px) cached, so frames of a video are cheap.
        """

        w, h = self._image_size
        if image.shape[:2] != (h, w):
            raise ValueError(f"Image is {image.shape[1]}x{image.shape[0]}, the intrinsics are for {w}x{h}.")

        self._find_edits()
        key = (self._K_version, self._D_version, self._image_size, self._model)

        if self._remap_key != key:

            px = np.stack(np.meshgrid(
                np.arange(w, dtype=np.float64),
                np.arange(h, dtype=np.float64)
            ), axis=-1)

            src = np.array(self.distort(px), dtype=np.float64)

            du = np.gradient(src, axis=1)
            dv = np.gradient(src, axis=0)

            if (du[..., 0] * dv[..., 1] - du[..., 1] * dv[..., 0] <= 0).any():
                back = np.asarray(self.undistort(src))
                src[~(np.linalg.norm(back - px, axis=-1) < 1e-3)] = -1.0

            self._remap = cv2.convertMaps(src[..., 0].astype(np.float32), src[..., 1].astype(np.float32), cv2.CV_16SC2)
            self._remap_key = key

        return cv2.remap(image, *self._remap, interpolation)

    # ──────────────── (De)serialisation and copy ────────────────

    @synchronized
    def to_dict(self) -> dict:
        data = {
            'K': np.asarray(self._K).tolist(),
            'D': np.asarray(self._D).tolist(),
            'image_size': list(self._image_size),
            'distortion_model': self._model,
        }

        if self.covariance is not None:
            data['covariance'] = np.array(self.covariance).tolist()

        if self.stats:
            data['stats'] = self.stats

        if self.metadata:
            data['metadata'] = self.metadata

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

        stats = data.get('stats', {})

        # Backward compatibility for loose error keys
        loose_err_key = _get_val(['calibration_error', 'reprojection_error', 'rms', 'error'])
        if loose_err_key is not None:
            stats.setdefault('rms', loose_err_key)

        return cls(
            K=k_data,
            D=d_data,
            image_size=img_size,
            distortion_model=_get_val(['distortion_model', 'model', 'dist_model']) or 'standard',
            covariance=data.get('covariance'),
            stats=stats,
            metadata=data.get('metadata', {})
        )

    @synchronized
    def copy(self) -> 'Intrinsics':
        obj = Intrinsics(
            K=np.copy(self._K),
            D=np.copy(self._D),
            distortion_model=self._model,
            image_size=self._image_size,
            stats=self.stats.copy(),
            metadata=self.metadata.copy()
        )
        obj.covariance = np.copy(self.covariance) if self.covariance is not None else None
        return obj