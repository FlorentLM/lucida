import difflib
import warnings
from dataclasses import dataclass, field
from typing import Tuple, Optional, Dict, Any, Union, Sequence, cast
from lucida.core.commons import Versioned, IOMixin, DistortionModel, synchronized, sensors, common_resolutions, mutates
import numpy as np

from lucida.geometry.backend import xp, xp_float, set_at, ArrayLike
from lucida.geometry import undistort, distort, normalize_pixel_coordinates


@dataclass
class Intrinsics(Versioned, IOMixin):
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
    """

    _K: xp.ndarray = field(init=False, repr=False)
    _D: xp.ndarray = field(init=False, repr=False)
    _image_size: Tuple[int, int] = field(init=False, repr=False)
    _image_corners: xp.ndarray = field(init=False, repr=False)
    _model: DistortionModel = field(init=False, repr=False)

    _K_version: int = field(init=False, repr=False, default=0)
    _D_version: int = field(init=False, repr=False, default=0)

    # Covariance matrix for [fx, fy, cx, cy, k1, k2, p1, p2, ...]
    # (size depends on the distortion model)
    covariance: Optional[xp.ndarray] = None

    # RMS/MRE from calibration
    stats: Dict[str, float] = field(default_factory=dict)

    metadata: Dict[str, Any] = field(default_factory=dict)

    def __init__(
            self,
            K: ArrayLike,
            D: Optional[ArrayLike] = None,
            image_size: Optional[ArrayLike] = None,
            distortion_model: DistortionModel = 'standard',
            covariance: Optional[ArrayLike] = None,
            stats: Optional[Dict[str, float]] = None,
            metadata: Optional[Dict[str, Any]] = None
    ):
        self.distortion_model = distortion_model
        self.K = K
        self.D = D
        self.image_size = image_size if image_size is not None else self._estimate_image_size()

        self.covariance = xp.asarray(covariance) if covariance is not None else None

        self.stats = stats if stats is not None else {}
        self.metadata = metadata if metadata is not None else {}

        self._touch()

    @synchronized
    def __repr__(self) -> str:
        d_str = xp.array2string(self._D, precision=4, separator=', ', suppress_small=True)
        skew_str = f", s={self.skew:.2f}" if abs(self.skew) > 1e-9 else ""
        meta_str = f", meta={list(self.metadata.keys())}" if self.metadata else ""

        return (
            f"<{self.__class__.__name__} ("
            f"fx={self.fx:.1f}, fy={self.fy:.1f}{skew_str}, "
            f"cx={self.cx:.1f}, cy={self.cy:.1f}, "
            f"dist={d_str} ({self.distortion_model}), "
            f"res={self.width}x{self.height}"
            f"{meta_str})>"
        )

    @classmethod
    def get_sensor_size(cls, name: str) -> Tuple[float, float]:
        """
        Finds sensor size by name using fuzzy matching.
        Raises ValueError if the match is too ambiguous.
        """
        if name in sensors:
            return sensors[name]

        # Calculate similarity scores for all keys
        candidates = []
        for key in sensors:
            ratio = difflib.SequenceMatcher(None, name, key).ratio()
            if ratio > 0.6:  # Filter out garbage matches
                candidates.append((ratio, key))

        if not candidates:
            raise ValueError(f"Sensor '{name}' not found. No similar keys.")

        # Sort by score descending
        candidates.sort(key=lambda x: x[0], reverse=True)
        best_score, best_key = candidates[0]

        # Check for ambiguity
        # if second is within 10% score of the winner it's unsafe to guess
        if len(candidates) > 1:
            second_score, second_key = candidates[1]
            if (best_score - second_score) < 0.10:
                raise ValueError(
                    f"Sensor '{name}' is ambiguous. "
                    f"Could be '{best_key}' (score {best_score:.2f}) or '{second_key}' (score {second_score:.2f})."
                )

        return sensors[best_key]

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
            distortion_model: Distortion model name, defaults to standard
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
            h, w = int(res[0]), int(res[1])

        else:
            rounded = np.round(principal_point).astype(int) * 2
            rounded[rounded % 2 != 0] += 1

            h, w = int(rounded[0]), int(rounded[1])
        warnings.warn(f'Image dimensions were not passed. Automatically determined from (cx, cy): {h, w}.')
        return h, w

    @staticmethod
    def _conform_dist_coeffs(model: DistortionModel, D: Optional[ArrayLike] = None) -> xp.ndarray:

        arr = xp.asarray(D, dtype=xp_float).flatten() if D is not None else xp.array([0.0], dtype=xp_float)

        known_models = {
            'none': 0,          # no distortion
            'simple': 4,        # k1, k2, p1, p2
            'standard': 5,      # k1, k2, p1, p2, k3
            'rational': 8,      # k1, k2, p1, p2, k3, k4, k5, k6
            'thinprism': 12,    # k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4
            'tilted': 14,       # k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4, tauX, tauY
            'fisheye': 4,       # k1, k2, k3, k4  (Kannala-Brandt model)
        }
        req_len = known_models.get(model, 5)

        if arr.size < req_len:
            pad_width = req_len - arr.size
            return xp.pad(arr, (0, pad_width), mode='constant')
        else:
            return xp.asarray(arr[:req_len])

    @property
    @synchronized
    def is_valid(self) -> bool:
        """
        Returns True if the parameters are mathematically stable.
        Focal lengths must be non-zero (non-singular), image dimensions must be positive, and no NaNs.
        """
        # Check for numerical corruption
        if not xp.all(xp.isfinite(self._K)) or not xp.all(xp.isfinite(self._D)):
            return False
        # Check for singularity (focal length near zero) to avoid div by 0 in back projection
        if abs(self.fx) < 1e-6 or abs(self.fy) < 1e-6:
            return False
        # Check for valid resolution
        if self.width <= 0 or self.height <= 0:
            return False
        return True

    @property
    @synchronized
    def is_set(self) -> bool:
        """
        Returns True if the intrinsics are valid and not the default uninitialised values.
        Useful to filter out cameras that haven't been estimated yet.
        """
        if not self.is_valid:
            return False
        if xp.all(self._K.diagonal()[:2]) <= 1:
            return False
        return True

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
        w, h = int(arr[0]), int(arr[1])
        self._image_size = w, h
        self._image_corners = xp.array([
            [0, 0], [w, 0], [w, h], [0, h],  # the 4 corners
            [w / 2, h / 2]  # also the center
        ], dtype=xp_float)

    @property
    @synchronized
    def distortion_model(self) -> DistortionModel:
        return self._model

    @distortion_model.setter
    @mutates
    def distortion_model(self, value: DistortionModel):
        new_model = cast(DistortionModel, value.lower())

        if not hasattr(self, '_model'):
            self._model = new_model
            return

        if new_model != self._model:
            self._model = new_model
            if hasattr(self, '_D'):
                # re-conform the coefficients
                self._D = self._conform_dist_coeffs(self._model, self._D)
                self._D_version += 1

                # Invalidate the covariance: previous stats no longer apply to new parameter set
                self.covariance = None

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
        """
        Sets the focal length.
        If only one value is passed, the aspect ratio is kept by scaling fx and fy.
        If two values are passed, fx and fy are overwritten directly.
        """
        val = np.array(value, dtype=np.float64).flatten()

        if val.size == 1:
            # scales existing fx/fy
            current_f = self.f
            scale = float(val[0]) / current_f
            new_fx = self.fx * scale
            new_fy = self.fy * scale
        elif val.size == 2:
            # overwrites fx/fy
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
        w, h = int(value), self._image_size[1]
        self._image_size = w, h
        self._image_corners = xp.array([
            [0, 0], [w, 0], [w, h], [0, h],
            [w / 2, h / 2]
        ], dtype=xp_float)

    @property
    @synchronized
    def height(self) -> int:
        return self._image_size[1]

    @height.setter
    @mutates
    def height(self, value):
        w, h = self._image_size[0], int(value)
        self._image_size = w, h
        self._image_corners = xp.array([
            [0, 0], [w, 0], [w, h], [0, h],
            [w / 2, h / 2]
        ], dtype=xp_float)

    @property
    @synchronized
    def image_corners(self) -> xp.ndarray:
        """
        Returns the 5 points of the image plane (top-left, top-right, bottom-right, bottom-left, centre).
        """
        return self._image_corners

    @property
    @synchronized
    def rms(self) -> Optional[float]:
        """Convenience accessor for the Euclidean RMS reprojection error, in pixels."""
        return self.stats.get('rms')

    @rms.setter
    @mutates
    def rms(self, value: float):
        self.stats['rms'] = value

    @property
    @synchronized
    def std_err(self) -> Optional[xp.ndarray]:
        """
        Standard deviation of parameters (sqrt of covariance diagonal).

        Returns:
            A 1D array of floats matching the order of params in the covariance matrix:
            [fx, fy, cx, cy, k1, k2...]
        """
        if self.covariance is None:
            return None
        # abs just in case of tiny negative numerical errors in diagonal
        return xp.sqrt(xp.abs(xp.diag(self.covariance)))

    @synchronized
    def rescale(self, scale_factor: float) -> 'Intrinsics':
        """
        Returns a new Intrinsics object scaled by the given factor.
        Useful for example when working with downsampled images.
        """

        if scale_factor == 1.0:
            return self.copy()

        # Scale K elements
        S = xp.diag(xp.array([scale_factor, scale_factor, 1.0], dtype=xp_float))
        new_K = S @ self.K

        # Scale resolution
        new_w = int(round(self.width * scale_factor))
        new_h = int(round(self.height * scale_factor))

        return Intrinsics(
            K=new_K,
            D=xp.copy(self.D),  # distortion doesn't change
            image_size=(new_w, new_h),
            distortion_model=self.distortion_model,
            metadata=self.metadata.copy()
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
        new_K = xp.copy(self.K)
        new_K = set_at(new_K, (0, slice(None)), new_K[0, :] * scale_x)
        new_K = set_at(new_K, (1, slice(None)), new_K[1, :] * scale_y)

        return Intrinsics(
            K=new_K,
            D=xp.copy(self.D),
            image_size=(target_w, target_h),
            distortion_model=self.distortion_model,
            metadata=self.metadata.copy()
        )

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
            K=xp.copy(self._K),
            D=xp.copy(self._D),
            distortion_model=self._model,
            image_size=self._image_size,
            stats=self.stats.copy(),
            metadata=self.metadata.copy()
        )
        obj.covariance = xp.copy(self.covariance) if self.covariance is not None else None
        return obj
