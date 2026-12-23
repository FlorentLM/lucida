from dataclasses import dataclass, field
import cv2
import numpy as np
from typing import Dict, Any, Optional, Tuple, Union

from lucida.core.mixins import CameraMixin, Versioned, synchronized, IOMixin, mutates, read_only, synced_property
from numpy.typing import ArrayLike
from lucida.core.commons import CoordinateSystem, ExtrinsicsConvention, systems_axes_desc, DistortionModel
from lucida.core.intrinsics import Intrinsics
from lucida.core.extrinsics import Extrinsics
from lucida.geometry import (
    project_full,
    unproject,
    px_to_ray,
    norm_to_ray,
    transform_vectors,
    projection_matrix,
    triangulate_norm,
    fundamental_matrix,
    reprojection_metrics,
    undistort_to_norm,
)

@dataclass
class CameraModel(Versioned, IOMixin, CameraMixin):
    """
    Represents a fully defined camera.
    Provides convenience methods for projection, back-projection and many things related.

    Attributes:
        intrinsics: Camera intrinsics object
        extrinsics: Camera extrinsics object
        name: Identifier for the camera
        metadata: Optional dictionary for extra info. Exemple: camera model, serial number,
                  assigned color for plots, etc.
    """

    _intrinsics: Intrinsics = field(init=False, repr=False)
    _extrinsics: Extrinsics = field(init=False, repr=False)
    _P: np.ndarray = field(init=False, repr=False)

    # Cache tracking
    _last_K_ver: int = field(init=False, repr=False, default=-1)
    _last_D_ver: int = field(init=False, repr=False, default=-1)
    _last_T_ver: int = field(init=False, repr=False, default=-1)

    name: str = 'unnamed'
    metadata: Dict[str, Any] = field(default_factory=dict)
    _stats: Dict[str, Any] = field(default_factory=dict, repr=False)

    def __init__(
            self,
            intrinsics: Optional[Intrinsics] = None,
            extrinsics: Optional[Extrinsics] = None,
            name: Optional[str] = 'unnamed',
            metadata: Optional[Dict[str, Any]] = None,
            stats: Optional[Dict[str, Any]] = None
    ):
        self.name = name if name else 'unnamed' # avoids None and empty  name

        self._intrinsics = intrinsics if intrinsics is not None else Intrinsics()
        self._extrinsics = extrinsics if extrinsics is not None else Extrinsics()

        self.metadata = metadata if metadata is not None else {}
        self._stats = stats if stats is not None else {}

        self._touch()

    def _before_read(self):
        self._check_updates()

    @property
    @synchronized
    def version(self) -> int:
        return max(self._version, self._intrinsics.version, self._extrinsics.version)

    @synchronized
    def __repr__(self) -> str:

        if self.intrinsics.is_set:
            intrinsics_status = (
                f"focal={self.intrinsics.f:.2f} px,"
                f" central point=({self.intrinsics.cx:.1f}, {self.intrinsics.cy:.1f})"
            )
        else:
            intrinsics_status = "intrinsics=default"

        if self.extrinsics.is_set:
            pos = self.center.flatten()
            rvec = self.rvec.flatten()
            extrinsics_status = (
                f"pos=[{pos[0]:.2f}, {pos[1]:.2f},"
                f" {pos[2]:.2f}], rot=[{rvec[0]:.3f},"
                f" {rvec[1]:.3f}, {rvec[2]:.2f}]"
            )
        else:
            extrinsics_status = "extrinsics=default"

        rms_str = f", rms={self.rms:.3f}" if self.rms else ""
        meta_str = f", meta={list(self.metadata.keys())}" if self.metadata else ""
        return (
            f"<{self.__class__.__name__}"
            f" (name='{self.name}',"
            f" {intrinsics_status},"
            f" {extrinsics_status}"
            f"{rms_str}{meta_str})>"
        )

    @synchronized
    def __matmul__(self, other: Union[Extrinsics, ArrayLike]) -> Union['CameraModel', np.ndarray]:
        """
        Implements the @ operator.

        Usage:
            Projection: pixels = camera @ points_3d (points behind camera will be NaNs)
            Transformation: new_cam = camera @ transform
        """

        if isinstance(other, Extrinsics):
            # Composition
            new_cam = self.copy()
            new_cam.transform(other.T)
            return new_cam

        arr = np.asarray(other)

        # Transformation by matrix
        if arr.ndim >= 2 and arr.shape[-2:] == (4, 4):
            new_cam = self.copy()
            new_cam.transform(arr)
            return new_cam

        # Point projection
        if arr.shape[-1] == 3:
            return self.project(arr)

        return NotImplemented

    @synchronized
    def _check_updates(self) -> Tuple[bool, bool, bool]:
        """
        Internal maintenance: Checks if child objects have changed since the
        last time this model was synced.
        """
        for part in (self._intrinsics, self._extrinsics):
            with part.lock:
                part._find_edits()

        K_changed = self._intrinsics._K_version != self._last_K_ver
        D_changed = self._intrinsics._D_version != self._last_D_ver
        T_changed = self._extrinsics._version != self._last_T_ver

        # Update local projection cache (D doesn't affect P)
        if K_changed or T_changed:
            self._P = projection_matrix(self._intrinsics.K, self._extrinsics.T)
            # self._P = self._intrinsics.K @ self._extrinsics.T[..., :3, :]

        self._last_K_ver = self._intrinsics._K_version
        self._last_D_ver = self._intrinsics._D_version
        self._last_T_ver = self._extrinsics._version

        return K_changed, D_changed, T_changed

    @property
    @synchronized
    def is_valid(self) -> bool:
        return self.intrinsics.is_valid and self.extrinsics.is_valid

    @property
    @synchronized
    def is_set(self) -> bool:
        """A camera is fully set if both its hardware and its pose are calibrated."""
        return self.intrinsics.is_set and self.extrinsics.is_set

    # ──────────────── Abstract property implementations (required by mixins) ────────────────

    @synced_property
    def K(self) -> np.ndarray:
        return self._intrinsics.K

    @synced_property
    def D(self) -> np.ndarray:
        return self._intrinsics.D

    @synced_property
    def distortion_model(self) -> DistortionModel:
        return self._intrinsics.distortion_model

    @synced_property
    def image_size(self) -> Tuple[int, int]:
        return self._intrinsics.image_size

    @synced_property
    def T(self) -> np.ndarray:
        return self._extrinsics.T

    @synced_property
    def P(self) -> np.ndarray:
        return read_only(self._P)

    # ──────────────── Setter delegations for intrinsics properties ────────────────

    @mutates
    def _set_D(self, value):
        self._intrinsics.D = value
        self._check_updates()

    @mutates
    def _set_K(self, value):
        self._intrinsics.K = value
        self._check_updates()

    @mutates
    def _set_T(self, value):
        self._extrinsics.T = value
        self._check_updates()

    @mutates
    def _set_distortion_model(self, value):
        self._intrinsics.distortion_model = value
        self._check_updates()

    @mutates
    def _set_image_size(self, value):
        self._intrinsics.image_size = value
        self._check_updates()

    @mutates
    def _set_fx(self, value):
        self._intrinsics.fx = value
        self._check_updates()

    @mutates
    def _set_fy(self, value):
        self._intrinsics.fy = value
        self._check_updates()

    @mutates
    def _set_f(self, value):
        self._intrinsics.f = value
        self._check_updates()

    @mutates
    def _set_pixel_ratio(self, value):
        self._intrinsics.pixel_ratio = value
        self._check_updates()

    @mutates
    def _set_skew(self, value):
        self._intrinsics.skew = value
        self._check_updates()

    @mutates
    def _set_cx(self, value):
        self._intrinsics.cx = value
        self._check_updates()

    @mutates
    def _set_cy(self, value):
        self._intrinsics.cy = value
        self._check_updates()

    @mutates
    def _set_c(self, value):
        self._intrinsics.c = value
        self._check_updates()

    @mutates
    def _set_width(self, value):
        self._intrinsics.width = value
        self._check_updates()

    @mutates
    def _set_height(self, value):
        self._intrinsics.height = value
        self._check_updates()

    # ──────────────── Setter delegations for extrinsics properties ────────────────

    @mutates
    def _set_R(self, value):
        self._extrinsics.R = value
        self._check_updates()

    @mutates
    def _set_tvec(self, value):
        self._extrinsics.tvec = value
        self._check_updates()

    @mutates
    def _set_rvec(self, value):
        self._extrinsics.rvec = value
        self._check_updates()

    @mutates
    def _set_T_c2w(self, value):
        self._extrinsics.T_c2w = value
        self._check_updates()

    @mutates
    def _set_R_c2w(self, value):
        self._extrinsics.R_c2w = value
        self._check_updates()

    @mutates
    def _set_center(self, value):
        self._extrinsics.center = value
        self._check_updates()

    @mutates
    def _set_rvec_c2w(self, value):
        self._extrinsics.rvec_c2w = value
        self._check_updates()

    @mutates
    def _set_x(self, value):
        self._extrinsics.x = value
        self._check_updates()

    @mutates
    def _set_y(self, value):
        self._extrinsics.y = value
        self._check_updates()

    @mutates
    def _set_z(self, value):
        self._extrinsics.z = value
        self._check_updates()

    # ──────────────── Internal object accessors ────────────────

    @synced_property
    def intrinsics(self) -> Intrinsics:
        return self._intrinsics

    @synced_property
    def extrinsics(self) -> Extrinsics:
        return self._extrinsics

    @mutates
    def _set_intrinsics(self, value: Intrinsics):
        self._intrinsics = value
        self._check_updates()

    @mutates
    def _set_extrinsics(self, value: Extrinsics):
        self._extrinsics = value
        self._check_updates()

    # ──────────────── Stats (special hierarchical handling) ────────────────

    @synced_property
    def stats(self) -> Dict[str, Any]:
        """
        Consolidated view: merges intrinsics, pose, and model-level stats.
        Model-level stats (local residuals) take precedence.
        """
        # Start with Intrinsics (focal, distortion, std_intr)
        res = self.intrinsics.stats.copy()
        # Update with Extrinsics (pose-specific metrics)
        res.update(self.extrinsics.stats)
        # Update with model-level metrics (e.g. from compute_metrics)
        res.update(self._stats)
        return res

    @synced_property
    def rms(self) -> Optional[float]:
        """
        Hierarchical getter:
        1. Local stats
        2. Extrinsics
        3. Intrinsics
        """
        return (self._stats.get('rms') or
                self.extrinsics.rms or
                self.intrinsics.rms)

    @mutates
    def _set_rms(self, value: Optional[float]):
        if value is not None:
            val = float(value)
            self._stats['rms'] = val
            self.extrinsics.rms = val
            self.intrinsics.rms = val
        else:
            self._stats.pop('rms', None)
            self.extrinsics.rms = None
            self.intrinsics.rms = None

    @synced_property
    def mre(self) -> Optional[float]:
        """
        Hierarchical getter:
        1. Local stats
        2. Extrinsics
        3. Intrinsics
        """
        return (self._stats.get('mre') or
                self.extrinsics.mre or
                self.intrinsics.mre)

    @mutates
    def _set_mre(self, value: Optional[float]):
        if value is not None:
            val = float(value)
            self._stats['mre'] = val
            self.extrinsics.mre = val
            self.intrinsics.mre = val
        else:
            self._stats.pop('mre', None)
            self.extrinsics.mre = None
            self.intrinsics.mre = None

    @mutates
    def update_stats(self, metrics: Dict[str, Any]):
        """Pushes a dictionary of metrics into the model's stats."""
        for k, v in metrics.items():
            if k == 'rms':
                self.rms = v
            elif k == 'mre':
                self.mre = v
            else:
                self.stats[k] = v

    @mutates
    def compute_metrics(
            self,
            points2d: ArrayLike,
            points3d: ArrayLike,
            visibility_mask: Optional[ArrayLike] = None,
            per_point: bool = False,
            include_residuals: bool = False,
            commit: bool = True,
    ) -> Dict[str, Union[float, np.ndarray]]:
        """
        Computes reprojection errors for this specific camera.

        Args:
            points2d: Observed 2D points (N, 2)
            points3d: 3D points to compare to (N, 3)
            visibility_mask: Optional mask (N,)
            per_point: If True, include per-point Mean Reprojection Error in output
            include_residuals: If True, include signed residuals
            commit: If True, commit the stats to the internal stats dict

        Returns:
            Dictionary with 'rms' (Euclidean, also aliased to 'rms_euclidean'), 'mre',
            and optional per-point ('mre_per_point')
        """

        self._check_updates()

        points2d = np.asarray(points2d)
        points3d = np.asarray(points3d)

        # Project 3D points
        points2d_reprojected = self.project(points3d)

        metrics = reprojection_metrics(
            points2d_observed=points2d,
            points2d_reprojected=points2d_reprojected,
            visibility_mask=np.asarray(visibility_mask) if visibility_mask is not None else None,
            per_view_errors=False,  # Monocular
            per_point_errors=per_point,
            return_residuals=include_residuals
        )

        if commit:
            # standard properties
            self.rms = float(metrics['rms'])
            self.mre = float(metrics['mre'])
            # Store metadata about this specific verification
            self.metadata['last_verification_count'] = int(
                np.sum(visibility_mask)) if visibility_mask is not None else len(points2d)

        return metrics

    # ──────────────── Intrinsics changes ────────────────

    @synchronized
    def rescale(self, scale_factor: float) -> 'CameraModel':
        """Returns a new CameraModel with scaled resolution."""
        return CameraModel(
            intrinsics=self.intrinsics.rescale(scale_factor),
            extrinsics=self.extrinsics.copy(),
            name=self.name,
            metadata=self.metadata.copy()
        )

    @synchronized
    def resize(self, new_size: Tuple[int, int]) -> 'CameraModel':
        """Returns a new CameraModel with specific resolution."""
        return CameraModel(
            intrinsics=self.intrinsics.resize(new_size),
            extrinsics=self.extrinsics.copy(),
            name=self.name,
            metadata=self.metadata.copy()
        )

    # ──────────────── Translation/rotation ────────────────

    @synchronized
    def translate(self, translation: ArrayLike, relative: bool = False, local: bool = False):
        """
        Changes the camera position while keeping the orientation fixed.

        Args:
            translation: (3,) vector representing the movement or new position.
            relative: If True, adds the input to the current position.
                      If False (default), replaces the current position.
            local: If True, the translation is applied in the camera's local
                   coordinate system (e.g. [0, 0, 1] is moving forward).
                   Only applicable when relative=True.
        """
        self.extrinsics.rotate(translation=translation, relative=relative, local=local)
        self._check_updates()

    @synchronized
    def rotate(self, rotation: ArrayLike, relative: bool = False):
        """
        Changes the camera orientation while keeping its centre fixed.

        Args:
            rotation: The rotation to apply. Can be a 3x3 rotation matrix
                     or a 3-element rotation vector (axis-angle)
            relative: If True, the rotation is applied relative to the
                     current orientation. If False, it replaces it
        """
        self.extrinsics.rotate(rotation=rotation, relative=relative)
        self._check_updates()

    @synchronized
    def look_at(self, target: ArrayLike, up: ArrayLike = (0, -1, 0)):
        """
        Orients the camera to face a target point while keeping its centre fixed.

        Args:
            target: The 3D point to face in world coordinates (3,).
            up: World vector defining the "up" direction for the camera (3,).
                Defaults to (0, -1, 0).
        """
        self.extrinsics.look_at(target=target, up=up)
        self._check_updates()

    # ──────────────── Coord changes ────────────────

    @synchronized
    def transform(self, matrix: ArrayLike) -> None:
        """Applies a rigid transformation to the camera in-place."""
        self.extrinsics.transform(matrix)
        self._check_updates()

    @synchronized
    def to_coordinate_system(self, target: CoordinateSystem) -> 'CameraModel':
        """
        Returns a new CameraModel converted to the target coordinate system.
        Useful for exporting cameras to external software (NeRF, Blender, Colmap, etc.).
        The metadata is updated with the target system name and axis description.

        Args:
            target: The target coordinate system (e.g., 'opencv', 'opengl', 'nerf')

        Returns:
            A new CameraModel instance in the target coordinate system
        """
        T_new = self._matrix_to_system(self.T, target)

        meta = self.metadata.copy()
        meta['coordinate_system'] = target
        meta['axes'] = systems_axes_desc.get(target.lower(), 'unknown')

        return CameraModel(
            intrinsics=self.intrinsics.copy(),
            extrinsics=Extrinsics(T=T_new),  # internal T is now the target basis T
            name=self.name,
            metadata=meta
        )

    @classmethod
    def from_coordinate_system(
            cls,
            T: ArrayLike,
            intrinsics: Intrinsics,
            source: CoordinateSystem,
            convention: ExtrinsicsConvention = 'w2c',
            name: str = 'unnamed'
    ) -> 'CameraModel':
        """
        Creates a CameraModel from a matrix defined in a specific coordinate system.

        Args:
            T: A 4x4 transformation matrix in the 'source' coordinate system
            intrinsics: The camera intrinsics object
            source: The coordinate system of the input matrix (e.g., 'nerf', 'blender')
            convention: The convention of the input matrix. Either 'w2c' (world-to-camera)
                        or 'c2w' (camera-to-world). Defaults to 'w2c'.
            name: Optional name for the camera, defaults to 'unnamed'

        Returns:
            A new CameraModel instance
        """
        T_internal = cls._matrix_from_system(T, source, convention)
        return cls(
            intrinsics=intrinsics,
            extrinsics=Extrinsics(T=T_internal),
            name=name
        )

    # ──────────────── Simple aliases for the mixin internals ────────────────

    @synchronized
    def vector_to(self, target: ArrayLike, normalize: bool = False) -> np.ndarray:
        """Returns the vector from the camera's center to the target (3,)."""
        return self._vector_to(target=target, normalize=normalize)

    @synchronized
    def distance_to(self, target: ArrayLike) -> np.ndarray:
        """Returns the vector from the camera's center to the target (3,)."""
        return self._distance_to(target=target)

    # ──────────────── Methods ────────────────

    @synchronized
    def undistort(self, points2d: ArrayLike) -> np.ndarray:
        """Removes lens distortion from 2D points."""
        return self._intrinsics.undistort(points2d)

    @synchronized
    def distort(self, points2d: ArrayLike) -> np.ndarray:
        """Applies lens distortion to a set of undistorted 2D pixel coordinates."""
        return self._intrinsics.distort(points2d)

    @synchronized
    def undistort_image(self, image: np.ndarray, interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
        """
        Removes lens distortion from an image.
        Remap tables (OpenCV fixed point, 1/32 px) cached, so frames of a video are cheap.
        """
        return self._intrinsics.undistort_image(image, interpolation)

    # ──────────────── Full camera methods ────────────────

    @synchronized
    def project(self, points3d: ArrayLike, apply_distortion=True) -> np.ndarray:
        """
        Projects world 3D points into this camera.
        Args:
            points3d: Points in 3D space to project to the image plan
            apply_distortion: Whether to apply lens distortion or not. Defaults to True.
        """
        self._check_updates()

        model = self.intrinsics.distortion_model if apply_distortion else 'none'

        return project_full(
            points_world=np.asarray(points3d),
            T_w2c=self.T,
            K=self.K,
            D=self.D,
            distortion_model=model
        )

    @synchronized
    def blur(self, points3d: ArrayLike) -> np.ndarray:
        """
        Expected defocus blur (Gaussian sigma, px) of world points (..., 3).
        """
        self._check_updates()
        return self.intrinsics.blur(np.asarray(points3d) @ self.T[2, :3] + self.T[2, 3])

    @synchronized
    def unproject(self, points2d: ArrayLike, depth: Union[float, ArrayLike], remove_distortion=True) -> np.ndarray:
        """
        Back-projects image points to 3D world space at specific depth.
        Args:
            points2d: Points in image space to project to 3D space
            depth: Depth at which the points should be back-peojected
            remove_distortion: If False, assumes points2d are already undistorted (linear)
        """
        self._check_updates()

        D_eff = self.D if remove_distortion else None

        return unproject(
            points_px=np.asarray(points2d),
            depth=depth,
            K=self.K,
            T_c2w=self.T_c2w,
            D=D_eff,
            distortion_model=self.intrinsics.distortion_model
        )

    @synchronized
    def raycast(self, points2d: ArrayLike, remove_distortion: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Converts 2D pixel coordinates into 3D rays in 'world' coordinates.

        Args:
            points2d: Pixel coordinates (..., N, 2) or (..., 2)
            remove_distortion: If False, assumes points2d are already undistorted (linear)

        Returns:
            origins: Ray origins in world coordinates (..., 3)
            directions: Normalised ray direction vectors in world coordinates (..., 3), NaN where the lens model
                can't be inverted
        """
        self._check_updates()

        # origins in 'world' coordinates is just the camera centre
        ray_origins = self.extrinsics.center

        points2d = np.atleast_2d(np.asarray(points2d))
        if remove_distortion:
            ray_dirs = norm_to_ray(undistort_to_norm(points2d, self.K, self.D, self.intrinsics.distortion_model))
        else:
            ray_dirs = px_to_ray(points2d, self.K)

        ray_dirs_world = transform_vectors(ray_dirs, self.T_c2w)

        origins_tiled = np.broadcast_to(ray_origins, ray_dirs_world.shape)
        return origins_tiled, ray_dirs_world

    @synchronized
    def triangulate_with(
            self,
            other: 'CameraModel',
            points2d_self: ArrayLike,
            points2d_other: ArrayLike,
            weights_self: Optional[ArrayLike] = None,
            weights_other: Optional[ArrayLike] = None,
            method: str = 'linear'
    ) -> np.ndarray:
        """
        Triangulates 3D points from corresponding observations in this camera and another camera.

        Args:
            other: An other CameraModel instance
            points2d_self: 2D points in this camera (N, 2)
            points2d_other: 2D points in the other camera (N, 2)
            weights_self: Optional confidence weights for this camera (N,)
            weights_other: Optional confidence weights for the other camera (N,)
            method: 'linear' (DLT, default), 'rays' (point closest to observation rays: for blobs, markers,
                    body parts) or 'reprojection' (least reprojection error: for sharp image features)

        Returns:
            points3d: Triangulated 3D points in world coordinates (N, 3)
        """

        self._check_updates()
        other._check_updates()  # Ensure other camera is up to date

        points2d_self_norm = undistort_to_norm(
            np.asarray(points2d_self),
            self.K,
            self.D,
            distortion_model=self.intrinsics.distortion_model
        )
        points2d_other_norm = undistort_to_norm(
            np.asarray(points2d_other),
            other.K,
            other.D,
            distortion_model=other.intrinsics.distortion_model
        )

        points2d_both = np.stack([points2d_self_norm, points2d_other_norm], axis=0)
        T_both = np.stack([self.T, other.T], axis=0)

        weights_both = None
        if weights_self is not None and weights_other is not None:
            weights_both = np.stack([np.asarray(weights_self), np.asarray(weights_other)], axis=0)

        focal = np.stack([
            np.stack([cam.K[0, 0], cam.K[1, 1]])
                for cam in (self, other)
        ])

        return triangulate_norm(points2d_both, T_both, weights=weights_both, focal=focal, method=method)

    @synchronized
    def F_with(self, other: 'CameraModel') -> np.ndarray:
        """
        Computes the Fundamental Matrix F relating this camera to another.
        The resulting F satisfies the epipolar constraint: x_other^T @ F @ x_self = 0

        Args:
            other: An other CameraModel instance

        Returns:
            F: 3x3 Fundamental Matrix
        """

        self._check_updates()
        other._check_updates()  # Ensure other camera is up to date

        return fundamental_matrix(
            K_pair=(self.K, other.K),
            T_w2c_pair=(self.extrinsics.T_w2c, other.extrinsics.T_w2c)
        )

    @synchronized
    def frustum_points(self, depth: Union[float, ArrayLike]) -> np.ndarray:
        """
        Returns the 5 frustum points (top-left, top-right, bottom-left, bottom-right, apex) in world coordinates.
        """
        depth = np.asarray(depth)

        return self.unproject(self.image_corners[:4], depth, remove_distortion=False)

    # ──────────────── (De)serialisation and copy ────────────────

    @synchronized
    def to_dict(self) -> dict:
        self._check_updates()
        data = {
            'intrinsics': self.intrinsics.to_dict(),
            'extrinsics': self.extrinsics.to_dict(),
            'name': self.name,
        }

        if self._stats:
            data['stats'] = self._stats # saves only model-level stats to avoid duplication

        if self.metadata:
            data['metadata'] = self.metadata

        return data

    @classmethod
    def from_dict(cls, data: dict) -> 'CameraModel':
        return cls(
            intrinsics=Intrinsics.from_dict(data['intrinsics']),
            extrinsics=Extrinsics.from_dict(data['extrinsics']),
            name=data.get('name', 'unnamed'),
            metadata=data.get('metadata', {}),
            stats=data.get('stats', {})
        )

    @synchronized
    def copy(self) -> 'CameraModel':
        self._check_updates()
        return CameraModel(
            name=self.name,
            intrinsics=self.intrinsics.copy(),
            extrinsics=self.extrinsics.copy(),
            metadata=self.metadata.copy()
        )