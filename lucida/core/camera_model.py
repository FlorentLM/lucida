from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Tuple, Union, Sequence

from lucida.core.mixins import CameraMixin, Versioned, synchronized, IOMixin, mutates
from lucida.geometry.backend import xp, ArrayLike
from lucida.core.commons import CoordinateSystem, DistortionModel, ExtrinsicsConvention, systems_axes_desc
from lucida.core.intrinsics import Intrinsics
from lucida.core.extrinsics import Extrinsics
from lucida.geometry import (project, unproject, undistort, pixels_to_rays, transform_vectors,
                             projection_matrix, triangulate_from_projections, fundamental_matrix,
                             reprojection_metrics)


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
    _P: xp.ndarray = field(init=False, repr=False)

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
    def __matmul__(self, other: Union[Extrinsics, ArrayLike]) -> Union['CameraModel', xp.ndarray]:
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

        arr = xp.asarray(other)

        # Transformation by matrix
        if arr.ndim >= 2 and arr.shape[-2:] == (4, 4):
            new_cam = self.copy()
            new_cam.transform(arr)
            return new_cam

        # Point projection
        if arr.shape[-1] == 3:
            return self.project(arr)

        return NotImplemented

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
    def is_valid(self) -> bool:
        return self.intrinsics.is_valid and self.extrinsics.is_valid

    @property
    @synchronized
    def is_set(self) -> bool:
        """A camera is fully set if both its hardware and its pose are calibrated."""
        return self.intrinsics.is_set and self.extrinsics.is_set

    # ──────────────── Main properties ────────────────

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
    def T(self) -> xp.ndarray:
        self._check_updates()
        return self._extrinsics.T

    @T.setter
    @synchronized
    def T(self, value: ArrayLike):
        self._extrinsics.T = value
        self._check_updates()

    # ──────────────── Derived properties ────────────────

    @property
    @synchronized
    def f(self) -> float:
        self._check_updates()
        return self._intrinsics.f

    @f.setter
    @synchronized
    def f(self, value: Union[float, int, Sequence[float], ArrayLike]):
        self._intrinsics.f = value
        self._check_updates()

    @property
    @synchronized
    def fx(self) -> float:
        self._check_updates()
        return self._intrinsics.fx

    @fx.setter
    @synchronized
    def fx(self, value: float):
        self._intrinsics.fx = value
        self._check_updates()

    @property
    @synchronized
    def fy(self) -> float:
        self._check_updates()
        return self._intrinsics.fy

    @fy.setter
    @synchronized
    def fy(self, value: float):
        self._intrinsics.fy = value
        self._check_updates()

    @property
    @synchronized
    def skew(self) -> float:
        self._check_updates()
        return self._intrinsics.skew

    @skew.setter
    @synchronized
    def skew(self, value: float):
        self._intrinsics.skew = value
        self._check_updates()

    @property
    @synchronized
    def cx(self) -> float:
        self._check_updates()
        return self._intrinsics.cx

    @cx.setter
    @synchronized
    def cx(self, value: float):
        self._intrinsics.cx = value
        self._check_updates()

    @property
    @synchronized
    def cy(self) -> float:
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
    def x(self) -> float:
        self._check_updates()
        return self._extrinsics.x

    @x.setter
    @synchronized
    def x(self, value: ArrayLike):
        self._extrinsics.x = value
        self._check_updates()

    @property
    @synchronized
    def y(self) -> float:
        self._check_updates()
        return self._extrinsics.y

    @y.setter
    @synchronized
    def y(self, value: ArrayLike):
        self._extrinsics.y = value
        self._check_updates()

    @property
    @synchronized
    def z(self) -> float:
        self._check_updates()
        return self._extrinsics.z

    @z.setter
    @synchronized
    def z(self, value: ArrayLike):
        self._extrinsics.z = value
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
    def distortion_model(self) -> 'DistortionModel':
        self._check_updates()
        return self._intrinsics.distortion_model

    @distortion_model.setter
    @synchronized
    def distortion_model(self, value: str):
        self._intrinsics.distortion_model = value
        self._check_updates()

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

    # ──────────────── Stats and metrics ────────────────

    @property
    @synchronized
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

    @property
    @synchronized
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

    @rms.setter
    @mutates
    def rms(self, value: Optional[float]):
        if value is not None:
            val = float(value)
            self._stats['rms'] = val
            self.extrinsics.rms = val
            self.intrinsics.rms = val
        else:
            self._stats.pop('rms', None)
            self.extrinsics.rms = None
            self.intrinsics.rms = None

    @property
    @synchronized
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

    @mre.setter
    @mutates
    def mre(self, value: Optional[float]):
        if value is not None:
            val = float(value)
            self._stats['mre'] = val
            self.extrinsics.mre = val
            self.intrinsics.mre = val
        else:
            self._stats.pop('mre', None)
            self.extrinsics.mre = None
            self.intrinsics.mre = None

    @synchronized
    def update_stats(self, metrics: Dict[str, Any]):
        """Pushes a dictionary of metrics into the model's stats."""
        for k, v in metrics.items():
            if k == 'rms':
                self.rms = v
            elif k == 'mre':
                self.mre = v
            else:
                self.stats[k] = v

    @synchronized
    def compute_metrics(
            self,
            points2d: ArrayLike,
            points3d: ArrayLike,
            visibility_mask: Optional[ArrayLike] = None,
            per_point: bool = False,
            include_residuals: bool = False,
            commit: bool = True,
    ) -> Dict[str, Union[float, xp.ndarray]]:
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
            Dictionary with 'rms' (also aliased to 'rms_euclidean'), 'rms_component', 'mre',
            and optional per-point ('mre_per_point')
        """

        self._check_updates()

        points2d = xp.asarray(points2d)
        points3d = xp.asarray(points3d)

        # Project 3D points
        points2d_reprojected = self.project(points3d)

        metrics = reprojection_metrics(
            points2d_observed=points2d,
            points2d_reprojected=points2d_reprojected,
            visibility_mask=xp.asarray(visibility_mask) if visibility_mask is not None else None,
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
                xp.sum(visibility_mask)) if visibility_mask is not None else len(points2d)

        return metrics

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

    # ──────────────── Methods ────────────────

    @synchronized
    def undistort(self, points2d: ArrayLike) -> xp.ndarray:
        """Removes lens distortion from 2D points."""
        return self._intrinsics.undistort(points2d)

    @synchronized
    def distort(self, points2d: ArrayLike) -> xp.ndarray:
        """Applies lens distortion to a set of undistorted 2D pixel coordinates."""
        return self._intrinsics.distort(points2d)

    # ──────────────── Full camera methods ────────────────

    @synchronized
    def project(self, points3d: ArrayLike) -> xp.ndarray:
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
        other._check_updates()  # Ensure other camera is up to date

        # Undistort using internal models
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

    # ──────────────── (De)serialisation and copy ────────────────

    @synchronized
    def to_dict(self) -> dict:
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
        return CameraModel(
            name=self.name,
            intrinsics=self.intrinsics.copy(),
            extrinsics=self.extrinsics.copy(),
            metadata=self.metadata.copy()
        )
