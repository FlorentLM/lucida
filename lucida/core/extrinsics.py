from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Union, cast, Tuple
import numpy as np

from lucida.core.commons import Versioned, IOMixin, ExtrinsicsConvention, CoordinateSystem, synchronized, mutates, coordinate_systems
from lucida.geometry.backend import xp, xp_float, set_at, ArrayLike
from lucida.geometry import rotation_matrix, rotation_vector, invert_transform, transform_points


@dataclass
class Extrinsics(Versioned, IOMixin):
    """
    Extrinsic camera parameters.
    Always stores the world-to-camera (w2c) transformation T internally.

    Attributes:
        T: 4x4 Homogeneous Transformation matrix (world-to-camera)
        R: 3x3 Rotation matrix (world-to-camera)
        tvec (or t): 3x1 Translation vector (world-to-camera)
        rvec (or r): 3x1 Rotation vector (world-to-camera)
        convention: Convention *of the input data* used during initialisation.
                    This is not stored. Extrinsics class always stores world-to-camera convention.
                    Default: assumes inputs to be world-to-camera as well.
        covariance: Optional 6x6 covariance matrix (Lie algebra se3)
        stats: Optional dictionary of pose estimation stats (e.g. 'pnp_error', 'inliers')
        metadata: Optional dictionary for extra info. Exemple: world origin, units, etc.
    """

    _T: xp.ndarray = field(init=False, repr=False)

    # Uncertainty matrix: 6x6 corresponding to [rx, ry, rz, tx, ty, tz]
    covariance: Optional[xp.ndarray] = None

    # Stats on how this pose was computed (e.g. PnP reprojection error)
    stats: Dict[str, float] = field(default_factory=dict)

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
            covariance: Optional[ArrayLike] = None,
            stats: Optional[Dict[str, float]] = None,
            metadata: Optional[Dict[str, Any]] = None
    ):

        self._identity = xp.eye(4, dtype=xp_float)

        self.stats = stats if stats is not None else {}
        self.covariance = xp.asarray(covariance) if covariance is not None else None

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
            T_mat = self._identity.copy()

            # Resolve Rotation
            if R is not None:
                # R was passed directly
                R_arr = xp.asarray(R, dtype=xp_float)
                T_mat = set_at(self._identity, (slice(3), slice(3)), R_arr)

            elif r_input is not None:
                # rvec was passed
                r_arr = xp.asarray(r_input, dtype=xp_float).flatten()
                R_from_vec = rotation_matrix(r_arr)
                T_mat = set_at(self._identity, (slice(3), slice(3)), R_from_vec)

            # Resolve Translation
            if t_input is not None:
                t_arr = xp.asarray(t_input, dtype=xp_float).flatten()
                T_mat = set_at(self._identity, (slice(3), 3), t_arr)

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
            f"<{self.__class__.__name__} ("
            f"pos=[{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}], "
            f"rot=[{rvec[0]:.3f}, {rvec[1]:.3f}, {rvec[2]:.2f}]"
            f"{meta_str})>"
        )

    @synchronized
    def __matmul__(self, other: Union['Extrinsics', ArrayLike]) -> Union['Extrinsics', xp.ndarray]:
        """
        Implements the @ operator.

        Usage:
            Composition: T_combined = T_outer @ T_inner
            Transformation: points_cam = T_w2c @ points_world
        """
        if isinstance(other, Extrinsics):
            # Composition of two Extrinsics objects
            return Extrinsics(
                T=self.T @ other.T,
                convention='w2c',
                metadata=self.metadata.copy()
            )

        arr = xp.asarray(other)

        # Transformation by matrix (composition): returns a new object
        if arr.ndim >= 2 and arr.shape[-2:] == (4, 4):
            new_obj = self.copy()
            new_obj.transform(arr)
            return new_obj

        # Point projection  (N, 3)
        if arr.shape[-1] == 3:
            return self.world_to_cam(arr)

        return NotImplemented

    @property
    @synchronized
    def is_valid(self) -> bool:
        """
        Returns True if the parameters are mathematically stable.
        """
        return bool(xp.all(xp.isfinite(self._T)))

    @property
    @synchronized
    def is_set(self) -> bool:
        """
        This one is just an alias to is_valid.
        Since a camera can be the origin, any valid extrinsics are considered 'set'.
        """
        # is_identity = xp.allclose(self._T, self._identity, atol=1e-7)
        return self.is_valid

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

    @property
    @synchronized
    def rms(self) -> Optional[float]:
        """Convenience accessor for the Euclidean RMS error (e.g. from PnP), in pixels."""
        return self.stats.get('rms')

    @rms.setter
    @mutates
    def rms(self, value: float):
        self.stats['rms'] = value

    @property
    @synchronized
    def std_err(self) -> Optional[Tuple[xp.ndarray, xp.ndarray]]:
        """
        Uncertainty of the pose parameters (standard deviations).

        Assumes the 6x6 covariance matrix is ordered as:
        [rot_x, rot_y, rot_z, trans_x, trans_y, trans_z]

        Returns:
            std_rot: Array of 3 floats (radians) [sigma_rx, sigma_ry, sigma_rz]
            std_trans: Array of 3 floats (scene units) [sigma_tx, sigma_ty, sigma_tz]
        """
        if self.covariance is None:
            return None

        diag = xp.diag(self.covariance)
        std = xp.sqrt(xp.abs(diag))

        std_rot = std[:3]   # (3,) array
        std_trans = std[3:] # (3,) array

        return std_rot, std_trans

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
    def inverse(self) -> 'Extrinsics':
        return Extrinsics(T=invert_transform(self._T), convention='w2c', metadata=self.metadata.copy())

    @mutates
    def transform(self, matrix: ArrayLike) -> None:
        """
        Applies a rigid transformation to the extrinsics in-place.
        """
        M = xp.asarray(matrix, dtype=xp_float)
        if M.shape != (4, 4):
            raise ValueError(f"Transformation matrix must be 4x4, got {M.shape}")

        self.T = self.T @ M

    @classmethod
    def _convert_coords(cls, T_w2c: ArrayLike, target: CoordinateSystem = 'opengl') -> xp.ndarray:
        """
        Converts a world-to-camera matrix from OpenCV coordinate system to a 'target' coordinate system.

        Args:
            T_w2c: A world-to-camera matrix with OpenCV coordinate system
            target: 'opencv', 'colmap', 'opengl', 'blender', 'nerf'
        """
        T = xp.asarray(T_w2c, dtype=xp_float)
        mat = coordinate_systems.get(cast(CoordinateSystem, target.lower()))
        if mat is None:
            raise ValueError(f"Unknown coordinate system: {target}")
        return mat @ T

    @synchronized
    def to_format(self, target: CoordinateSystem = 'opengl') -> xp.ndarray:
        """
        Returns a copy of the current Transform matrix with the axis flipped/rotated
        for the target coordinate system.

        Args:
            target: The convention to convert to ('opencv', 'colmap', 'opengl', 'blender', 'nerf')
        """
        return self._convert_coords(self.T, target)

    @classmethod
    def from_format(cls, T: ArrayLike, source: CoordinateSystem, convention: ExtrinsicsConvention = 'w2c') -> 'Extrinsics':
        """
        Creates an Extrinsics object from a matrix in a specific format
        (e.g. loaded from a NeRF transforms.json)

        Args:
            T: A world-to-camera matrix with 'source' coordinate system
            source: The coordinate system of the passed Transform matrix ('opencv', 'colmap', 'opengl', 'blender', 'nerf')
            convention: Whether input T is 'w2c' (default) or 'c2w'
                        Note: NeRF/Blender transforms are usually 'c2w'
        """
        T_arr = xp.asarray(T, dtype=xp_float)
        if convention.lower() in ('c2w', 'cam-to-world', 'camera-to-world'):
            T_w2c_source = invert_transform(T_arr)
        else:
            T_w2c_source = T_arr
        # Apply the conversion matrix M on the left
        T_internal = cls._convert_coords(T_w2c_source, source)
        return cls(T=T_internal, convention='w2c')

    @synchronized
    def to_dict(self) -> dict:
        data = {
            'T': np.array(self._T).tolist(),
            'rvec': np.array(rotation_vector(self._T[:3, :3])).tolist(),
            'tvec': np.array(self._T[:3, 3]).tolist(),
            'center': np.array(-self._T[:3, :3].T @ self._T[:3, 3]).tolist(),
        }

        if self.covariance is not None:
            data['covariance'] = np.array(self.covariance).tolist()

        if self.stats:
            data['stats'] = self.stats

        if self.metadata:
            data['metadata'] = self.metadata

        return data

    @classmethod
    def from_dict(cls, data: dict) -> 'Extrinsics':

        def _get_val(aliases):
            return next((data[k] for k in aliases if k in data), None)

        convention = _get_val(['convention']) or 'w2c'
        meta = data.get('metadata', {})
        stats = data.get('stats', {})
        cov = data.get('covariance')

        # Backward compatibility for loose error keys
        loose_err_key = _get_val(['pnp_error', 'reprojection_error', 'rms', 'error', 'calibration_error'])
        if loose_err_key is not None:
            stats.setdefault('rms', loose_err_key)

        T_data = _get_val(['T', 'T_mat', 'transform'])
        if T_data is not None:
            return cls(T=T_data, convention=convention, covariance=cov, stats=stats, metadata=meta)

        rvec = _get_val(['rvec', 'r', 'rotation_vector', 'axis_angle'])
        tvec = _get_val(['tvec', 't', 'translation_vector', 'position', 'location', 'pos'])
        R = _get_val(['R', 'R_mat', 'rotation', 'rotation_matrix'])

        if tvec is None:
            raise ValueError("Missing translation vector.")

        if rvec is None and R is None:
            raise ValueError("Missing rotation.")

        return cls(R=R, rvec=rvec, tvec=tvec, covariance=cov, stats=stats, metadata=meta)

    @synchronized
    def copy(self) -> 'Extrinsics':
        obj = Extrinsics(
            T=xp.copy(self._T),
            metadata=self.metadata.copy(),
            stats=self.stats.copy()
        )
        obj.covariance = xp.copy(self.covariance) if self.covariance is not None else None
        return obj
