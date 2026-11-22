from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Union, Tuple
import numpy as np

from lucida.core.commons import ExtrinsicsConvention, CoordinateSystem, systems_axes_desc
from lucida.core.mixins import ExtrinsicsAccessorMixin, Versioned, mutates, synchronized, IOMixin
from lucida.geometry.backend import xp, xp_float, set_at, ArrayLike
from lucida.geometry import rotation_matrix, rotation_vector, invert_transform, lookat_matrix


@dataclass
class Extrinsics(Versioned, IOMixin, ExtrinsicsAccessorMixin):
    """
    Extrinsic camera parameters.
    Always stores the world-to-camera (w2c) transformation T internally as a reference.
    Also caches the c2w version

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
    _T_c2w: xp.ndarray = field(init=False, repr=False)

    # Uncertainty matrix: 6x6 corresponding to [rx, ry, rz, tx, ty, tz]
    covariance: Optional[xp.ndarray] = None

    # Stats on how this pose was computed (e.g. PnP reprojection error)
    stats: Dict[str, Any] = field(default_factory=dict)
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
            metadata: Optional[Dict[str, Any]] = None,
            stats: Optional[Dict[str, Any]] = None
        ):

        self.metadata = metadata if metadata is not None else {}
        self.stats = stats if stats is not None else {}
        self.covariance = xp.asarray(covariance) if covariance is not None else None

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
            self._T_c2w = T_mat
            self._T = invert_transform(T_mat)
        else:
            self._T = T_mat
            self._T_c2w = invert_transform(T_mat)
        self._touch()

    @synchronized
    def __repr__(self) -> str:
        if not self.is_set:
            return f"<{self.__class__.__name__} (status=default)>"

        pos = self.center.flatten()
        rvec = self.rvec.flatten()
        rms_str = f", rms={self.rms:.3f}" if self.rms else ""
        meta_str = f", meta={list(self.metadata.keys())}" if self.metadata else ""

        return (
            f"<{self.__class__.__name__} (status=set, "
            f"pos=[{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}], "
            f"rot=[{rvec[0]:.3f}, {rvec[1]:.3f}, {rvec[2]:.3f}]"
            f"{rms_str}{meta_str})>"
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

    # ────────────────  Validity and state ────────────────

    @property
    @synchronized
    def is_valid(self) -> bool:
        """Returns True if the parameters contain finite numbers."""
        return self._is_valid_extrinsics

    @property
    @synchronized
    def is_set(self) -> bool:
        """
        Returns True if extrinsics are valid and represent a calibrated state.

        A pose is 'set' if it is non-identity, or if it is identity but has statistics
        (deliberately placed as an anchor).
        """
        if not self._is_valid_extrinsics:
            return False

        is_identity = xp.allclose(self.T, self._identity, atol=1e-6)
        if is_identity:
            # Identity is only 'set' if it has metrics (rms, mre, etc.) or a covariance matrix
            return len(self.stats) > 0 or self.covariance is not None

        return True

    # ──────────────── Main property (abstract in mixin) ────────────────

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
        self._T_c2w = invert_transform(arr)

    # ──────────────── Setters for all other properties ────────────────

    @mutates
    def _set_R(self, value: ArrayLike):
        """Set 3x3 Rotation matrix (world -> camera)."""
        arr = xp.array(value, dtype=xp_float)
        if arr.shape != (3, 3):
            if arr.size == 9:
                arr = arr.reshape(3, 3)
            else:
                raise ValueError(f"Rotation matrix must be 3x3, got {arr.shape}")
        self._T = set_at(self._T, (slice(3), slice(3)), arr)
        self._T_c2w = invert_transform(self._T)

    @mutates
    def _set_tvec(self, value: ArrayLike):
        """Set translation vector (world -> camera)."""
        arr = xp.array(value, dtype=xp_float).flatten()
        if arr.size != 3:
            raise ValueError(f"Translation vector must have 3 elements, got {arr.size}")
        self._T = set_at(self._T, (slice(3), 3), arr)
        self._T_c2w = invert_transform(self._T)

    @mutates
    def _set_rvec(self, value: ArrayLike):
        """Set rotation vector (world -> camera)."""
        arr = xp.array(value, dtype=xp_float).flatten()
        if arr.size != 3:
            raise ValueError(f"Rotation vector must have 3 elements, got {arr.size}")
        self._set_R(rotation_matrix(arr))

    @mutates
    def _set_T_c2w(self, value: ArrayLike):
        """Set 4x4 Transformation matrix (camera -> world)."""
        arr = xp.array(value, dtype=xp_float)
        if arr.shape != (4, 4):
            raise ValueError(f"Transformation matrix must be 4x4, got {arr.shape}")
        self._T_c2w = arr
        self._T = invert_transform(arr)

    @mutates
    def _set_R_c2w(self, value: ArrayLike):
        """Set 3x3 Rotation matrix (camera -> world)."""
        arr = xp.asarray(value, dtype=xp_float)
        if arr.shape != (3, 3):
            if arr.size == 9:
                arr = arr.reshape(3, 3)
            else:
                raise ValueError(f"Rotation matrix must be 3x3, got {arr.shape}")
        self._set_R(arr.T)  # R_w2c = R_c2w.T

    @mutates
    def _set_center(self, value: ArrayLike):
        """Set center/position/tvec_c2w."""
        C = xp.asarray(value, dtype=xp_float).flatten()
        if C.size != 3:
            raise ValueError(f"Camera center must have 3 elements, got {C.size}")
        # center = -R.T @ tvec, so tvec = -R @ center
        self._set_tvec(-self.R @ C)

    @mutates
    def _set_rvec_c2w(self, value: ArrayLike):
        """Set rotation vector (camera -> world)."""
        arr = xp.array(value, dtype=xp_float).flatten()
        if arr.size != 3:
            raise ValueError(f"Rotation vector must have 3 elements, got {arr.size}")
        self._set_R(rotation_matrix(arr).T)

    @mutates
    def _set_x(self, value: float):
        """Set x coordinate of camera position."""
        C = self.center.copy()
        C[0] = value
        self._set_center(C)

    @mutates
    def _set_y(self, value: float):
        """Set y coordinate of camera position."""
        C = self.center.copy()
        C[1] = value
        self._set_center(C)

    @mutates
    def _set_z(self, value: float):
        """Set coordinate of camera position."""
        C = self.center.copy()
        C[2] = value
        self._set_center(C)

    # ──────────────── Simple aliases for the mixin internals ────────────────

    @synchronized
    def vector_to(self, target: ArrayLike, normalize: bool = False) -> xp.ndarray:
        """Returns the vector from the pose to the target (3,)."""
        return self._vector_to(target=target, normalize=normalize)

    @synchronized
    def distance_to(self, target: ArrayLike) -> xp.ndarray:
        """Returns the vector from the pose to the target (3,)."""
        return self._distance_to(target=target)

    # ──────────────── Stats and metrics ────────────────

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

        # Sync with stats dict as a flat list [rx, ry, rz, tx, ty, tz]
        self.stats['std_pose'] = std.tolist()

        return std[:3], std[3:]

    # ──────────────── Translation/rotation ────────────────

    @mutates
    def translate(self, translation: ArrayLike, relative: bool = False, local: bool = False):
        """
        Changes the pose position while keeping the orientation fixed.

        Args:
            translation: (3,) vector representing the movement or new position.
            relative: If True, adds the input to the current position.
                      If False (default), replaces the current position.
            local: If True, the translation is applied in the camera's local
                   coordinate system (e.g. [0, 0, 1] is moving forward).
                   Only applicable when relative=True.
        """
        v = xp.asarray(translation, dtype=xp_float).flatten()

        if relative:
            if local:
                # Transform the local offset into a world offset
                # world_offset = R_c2w @ local_offset
                v = self.R.T @ v
            self.tvec_c2w = self.center + v
        else:
            if local:
                raise ValueError("local=True is only supported for relative translations.")

            self.tvec_c2w = v

    @mutates
    def rotate(self, rotation: ArrayLike, relative: bool = False):
        """
        Changes the pose orientation while keeping its centre fixed.

        Args:
            rotation: The rotation to apply. Can be a 3x3 rotation matrix
                     or a 3-element rotation vector (axis-angle)
            relative: If True, the rotation is applied relative to the
                     current orientation. If False, it replaces it
        """
        C = self.center.copy()

        # Resolve input R
        r_arr = xp.asarray(rotation, dtype=xp_float)
        R_input = rotation_matrix(r_arr) if r_arr.size == 3 else r_arr

        # Apply rotation
        if relative:
            # Note: R_input @ self.R rotates in world-fixed axes
            # self.R @ R_input rotates in local camera axes
            self.R = R_input @ self.R
        else:
            self.R = R_input

        # Restore center (this recalculates tvec internally)
        self.tvec_c2w = C

    @mutates
    def look_at(self, target: ArrayLike, up: ArrayLike = (0, 0, 1)):
        """
        Orients the pose to face a target point while keeping its centre fixed.

        Args:
            target: The 3D point to face in world coordinates (3,).
            up: World vector defining the "up" direction for the camera (3,).
                Defaults to (0, -1, 0).
        """
        T_new = lookat_matrix(eye=self.center, target=target, up=up)

        self.rotate(T_new[:3, :3], relative=False)

    @mutates
    def transform(self, matrix: ArrayLike) -> None:
        """
        Applies a rigid transformation to the extrinsics in-place.
        """
        M = xp.asarray(matrix, dtype=xp_float)
        if M.shape != (4, 4):
            raise ValueError(f"Transformation matrix must be 4x4, got {M.shape}")

        self.T = self.T @ M

    # ──────────────── Coord changes ────────────────

    @synchronized
    def inverse(self) -> 'Extrinsics':
        return Extrinsics(T=self._T_c2w, convention='w2c', metadata=self.metadata.copy())

    @synchronized
    def to_coordinate_system(self, target: CoordinateSystem) -> 'Extrinsics':
        """
        Returns a new Extrinsics object converted to the target coordinate system.

        The resulting object contains the transformation matrix expressed in the
        target basis. It injects the coordinate system name and axis description into the metadata.

        Args:
            target: The target coordinate system (e.g., 'opencv', 'opengl', 'nerf')

        Returns:
            A new Extrinsics instance in the target coordinate system
        """
        T_new = self._matrix_to_system(self._T, target)

        meta = self.metadata.copy()
        meta['coordinate_system'] = target
        meta['axes'] = systems_axes_desc.get(target.lower(), 'unknown')

        return Extrinsics(T=T_new, convention='w2c', metadata=meta)

    @classmethod
    def from_coordinate_system(
            cls,
            T: ArrayLike,
            source: CoordinateSystem,
            convention: ExtrinsicsConvention = 'w2c'
    ) -> 'Extrinsics':
        """
        Creates an Extrinsics object from a matrix defined in a specific coordinate system.

        Automatically converts the input matrix into the standard internal representation
        (OpenCV-style world-to-camera).

        Args:
            T: A 4x4 transformation matrix (or array-like)
            source: The coordinate system of the input matrix (e.g., 'nerf', 'blender')
            convention: The convention of the input matrix. Either 'w2c' (world-to-camera)
                        or 'c2w' (camera-to-world). Defaults to 'w2c'.

        Returns:
            A new Extrinsics instance (normalised to internal coordinate system)
        """
        T_internal = cls._matrix_from_system(T, source, convention)
        return cls(T=T_internal, convention='w2c')

    # ──────────────── (De)serialisation and copy ────────────────

    @synchronized
    def to_dict(self) -> dict:
        data = {
            'T': np.asarray(self._T).tolist(),
            'rvec': np.asarray(rotation_vector(self._T[:3, :3])).tolist(),
            'tvec': np.asarray(self._T[:3, 3]).tolist(),
            'center': np.asarray(-self._T[:3, :3].T @ self._T[:3, 3]).tolist()
        }

        if self.covariance is not None:
            data['covariance'] = np.asarray(self.covariance).tolist()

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
