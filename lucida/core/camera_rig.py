from dataclasses import dataclass, field
from typing import cast, Tuple, Dict, List, Any, Union, Sequence, Optional, Iterator, Literal
import warnings
from collections import Counter
import numpy as np

from lucida.core.mixins import CameraMixin, Versioned, mutates, read_only, synchronized, IOMixin, synced_property
from numpy.typing import ArrayLike
from lucida.core.camera_model import CameraModel
from lucida.core.extrinsics import Extrinsics
from lucida.core.intrinsics import Intrinsics
from lucida.core.commons import ExtrinsicsConvention, CoordinateSystem, systems_axes_desc, LEVEL_AXES
from lucida.geometry import (
    invert_transform,
    unproject,
    fundamental_matrix,
    reprojection_metrics,
    intersect_rays,
    align_rigid,
    lookat_matrix,
    rotation_matrix,
    transform_points,
    projection_matrix,
    undistort_points,
    undistort_to_norm,
    px_to_ray,
    norm_to_ray,
    project_to_views,
    project_to_views_multi,
    project_object_to_views,
    triangulate_norm, px_to_norm, estimate_volume, check_hull_inclusion,
    point_covariance, covariance_factor, pixel_noise, largest_std,
)


@dataclass
class CameraRig(Versioned, IOMixin, CameraMixin):
    """
    A collection of CameraModel objects.
    Automatically synchronises internal stacked arrays when cameras are modified.

    Attributes:
        cameras: One or more CameraModel objects, one or more names to initialise default cameras,
            or a number of cameras to initialise (names will be 'camera_#').
        metadata: Optional dictionary for extra info. Exemple: rig name, etc.
        stats: Optional dictionary for stats.
    """

    _cameras: Tuple['CameraModel', ...] = field(init=False, repr=False)
    _nti: Dict[str, int] = field(init=False, repr=False)
    _iti: Dict[int, int] = field(init=False, repr=False)

    # Version tracking for lazy sync
    _camera_versions: List[Tuple[int, int, int]] = field(init=False, repr=False)  # (K_ver, D_ver, T_ver)

    _K_stack: np.ndarray = field(init=False, repr=False)
    _T_stack: np.ndarray = field(init=False, repr=False)
    _D_stack: np.ndarray = field(init=False, repr=False)
    _P_stack: np.ndarray = field(init=False, repr=False)
    _T_c2w_stack: np.ndarray = field(init=False, repr=False)

    # Geometry Cache
    _enable_F_cache: bool = True
    _F_matrix_cache: Optional[np.ndarray] = field(init=False, repr=False)
    _conv_point_cache: Optional[np.ndarray] = field(init=False, repr=False, default=None)
    _depths_cache: Optional[np.ndarray] = field(init=False, repr=False, default=None)

    metadata: Dict[str, Any] = field(default_factory=dict)
    stats: Dict[str, Any] = field(default_factory=dict)

    def __init__(
            self,
            cameras: Union[int, str, 'CameraModel', Sequence[Union['CameraModel', str]]] = 0,
            metadata: Optional[Dict[str, Any]] = None,
            stats: Optional[Dict[str, Any]] = None
    ):
        self.metadata = metadata if metadata is not None else {}
        self.stats = stats if stats is not None else {}

        if isinstance(cameras, int):
            input_cams = [CameraModel(name=f"camera_{i}") for i in range(cameras)]
        elif isinstance(cameras, str):
            input_cams = [CameraModel(name=cameras)]
        elif isinstance(cameras, CameraModel):
            input_cams = [cameras]
        elif isinstance(cameras, Sequence):
            input_cams = []
            for c in cameras:
                if isinstance(c, CameraModel):
                    input_cams.append(c)
                elif isinstance(c, str):
                    input_cams.append(CameraModel(name=str(c)))
                else:
                    raise TypeError(f'Unknown argument type: {c}')
        else:
            raise TypeError(f'Unknown argument type: {cameras}')

        final_cams = []
        seen_ids = set()
        seen_names = set()

        for i, cam in enumerate(input_cams):
            if id(cam) in seen_ids:
                warnings.warn(f"Duplicate camera instance ignored: '{cam.name}' (index {i}).", UserWarning)
                continue
            seen_ids.add(id(cam))

            # Ensure unique name (mutates the object in-place)
            self._ensure_unique_name(cam, seen_names, default_idx=len(final_cams))

            seen_names.add(cam.name)
            final_cams.append(cam)

        self._cameras = tuple(final_cams)

        self._initialise_cache()
        self._touch()

    def _before_read(self):
        self._ensure_synced()

    @property
    @synchronized
    def version(self) -> int:
        return max([self._version, *(cam.version for cam in self._cameras)])

    @synchronized
    def __repr__(self) -> str:
        anchor = self.anchor_camera
        anchor_str = f", anchor='{anchor.name}'" if anchor else ""
        rms_str = f", global_rms={self.rms:.3f}" if self.rms else ""
        meta_str = f", meta={list(self.metadata.keys())}" if self.metadata else ""
        return f"<{self.__class__.__name__} (cams={len(self)}{anchor_str}{rms_str}{meta_str})>"

    @synchronized
    def __len__(self) -> int:
        return len(self._cameras)

    @synchronized
    def __matmul__(self, matrix: ArrayLike) -> 'CameraRig':
        """
        Returns a new Rig transformed by the matrix.
        Usage: new_rig = old_rig @ transform_matrix
        """
        arr = np.asarray(matrix)
        if arr.ndim >= 2 and arr.shape[-2:] == (4, 4):
            new_rig = self.copy()
            new_rig.transform(arr)
            return new_rig

        return NotImplemented

    @synchronized
    def __getitem__(self, key: Union[int, str]) -> 'CameraModel':
        """Access to the underlying CameraModel object."""
        if isinstance(key, str):
            idx = self.get_index(key)
            return self._cameras[idx]
        else:
            return self._cameras[key]

    @mutates
    def __setitem__(self, key: Union[int, str], camera: 'CameraModel'):
        """
        Write a camera instance to a given index / key
        """

        idx = self._resolve_idx(key)
        old_cam = self._cameras[idx]

        # Check if this exact instance exists elsewhere in the rig
        existing_idx = self._iti.get(id(camera))
        if existing_idx is not None and existing_idx != idx:
            raise ValueError(f"Cannot set item: This camera instance is already at index {existing_idx}.")

        # Respect the new camera's name but ensure uniqueness
        if camera.name != old_cam.name:
            if camera.name in self._nti:
                raise ValueError(f"Cannot rename camera to '{camera.name}': name already exists in rig.")

            del self._nti[old_cam.name]
            self._nti[camera.name] = idx

        # Update ID map
        # Remove old ID (only if it's not the same object being re-assigned to same slot)
        if id(old_cam) != id(camera):
            del self._iti[id(old_cam)]
            self._iti[id(camera)] = idx

        lst = list(self._cameras)
        lst[idx] = camera
        self._cameras = tuple(lst)

        self._update_camera_index(idx, True, True, True)

    @synchronized
    def __iter__(self) -> Iterator['CameraModel']:
        return iter(self._cameras)

    @synchronized
    def __contains__(self, cam: Union['CameraModel', str]):
        if isinstance(cam, str):
            return cam in self._nti.keys()
        elif isinstance(cam, CameraModel):
            return id(cam) in self._iti.keys()

    # Factory methods

    @classmethod
    def from_circular_layout(
            cls,
            cameras: Union[int, str, 'CameraModel', Sequence[Union['CameraModel', str]]] = 0,
            radius: float = 5.0,
            center: Optional[ArrayLike] = None,
            target: ArrayLike = (0.0, 0.0, 0.0),
            plane: Literal['XY', 'XZ', 'YZ', 'xy', 'xz', 'yz'] = 'xy',
            intrinsics: Optional[Intrinsics] = None,
            metadata: Optional[Dict[str, Any]] = None,
    ) -> 'CameraRig':
        """
        Arranges cameras in a uniform circular distribution.
        """

        rig = cls(cameras=cameras, metadata=metadata)
        C = len(rig)
        if C == 0:
            return rig

        target_arr = np.asarray(target, dtype=np.float64)
        center_arr = np.asarray(center, dtype=np.float64) if center is not None else target_arr
        plane = plane.lower()

        if plane == 'xz':
            up = (0, 1, 0)
        elif plane == 'xy':
            up = (0, 0, 1)
        elif plane == 'yz':
            up = (1, 0, 0)
        else:
            raise ValueError(f"Invalid plane: {plane}")

        for i, cam in enumerate(rig):
            angle = 2.0 * np.pi * i / C
            cos_a = radius * np.cos(angle)
            sin_a = radius * np.sin(angle)

            if plane == 'xz':
                pos = np.array([center_arr[0] + cos_a, center_arr[1], center_arr[2] + sin_a], dtype=np.float64)
            elif plane == 'xy':
                pos = np.array([center_arr[0] + cos_a, center_arr[1] + sin_a, center_arr[2]], dtype=np.float64)
            elif plane == 'yz':
                pos = np.array([center_arr[0], center_arr[1] + cos_a, center_arr[2] + sin_a], dtype=np.float64)

            cam.tvec_c2w = pos
            cam.look_at(target_arr, up=up)
            if intrinsics:
                cam.intrinsics = intrinsics.copy()

        rig._ensure_synced()
        return rig

    @classmethod
    def from_grid_layout(
            cls,
            cameras: Union[int, str, 'CameraModel', Sequence[Union['CameraModel', str]]],
            rows: int,
            cols: int,
            spacing: Union[float, Tuple[float, float]] = 1.0,
            center: Optional[ArrayLike] = None,
            target: Optional[ArrayLike] = None,
            plane: Literal['XY', 'XZ', 'YZ', 'xy', 'xz', 'yz'] = 'xy',
            intrinsics: Optional[Intrinsics] = None,
            metadata: Optional[Dict[str, Any]] = None,
    ) -> 'CameraRig':
        """
        Arranges cameras in a grid distribution.
        """
        rig = cls(cameras=cameras, metadata=metadata)
        C = len(rig)

        if C == 0:
            return rig
        elif C < (rows * cols):
            warnings.warn(f"Grid {rows}x{cols} is larger than camera count.")

        center_arr = np.asarray(center if center is not None else [0, 0, 0], dtype=np.float64)
        plane = plane.lower()

        if plane == 'xz':
            up = (0, 0, 1)
        elif plane == 'xy':
            up = (0, 1, 0)
        elif plane == 'yz':
            up = (0, 1, 0)

        dx = spacing if isinstance(spacing, (int, float)) else spacing[0]
        dy = spacing if isinstance(spacing, (int, float)) else spacing[1]
        offset_w, offset_h = (cols - 1) * dx / 2.0, (rows - 1) * dy / 2.0

        for r in range(rows):
            for c in range(cols):
                idx = r * cols + c
                if idx >= len(rig):
                    break
                u, v = c * dx - offset_w, -(r * dy - offset_h)

                if plane == 'xy':
                    pos = center_arr + np.array([u, v, 0], dtype=np.float64)
                elif plane == 'xz':
                    pos = center_arr + np.array([u, 0, v], dtype=np.float64)
                elif plane == 'yz':
                    pos = center_arr + np.array([0, u, v], dtype=np.float64)

                rig[idx].tvec_c2w = pos
                if target is not None:
                    rig[idx].look_at(np.asarray(target), up=up)
                else:
                    rig[idx].rotate(np.eye(3))

                if intrinsics:
                    rig[idx].intrinsics = intrinsics.copy()

        rig._ensure_synced()
        return rig

    @classmethod
    def from_sphere_layout(
            cls,
            cameras: Union[int, str, 'CameraModel', Sequence[Union['CameraModel', str]]],
            radius: float = 5.0,
            target: ArrayLike = (0.0, 0.0, 0.0),
            hemisphere: bool = False,
            up: ArrayLike = (0, -1, 0),
            intrinsics: Optional[Intrinsics] = None,
            metadata: Optional[Dict[str, Any]] = None,
    ) -> 'CameraRig':
        """
        Arranges cameras in a uniform spherical (or hemispherical) distribution.
        """
        rig = cls(cameras=cameras, metadata=metadata)
        C = len(rig)
        if C == 0:
            return rig

        target = np.asarray(target, dtype=np.float64)

        phi = np.pi * (3. - np.sqrt(5.))  # golden angle in radians

        for c in range(C):
            # if hemisphere, scale z distribution
            if hemisphere:
                y = 1.0 - (c / float(C - 1))  # 1.0 down to 0.0
            else:
                y = 1.0 - (c / float(C - 1)) * 2  # 1.0 down to -1.0

            radius_at_y = np.sqrt(1 - y * y)
            theta = phi * c

            x = np.cos(theta) * radius_at_y
            z = np.sin(theta) * radius_at_y

            pos = np.array([x, y, z], dtype=np.float64) * radius + target

            rig[c].position = pos
            rig[c].look_at(target, up=up)
            if intrinsics:
                rig[c].intrinsics = intrinsics.copy()

        rig._ensure_synced()
        return rig

    # Internal helpers

    def _ensure_unique_name(self, cam: 'CameraModel', existing_names: set, default_idx: int):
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
    def _ensure_synced(self):
        """
        Checks versions of all cameras and updates stack slices if needed.
        Note: Caller must hold self._lock.
        """
        for i, cam in enumerate(self._cameras):
            with cam.lock:
                cam._check_updates()
                K_ver, D_ver, T_ver = cam._last_K_ver, cam._last_D_ver, cam._last_T_ver

            old_K_ver, old_D_ver, old_T_ver = self._camera_versions[i]

            K_changed = K_ver != old_K_ver
            D_changed = D_ver != old_D_ver
            T_changed = T_ver != old_T_ver

            if K_changed or D_changed or T_changed:
                self._update_camera_index(i, K_changed, D_changed, T_changed)
                self._camera_versions[i] = K_ver, D_ver, T_ver

    def _update_camera_index(self, idx: int, K_changed: bool, D_changed: bool, T_changed: bool):
        """
        Updates internal stacks for a specific index.
        Note: Caller must hold self._lock.
        """
        camera = self._cameras[idx]

        if K_changed:
            self._K_stack[idx, :, :] = camera.K

        if T_changed:
            self._T_stack[idx, :, :] = camera.T
            self._T_c2w_stack[idx, :, :] = camera.T_c2w
            # Invalidate geometry cache
            self._conv_point_cache = None
            self._depths_cache = None

        if K_changed or T_changed:
            self._P_stack[idx, :, :] = camera.P

        if D_changed:
            d_flat = camera.D.flatten()
            if d_flat.size > self._D_stack.shape[1]:
                self._build_distortion_stack()
            else:
                if d_flat.size < self._D_stack.shape[1]:
                    d_flat = np.pad(d_flat, (0, self._D_stack.shape[1] - d_flat.size), mode='constant')
                self._D_stack[idx, :] = d_flat

        if (K_changed or T_changed) and self._F_matrix_cache is not None:
            self._update_F_slices(idx, camera)

    def _initialise_cache(self):
        """
        Builds all internal caches.

        Note: Called from __init__ before object is shared, no lock needed.
        """

        self._nti = {cam.name: i for i, cam in enumerate(self._cameras)}
        self._iti = {id(cam): i for i, cam in enumerate(self._cameras)}

        # Safety: if external modification caused duplicates that weren't caught
        if len(self._nti) != len(self._cameras):
            raise ValueError("Duplicate camera names detected. Names must be unique.")

        # Safety check for duplicate instances
        if len(self._iti) != len(self._cameras):
            raise ValueError("Duplicate camera instances detected.")

        self._camera_versions = [
            (c.intrinsics._K_version, c.intrinsics._D_version, c.extrinsics._version)
          for c in self._cameras
        ]

        if not self._cameras:
            self._clear_caches()
            return

        # Build stacks

        # Accessing c.K/c.T triggers lazy updates in CameraModel, possibly bumping their versions
        self._K_stack = np.stack([c.K for c in self._cameras], axis=0)
        self._T_stack = np.stack([c.T for c in self._cameras], axis=0)
        self._P_stack = projection_matrix(self._K_stack, self._T_stack)
        self._T_c2w_stack = np.stack([c.T_c2w for c in self._cameras], axis=0)

        self._build_distortion_stack()

        # Re-capture versions after stack property access (which might trigger updates)
        self._camera_versions = [
            (c.intrinsics._K_version, c.intrinsics._D_version, c.extrinsics._version)
            for c in self._cameras
        ]

        # Compute F matrices

        # Heuristic: if > 1000 cameras, cache becomes > 360MB (float32) or 720MB (float64) and computation is N^2
        nb_cams = len(self._cameras)
        if nb_cams > 1000:
            warnings.warn(f'Rig initialised with too many ({nb_cams}) cameras. F-matrix cache is disabled.')
            self._enable_F_cache = False

        if self._enable_F_cache:
            # this calls self.rvec -> _ensure_synced but since versions now match, _ensure_synced does nothing
            self._recompute_all_F()
        else:
            self._F_matrix_cache = None

    def _clear_caches(self):
        """Note: Caller must hold self._lock (or be in __init__)."""
        self._K_stack = np.zeros((0, 3, 3), dtype=np.float64)
        self._T_stack = np.zeros((0, 4, 4), dtype=np.float64)
        self._D_stack = np.zeros((0, 1), dtype=np.float64)
        self._P_stack = np.zeros((0, 3, 4), dtype=np.float64)
        self._F_matrix_cache = np.zeros((0, 0, 3, 3), dtype=np.float64)
        self._conv_point_cache = None
        self._depths_cache = None

    def _build_distortion_stack(self):
        """
        Pads distortion coeffs to max length in rig.
        Note: Caller must hold self._lock.
        """

        d_arrays = [c.D.flatten() for c in self._cameras]

        if not d_arrays:
            self._D_stack = np.zeros((0, 1), dtype=np.float64)
            return

        max_len = max(d.size for d in d_arrays)
        d_padded = []
        for d in d_arrays:
            if d.size < max_len:
                d_padded.append(np.pad(d, (0, max_len - d.size), mode='constant'))
            else:
                d_padded.append(d)
        self._D_stack = np.stack(d_padded, axis=0)

    def _recompute_all_F(self):
        """
        (Re)computes the NxN Fundamental matrices stack.
        Note: Caller must hold self._lock.
        """

        self._F_matrix_cache = fundamental_matrix(
            K_pair=(self._K_stack[:, None, :, :], self._K_stack[None, :, :, :]),
            T_w2c_pair=(self.T[:, None, :], self.T[None, :, :])
        )

    def _resolve_idx(self, key: Union[int, str]) -> int:
        """Note: Caller must hold self._lock."""

        if isinstance(key, (int, np.integer)):
            if key < 0 or key >= len(self._cameras):
                raise IndexError(f"Index {key} out of range.")
            return int(key)

        idx = self._nti.get(key)

        if idx is None:
            raise KeyError(f"Camera '{key}' not found.")
        return idx

    def _resolve_subset_indices(self, cameras: Optional[Union[Sequence[int], Sequence[str]]]) -> np.ndarray:
        """Converts a list of names or indices to a strictly integer index array."""

        if cameras is None:
            return np.arange(len(self), dtype=np.int32)
        return np.array([self._resolve_idx(c) for c in cameras], dtype=np.int32)

    def _subset_views(self, data: np.ndarray, idx: np.ndarray, label: str) -> np.ndarray:
        """Per-camera data restricted to subset 'idx'."""

        if data.shape[0] == len(self):
            return data[idx]
        if data.shape[0] == len(idx):
            return data

        raise ValueError(f"{label} has {data.shape[0]} views, expected {len(self)} or {len(idx)}.")

    def _expand_F_cache(self, new_cam: 'CameraModel'):
        """
        Linearly appends new F-matrices to the cache.
        Note: Caller must hold self._lock.
        """

        if self._F_matrix_cache is None or self._F_matrix_cache.size == 0:
            self._F_matrix_cache = np.zeros((1, 1, 3, 3), dtype=np.float64)
            return

        K_all = self._K_stack[:-1]  # excludes the just-added camera at the end
        T_all = self._T_stack[:-1]
        K_new = new_cam.K[None, ...]
        T_new = new_cam.T[None, ...]

        F_row = fundamental_matrix((K_new[:, None], K_all[None, :]), (T_new[:, None], T_all[None, :]))
        F_col = fundamental_matrix((K_all[:, None], K_new[None, :]), (T_all[:, None], T_new[None, :]))
        F_self = np.zeros((1, 1, 3, 3), dtype=np.float64)

        top = np.concatenate([self._F_matrix_cache, F_col], axis=1)
        bot = np.concatenate([F_row, F_self], axis=1)
        self._F_matrix_cache = np.concatenate([top, bot], axis=0)

    def _update_F_slices(self, idx: int, cam: 'CameraModel'):
        """
        Updates row `idx` and col `idx` of the F-matrix tensor.
        Note: Caller must hold self._lock.
        """
        F_row = fundamental_matrix(
            (cam.K[None, None], self._K_stack[None, :]),
            (cam.T[None, None], self._T_stack[None, :])
        )
        F_col = fundamental_matrix(
            (self._K_stack[:, None], cam.K[None, None]),
            (self._T_stack[:, None], cam.T[None, None])
        )
        self._F_matrix_cache[idx, :] = F_row[0]
        self._F_matrix_cache[:, idx] = F_col[:, 0]

    def _transform_working_volume(self, M: np.ndarray):
        """
        Internal helper to transform the working volume metadata (Hull Vertices, AABB, and Plane Equations).
        Args:
             M: The 4x4 transformation matrix applied to the points
        """

        wv = self.metadata.get('working_volume')
        if not wv:
            return

        verts = wv.get('vertices')
        if verts is not None:
            verts = np.asarray(verts, dtype=np.float64)
            new_verts = transform_points(verts, M)

            wv['vertices'] = new_verts.tolist()

            # Recompute AABB from new vertices
            mins = np.min(new_verts, axis=0)
            maxs = np.max(new_verts, axis=0)

            # Update AABB
            wv['aabb'] = {
                'x': (float(mins[0]), float(maxs[0])),
                'y': (float(mins[1]), float(maxs[1])),
                'z': (float(mins[2]), float(maxs[2]))
            }

        else:
            aabb = wv.get('aabb')
            if aabb is not None:
                # if no vertices stored, transform AABB corners
                # (but obviously box grows with every rotation)
                x, y, z = aabb['x'], aabb['y'], aabb['z']

                corners = np.array([
                    [x[0], y[0], z[0]], [x[1], y[0], z[0]], [x[0], y[1], z[0]], [x[1], y[1], z[0]],
                    [x[0], y[0], z[1]], [x[1], y[0], z[1]], [x[0], y[1], z[1]], [x[1], y[1], z[1]],
                ], dtype=np.float64)

                new_verts = transform_points(corners, M)
                mins = np.min(new_verts, axis=0)
                maxs = np.max(new_verts, axis=0)

                # Update AABB
                wv['aabb'] = {
                    'x': (float(mins[0]), float(maxs[0])),
                    'y': (float(mins[1]), float(maxs[1])),
                    'z': (float(mins[2]), float(maxs[2]))
                }

        hull_equations = wv.get('hull_equations')
        if hull_equations is not None:
            eqs = np.asarray(hull_equations, dtype=np.float64)

            M_inv_T = np.linalg.inv(M).T
            new_eqs = (M_inv_T @ eqs.T).T

            normals = new_eqs[:, :3]
            norms = np.linalg.norm(normals, axis=1, keepdims=True)

            new_eqs = new_eqs / (norms + 1e-12)

            wv['hull_equations'] = new_eqs.tolist()

    def _volume_padding(self, bounds: Dict[str, Tuple[float, float]], padding: float) -> Dict[str, Tuple[float, float]]:
        if padding <= 0:
            return bounds
        res = {}
        for axis, (low, high) in bounds.items():
            span = max(high - low, 1e-6)
            res[axis] = (low - span * padding, high + span * padding)
        return res

    # Main accessors

    @synchronized
    def get_index(self, key: Union['CameraModel', int, str]) -> int:
        if isinstance(key, CameraModel):
            return self._iti.get(id(key))
        elif isinstance(key, str):
            idx = self._nti.get(key)
            if idx is None:
                raise KeyError(f"Camera '{key}' not found.")
            return idx
        else:
            if key >= len(self):
                raise KeyError(f"Index {key} out of bounds.")
            return int(key)

    @synchronized
    def get_name(self, key: Union['CameraModel', int, str]) -> str:
        if isinstance(key, CameraModel):
            # useless, but for consistency
            return key.name
        elif isinstance(key, str):
            if key not in self._nti.keys():
                raise KeyError(f"Camera '{key}' not found.")
            return key
        return self._cameras[key].name

    @mutates
    def add_camera(self, camera: 'CameraModel'):
        """
        Adds a camera and updates stacks without full rebuild. Renames the camera objects in place.
        """
        self._ensure_synced()

        # Prevent adding the exact same object twice
        if id(camera) in self._iti:
            warnings.warn(f"Camera instance (name='{camera.name}') is already in the rig. Ignoring.", UserWarning)
            return

        current_names = set(self._nti.keys())
        self._ensure_unique_name(camera, current_names, default_idx=len(self._cameras))

        self._cameras = self._cameras + (camera,)
        new_idx = len(self._cameras) - 1

        self._nti[camera.name] = new_idx
        self._iti[id(camera)] = new_idx

        self._camera_versions.append(
            (camera.intrinsics._K_version, camera.intrinsics._D_version, camera.extrinsics._version)
        )

        self._K_stack = np.concatenate([self._K_stack, camera.K[None, ...]], axis=0)
        self._T_stack = np.concatenate([self._T_stack, camera.T[None, ...]], axis=0)
        self._T_c2w_stack = np.concatenate([self._T_c2w_stack, camera.T_c2w[None, ...]], axis=0)
        self._P_stack = np.concatenate([self._P_stack, camera.P[None, ...]], axis=0)
        self._conv_point_cache = None
        self._depths_cache = None

        # Check distortion size compatibility
        d_flat = camera.D.flatten()
        current_d_dim = self._D_stack.shape[1] if self._D_stack.ndim > 1 else 0

        if d_flat.size > current_d_dim:
            self._build_distortion_stack()
        else:
            if d_flat.size < current_d_dim:
                d_flat = np.pad(d_flat, (0, current_d_dim - d_flat.size), mode='constant')
            self._D_stack = np.concatenate([self._D_stack, d_flat[None, ...]], axis=0)

        self._expand_F_cache(camera)

    @mutates
    def remove_camera(self, key: Union[int, str]):
        """Removes a camera."""
        self._ensure_synced()

        idx = self._resolve_idx(key)

        self._cameras = self._cameras[:idx] + self._cameras[idx + 1:]

        # Rebuild maps because indices > idx have shifted
        self._nti = {c.name: i for i, c in enumerate(self._cameras)}
        self._iti = {id(c): i for i, c in enumerate(self._cameras)}

        self._camera_versions.pop(idx)

        def _del(arr, axis=0):
            if arr is None:
                return None

            return np.concatenate(
                [
                    np.take(arr, np.arange(idx), axis=axis),
                    np.take(arr, np.arange(idx + 1, arr.shape[axis]), axis=axis)
                ], axis=axis)

        self._K_stack = _del(self._K_stack)
        self._T_stack = _del(self._T_stack)
        self._T_c2w_stack = _del(self._T_c2w_stack)
        self._P_stack = _del(self._P_stack)
        self._D_stack = _del(self._D_stack)
        self._conv_point_cache = None
        self._depths_cache = None

        if self._F_matrix_cache is not None:
            temp = _del(self._F_matrix_cache, axis=0)
            self._F_matrix_cache = _del(temp, axis=1)

    # Main properties

    @synced_property
    def K(self) -> np.ndarray:
        """Returns stacked K matrices: shape (N, 3, 3)"""
        return read_only(self._K_stack)

    @synced_property
    def T(self) -> np.ndarray:
        """Returns stacked T matrices: shape (N, 4, 4)"""
        return read_only(self._T_stack)

    @synced_property
    def T_c2w(self) -> np.ndarray:
        """Returns stacked c2w matrices (N, 4, 4)."""
        return read_only(self._T_c2w_stack)

    @synced_property
    def P(self) -> np.ndarray:
        """Returns stacked P matrices (N, 3, 4)"""
        return read_only(self._P_stack)

    @synced_property
    def D(self) -> np.ndarray:
        """Returns stacked D vectors: shape (N, M)"""
        return read_only(self._D_stack)

    @synced_property
    def image_size(self) -> np.ndarray:
        """Returns the image resolutions of all cameras as an (N, 2) array."""
        return np.array([c.image_size for c in self._cameras], dtype=np.uint32)

    @synced_property
    def distortion_model(self) -> str:
        """
        Returns the distortion model of the cameras in the rig.
        Raises ValueError if cameras have mixed distortion models (not supported for vectorized rig operations).
        """
        # TODO: Maybe supporting mixed models could be good?

        if not self._cameras:
            return 'none'

        # Check first camera
        model = self._cameras[0].intrinsics.distortion_model

        models = {c.intrinsics.distortion_model for c in self._cameras}
        if len(models) > 1:
            raise ValueError(
                f"Rig contains mixed distortion models: {models}. "
                "Vectorized operations (project, triangulate) require a uniform model."
            )
        return model

    @mutates
    def _set_T(self, value: ArrayLike):
        """Set all camera transforms at once. Shape must be (N, 4, 4)."""
        arr = np.asarray(value, dtype=np.float64)
        if arr.shape != (len(self), 4, 4):
            raise ValueError(f"Expected shape ({len(self)}, 4, 4), got {arr.shape}")
        for i, cam in enumerate(self._cameras):
            cam.T = arr[i]
        self._ensure_synced()

    @mutates
    def _set_distortion_model(self, model: str):
        """Batch updates the distortion model for all cameras in the rig."""
        for cam in self._cameras:
            cam.intrinsics.distortion_model = model

        # Force cache update since D_stack size might change
        self._ensure_synced()

    # Derived properties

    @synced_property
    def F(self) -> Optional[np.ndarray]:
        """
        Returns cached tensor of Fundamental matrices (N, N, 3, 3),
        or computes it on demand if cache disabled.
        """

        if self._enable_F_cache:
            return read_only(self._F_matrix_cache)

        # If cache is disabled, users probably shouldn't be asking for the *whole* tensor...
        warnings.warn("Computing all F-matrices for a large rig: slow, and not cached.")
        return fundamental_matrix(
            K_pair=(self._K_stack[:, None], self._K_stack[None, :]),
            T_w2c_pair=(self._T_stack[:, None], self._T_stack[None, :])
        )

    # Rig exclusive properties

    @synced_property
    def names(self) -> Tuple[str, ...]:
        return tuple(c.name for c in self)

    @synced_property
    def cameras(self) -> Tuple['CameraModel', ...]:
        return tuple(self._cameras)

    @synced_property
    def centroid(self):
        return np.mean(self.centers, axis=0)

    @synced_property
    def is_convergent(self) -> bool:
        """Detects if the rig is inward-facing (convergent) or outward-facing (divergent)."""

        if len(self) <= 1:
            return True

        # Vector from each camera to intersection point
        to_focal = self.vectors_to(self.convergence_point, normalize=True)
        alignment = np.sum(self.forwards * to_focal, axis=1)

        # If focal point is behind cameras or the intersection is garbage, it's not convergent
        return float(np.mean(alignment)) > 0.5

    @synced_property
    def origin_type(self) -> str:
        """Returns the description of the world origin (e.g. 'convergence', 'camera:0')."""
        return self.metadata.get('origin', 'unknown')

    @synced_property
    def anchor_camera(self) -> Optional['CameraModel']:
        """
        Returns the camera acting as the world origin.
        """

        # Check metadata for explicit name
        origin_meta = self.metadata.get('origin', '')
        if isinstance(origin_meta, str) and origin_meta.startswith('camera:'):
            name = origin_meta.split(':', 1)[1]
            if name in self:
                return self[name]

        # Check for a single 'set' camera at identity
        # A camera is identity if it's at [0, 0, 0] and rotation is identity
        candidates = []
        for cam in self._cameras:
            if cam.extrinsics.is_set and np.allclose(cam.T, np.eye(4), atol=1e-5):
                candidates.append(cam)

        return candidates[0] if len(candidates) == 1 else None

    @synced_property
    def convergence_point(self) -> np.ndarray:
        """
        The 3D point in world space where the optical axes of the cameras best intersect.
        Represents the geometric 'centre of attention' of the rig.
        """
        self._ensure_synced()

        if self._conv_point_cache is not None:
            return self._conv_point_cache

        self._conv_point_cache = intersect_rays(self.centers, self.forwards)
        return self._conv_point_cache

    focal_point = convergence_point

    @synced_property
    def directionality(self) -> Tuple[np.ndarray, float]:
        """
        Computes the collective alignment of the rig's cameras.

        Returns:
            vector: The average forward unit vector (3,)
            score:  A float [0, 1] representing coherence.
                    1.0 = perfectly parallel, 0.0 = vectors cancel out (divergent or facing-in).
        """
        self._ensure_synced()

        if len(self) == 0:
            return np.array([0., 0., 1.]), 0.0

        # Average of all cameras' forward vectors
        avg_forward = self.forward
        strength = float(np.linalg.norm(avg_forward))

        if strength < 0.1:
            # Rig is highly divergent: fallback to first camera's direction
            return self.anchor_camera.T[:3, 2], 0.0

        return avg_forward / strength, strength

    @synced_property
    def depths(self) -> np.ndarray:

        if self.is_convergent:
            # Use the distance to the actual intersection point
            lookat = self.convergence_point
            dists = np.linalg.norm(self.centers - lookat, axis=1)
        else:
            # Divergent rig: intersection is meaningless
            # -> depth proportional to the rig's physical size
            centers = self.centers
            rig_diameter = np.max(np.linalg.norm(centers[:, None] - centers[None, :], axis=-1))
            dists = np.full(len(self), rig_diameter * 2.0)

        # 1 mm as the very minimum
        return np.maximum(dists, 1e-3)

    @synchronized
    def frustum_points(self, depth: Optional[Union[float, ArrayLike]] = None) -> np.ndarray:
        """
        Returns the 5 frustum points (top-left, top-right, bottom-left, bottom-right, apex) in world coordinates.
        Uses the estimated convergence depth for each camera if depth is not provided.

        Returns:
             frustums: (C, 5, 3)
        """

        if depth is None:
            depth = self.depths

        # Ensure depth is (C,)
        depth = np.asarray(depth)
        if depth.ndim == 0:
            depth = np.broadcast_to(depth, (len(self),))

        frustum_bases = self.unproject(self.image_corners[:, :4], depth[:, None], remove_distortion=False)
        return np.concatenate((frustum_bases, self.centers[:, None, :]), axis=1)

    # Plural accessors for clarity

    @synced_property
    def centers(self) -> np.ndarray:
        """Returns the stack of camera centers (C, 3)."""
        return self.T_c2w[..., :3, 3]

    positions = centres = centers

    @synced_property
    def forwards(self) -> np.ndarray:
        """Returns the stack of forward vectors (C, 3)."""
        return self.T[..., 2, :3]

    @synced_property
    def ups(self) -> np.ndarray:
        return -self.T[..., 1, :3]

    @synced_property
    def rights(self) -> np.ndarray:
        return self.T[..., 0, :3]

    @synchronized
    def vectors_to(self, target: ArrayLike, normalize: bool = False) -> np.ndarray:
        """Returns unit vectors from each camera toward a target (C, 3)."""
        return self._vector_to(target=target, source_override=self.centers, normalize=normalize)

    @synchronized
    def distances_to(self, target: ArrayLike) -> np.ndarray:
        """Returns the Euclidean distance from each camera to a target (C,)."""
        return self._distance_to(target=target, source_override=self.centers)

    # Repurposing / disabling singular versions

    pos = position = centre = center = centroid

    @synced_property
    def forward(self) -> np.ndarray:
        """The collective direction of the rig (3,)."""
        return np.mean(self.forwards, axis=0)

    @synced_property
    def vector_to(self, target: ArrayLike, normalize: bool = False) -> np.ndarray:
        """Returns the vector from the rig's centroid to the target (3,)."""
        return self._vector_to(target=target, source_override=self.centroid, normalize=normalize)

    @synced_property
    def distance_to(self, target: ArrayLike) -> float:
        """Returns the Euclidean distance from the rig's centroid to a target."""
        return self._distance_to(target=target, source_override=self.centroid)

    # Stats and metrics

    @synced_property
    def rms(self) -> Optional[float]:
        """
        Hierarchy:
        1. Global Rig RMS (Triangulation/BA error)
        2. Mean RMS of all individual cameras
        """
        # Try global first
        global_rms = self.stats.get('rms')
        if global_rms is not None:
            return float(global_rms)

        # Fallback: mean of all cameras
        if not self._cameras:
            return None

        cam_errors = [c.rms for c in self._cameras if c.rms is not None]
        return float(np.mean(cam_errors)) if cam_errors else None

    @mutates
    def _set_rms(self, value: Optional[float]):
        if value is not None:
            self.stats['rms'] = float(value)
        else:
            self.stats.pop('rms', None)

    @synced_property
    def mre(self) -> Optional[float]:
        """
        Hierarchy:
        1. Global Rig MRE (Triangulation/BA error)
        2. MRE of all individual cameras
        """
        # Try global first
        global_mre = self.stats.get('mre')
        if global_mre is not None:
            return float(global_mre)

        # Fallback: mean of all cameras
        if not self._cameras:
            return None

        mre_per_cam = [c.mre for c in self._cameras if c.mre is not None]
        return float(np.mean(mre_per_cam)) if mre_per_cam else None

    @mutates
    def _set_mre(self, value: Optional[float]):
        if value is not None:
            self.stats['mre'] = float(value)
        else:
            self.stats.pop('mre', None)

    @mutates
    def update_stats(
            self,
            global_metrics: Dict[str, Any],
            per_camera_metrics: Optional[Sequence[Dict[str, Any]]] = None
    ):
        """The central method to push calibration results into the rig."""
        # Update rig-level stats (triangulation error, global RMS, etc)

        # strip out arrays to keep stats serializable (scalars as Python numbers whatever the backend)
        clean_global = {k: v if isinstance(v, (str, dict)) else np.asarray(v).item() for k, v in global_metrics.items()
                        if isinstance(v, (str, dict)) or (v is not None and np.ndim(v) == 0)}
        self.stats.update(clean_global)

        if per_camera_metrics is not None:
            if len(per_camera_metrics) != len(self):
                raise ValueError("per_camera_metrics length mismatch.")

            for i, cam_stats in enumerate(per_camera_metrics):
                self._cameras[i].update_stats(cam_stats)

    @mutates
    def compute_metrics(
            self,
            points2d: ArrayLike,
            points3d: Optional[ArrayLike] = None,
            weights: Optional[ArrayLike] = None,
            visibility_mask: Optional[ArrayLike] = None,
            cameras: Optional[Union[Sequence[int], Sequence[str]]] = None,
            per_view: bool = False,
            per_point: bool = False,
            include_residuals: bool = False,
            commit: bool = True
    ) -> Dict[str, Union[float, np.ndarray]]:
        """
        Computes reprojection metrics.

        Args:
            points2d: Observed 2D points (C, N, 2)
            points3d: Optional 3D points (N, 3). If None, they are triangulated
            weights: Optional weights (C, N) used for triangulation (if needed)
            visibility_mask: Optional mask (C, N)
            cameras: Optional, subset of cameras to use
            per_view: If True, include per-view Euclidean RMS Error, and per-view Mean Reprojection Error in output
            per_point: If True, include per-point metrics in output
            include_residuals: If True, include signed residuals
            commit: If True, commit the stats to the internal stats dict

        Returns:
            Dictionary with 'rms' (Euclidean, also aliased to 'rms_euclidean'), 'mre',
            and optional per-point ('mre_per_point'), per-view ('rms_per_view', 'mre_per_view'), and residual values.
        """
        self._ensure_synced()

        points2d = np.asarray(points2d)

        if cameras is not None:
            subset_idx = self._resolve_subset_indices(cameras)
            cam_centres = self.centers[subset_idx]
        else:
            cam_centres = self.centers

        # Triangulate if no 3D points passed
        if points3d is None:
            points3d = self.triangulate(
                points2d=points2d,
                weights=weights,
                cameras=cameras
            )
        points3d = np.asarray(points3d)

        # Project 3D points to all cameras
        points2d_reprojected = self.project(points3d, cameras=cameras)

        metrics = reprojection_metrics(
            points_observed=points2d,
            points_reprojected=points2d_reprojected,
            visibility_mask=np.asarray(visibility_mask) if visibility_mask is not None else None,
            per_view_errors=per_view,
            per_point_errors=per_point,
            return_residuals=include_residuals,
            points3d=points3d,
            camera_centers=cam_centres,
            view_axis=0,  # Cameras are axis 0
        )

        metrics['points3d'] = points3d

        if commit:

            # Extract per-view RMS/MRE if available
            p_cam = None
            if 'rms_per_view' in metrics:
                p_cam = []
                rms_pv = metrics['rms_per_view']
                mre_pv = metrics.get('mre_per_view', [metrics['mre']] * len(self))
                for i in range(len(self)):
                    p_cam.append({'rms': float(rms_pv[i]), 'mre': float(mre_pv[i])})

            self.update_stats(metrics, per_camera_metrics=p_cam)

        return metrics

    # Full rig methods

    @mutates
    def uniformize_intrinsics(self, method: str = 'median') -> None:
        """
        Forces all cameras in the rig to share the same intrinsic parameters.
        Computes the aggregate (mean or median) of K and D across all cameras
        and applies this result to every camera.

        Args:
            method: 'median' (default) or 'mean'
        """

        if not self._cameras:
            return

        # Ensure models are compatible
        models = {c.intrinsics.distortion_model for c in self._cameras}
        if len(models) > 1:
            raise ValueError(f"Cannot uniformize intrinsics: Cameras have mixed distortion models: {models}.")

        self._ensure_synced()

        all_K = self._K_stack
        all_D = self._D_stack

        if method == 'median':
            new_K = np.median(all_K, axis=0)
            new_D = np.median(all_D, axis=0)
        elif method == 'mean':
            new_K = np.mean(all_K, axis=0)
            new_D = np.mean(all_D, axis=0)
        else:
            raise ValueError(f"Unknown method '{method}'. Use 'mean' or 'median'.")

        # Resolution: most frequent resolution
        res_counts = Counter([c.intrinsics.image_size for c in self._cameras])
        target_res = res_counts.most_common(1)[0][0]

        for cam in self._cameras:
            # Uniformize implies identical hardware obviously. If resolution mismatch then f will be wrong. Warn.
            if cam.intrinsics.image_size != target_res:
                warnings.warn(f"'{cam.name}' is {cam.intrinsics.image_size}, not {target_res}: f (px) may be wrong.")
            cam.intrinsics.K = new_K
            cam.intrinsics.D = new_D
            cam.intrinsics.image_size = target_res

        # force sync immediately
        self._ensure_synced()
        self.set_uncertainty(None)

    @synchronized
    def project(
            self,
            points3d: ArrayLike,
            cameras: Optional[Union[Sequence[int], Sequence[str]]] = None,
            apply_distortion: bool = True
    ) -> np.ndarray:
        """
        Projects world 3D points into all cameras.

        Args:
            points3d: Points in world coordinates (N, 3) or (P, N, 3) for temporal sequences
            cameras: Optional, subset of cameras to use

        Returns:
            points2d: Projected 2D points (C, N, 2) or (C, P, N, 2).
                      Invalid points (behind camera) are NaN.
        """
        self._ensure_synced()

        idx = self._resolve_subset_indices(cameras)

        points3d = np.asarray(points3d)
        model = self.distortion_model if apply_distortion else 'none'

        if points3d.ndim == 2:
            # (N, 3) -> (C, N, 2)
            return project_to_views(
                points3d,
                T_w2c=self._T_stack[idx],
                K=self._K_stack[idx],
                D=self._D_stack[idx],
                distortion_model=model
            )
        else:
            # (P, N, 3) -> (C, P, N, 2)
            return project_to_views_multi(
                points3d,
                T_w2c=self._T_stack[idx],
                K=self._K_stack[idx],
                D=self._D_stack[idx],
                distortion_model=model
            )

    @synchronized
    def blur(
            self,
            points3d: ArrayLike,
            cameras: Optional[Union[Sequence[int], Sequence[str]]] = None
    ) -> np.ndarray:
        """
        Expected defocus blur (Gaussian sigma, in px) of world points (..., 3) in each camera: (C, ...).
        NaN for cameras whose focus is not known, and for points behind them.
        """
        return np.stack([self._cameras[i].blur(points3d) for i in self._resolve_subset_indices(cameras)])

    @synchronized
    def triangulate(
            self,
            points2d: ArrayLike,
            weights: Optional[ArrayLike] = None,
            cameras: Optional[Union[Sequence[int], Sequence[str]]] = None,
            undistorted: bool = False,
            method: str = 'linear',
            use_blur: bool = False,
            return_covariance: bool = False,
            noise: Optional[float] = None
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Triangulates 3D points from 2D observations across all cameras.

        Args:
            points2d: 2D observations (C, N, 2), or (C, 2) for a single point.
                      Use NaN for missing observations.
            weights: Optional confidence weights (C, N), or (C,) for a single point
            cameras: Optional, subset of cameras to use (points2d and weights passed only for the subset)
            undistorted: If True, input is already undistorted pixels
            method: 'linear' (DLT, default), 'rays' (point closest to observation rays: for blobs, markers,
                    body parts) or 'reprojection' (least reprojection error: for sharp image features)
            use_blur: If True, cameras count less for the points that are out of their focus (multiplies 'weights', if
                    given). Cameras with unknown focus are not changed
            return_covariance: Also return the covariances of the points
            noise: Std dev of the observations (px per axis) where the weight is 1, for return_covariance.
                   Default: estimated from the reprojection errors of these points, or from those of the calibration
                   if there are too few points

        Returns:
            points3d: Triangulated 3D points in world coordinates (N, 3), or (3,) for a single point
            covariance: if return_covariance, (N, 3, 3), or (3, 3) for a single point
        """
        self._ensure_synced()

        idx = self._resolve_subset_indices(cameras)

        points2d = self._subset_views(np.asarray(points2d), idx, 'points2d')
        if weights is not None:
            weights = self._subset_views(np.asarray(weights), idx, 'weights')

        single_point = (points2d.ndim == 2)
        if single_point:
            points2d = points2d[:, None, :]
            if weights is not None and weights.ndim == 1:
                weights = weights[:, None]

        if undistorted:
            pts2d_norm = px_to_norm(points2d, self._K_stack[idx][:, None, :, :])
        else:
            pts2d_norm = undistort_to_norm(
                points_dist=points2d,
                K=self._K_stack[idx][:, None, :, :],  # (C, 1, 3, 3) for broadcasting
                D=self._D_stack[idx][:, None, :],  # (C, 1, D)
                distortion_model=self.distortion_model
            )

        K = self._K_stack[idx]

        def solve(w):
            return triangulate_norm(
                points_norm=pts2d_norm,
                T_w2c=self._T_stack[idx],
                weights=w,
                focal=np.stack([K[:, 0, 0], K[:, 1, 1]], axis=-1),
                method=method
            )

        points3d = solve(weights)

        # The blur depends on the distances of the points: found with a first triangulation
        if use_blur:
            cams = [self._cameras[i] for i in idx]
            if not any(cam.intrinsics.has_focus for cam in cams):
                raise ValueError("use_blur: the focus of the cameras is not known (found when calibrating the "
                                 "extrinsics from images of a board).")

            blur_w = np.stack([cam.intrinsics.blur_weights(cam.blur(points3d)) for cam in cams])
            weights = blur_w if weights is None else weights * blur_w
            points3d = solve(weights)

        if not return_covariance:
            return points3d[0] if single_point else points3d

        seen = np.where(np.isfinite(pts2d_norm).all(axis=-1), 1.0 if weights is None else weights, 0.0)
        if noise is None:
            uv = self.project(points3d.reshape(-1, 3), cameras=idx, apply_distortion=not undistorted)
            noise = pixel_noise(points2d.reshape(uv.shape) - uv, seen.reshape(uv.shape[:2]))

        cov = self.point_covariance(points3d, weights=seen, cameras=idx, noise=noise, method=method)

        return (points3d[0], cov[0]) if single_point else (points3d, cov)

    @synchronized
    def point_covariance(
            self,
            points3d: ArrayLike,
            weights: Optional[ArrayLike] = None,
            cameras: Optional[Union[Sequence[int], Sequence[str]]] = None,
            noise: Optional[float] = None,
            method: str = 'linear'
    ) -> np.ndarray:
        """
        Uncertainty of triangulated 3D points, from the noise of their observations and from the uncertainty of the
        calibration.

        This is the uncertainty relative to the rest of the scene: errors of the calibration that move, rotate or scale
        the whole scene are left out (except if the world is that of known points). Systematic errors (wrong lens
        model, wrong board size, wrong 2D points) are not known, so not included.

        Args:
            points3d: World points (..., 3)
            weights: Optional weights of the observations (C, ...), taken as noise / std dev: 0 or NaN where not seen.
                     Default: 1 in all the images that the points fall in
            cameras: Optional, subset of cameras (weights passed only for the subset)
            noise: Std dev of observations with a weight of 1 (px per axis). Default: that of the calibration
            method: Triangulation method ('linear', 'rays' or 'reprojection')

        Returns:
            Covariances (..., 3, 3), in world units squared. NaN for points seen by fewer than 2 cameras
        """
        self._ensure_synced()

        idx = self._resolve_subset_indices(cameras)
        shape = np.shape(points3d)[:-1]
        X = np.asarray(points3d, dtype=np.float64).reshape(-1, 3)

        if weights is None:
            uv = np.asarray(self.project(X, cameras=idx))
            size = np.array([self._cameras[i].image_size for i in idx])[:, None, :]
            w = ((uv >= 0) & (uv < size)).all(axis=-1).astype(np.float64)
        else:
            w = np.nan_to_num(np.asarray(self._subset_views(np.asarray(weights), idx, 'weights'), dtype=np.float64))
            w = w.reshape(len(idx), -1)

        if noise is None:
            if self.rms is None or not np.isfinite(self.rms):
                raise ValueError("The noise of the observations is not known (no calibration errors in this rig): "
                                 "pass 'noise'.")
            noise = self.rms / np.sqrt(2)

        factor = self.uncertainty_factor(idx)
        if factor is None:
            warnings.warn("Calibration uncertainty not known: only observation noise is included.")

        cov = point_covariance(
            X, self._T_stack[idx], self._K_stack[idx], self._D_stack[idx], self.distortion_model,
            weights=w, noise=noise, factor=factor, method=method
        )

        return cov.reshape(shape + (3, 3))

    def uncertainty_factor(
            self,
            cameras: Optional[Union[Sequence[int], Sequence[str]]] = None
    ) -> Optional[np.ndarray]:
        """
        Uncertainty of the cameras, as L (C, n, r): their joint covariance is L @ L.T, with L reshaped to (C * n, r).
        None if not known for all of them.
        """

        stored = self.stats.get('uncertainty')
        names = [self._cameras[i].name for i in self._resolve_subset_indices(cameras)]
        if stored is None or not set(names) <= set(stored['cameras']):
            return None

        L = np.asarray(stored['factor'], dtype=np.float64)
        L = L.reshape(len(stored['cameras']), -1, L.shape[-1])

        return L[[stored['cameras'].index(n) for n in names]]

    @mutates
    def set_uncertainty(self, covariance: Optional[ArrayLike], points3d: Optional[ArrayLike] = None):
        """
        Stores the uncertainty of the cameras, to estimate that of triangulated points.

        Args:
            covariance: Covariance of the parameters of all the cameras (C * n, C * n), or None if unknown.
                        (n parameters per camera: rotation, translation (in the camera's frame), fx, fy, cx, cy, distortion)
            points3d: Points of the scene (N, 3). If given, errors that only move, rotate or scale the whole scene are ignored.
        """
        self._ensure_synced()

        self.stats.pop('uncertainty', None)
        if covariance is None or not np.isfinite(covariance).all():
            return

        L = covariance_factor(
            covariance=covariance,
            T_w2c=self._T_stack,
            K=self._K_stack,
            D=self._D_stack,
            distortion_model=self.distortion_model,
            points3d=points3d
        )

        self.stats['uncertainty'] = {
            'cameras': list(self.names),
            'factor': L.tolist()
        }

    @synchronized
    def undistort(
            self,
            points2d: ArrayLike,
            cameras: Optional[Union[Sequence[int], Sequence[str]]] = None,
    ) -> np.ndarray:
        """
        Removes lens distortion from 2D points for all cameras.

        Args:
            points2d: Distorted 2D points (C, ..., 2)
            cameras: Optional, subset of cameras to use

        Returns:
            Undistorted 2D points (C, ..., 2)
        """
        self._ensure_synced()

        idx = self._resolve_subset_indices(cameras)

        return undistort_points(
            points_dist=np.asarray(points2d),
            K=self._K_stack[idx],
            D=self._D_stack[idx],
            distortion_model=self.distortion_model
        )

    @synchronized
    def raycast(
            self,
            points2d: ArrayLike,
            cameras: Optional[Union[Sequence[int], Sequence[str]]] = None,
            remove_distortion: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Converts 2D pixel coordinates into 3D rays in world coordinates for all cameras.

        Args:
            points2d: 2D points per camera (C, N, 2)
            cameras: Optional, subset of cameras to use
            remove_distortion: If False, assumes points2d are already undistorted (linear)

        Returns:
            origins: (C, 3)
            directions: (C, N, 3), NaN where the lens model can't be inverted
        """
        self._ensure_synced()

        idx = self._resolve_subset_indices(cameras)
        T_subset = self._T_stack[idx]
        K_subset = self._K_stack[idx]

        points2d = np.asarray(points2d)

        if remove_distortion:
            ray_dirs_cam = norm_to_ray(
                undistort_to_norm(
                    points2d,
                    K_subset,
                    self._D_stack[idx],
                    self.distortion_model
                )
            )  # (C, N, 3)
        else:
            ray_dirs_cam = px_to_ray(points2d, K_subset)

        # Transform directions to world frame
        R_w2c = T_subset[:, :3, :3]  # (C, 3, 3)
        ray_dirs_world = np.einsum('cji, ckj -> cki', R_w2c, ray_dirs_cam)

        # Camera centers in world coordinates
        origins = self.centers[idx]  # (C, 3)

        return origins, ray_dirs_world

    @synchronized
    def F_between(
            self,
            cam_a: Union[int, str],
            cam_b: Union[int, str]
    ) -> np.ndarray:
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
    def intersect_rays(
            self,
            points2d: ArrayLike,
            cameras: Optional[Union[Sequence[int], Sequence[str]]] = None
    ) -> np.ndarray:
        """
        Finds the 3D point that minimizes the sum of squared distances to rays from all cameras.
        Useful for single-point triangulation from multiple views.

        Args:
            points2d: Single 2D observation per camera (C, 2)
            cameras: Optional, subset of cameras to use

        Returns:
            point3d: The optimal intersection point (3,)
        """
        self._ensure_synced()

        points2d = np.asarray(points2d)

        # Get rays
        origins, directions = self.raycast(
            points2d=points2d[:, None, :],  # (C, 1, 2) -> origins (C, 3), dirs (C, 1, 3)
            cameras=cameras
        )
        directions = directions[:, 0, :]  # (C, 3)

        return intersect_rays(origins, directions)

    @synchronized
    def project_object(
            self,
            object_points3d: ArrayLike,
            T_o2w: ArrayLike,
            cameras: Optional[Union[Sequence[int], Sequence[str]]] = None,
    ) -> np.ndarray:
        """
        Projects object points through object poses into all cameras.

        Args:
            object_points3d: 3D points in object coordinates (N, 3)
            T_o2w: Object-to-world transforms (P, 4, 4) for P poses
            cameras: Optional, subset of cameras to use

        Returns:
            points2d: Projected 2D points (C, P, N, 2)
        """
        self._ensure_synced()

        idx = self._resolve_subset_indices(cameras)

        return project_object_to_views(
            object_points=np.asarray(object_points3d),
            T_w2c=self._T_stack[idx],
            T_o2w=np.asarray(T_o2w),
            K=self._K_stack[idx],
            D=self._D_stack[idx],
            distortion_model=self.distortion_model
        )

    @synchronized
    def unproject(
            self,
            points2d: ArrayLike,
            depth: Union[float, ArrayLike],
            cameras: Optional[Union[Sequence[int], Sequence[str]]] = None,
            remove_distortion: bool = True
    ) -> np.ndarray:
        """
        Back-projects 2D points from all cameras into 3D world coordinates at given depths.

        Args:
            points2d: 2D points per camera (C, N, 2)
            depth: Depth values: scalar, or (C, N), or (C,) per camera
            cameras: Optional, subset of cameras to use
            remove_distortion: If False, assumes points2d are already undistorted (linear)

        Returns:
            points3d: 3D points in world coordinates (C, N, 3)
        """
        self._ensure_synced()

        idx = self._resolve_subset_indices(cameras)

        D_eff = self._D_stack[idx] if remove_distortion else None

        return unproject(
            points_px=np.asarray(points2d),
            depth=depth,
            K=self._K_stack[idx],
            T_c2w=invert_transform(self._T_stack[idx]),
            D=D_eff,
            distortion_model=self.distortion_model
        )

    @mutates
    def set_working_volume(
            self,
            points2d: Optional[ArrayLike] = None,
            points3d: Optional[ArrayLike] = None,
            weights: Optional[ArrayLike] = None,
            errors: Optional[ArrayLike] = None,
            error_threshold: float = 2.0,
            method: str = 'iqr',
            percentile: float = 1.0,
            iqr_factor: float = 1.5,
            padding: float = 0.05,
            max_uncertainty: Optional[float] = None
    ):
        """
        Computes and stores the working volume (convex hull) to the rig metadata.
        Filters outliers based on reprojection error, uncertainty (if points2d are given) and statistical distribution.

        Args:
            points2d: Optional 2D observations (C, N, 2), NaN where not seen
            points3d: Optional 3D points (N, 3). If not provided, points2d are triangulated
            weights: Optional weights for triangulation
            errors: Optional error values to use in statistical estimation (otherwise computed, provided points are passed)
            error_threshold: Max reprojection error (pixels) for a point to be included
            method: Statistical method ('iqr' or 'percentile') to clip spatial outliers
            percentile: Percentile to clip (used for 'percentile' method)
            iqr_factor: Multiplier for IQR (used for 'iqr' method)
            max_uncertainty: Largest std dev of a point to be included, in its worst direction (world units).
                             Default: points whose std dev is an outlier (with 'method') are left out
        """

        self._ensure_synced()

        if points3d is not None:
            p3d = np.asarray(points3d)
        elif points2d is not None:
            p3d = self.triangulate(points2d, weights=weights)
        else:
            raise ValueError("Must provide either points3d or points2d.")

        if errors is not None:
            errs = np.asarray(errors)
        elif points2d is not None:
            # quick metric calc without commit
            metrics = self.compute_metrics(points2d, p3d, per_point=True, commit=False)
            errs = metrics['mre_per_point']
        else:
            errs = None

        std = None
        if points2d is not None:
            X = np.asarray(p3d).reshape(-1, 3)
            uv = np.asarray(points2d).reshape(len(self), -1, 2)

            w = np.where(np.isfinite(uv).all(axis=-1), 1.0 if weights is None else np.reshape(weights, uv.shape[:2]), 0.0)
            noise = pixel_noise(uv - self.project(X), w)

            if noise is not None or self.rms is not None:
                std = largest_std(self.point_covariance(X, weights=w, noise=noise))

        vertices, hull_eqs, aabb, uncertainty = estimate_volume(
            points3d=p3d,
            errors=errs,
            error_threshold=error_threshold,
            method=method,
            percentile=percentile,
            iqr_factor=iqr_factor,
            padding=padding,
            uncertainty=std,
            max_uncertainty=max_uncertainty
        )

        self.metadata['working_volume'] = {
            'threshold': float(error_threshold),
            'method': method,
            'padding': float(padding)
        }

        if uncertainty is not None:
            self.metadata['working_volume']['uncertainty'] = uncertainty
        if vertices is not None:
            self.metadata['working_volume']['vertices'] = vertices.tolist()
        if hull_eqs is not None:
            self.metadata['working_volume']['hull_equations'] = hull_eqs.tolist()
        if aabb:
            self.metadata['working_volume']['aabb'] = aabb

        self._touch()

    @synchronized
    def is_inside_volume(self, points3d: ArrayLike) -> np.ndarray:
        """
        Checks if points are inside the working volume.
        Uses convex hull if available, falls back to AABB, then defaults to True.
        """

        points3d = np.asarray(points3d)

        wv = self.metadata.get('working_volume', None)
        if not wv:
            return np.ones(points3d.shape[:-1], dtype=bool)

        # Fast pass: AABB check
        aabb = wv.get('aabb')
        mask_aabb = None
        if aabb:
            x, y, z = points3d[..., 0], points3d[..., 1], points3d[..., 2]
            mask_aabb = (x >= aabb['x'][0]) & (x <= aabb['x'][1]) & \
                        (y >= aabb['y'][0]) & (y <= aabb['y'][1]) & \
                        (z >= aabb['z'][0]) & (z <= aabb['z'][1])

            hull_eqs = wv.get('hull_equations')
            if hull_eqs is None:
                return mask_aabb

        # Precise pass: convex hull equations
        hull = np.asarray(wv['hull_equations'], dtype=np.float64)
        mask_hull = check_hull_inclusion(points3d, hull)

        if mask_aabb is not None:
            return mask_aabb & mask_hull

        return mask_hull

    @synchronized
    def rig_bounds(self, padding: float = 0.0) -> Dict[str, Tuple[float, float]]:
        """
        Computes the AABB encompassing all camera centers.

        Args:
            padding: Fractional padding to add (e.g. 0.1 for 10% expansion)

        Returns:
            Dict with 'x', 'y', 'z' tuples (min, max)
        """
        if not self._cameras:
            return {'x': (0.0, 0.0), 'y': (0.0, 0.0), 'z': (0.0, 0.0)}

        centers = self.centers
        min_v = np.min(centers, axis=0)
        max_v = np.max(centers, axis=0)

        bounds = {
            'x': (float(min_v[0]), float(max_v[0])),
            'y': (float(min_v[1]), float(max_v[1])),
            'z': (float(min_v[2]), float(max_v[2]))
        }
        return self._volume_padding(bounds, padding)

    @synchronized
    def subject_bounds(self,
            points3d: Optional[ArrayLike] = None,
            padding: float = 0.0
        ) -> Dict[str, Tuple[float, float]]:
        """
        Returns the AABB of the subject/scene content.

        Priority:
            1. The rig's working volume (calibrated space) if it exists
            2. Bounding box of provided 'points3d'
            3. Geometric fallback (convergence point or forward-projected centers)

        Args:
            points3d: Optional, points to use in case the working volume is not set
            padding: Fractional padding to add to the volume
        """

        aabb = self.metadata.get('working_volume', {}).get('aabb')
        if aabb:
            return self._volume_padding(aabb, padding)

        self._ensure_synced()

        if points3d is not None:
            p3d = np.asarray(points3d)
            valid = np.all(np.isfinite(p3d), axis=1)
            if np.any(valid):
                p3d = p3d[valid]
                min_v = np.min(p3d, axis=0)
                max_v = np.max(p3d, axis=0)
                bounds = {
                    'x': (float(min_v[0]), float(max_v[0])),
                    'y': (float(min_v[1]), float(max_v[1])),
                    'z': (float(min_v[2]), float(max_v[2]))
                }
                return self._volume_padding(bounds, padding)

        # Geometric fallback
        if self.is_convergent:
            # small box around convergence point
            c = self.convergence_point
            # estimate size based on camera distance
            avg_dist = np.mean(self.depths)
            size = avg_dist * 0.2  # arbitrary 20% of depth
            min_v = c - size
            max_v = c + size

        else:
            # Divergent: project from cameras
            p3d = self.centers + (self.forwards * self.depths[:, None])
            min_v = np.nanmin(p3d, axis=0)
            max_v = np.nanmax(p3d, axis=0)

        bounds = {
            'x': (float(min_v[0]), float(max_v[0])),
            'y': (float(min_v[1]), float(max_v[1])),
            'z': (float(min_v[2]), float(max_v[2]))
        }
        return self._volume_padding(bounds, padding)

    @synchronized
    def scene_bounds(
            self,
            points3d: Optional[ArrayLike] = None,
            padding: float = 0.0
        ) -> Dict[str, Tuple[float, float]]:
        """
        Convenience method: Bounding box of the full scene (union of rig volume and working volume).

        Args:
            points3d: Optional. Passed down to subject_bounds in case the working volume is not set
            padding: Fractional padding to add to the volume

        Returns:
            Dict with 'x', 'y', 'z' tuples (min, max)
        """
        self._ensure_synced()

        rb = self.rig_bounds(padding=0.0)
        sb = self.subject_bounds(points3d=points3d, padding=0.0)

        union_bounds = {}
        for axis in ['x', 'y', 'z']:
            low = min(rb[axis][0], sb[axis][0])
            high = max(rb[axis][1], sb[axis][1])
            union_bounds[axis] = (low, high)

        return self._volume_padding(union_bounds, padding)

    # Translation/rotation

    @mutates
    def translate(self, translation: ArrayLike, relative: bool = False, local: bool = False):
        """
        Moves the entire rig rigidly.

        Args:
            translation: (3,) vector representing the movement or new position
            relative: If True, adds to the current position. If False, moves the
                     rig center to the target coordinate.
            local: If True, applies translation in the rig's local coordinate system
                   (based on average orientation). Only valid if relative=True.
        """
        self._ensure_synced()

        v = np.asarray(translation, dtype=np.float64).flatten()

        if not relative:
            current_center = np.mean(self.centers, axis=0)
            v = v - current_center

        if local:
            # Use the Rig's average world-to-camera rotation for 'local'
            # TODO: This will be crap in divergent rigs
            avg_R_w2c = np.mean(self.T[:, :3, :3], axis=0)
            v = avg_R_w2c.T @ v

        M = np.eye(4, dtype=np.float64)
        M[:3, 3] = v
        self.transform(M)

    @mutates
    def rotate(self, rotation: ArrayLike, pivot: Optional[ArrayLike] = None):
        """
        Rotates the entire rig rigidly around a pivot point.

        Args:
            rotation: The rotation to apply. Can be a 3x3 rotation matrix
                     or a 3-element rotation vector (axis-angle)
            pivot: Optional pivot point. Defaults to the Rig's convergence point.
        """
        self._ensure_synced()

        if pivot is None:
            pivot = self.convergence_point

        r_arr = np.asarray(rotation, dtype=np.float64)
        R = rotation_matrix(r_arr) if r_arr.size == 3 else r_arr

        # M = T(pivot) @ R @ T(-pivot)
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = R
        M[:3, 3] = pivot - R @ pivot
        self.transform(M)

    @mutates
    def transform(self, matrix: ArrayLike) -> None:
        """
        Applies a rigid transformation to the entire rig in-place.

        Args:
            matrix: 4x4 Homogeneous transformation matrix (XP array)
        """
        self._ensure_synced()

        M = np.asarray(matrix, dtype=np.float64)

        # Vectorized update of the internal stack
        # T_new = T_old @ M
        self._ensure_synced()
        self._T_stack = self._T_stack @ M

        # Update individual camera objects to keep them in sync
        for cam in self._cameras:
            cam.extrinsics.transform(M)

        # Update spatial metadata if it exists
        if 'working_volume' in self.metadata:
            self._transform_working_volume(invert_transform(M))

        self._conv_point_cache = None
        self._depths_cache = None

    @mutates
    def orient_cameras(self, target: ArrayLike, up: ArrayLike = (0, 0, 1)):
        """
        Non-rigidly forces every camera in the rig to face a common target point.

        Unlike `reorient`, this changes the relative angles between cameras
        so that every individual optical axis converges on the target.

        Args:
            target: The world-space point every camera should look at (3,)
            up: The world-space "up" vector for camera orientation (3,)
        """
        self._ensure_synced()

        new_T_stack = lookat_matrix(eye=self.centers, target=target, up=up)

        # Update individual objects (to keep them in sync)
        for i, cam in enumerate(self._cameras):
            cam.extrinsics.T = new_T_stack[i]

        # Invalidate Rig-level geometry caches
        self._conv_point_cache = None
        self._depths_cache = None

    @synchronized
    def align_rig(
            self,
            other_rig: 'CameraRig',
            points2d: ArrayLike,
            points2d_other: ArrayLike,
            weights: Optional[ArrayLike] = None,
            weights_other: Optional[ArrayLike] = None
    ) -> 'CameraRig':
        """
        Returns a new rig which is a copy of 'target_rig' aligned to 'self'.

        It triangulates common points in both rigs to find the transformation
        (target_world -> self_world) and applies it to the new rig.

        Args:
            other_rig: The rig to be aligned (the "moving" rig)
            points2d: Observations in 'self' (the "reference" rig)
            points2d_other: Observations in the other rig
            weights: Optional weights for triangulation in reference rig
            weights_other: Optional weights for triangulation in the other rig

        Returns:
            aligned_rig: A new CameraRig instance (copy of target_rig, transformed).
        """

        # Reconstruct scene in both coordinate systems
        P_ref = self.triangulate(points2d, weights=weights)  # 'self' world coordinates
        P_other = other_rig.triangulate(points2d_other, weights=weights_other)  # 'other' world coordinates

        # We need points that successfully triangulated in *both* rigs
        valid_both = np.all(np.isfinite(P_ref), axis=-1) & np.all(np.isfinite(P_other), axis=-1)

        if np.sum(valid_both.astype(np.float32)) < 3:
            raise ValueError("Not enough common valid 3D points to align rigs.")

        R_align, t_align = align_rigid(P_other[valid_both], P_ref[valid_both])

        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = R_align
        M[:3, 3] = t_align

        aligned_rig = other_rig.copy()
        aligned_rig.transform(invert_transform(M))  # Transform rig via inverse of coordinate transform
        return aligned_rig

    @mutates
    def set_origin(
            self,
            target: Optional[Union[str, int, 'CameraModel', Sequence[float]]] = None,
            return_transform: bool = False
    ) -> Optional[np.ndarray]:
        """
        Moves the current rig's world origin (0, 0, 0) to a specific target.

        Args:
            target: Optional. If not passed, the intersection of all optical axes (convergence point) is used
                if the rig is convergent. Otherwise, the centroid of the rig is used.

                If specified, it accepts:
                    - Name (str) or index (int) of a camera in the rig. That camera becomes (0, 0, 0) and the
                        world is aligned with its local axes.
                    - CameraModel: A camera to become the origin (it doesn't necessarily have to be part of the rig).
                        The world origin is also aligned with this camera's local axes.
                    - Sequence[float]: A (3,) vector to become the new origin (keeping rotation)

            return_transform: If True, returns the 4x4 matrix 'T_old2new' that maps points from the old
                coordinate system to the new one.
        """
        self._ensure_synced()

        # Case A: Scene center
        if target is None:
            if self.is_convergent:
                # Puts (0, 0, 0) where the cameras are looking
                center = self.convergence_point
            else:
                # Divergent/360 Rig: Puts (0, 0, 0) in the middle of the camera ring
                center = np.mean(self.centers, axis=0)

            M = np.eye(4, dtype=np.float64)
            M[:3, 3] = -center
            orig_desc = 'convergence' if self.is_convergent else 'centroid'

        # Case B: Specific camera (by object, name, or index)
        elif isinstance(target, (str, int, CameraModel)):

            if isinstance(target, CameraModel):
                cam_target = target
                # If the camera is part of the rig already, use its name. If not part of the rig, it is just a coord.
                orig_desc = f"camera:{cam_target.name}" if cam_target in self else 'manual_offset'
            else:
                idx = self._resolve_idx(target)
                cam_target = self._cameras[idx]
                orig_desc = f"camera:{cam_target.name}"

            M = cam_target.T

        # Case C: Custom coordinate
        elif len(target) == 3:
            vec = np.asarray(target, dtype=np.float64)
            M = np.eye(4, dtype=np.float64)
            M[:3, 3] = -vec
            orig_desc = 'manual_offset'

        else:
            raise ValueError(f"Unknown target: {target}")

        T_old2new = M
        self.transform(invert_transform(M))

        self.metadata['origin'] = orig_desc
        axes = systems_axes_desc.get(self.metadata.get('coordinate_system', 'lucida'), 'unknown')

        if isinstance(target, (str, int, CameraModel)):
            self.metadata['axes'] = axes
        else:
            self.metadata.setdefault('axes', axes)    # only moved

        return T_old2new if return_transform else None

    @mutates
    def level(
            self,
            points3d: Optional[ArrayLike] = None,
            max_roll: float = 5.0,
            invert: bool = False
    ) -> Optional[np.ndarray]:
        """
        Roughly levels the world: Z up, and floor at Z = 0 if points are given.

        This assumes that cameras are panned and tilted but mostly not rolled, so 'up' is the direction
        most perpendicular to image axes. Note: 2 cameras always agree, a roll can only be noticed with 3+.

        Args:
            points3d: Optional, points of the scene (..., 3). The floor is their 1st percentile in height
            max_roll: Largest roll of a camera relative to the common horizon (degrees)
            invert: Swap up and down, for cameras that all look straight up at the scene, or are mounted upside down

        Returns:
            T_old2new (4, 4), that maps points from the old coordinate system to the new one.
            None (and the rig is left unchanged) if no common horizon was found
        """
        self._ensure_synced()

        rights = np.asarray(self.rights, dtype=np.float64)
        eigvals, eigvecs = np.linalg.eigh(rights.T @ rights / len(self))
        up = eigvecs[:, 0]

        spread = np.degrees(np.arcsin(np.sqrt(np.clip(eigvals[1], 0.0, 1.0))))
        if spread < 5.0:
            warnings.warn("Rig not levelled: the cameras' horizontal axes are nearly parallel.")
            return None

        roll = np.degrees(np.arcsin(np.clip(np.abs(rights @ up), 0.0, 1.0))).max()
        if roll > max_roll:
            warnings.warn(f"Rig not levelled: cameras rolled by up to {roll:.1f} deg.")
            return None

        points = np.empty((0, 3)) if points3d is None else np.asarray(points3d, dtype=np.float64).reshape(-1, 3)
        points = points[np.isfinite(points).all(axis=-1)]

        # If all cameras look straight up or down, we assume they are above the scene
        side = float(np.mean(self.ups @ up))
        if abs(side) < 0.1:
            scene = np.median(points, axis=0) if len(points) else self.convergence_point
            side = float((self.centroid - scene) @ up)

        up = up if (side >= 0) != invert else -up

        # Keep the heading: new X is the old one but horizontal (or the old Z if X was vertical)
        x = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        x = x - (x @ up) * up
        x /= np.linalg.norm(x)

        T_old2new = np.eye(4, dtype=np.float64)
        T_old2new[:3, :3] = np.stack([x, np.cross(up, x), up])
        if len(points):
            T_old2new[2, 3] = -np.percentile(points @ up, 1)

        self.transform(invert_transform(T_old2new))

        self.metadata['origin'] = 'level'
        self.metadata['axes'] = LEVEL_AXES

        return T_old2new

    @mutates
    def reorient(self, direction: ArrayLike, up: ArrayLike = (0, 0, 1)):
        """
        Rigidly rotates the entire rig to face a specific target direction.

        The rig rotates as a single block around its centre of gravity. The
        average optical axis of all cameras will align with the target direction.

        Args:
            direction: The world-space vector the rig should face (3,)
            up: The world-space "up" vector to resolve rig roll (3,)
        """
        self._ensure_synced()

        direction = np.asarray(direction, dtype=np.float64)
        pivot = np.mean(self.centers, axis=0)

        current_fwd_vec, strength = self.directionality
        if strength > 0.3:
            # Rig has a clear collective direction
            current_fwd = current_fwd_vec
        else:
            # Rig is either divergent / or symmetrical
            current_fwd = self.anchor_camera.center - pivot

        desired_fwd = direction / (np.linalg.norm(direction) + 1e-9)

        R_start = lookat_matrix(eye=pivot, target=pivot + current_fwd, up=up)[:3, :3]
        R_end = lookat_matrix(eye=pivot, target=pivot + desired_fwd, up=up)[:3, :3]

        R_delta = R_end @ R_start.T
        self.rotate(R_delta, pivot=pivot)

    # Coord changes

    @synchronized
    def to_coordinate_system(self, target: CoordinateSystem) -> 'CameraRig':
        """
        Returns a new CameraRig with all cameras converted to the target coordinate system.

        Args:
            target: The target coordinate system (e.g., 'opencv', 'opengl', 'nerf')

        Returns:
            A new CameraRig instance in the target coordinate system
        """

        T_stack_new = self._matrix_to_system(self.T, target)

        new_cameras = []

        axis_desc = systems_axes_desc.get(cast(CoordinateSystem, target.lower()), 'unknown')

        for i, cam in enumerate(self._cameras):

            cam_meta = cam.metadata.copy()
            cam_meta['coordinate_system'] = target
            cam_meta['axes'] = axis_desc

            new_cam = CameraModel(
                intrinsics=cam.intrinsics.copy(),
                extrinsics=Extrinsics(T=T_stack_new[i]),
                name=cam.name,
                metadata=cam_meta
            )
            new_cameras.append(new_cam)

        rig_meta = self.metadata.copy()
        rig_meta['coordinate_system'] = target
        rig_meta['axes'] = axis_desc

        return CameraRig(cameras=new_cameras, metadata=rig_meta)

    @classmethod
    def from_coordinate_system(
            cls,
            T: ArrayLike,
            intrinsics: Union[Intrinsics, Sequence[Intrinsics]],
            source: CoordinateSystem,
            convention: ExtrinsicsConvention = 'w2c',
            names: Optional[Sequence[str]] = None
    ) -> 'CameraRig':
        """
        Creates a CameraRig from a stack of matrices in a specific coordinate system.

        Args:
            T: A (N, 4, 4) stack of matrices in the 'source' coordinate system
            intrinsics: Either a single Intrinsics object shared by all cameras,
                        or a sequence of Intrinsics objects of length N
            source: The coordinate system of the input matrices (e.g., 'nerf', 'blender')
            convention: Whether input T is 'w2c' (default) or 'c2w'
            names: Optional list of names for the cameras

         Returns:
            A new CameraRig instance
        """

        T_internal_stack = cls._matrix_from_system(T, source, convention)
        C = T_internal_stack.shape[0]

        # Intrinsics
        if isinstance(intrinsics, Sequence) and not isinstance(intrinsics, Intrinsics):
            if len(intrinsics) != C:
                raise ValueError(
                    f"Length of intrinsics list ({len(intrinsics)}) must match number of transforms ({C}).")
            intrin_list = list(intrinsics)
        else:
            # Single object shared (copy it for safety so they can diverge later if needed)
            intrin_list = [intrinsics.copy() for _ in range(C)]

        # Handle Names
        if names is None:
            names = [f"camera_{i}" for i in range(C)]
        elif len(names) != C:
            raise ValueError(f"Length of names list ({len(names)}) must match number of transforms ({C}).")

        # Create Models
        cameras = []
        for i in range(C):
            cam = CameraModel(
                intrinsics=intrin_list[i],
                extrinsics=Extrinsics(T=T_internal_stack[i]),
                name=names[i]
            )
            cameras.append(cam)

        return cls(cameras=cameras)

    @mutates
    def update_from(self, other: 'CameraRig'):
        """
        Takes the calibration of the cameras that are also in 'other' (same names).
        (remaining cameras lose their poses)
        """
        common = [cam for cam in other if cam.name in self]

        for cam in common:
            if tuple(cam.image_size) != tuple(self[cam.name].image_size):
                raise ValueError(f"'{cam.name}': image sizes differ ({cam.image_size} and {self[cam.name].image_size}).")

        has_poses = any(cam.extrinsics.is_set for cam in common)
        if has_poses:
            for cam in self._cameras:
                cam.extrinsics = Extrinsics()

        for cam in common:
            self[cam.name].intrinsics = cam.intrinsics.copy()
            if has_poses:
                self[cam.name].extrinsics = cam.extrinsics.copy()

        self.metadata.update(other.metadata)

    # (De)serialisation and copy

    @synchronized
    def to_dict(self) -> dict:
        self._ensure_synced()

        data = {'cameras': [cam.to_dict() for cam in self._cameras]}

        if self.metadata:
            data['metadata'] = self.metadata

        if self.stats:
            data['stats'] = self.stats

        return data

    @classmethod
    def from_dict(cls, data: dict) -> 'CameraRig':
        cams = []

        for c_data in data.get('cameras', []):
            cams.append(CameraModel.from_dict(c_data))

        return cls(
            cameras=cams,
            metadata=data.get('metadata', {}),
            stats=data.get('stats', {})
        )

    @synchronized
    def copy(self) -> 'CameraRig':
        """Returns a deep copy of the camera rig."""
        self._ensure_synced()
        new_cams = [cam.copy() for cam in self._cameras]
        return CameraRig(new_cams, metadata=self.metadata.copy(), stats=self.stats.copy())