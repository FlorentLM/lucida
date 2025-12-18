from dataclasses import dataclass, field
from typing import Tuple, Dict, List, Any, Union, Sequence, Optional, Iterator, Literal, cast
import warnings
from collections import Counter

from lucida.core.mixins import CameraMixin, Versioned, mutates, synchronized, IOMixin
from lucida.geometry.backend import xp, xp_float, set_at, ArrayLike
from lucida.core.camera_model import CameraModel
from lucida.core.extrinsics import Extrinsics
from lucida.core.intrinsics import Intrinsics
from lucida.core.commons import ExtrinsicsConvention, CoordinateSystem, systems_axes_desc
from lucida.geometry import (invert_transform, unproject, undistort, pixels_to_rays, fundamental_matrix,
                             project_to_cameras, project_to_cameras_multi, project_object_to_cameras,
                             triangulate, reprojection_metrics, intersect_rays, compute_bounds, align_rigid,
                             lookat_matrix, rotation_matrix)


@dataclass
class CameraRig(Versioned, IOMixin, CameraMixin):
    """
    A collection of CameraModel objects.
    Automatically synchronizes internal stacked arrays when cameras are modified.

    Attributes:
        cameras: One or more CameraModel objects.
        metadata: Optional dictionary for extra info. Exemple: rig name, etc.

    """

    _cameras: Tuple['CameraModel', ...] = field(init=False, repr=False)
    _nti: Dict[str, int] = field(init=False, repr=False)
    _iti: Dict[int, int] = field(init=False, repr=False)

    # Version tracking for lazy sync
    _camera_versions: List[Tuple[int, int, int]] = field(init=False, repr=False)  # (K_ver, D_ver, T_ver)

    _K_stack: xp.ndarray = field(init=False, repr=False)
    _T_stack: xp.ndarray = field(init=False, repr=False)
    _D_stack: xp.ndarray = field(init=False, repr=False)

    # Geometry Cache
    _enable_F_cache: bool = True
    _F_matrix_cache: Optional[xp.ndarray] = field(init=False, repr=False)
    _conv_point_cache: Optional[xp.ndarray] = field(init=False, repr=False, default=None)
    _depths_cache: Optional[xp.ndarray] = field(init=False, repr=False, default=None)

    metadata: Dict[str, Any] = field(default_factory=dict)

    def __init__(
            self,
            cameras: Union['CameraModel', Sequence['CameraModel']],
            metadata: Optional[Dict[str, Any]] = None
    ):
        self.metadata = metadata if metadata is not None else {}

        if isinstance(cameras, CameraModel):
            input_cams = [cameras]
        else:
            input_cams = list(cameras)

        final_cams = []
        seen_ids = set()
        seen_names = set()

        for i, cam in enumerate(input_cams):
            if id(cam) in seen_ids:
                warnings.warn(
                    f"Duplicate camera instance detected at index {i} (name='{cam.name}'). "
                    "This instance has already been added to the rig and will be ignored.",
                    UserWarning
                )
                continue
            seen_ids.add(id(cam))

            # Ensure unique name (mutates the object in-place)
            self._ensure_unique_name(cam, seen_names, default_idx=len(final_cams))

            seen_names.add(cam.name)
            final_cams.append(cam)

        self._cameras = tuple(final_cams)

        self._initialise_cache()
        self._touch()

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
    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} (cameras={len(self)})>"

    @synchronized
    def __len__(self) -> int:
        return len(self._cameras)

    @synchronized
    def __matmul__(self, matrix: ArrayLike) -> 'CameraRig':
        """
        Returns a new Rig transformed by the matrix.
        Usage: new_rig = old_rig @ transform_matrix
        """
        arr = xp.asarray(matrix)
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

    def __contains__(self, cam: Union['CameraModel', str]):
        if isinstance(cam, str):
            return cam in self._nti.keys()
        elif isinstance(cam, CameraModel):
            return id(cam) in self._iti.keys()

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
            # Invalidate geometry cache
            self._conv_point_cache = None
            self._depths_cache = None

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
        self._K_stack = xp.stack([c.K for c in self._cameras], axis=0)
        self._T_stack = xp.stack([c.T for c in self._cameras], axis=0)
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
        self._K_stack = xp.zeros((0, 3, 3), dtype=xp_float)
        self._T_stack = xp.zeros((0, 4, 4), dtype=xp_float)
        self._D_stack = xp.zeros((0, 1), dtype=xp_float)
        self._F_matrix_cache = xp.zeros((0, 0, 3, 3), dtype=xp_float)
        self._conv_point_cache = None
        self._depths_cache = None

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
    def add_camera(self, camera: 'CameraModel'):
        """
        Adds a camera and updates stacks without full rebuild. Renames the camera objects in place.
        """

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

        self._K_stack = xp.concatenate([self._K_stack, camera.K[None, ...]], axis=0)
        self._T_stack = xp.concatenate([self._T_stack, camera.T[None, ...]], axis=0)
        self._conv_point_cache = None
        self._depths_cache = None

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
        """Removes a camera."""

        idx = self._resolve_idx(key)

        self._cameras = self._cameras[:idx] + self._cameras[idx + 1:]

        # Rebuild maps because indices > idx have shifted
        self._nti = {c.name: i for i, c in enumerate(self._cameras)}
        self._iti = {id(c): i for i, c in enumerate(self._cameras)}

        self._camera_versions.pop(idx)

        def _del(arr, axis=0):
            if arr is None:
                return None

            return xp.concatenate(
                [
                    xp.take(arr, xp.arange(idx), axis=axis),
                    xp.take(arr, xp.arange(idx + 1, arr.shape[axis]), axis=axis)
                ], axis=axis)

        self._K_stack = _del(self._K_stack)
        self._T_stack = _del(self._T_stack)
        self._D_stack = _del(self._D_stack)
        self._conv_point_cache = None
        self._depths_cache = None

        if self._F_matrix_cache is not None:
            temp = _del(self._F_matrix_cache, axis=0)
            self._F_matrix_cache = _del(temp, axis=1)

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

        all_K = self._K_stack
        all_D = self._D_stack

        if method == 'median':
            new_K = xp.median(all_K, axis=0)
            new_D = xp.median(all_D, axis=0)
        elif method == 'mean':
            new_K = xp.mean(all_K, axis=0)
            new_D = xp.mean(all_D, axis=0)
        else:
            raise ValueError(f"Unknown method '{method}'. Use 'mean' or 'median'.")

        # Resolution: most frequent resolution
        res_counts = Counter([c.intrinsics.image_size for c in self._cameras])
        target_res = res_counts.most_common(1)[0][0]

        for cam in self._cameras:
            # Uniformize implies identical hardware obviously. If resolution mismatch then f will be wrong. Warn.
            if cam.intrinsics.image_size != target_res:
                warnings.warn(
                    f"Camera '{cam.name}' resolution {cam.intrinsics.image_size} differs from "
                    f"target {target_res}. Focal length (pixels) might be invalid after uniformization."
                )
            cam.intrinsics.K = new_K
            cam.intrinsics.D = new_D
            cam.intrinsics.image_size = target_res

        # force sync immediately
        self._ensure_synced()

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

    def _resolve_subset_indices(self, cameras: Optional[Union[Sequence[int], Sequence[str]]]) -> xp.ndarray:
        """Converts a list of names or indices to a strictly integer index array."""

        if cameras is None:
            return xp.arange(len(self), dtype=xp.int32)
        return xp.array([self._resolve_idx(c) for c in cameras], dtype=xp.int32)

    def _expand_F_cache(self, new_cam: 'CameraModel'):
        """
        Linearly appends new F-matrices to the cache.
        Note: Caller must hold self._lock.
        """

        if self._F_matrix_cache is None or self._F_matrix_cache.size == 0:
            self._F_matrix_cache = xp.zeros((1, 1, 3, 3), dtype=xp_float)
            return

        K_all = self._K_stack[:-1]  # excludes the just-added camera at the end
        T_all = self._T_stack[:-1]
        K_new = new_cam.K[None, ...]
        T_new = new_cam.T[None, ...]

        F_row = fundamental_matrix((K_new[:, None], K_all[None, :]), (T_new[:, None], T_all[None, :]))
        F_col = fundamental_matrix((K_all[:, None], K_new[None, :]), (T_all[:, None], T_new[None, :]))
        F_self = xp.zeros((1, 1, 3, 3), dtype=xp_float)

        top = xp.concatenate([self._F_matrix_cache, F_col], axis=1)
        bot = xp.concatenate([F_row, F_self], axis=1)
        self._F_matrix_cache = xp.concatenate([top, bot], axis=0)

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
        self._F_matrix_cache = set_at(self._F_matrix_cache, (idx, slice(None)), F_row[0])
        self._F_matrix_cache = set_at(self._F_matrix_cache, (slice(None), idx), F_col[:, 0])

    # ──────────────── Main properties ────────────────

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
    def image_size(self) -> xp.ndarray:
        """Returns the image resolutions of all cameras as an (N, 2) array."""
        return xp.array([c.image_size for c in self._cameras], dtype=xp.int32)

    @property
    @synchronized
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

    @distortion_model.setter
    @mutates
    def distortion_model(self, model: str):
        """Batch updates the distortion model for all cameras in the rig."""
        for cam in self._cameras:
            cam.intrinsics.distortion_model = model

        # Force cache update since D_stack size might change
        self._ensure_synced()

    # ──────────────── Derived properties ────────────────

    @property
    @synchronized
    def F(self) -> Optional[xp.ndarray]:
        """
        Returns cached tensor of Fundamental matrices (N, N, 3, 3),
        or computes it on demand if cache disabled.
        """
        self._ensure_synced()

        if self._enable_F_cache:
            return self._F_matrix_cache

        # If cache is disabled, users probably shouldn't be asking for the *whole* tensor...
        warnings.warn("Computing full F-matrix tensor for large rig. This may be slow. It will not be kept in cache.")
        return fundamental_matrix(
            K_pair=(self._K_stack[:, None], self._K_stack[None, :]),
            T_w2c_pair=(self.T[:, None], self.T[:, None])
        )

    # ──────────────── Rig geometry & raycasting ────────────────

    @property
    @synchronized
    def convergence_point(self) -> xp.ndarray:
        """
        The 3D point in world space where the optical axes of the cameras best intersect.
        Represents the geometric 'centre of attention' of the rig.
        """
        self._ensure_synced()

        if self._conv_point_cache is not None:
            return self._conv_point_cache

        # Optical axes are the Z axes of the camera coordinate systems.
        # In world coordinates, this is the 3rd column of R_c2w (or 3rd row of R_w2c).
        optical_axes = self.T[:, 2, :3]
        centers = self.centers

        self._conv_point_cache = intersect_rays(centers, optical_axes)
        return self._conv_point_cache

    focal_point = convergence_point

    @property
    @synchronized
    def depths(self) -> xp.ndarray:
        """
        The distance from each camera centre to the rig's convergence point.
        """
        self._ensure_synced()

        if self._depths_cache is not None:
            return self._depths_cache

        centers = self.centers
        lookat = self.convergence_point

        # Calculate Euclidean distances
        dists = xp.linalg.norm(centers - lookat, axis=1)

        # Safety check: Rig diameter (max span between centers)
        if len(self) > 1:
            rig_diameter = xp.max(xp.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1))
        else:
            rig_diameter = 1.0

        # Handle divergence (parallel cameras)
        # If intersection is behind cameras or > 1000x the rig size, it's divergent
        # so fallback to a reasonable view distance (3x rig diameter)
        limit = rig_diameter * 1000.0
        is_divergent = (dists > limit) | (xp.isnan(dists))

        safe_depths = xp.where(is_divergent, rig_diameter * 3.0, dists)

        # Absolute minimum floor (1 mm)
        self._depths_cache = xp.maximum(safe_depths, 1e-3)
        return self._depths_cache

    @synchronized
    def frustum_corners(self, depth: Optional[Union[float, ArrayLike]] = None) -> xp.ndarray:
        """
        Returns the 5 frustum corners (top-left, top-right, bottom-left, bottom-right, centre) in world coordinates.
        Uses the estimated convergence depth for each camera if depth is not provided.

        Returns:
             frustums: (C, 5, 3)
        """
        self._ensure_synced()

        if depth is None:
            depth = self.depths

        # Ensure depth is (C,)
        depth = xp.asarray(depth)
        if depth.ndim == 0:
            depth = xp.broadcast_to(depth, (len(self),))

        # 5 corners per camera (image_corners is (C, 5, 2))
        corners_2d = xp.stack([c.intrinsics.image_corners for c in self._cameras])

        # Unproject expects depth broadcastable to (C, 5)
        # depth[:, None] -> (C, 1)
        return self.unproject(corners_2d, depth[:, None])

    @synchronized
    def raycast(
            self,
            points2d: ArrayLike,
            cameras: Optional[Union[Sequence[int], Sequence[str]]] = None
    ) -> Tuple[xp.ndarray, xp.ndarray]:
        """
        Converts 2D pixel coordinates into 3D rays in world coordinates for all cameras.
        Returns:
            origins: (C, 3)
            directions: (C, N, 3)
        """
        self._ensure_synced()

        idx = self._resolve_subset_indices(cameras)
        T_subset = self._T_stack[idx]
        K_subset = self._K_stack[idx]

        points2d = xp.asarray(points2d)

        # Ray directions in camera frame
        ray_dirs_cam = pixels_to_rays(points2d, K_subset)  # (C, N, 3)

        # Transform directions to world frame
        R_w2c = T_subset[:, :3, :3]  # (C, 3, 3)
        ray_dirs_world = xp.einsum('cij, ckj -> cki', R_w2c, ray_dirs_cam)

        # Camera centers in world coordinates
        origins = self.centers[idx]  # (C, 3)

        return origins, ray_dirs_world

    # ──────────────── Rig exclusive properties ────────────────

    @property
    @synchronized
    def names(self) -> Tuple[str, ...]:
        return tuple(c.name for c in self)

    @property
    @synchronized
    def cameras(self) -> Tuple['CameraModel', ...]:
        return tuple(self._cameras)

    # Just a smol alias for convenience
    @property
    @synchronized
    def centers(self):
        return self.center

    @property
    def is_convergent(self) -> bool:
        """Detects if the rig is convergent (facing in) or divergent (facing out)."""

        if len(self) < 2:
            return True

        # Forward vectors (Z-axis) for all cameras in world space
        optical_axes = self.T[:, :3, 2]

        # Vector from each camera centre to the rig centroid
        centers = self.centers
        centroid = xp.mean(centers, axis=0)
        to_centroid = centroid - centers
        # Normalise
        to_centroid /= (xp.linalg.norm(to_centroid, axis=1, keepdims=True) + 1e-8)

        alignment = xp.sum(optical_axes * to_centroid, axis=1)
        avg_alignment = xp.mean(alignment)

        return avg_alignment > 0.2  # > 0 means generally inward-facing

    # ──────────────── Full rig methods ────────────────

    @synchronized
    def project(
            self,
            points3d: ArrayLike,
            cameras: Optional[Union[Sequence[int], Sequence[str]]] = None,
    ) -> xp.ndarray:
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

        points3d = xp.asarray(points3d)
        model = self.distortion_model

        if points3d.ndim == 2:
            # (N, 3) -> (C, N, 2)
            return project_to_cameras(
                points3d,
                T_w2c=self._T_stack[idx],
                K=self._K_stack[idx],
                D=self._D_stack[idx],
                distortion_model=model
            )
        else:
            # (P, N, 3) -> (C, P, N, 2)
            return project_to_cameras_multi(
                points3d,
                T_w2c=self._T_stack[idx],
                K=self._K_stack[idx],
                D=self._D_stack[idx],
                distortion_model=model
            )

    @synchronized
    def triangulate(
            self,
            points2d: ArrayLike,
            weights: Optional[ArrayLike] = None,
            cameras: Optional[Union[Sequence[int], Sequence[str]]] = None,
    ) -> xp.ndarray:
        """
        Triangulates 3D points from 2D observations across all cameras.

        Args:
            points2d: 2D observations (C, N, 2). Use NaN for missing observations.
            weights: Optional confidence weights (C, N)
            cameras: Optional, subset of cameras to use

        Returns:
            points3d: Triangulated 3D points in world coordinates (N, 3)
        """
        self._ensure_synced()

        idx = self._resolve_subset_indices(cameras)

        return triangulate(
            points2d=xp.asarray(points2d),
            T_w2c=self._T_stack[idx],
            K=self._K_stack[idx],
            D=self._D_stack[idx],
            weights=weights,
            distortion_model=self.distortion_model
        )

    @synchronized
    def undistort(
            self,
            points2d: ArrayLike,
            cameras: Optional[Union[Sequence[int], Sequence[str]]] = None,
    ) -> xp.ndarray:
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

        return undistort(
            points2d=xp.asarray(points2d),
            K=self._K_stack[idx],
            D=self._D_stack[idx],
            distortion_model=self.distortion_model
        )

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
    def reprojection_metrics(
            self,
            points2d: ArrayLike,
            points3d: Optional[ArrayLike] = None,
            weights: Optional[ArrayLike] = None,
            visibility_mask: Optional[ArrayLike] = None,
            cameras: Optional[Union[Sequence[int], Sequence[str]]] = None,
            per_view: bool = False,
            per_point: bool = False,
            include_residuals: bool = False
    ) -> Dict[str, Union[float, xp.ndarray]]:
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

        Returns:
            Dictionary with 'rms' (also aliased to 'rms_euclidean'), 'rms_component', 'mre',
            and optional per-point ('mre_per_point'), per-view ('rms_per_view', 'mre_per_view'), and residual values.
        """
        self._ensure_synced()

        points2d = xp.asarray(points2d)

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
        points3d = xp.asarray(points3d)

        # Project 3D points to all cameras
        points2d_reprojected = self.project(points3d, cameras=cameras)

        return reprojection_metrics(
            points2d_observed=points2d,
            points2d_reprojected=points2d_reprojected,
            visibility_mask=xp.asarray(visibility_mask) if visibility_mask is not None else None,
            per_view_errors=per_view,
            per_point_errors=per_point,
            return_residuals=include_residuals,
            points3d=points3d,
            camera_centers=cam_centres,
            view_axis=0,  # Cameras are axis 0
        )

    @synchronized
    def intersect_rays(
            self,
            points2d: ArrayLike,
            cameras: Optional[Union[Sequence[int], Sequence[str]]] = None
    ) -> xp.ndarray:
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

        points2d = xp.asarray(points2d)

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
    ) -> xp.ndarray:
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

        return project_object_to_cameras(
            object_points3d=xp.asarray(object_points3d),
            T_w2c=self._T_stack[idx],
            T_o2w=xp.asarray(T_o2w),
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
    ) -> xp.ndarray:
        """
        Back-projects 2D points from all cameras into 3D world coordinates at given depths.

        Args:
            points2d: 2D points per camera (C, N, 2)
            depth: Depth values: scalar, or (C, N), or (C,) per camera
            cameras: Optional, subset of cameras to use

        Returns:
            points3d: 3D points in world coordinates (C, N, 3)
        """
        self._ensure_synced()

        idx = self._resolve_subset_indices(cameras)

        return unproject(
            points2d=xp.asarray(points2d),
            depth=depth,
            K=self._K_stack[idx],
            T_c2w=invert_transform(self._T_stack[idx]),
            D=self._D_stack[idx],
            distortion_model=self.distortion_model
        )

    @synchronized
    def scene_bounds(
            self,
            points2d: Optional[ArrayLike] = None,
            weights: Optional[ArrayLike] = None,
            error_threshold: float = 2.0,
            frustum_overlap_threshold: float = 0.75,
            frustum_depth_range: Optional[Tuple[float, float]] = None,
            method: str = 'iqr',  # 'iqr' or 'percentile'
            percentile: float = 1.0,
            iqr_factor: float = 1.5
    ) -> Dict[str, Tuple[float, float]]:
        """
        Estimates the bounding box of the working volume.

        Two modes:
            - If 'points2d' observations are provided, triangulates 3D points and computes
            bounds based on valid observations. Precise, but requires sparse data.

            - If no observations are provided, uses the volume where the frustums overlap.
           Useful for initialising volumes (NeRF/Voxel) without sparse features.

        Args:
            points2d: Optional observations (C, N, 2): if not provided, the frustum intersection is used
            weights: Optional weights for triangulation
            error_threshold: Max error for triangulation filtering (in pixels)
            frustum_overlap_threshold: (0.0 to 1.0). When using frustum intersection, a point must be
                                       seen by this fraction of cameras to be included
            frustum_depth_range: (min, max) depth. If None, estimated automatically from camera convergence
            method: Which method to use, IQR or percentile
            percentile: Percentile to clip outliers when computing bounds, defaults to 1.0 (only used when method = 'percentile')
            iqr_factor: Multiplier for IQR, defaults to 1.5 (only used when method = 'iqr')

        Returns:
            Dict with 'x', 'y', 'z' tuples (min, max)
        """

        # Reprojection error mode
        if points2d is not None:
            points2d = xp.asarray(points2d)

            points3d = self.triangulate(
                points2d=points2d,
                weights=xp.asarray(weights) if weights is not None else None,
            )

            # Compute errors for filtering
            metrics_dict = self.reprojection_metrics(
                points2d=points2d,
                points3d=points3d,
                per_point=True
            )

            return compute_bounds(
                points3d=points3d,
                errors=metrics_dict['mre_per_point'],
                error_threshold=error_threshold,
                method=method,
                percentile=percentile,
                iqr_factor=iqr_factor
            )

        # Frustum intersection mode
        else:
            if frustum_depth_range is not None:
                z_min, z_max = frustum_depth_range
            else:
                avg_depth = xp.median(self.depths)
                z_min, z_max = avg_depth * 0.2, avg_depth * 2.0

            # Generate candidate points using cached frustum geometry
            # Get corners at various depth slices
            depth_steps = xp.linspace(z_min, z_max, num=5)

            # Use raycast on corners directly
            corners_2d = xp.stack([c.intrinsics.image_corners[:4] for c in self._cameras])  # (C, 4, 2)
            origins, directions = self.raycast(corners_2d)  # O: (C, 3), D: (C, 4, 3)

            candidates = []
            for z in depth_steps:
                # P = O + D * z
                pts = origins[:, None, :] + directions * z  # (C, 4, 3)
                candidates.append(pts.reshape(-1, 3))

            all_candidates = xp.concatenate(candidates, axis=0)

            # Filter visibility
            proj = self.project(all_candidates)  # (C, N, 2)
            visibility_counts = xp.sum(xp.isfinite(proj[..., 0]).astype(xp.float32), axis=0)

            # Ensure at least 2 cameras if threshold yields 0 or 1
            required_counts = max(len(self) * frustum_overlap_threshold, 2.0)
            survivors = all_candidates[visibility_counts >= required_counts]

            if survivors.shape[0] == 0:
                # Fallback: returning bounds of all candidates limited by z_range
                survivors = all_candidates

            # Compute bounds
            mins = xp.nanmin(survivors, axis=0)
            maxs = xp.nanmax(survivors, axis=0)

            return {
                'x': (float(mins[0]), float(maxs[0])),
                'y': (float(mins[1]), float(maxs[1])),
                'z': (float(mins[2]), float(maxs[2]))
            }

    @synchronized
    def rig_bounds(
            self,
            scene_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
            padding: float = 0.0,
            **kwargs
    ) -> Dict[str, Tuple[float, float]]:
        """
        Computes the bounding box encompassing the cameras and the scene.

        If 'scene_bounds' is not passed, it generates it internally,
        then expands that box to include the camera centers.

        Args:
            padding: Fractional padding to add (e.g. 0.1 for 10% expansion)
            **kwargs: Arguments passed directly to `scene_bounds()` method

        Returns:
            Dict with 'x', 'y', 'z' tuples (min, max).
        """

        sb = scene_bounds if scene_bounds is not None else self.scene_bounds(**kwargs)

        scene_min = xp.array([sb['x'][0], sb['y'][0], sb['z'][0]], dtype=xp_float)
        scene_max = xp.array([sb['x'][1], sb['y'][1], sb['z'][1]], dtype=xp_float)

        points = xp.concatenate([self.centers, scene_min[None, :], scene_max[None, :]], axis=0)

        g_min = xp.min(points, axis=0)
        g_max = xp.max(points, axis=0)

        if padding > 0:
            # Avoid zero-span issues (single point)
            span = xp.maximum(g_max - g_min, 1e-6)
            g_min -= span * padding
            g_max += span * padding

        return {
            'x': (float(g_min[0]), float(g_max[0])),
            'y': (float(g_min[1]), float(g_max[1])),
            'z': (float(g_min[2]), float(g_max[2]))
        }

    # ──────────────── Translation/rotation ────────────────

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
        v = xp.asarray(translation, dtype=xp_float).flatten()

        if not relative:
            current_center = xp.mean(self.centers, axis=0)
            v = v - current_center

        if local:
            # Use the Rig's average world-to-camera rotation for 'local'
            # TODO: This will be crap in divergent rigs
            avg_R_w2c = xp.mean(self.T[:, :3, :3], axis=0)
            v = avg_R_w2c.T @ v

        M = xp.eye(4, dtype=xp_float)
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
        if pivot is None:
            pivot = self.convergence_point

        r_arr = xp.asarray(rotation, dtype=xp_float)
        R = rotation_matrix(r_arr) if r_arr.size == 3 else r_arr

        # M = T(pivot) @ R @ T(-pivot)
        M = xp.eye(4, dtype=xp_float)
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
        M = xp.asarray(matrix, dtype=xp_float)

        # Vectorized update of the internal stack
        # T_new = T_old @ M
        self._ensure_synced()
        self._T_stack = self._T_stack @ M

        # Update individual camera objects to keep them in sync
        for i, cam in enumerate(self._cameras):
            cam.extrinsics.T = self._T_stack[i]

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
        valid_both = xp.all(xp.isfinite(P_ref), axis=-1) & xp.all(xp.isfinite(P_other), axis=-1)

        if xp.sum(valid_both.astype(xp.float32)) < 3:
            raise ValueError("Not enough common valid 3D points to align rigs.")

        R_align, t_align = align_rigid(P_other[valid_both], P_ref[valid_both])

        M = xp.eye(4, dtype=xp_float)
        M = set_at(M, (slice(3), slice(3)), R_align)
        M = set_at(M, (slice(3), 3), t_align)

        aligned_rig = other_rig.copy()
        aligned_rig.transform(invert_transform(M))  # Transform rig via inverse of coordinate transform
        return aligned_rig

    @mutates
    def set_origin(
            self,
            target: Union[str, int, 'CameraModel', Literal['scene'], Sequence[float]],
            return_transform: bool = False
    ) -> Optional[xp.ndarray]:
        """
        Moves the current rig's world origin (0, 0, 0) to a specific target (keeps orientation).

        Args:
            target:
                - str/int: Name or index of a camera. That camera becomes (0, 0, 0)
                - CameraModel: The camera to become the origin (it doesn't have to be part of the rig).
                - 'scene': Computes the intersection of all optical axes (look-at point)
                - Sequence[float]: A (3,) vector to become the new origin (keeping rotation)
             return_transform: If True, returns the 4x4 matrix 'T_old2new' that maps
                              points from the old coordinate system to the new one.
        """

        # Case A: Scene center (look-at point)
        if isinstance(target, str) and target == 'scene':
            # Convergence point becomes (0, 0, 0), keep identity rotation
            center = self.convergence_point
            M = xp.eye(4, dtype=xp_float)
            M[:3, 3] = -center  # Move world so this point is 0
            desc = f"lookat:{center.tolist()}"

        # Case B: Specific camera (by object, name, or index)
        elif isinstance(target, (str, int, CameraModel)):

            if isinstance(target, CameraModel):
                cam_target = target

                if cam_target in self:
                    # If the camera is part of the rig already, use its name
                    desc = f"camera:{cam_target.name}"
                else:
                    # Otherwise use its position
                    desc = f"coords:{cam_target.center.tolist()}"
            else:
                idx = self._resolve_idx(target)
                cam_target = self._cameras[idx]
                desc = f"camera:{cam_target.name}"

            M = cam_target.T

        # Case C: Custom coordinate
        elif len(target) == 3:
            vec = xp.asarray(target, dtype=xp_float)
            M = xp.eye(4, dtype=xp_float)
            M[:3, 3] = -vec
            desc = f"coords:{vec.tolist()}"

        else:
            raise ValueError(f"Unknown target: {target}")

        self.transform(invert_transform(M))
        self.metadata['origin'] = desc

        return M if return_transform else None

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

        direction = xp.asarray(direction, dtype=xp_float)
        up = xp.asarray(up, dtype=xp_float)

        # Determine Rig gaze
        pivot = xp.mean(self.centers, axis=0)
        current_fwd = xp.mean(self.T[:, :3, 2], axis=0)  # Average world-Z of cameras
        desired_fwd = direction / (xp.linalg.norm(direction) + 1e-9)

        # Rotation for 'facing the current way'
        R_start = lookat_matrix(eye=pivot, target=pivot + current_fwd, up=up)[:3, :3]
        # Rotation for 'facing the new way'
        R_end = lookat_matrix(eye=pivot, target=pivot + desired_fwd, up=up)[:3, :3]

        R_delta = R_end @ R_start.T
        self.rotate(R_delta, pivot=pivot)

    # ──────────────── Coord changes ────────────────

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

    # ──────────────── (De)serialisation and copy ────────────────

    @synchronized
    def to_dict(self) -> dict:
        data = {'cameras': [cam.to_dict() for cam in self._cameras]}

        if self.metadata:
            data['metadata'] = self.metadata

        return data

    @classmethod
    def from_dict(cls, data: dict) -> 'CameraRig':
        cams = []

        for c_data in data.get('cameras', []):
            cams.append(CameraModel.from_dict(c_data))

        return cls(
            cameras=cams,
            metadata=data.get('metadata', {})
        )

    @synchronized
    def copy(self) -> 'CameraRig':
        """Returns a deep copy of the camera rig."""
        new_cams = [cam.copy() for cam in self._cameras]
        return CameraRig(new_cams, metadata=self.metadata.copy())
