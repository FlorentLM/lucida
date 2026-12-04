"""
Layout of the optimisation vector: blocks, packing and unpacking, scales, bounds, Jacobian sparsity.
"""
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import csr_matrix, vstack as sparse_vstack

from lucida.core.commons import dist_coeffs_names, EXTRINSICS_NAMES
from lucida.geometry import transform_points
from lucida.jaxconf import jnp

if TYPE_CHECKING:
    from lucida.calibration.profiles import DistortionBounds
    from .priors import PriorInfo


class ParameterLayout:
    """
    Structure of the optimisation vector x in blocks (only the free parameters):
        [K (per intrinsics set) | D (per set) | extrinsics (rvecs, tvecs) | object poses (rvecs, tvecs) | object points]
    The points of a rigid object (object poses optimised too) are shared by all the frames, like the cameras:
    they come before the object poses, which stay the only per-frame block.
    """

    def __init__(self,
             nb_cams: int,
             nb_frames: int,
             nb_points: int,
             nb_points_to_optim: int,
             origin_cam_idx: Optional[int],
             distortion_model: str,
             fix_intrinsics: bool,
             fix_extrinsics: bool,
             fix_object_points: bool,
             fix_object_poses: bool,
             fix_aspect_ratio: bool,
             shared_intrinsics: bool,
             silent: bool = False
         ):

        self.nb_cams = nb_cams
        self.nb_frames = nb_frames
        self.nb_points = nb_points
        self.origin_cam_idx = origin_cam_idx
        self.distortion_model = distortion_model
        self.fix_intrinsics = fix_intrinsics
        self.fix_extrinsics = fix_extrinsics
        self.fix_object_points = fix_object_points
        self.fix_object_poses = fix_object_poses
        self.fix_aspect_ratio = fix_aspect_ratio
        self.shared_intrinsics = shared_intrinsics

        self.silent = silent

        self.optim_cams = tuple(c for c in range(nb_cams) if origin_cam_idx is None or c != origin_cam_idx)
        self.is_shared = shared_intrinsics and nb_cams > 1
        self.nb_sets = 1 if self.is_shared else nb_cams

        self.dist_names = dist_coeffs_names(distortion_model)
        self.nb_dist = len(self.dist_names)
        self.nb_k = 3 if fix_aspect_ratio else 4

        sizes = {}
        if not fix_intrinsics:
            sizes['K'] = self.nb_k * self.nb_sets
            if self.nb_dist > 0:
                sizes['D'] = self.nb_dist * self.nb_sets

        if not fix_extrinsics:
            sizes['extrinsics'] = 6 * len(self.optim_cams)

        local = {}
        if not fix_object_poses and nb_frames > 0:
            local['object_poses'] = 6 * nb_frames

        if not fix_object_points and nb_points_to_optim > 0:
            local['object_points'] = 3 * nb_points_to_optim

        sizes.update(reversed(local.items()))

        self.blocks: Dict[str, slice] = {}

        offset = 0
        for name, size in sizes.items():
            self.blocks[name] = slice(offset, offset + size)
            offset += size
        self.size = offset

    @property
    def key(self) -> tuple:
        """
        Everything the structure (sparsity) depends on.
        """
        return (
            self.nb_cams, self.nb_frames, self.nb_points, self.size, self.origin_cam_idx, self.distortion_model,
            self.fix_intrinsics, self.fix_extrinsics, self.fix_object_points, self.fix_object_poses,
            self.fix_aspect_ratio, self.shared_intrinsics, tuple((k, b.start, b.stop) for k, b in self.blocks.items())
        )

    def __contains__(self, block: str) -> bool:
        return block in self.blocks

    @property
    def intrinsics_dim(self) -> int:
        """Size of one intrinsics set: K + D (only the free blocks)."""
        return (self.nb_k if 'K' in self else 0) + (self.nb_dist if 'D' in self else 0)

    @property
    def nb_camera_params(self) -> int:
        """Size of the camera part (intrinsics, extrinsics) before per-frame / per-point blocks."""
        return min((self.blocks[k].start for k in ('object_poses', 'object_points') if k in self), default=self.size)

    # Index helpers

    def intrinsics_indices(self, s: int) -> List[int]:
        """Indices in x of intrinsics set s ([K, D])."""
        idx = []
        for name, n in (('K', self.nb_k), ('D', self.nb_dist)):
            if name in self:
                start = self.blocks[name].start + s * n
                idx.extend(range(start, start + n))
        return idx

    def extrinsics_indices(self, i: int) -> List[int]:
        """Indices in x of the i-th optimised camera's [rvec, tvec]."""
        b = self.blocks['extrinsics']
        nb_opt = len(self.optim_cams)
        return list(range(b.start + 3 * i, b.start + 3 * i + 3)) + \
            list(range(b.start + 3 * nb_opt + 3 * i, b.start + 3 * nb_opt + 3 * i + 3))

    def labels(self, camera_names: Optional[Sequence[str]] = None) -> List[Tuple[str, str, str]]:
        """
        (section, entity, name) of each parameter, in x order,
        e.g. ('Cameras', 'Cam 1', 'k2'), ('Object poses', 'F3', 'tx'), ('Object points', 'P5', 'z').
        """

        cams = list(camera_names) if camera_names is not None else [f'Cam {c}' for c in range(self.nb_cams)]
        k_names = ['f', 'cx', 'cy'] if self.fix_aspect_ratio else ['fx', 'fy', 'cx', 'cy']
        intr_names = (k_names if 'K' in self else []) + (self.dist_names if 'D' in self else [])
        out = [None] * self.size

        for s, entity in enumerate(['Shared'] if self.is_shared else cams):
            for i, name in zip(self.intrinsics_indices(s), intr_names):
                out[i] = ('Cameras', entity, name)

        if 'extrinsics' in self:
            for k, c in enumerate(self.optim_cams):
                for i, name in zip(self.extrinsics_indices(k), EXTRINSICS_NAMES):
                    out[i] = ('Cameras', cams[c], name)

        if 'object_poses' in self:
            b = self.blocks['object_poses']
            for k in range(b.stop - b.start):
                half, rest = divmod(k, 3 * self.nb_frames)      # all rvecs, then all tvecs
                p, a = divmod(rest, 3)
                out[b.start + k] = ('Object poses', f'F{p}', EXTRINSICS_NAMES[3 * half + a])

        if 'object_points' in self:
            b = self.blocks['object_points']
            for k in range(b.stop - b.start):
                out[b.start + k] = ('Object points', f'P{k // 3}', 'xyz'[k % 3])

        return out

    # Packing / unpacking

    def intrinsics_vector(self, K, D, xp=np):
        """NumPy or JAX."""

        if self.fix_aspect_ratio:
            f = (K[:, 0, 0] + K[:, 1, 1]) * 0.5
            parts = [xp.column_stack([f, K[:, 0, 2], K[:, 1, 2]])]
        else:
            parts = [xp.column_stack([K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]])]
        if self.nb_dist > 0:
            parts.append(D[:, :self.nb_dist])

        return xp.concatenate(parts, axis=-1)

    def from_stored(self, cov) -> np.ndarray:
        """
        Intrinsics covariance(s) [fx, fy, ...] -> BA layout
        (f = (fx + fy) / 2 if fix_aspect_ratio)
        """

        cov = np.asarray(cov, dtype=np.float64)
        if not self.fix_aspect_ratio:
            return cov

        n = cov.shape[-1]
        A = np.zeros((n - 1, n))

        A[0, 0] = A[0, 1] = 0.5
        A[1:, 2:] = np.eye(n - 2)

        return A @ cov @ A.T

    def to_stored(self, cov) -> np.ndarray:
        """
        BA layout -> intrinsics covariance(s) [fx, fy, ...]
        (fx and fy fully correlated if fix_aspect_ratio)
        """

        cov = np.asarray(cov, dtype=np.float64)
        if not self.fix_aspect_ratio:
            return cov

        n = cov.shape[-1]
        B = np.zeros((n + 1, n))
        B[0, 0] = B[1, 0] = 1.0
        B[2:, 1:] = np.eye(n - 1)

        return B @ cov @ B.T

    def pack(self, K, D, camera_rvecs, camera_tvecs, object_points, object_rvecs, object_tvecs) -> np.ndarray:
        """Initial parameters -> x0 (NumPy, once at setup)."""
        K, D, camera_rvecs, camera_tvecs, object_points, object_rvecs, object_tvecs = (
            None if a is None else np.asarray(a) for a in (K, D, camera_rvecs, camera_tvecs, object_points, object_rvecs,
                                                           object_tvecs))
        parts = []

        if 'K' in self or 'D' in self:
            intr = self.intrinsics_vector(K, D)
            for name, cols in (('K', slice(0, self.nb_k)), ('D', slice(self.nb_k, None))):
                if name in self:
                    block = intr[:, cols]
                    parts.append(np.mean(block, axis=0) if self.is_shared else block.ravel())

        if 'extrinsics' in self:
            optim_cams = list(self.optim_cams)
            parts.append(camera_rvecs[optim_cams].ravel())
            parts.append(camera_tvecs[optim_cams].ravel())

        local = {}
        if 'object_poses' in self:
            local['object_poses'] = [object_rvecs.ravel(), object_tvecs.ravel()]

        if 'object_points' in self:
            local['object_points'] = [object_points.ravel()]

        for name in sorted(local, key=lambda n: self.blocks[n].start):
            parts.extend(local[name])

        return np.concatenate(parts) if parts else np.array([])

    def unpack(self, x, fixed_params):
        """x -> K, D, camera_rvecs, camera_tvecs, object_points, object_rvecs, object_tvecs (JAX, in the cost)."""

        C, P = self.nb_cams, self.nb_frames

        K = fixed_params['K']  # (C, 3, 3)
        D = fixed_params['D']  # (C, nb_dist_coeffs)

        if 'K' in self:
            block = x[self.blocks['K']].reshape(-1, self.nb_k)  # (sets, params)
            if self.is_shared:
                block = jnp.tile(block, (C, 1))

            if self.fix_aspect_ratio:
                K = K.at[:, 0, 0].set(block[:, 0])
                K = K.at[:, 1, 1].set(block[:, 0])
                K = K.at[:, 0, 2].set(block[:, 1])
                K = K.at[:, 1, 2].set(block[:, 2])
            else:
                K = K.at[:, 0, 0].set(block[:, 0])
                K = K.at[:, 1, 1].set(block[:, 1])
                K = K.at[:, 0, 2].set(block[:, 2])
                K = K.at[:, 1, 2].set(block[:, 3])

        if 'D' in self:
            block = x[self.blocks['D']].reshape(-1, self.nb_dist)
            if self.is_shared:
                block = jnp.tile(block, (C, 1))
            D = D.at[:, :self.nb_dist].set(block)

        camera_rvecs = fixed_params['camera_rvecs']
        camera_tvecs = fixed_params['camera_tvecs']

        if 'extrinsics' in self:
            vals = x[self.blocks['extrinsics']]
            nb_opt = len(self.optim_cams)
            optim_indices = jnp.array(self.optim_cams, dtype=jnp.int32)
            camera_rvecs = camera_rvecs.at[optim_indices].set(vals[:3 * nb_opt].reshape(nb_opt, 3))
            camera_tvecs = camera_tvecs.at[optim_indices].set(vals[3 * nb_opt:].reshape(nb_opt, 3))

        object_rvecs = fixed_params.get('object_rvecs')
        object_tvecs = fixed_params.get('object_tvecs')

        if 'object_poses' in self:
            vals = x[self.blocks['object_poses']]
            object_rvecs = vals[:3 * P].reshape(P, 3)
            object_tvecs = vals[3 * P:].reshape(P, 3)

        object_points = fixed_params.get('object_points')
        if 'object_points' in self:
            object_points = x[self.blocks['object_points']].reshape(-1, 3)

        return K, D, camera_rvecs, camera_tvecs, object_points, object_rvecs, object_tvecs

    # Solver policy: scales and bounds

    def scales(self, initial_params, images_sizes_wh, depth: float) -> np.ndarray:
        """
        Characteristic scale for each parameter.
        """

        scales = np.ones(self.size, dtype=np.float64)

        if 'K' in self:
            K_init = initial_params.get('K', None)

            for i in range(self.nb_sets):
                cam_idx = 0 if self.is_shared else i
                w, h = images_sizes_wh[cam_idx]
                offset = self.blocks['K'].start + i * self.nb_k
                f_val = (K_init[cam_idx, 0, 0] + K_init[cam_idx, 1, 1]) / 2.0 if K_init is not None else 0.0
                f_scale = max(float(f_val), 0.1 * max(w, h))

                if self.fix_aspect_ratio:
                    scales[offset:offset + 3] = [f_scale, w, h]
                else:
                    scales[offset:offset + 4] = [f_scale, f_scale, w, h]

        if 'extrinsics' in self:
            nb_optim_cams = len(self.optim_cams)
            t_scales = np.ones(3 * nb_optim_cams)

            # Spread of the cameras (unless very close together)
            if 'camera_tvecs' in initial_params:
                spread = float(np.mean(np.std(initial_params['camera_tvecs'], axis=0)))
                t_scales[:] = max(spread, 0.01 * depth)

            scales[self.blocks['extrinsics']] = np.concatenate([np.full(3 * nb_optim_cams, 0.1), t_scales])

        if 'object_poses' in self:
            P = self.nb_frames
            scales[self.blocks['object_poses']] = np.concatenate([np.full(3 * P, 0.1), np.full(3 * P, 0.01 * depth)])

        if 'object_points' in self:
            scales[self.blocks['object_points']] = 0.01 * depth

        return scales

    def bounds(self, images_sizes_wh, distortion_bounds: 'DistortionBounds') -> Tuple[np.ndarray, np.ndarray]:

        lb = np.full(self.size, -np.inf)
        ub = np.full(self.size, np.inf)

        if 'K' in self:

            for i in range(self.nb_sets):
                offset = self.blocks['K'].start + i * self.nb_k
                w, h = images_sizes_wh[0 if self.shared_intrinsics else i]

                if self.fix_aspect_ratio:
                    lb[offset:offset + 3] = [10.0, -w, -h]
                    ub[offset:offset + 3] = [100000.0, 2 * w, 2 * h]
                else:
                    lb[offset:offset + 4] = [10.0, 10.0, -w, -h]
                    ub[offset:offset + 4] = [100000.0, 100000.0, 2 * w, 2 * h]

        if 'D' in self:

            b = distortion_bounds
            if self.distortion_model == 'fisheye':
                per_coeff = [b.k_radial] * self.nb_dist

            else:
                by_name = {
                    'k1': b.k_radial, 'k2': b.k_radial, 'k3': b.k_radial,
                    'k4': b.k_higher, 'k5': b.k_higher, 'k6': b.k_higher,
                    'p1': b.p_tangential, 'p2': b.p_tangential,
                    's1': b.s_prism, 's2': b.s_prism, 's3': b.s_prism, 's4': b.s_prism,
                    'tx': b.tilt, 'ty': b.tilt
                }
                per_coeff = [by_name[n] for n in self.dist_names]

            bound = np.tile(per_coeff, self.nb_sets)

            lb[self.blocks['D']] = -bound
            ub[self.blocks['D']] = bound

        return lb, ub

    def near_bounds(self, x, lb, ub, near_bound_fraction: float = 0.8) -> List[str]:
        """
        Distortion coefficients that ended up close to their bounds.
        """

        if 'D' not in self:
            return []

        labels = self.labels()
        messages = []
        for i in range(self.blocks['D'].start, self.blocks['D'].stop):
            lo, hi = lb[i], ub[i]
            frac = abs(x[i] - 0.5 * (hi + lo)) / (0.5 * (hi - lo))  # 0 at centre, 1 at a bound

            if frac >= near_bound_fraction:
                _, entity, name = labels[i]
                messages.append(f"{entity} {name}={x[i]:+.4f} at {100 * frac:.0f}% of its bounds [{lo:g}, {hi:g}]")

        return messages

    # Structure for the solver and the covariance

    def local_blocks(self) -> Optional[Tuple[int, int, np.ndarray]]:
        """
        Per-frame / per-point parameters that can be eliminated with Schur complement: the last block (object
        poses, or object points in world coordinates), after the parameters shared by all the frames.

        Returns (offset, block size, order), where order groups each frame's (or point's) parameters together.
        """

        local = next((name for name in ('object_poses', 'object_points') if name in self), None)
        if local is None:
            return None
        b = self.blocks[local]

        if local == 'object_poses':
            # all rvecs, all tvecs -> [rvec_p, tvec_p] per frame
            P = (b.stop - b.start) // 6
            first = np.concatenate([3 * np.arange(P)[:, None], 3 * P + 3 * np.arange(P)[:, None]], axis=1)   # (P, 2)
            order = (first[:, :, None] + np.arange(3)[None, None, :]).ravel()

            return b.start, 6, order

        return b.start, 3, np.arange(b.stop - b.start)    # [x, y, z] per point

    def sparsity(self, prior_info: 'PriorInfo') -> csr_matrix:
        """
        Jacobian sparsity pattern (once at setup).
        Prior blocks are dense: SRIM couples all the parameters of a block.
        """

        C, P, N = self.nb_cams, self.nb_frames, self.nb_points

        optim_cam_indices = np.array(self.optim_cams, dtype=np.int64)

        nb_residuals = 2 * P * C * N
        nb_depth_residuals = P * C * N

        # One observation per (camera, frame, point), same order as residuals
        nb_obs = C * P * N
        obs = np.arange(nb_obs)
        c_idx, p_idx, n_idx = np.unravel_index(obs, (C, P, N))

        obs_rows, obs_cols = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.int64)]

        def depends(rows, first_cols, width):
            obs_rows.append(np.repeat(rows, width))
            obs_cols.append((np.asarray(first_cols)[:, None] + np.arange(width)[None, :]).ravel())

        # Camera intrinsics
        intr_set_idx = np.zeros(nb_obs, dtype=np.int64) if self.is_shared else c_idx
        for name, n in (('K', self.nb_k), ('D', self.nb_dist)):
            if name in self:
                depends(obs, self.blocks[name].start + intr_set_idx * n, n)

        # Camera extrinsics
        if 'extrinsics' in self:
            start = self.blocks['extrinsics'].start
            nb_optim_cams = len(optim_cam_indices)
            optim_pos = np.full(C, -1, dtype=np.int64)
            optim_pos[optim_cam_indices] = np.arange(nb_optim_cams)

            movable = optim_pos[c_idx] >= 0
            pos = optim_pos[c_idx[movable]]
            depends(obs[movable], start + pos * 3, 3)
            depends(obs[movable], start + nb_optim_cams * 3 + pos * 3, 3)

        # Object poses
        if 'object_poses' in self:
            start = self.blocks['object_poses'].start
            depends(obs, start + p_idx * 3, 3)
            depends(obs, start + P * 3 + p_idx * 3, 3)

        # 3D points
        if 'object_points' in self:
            # Rigid object with poses optimised: all frames refer to the same N points. Otherwise N points per frame
            point_idx = n_idx if not self.fix_object_poses else p_idx * N + n_idx
            depends(obs, self.blocks['object_points'].start + point_idx * 3, 3)

        obs_rows = np.concatenate(obs_rows)
        obs_cols = np.concatenate(obs_cols)
        S_obs = csr_matrix((np.ones(len(obs_rows), dtype=bool), (obs_rows, obs_cols)), shape=(nb_obs, self.size))

        # 2 reproj rows (u, v) + 1 depth barrier row per observation
        S = sparse_vstack([S_obs[np.repeat(obs, 2)], S_obs], format='lil')
        curr_row = nb_residuals + nb_depth_residuals

        if prior_info.extrinsics_srim is not None and 'extrinsics' in self:
            nb_optim_cams = len(optim_cam_indices)
            S.resize(curr_row + 6 * nb_optim_cams, self.size)
            for i in range(nb_optim_cams):
                S[curr_row + 6 * i:curr_row + 6 * i + 6, self.extrinsics_indices(i)] = True
            curr_row += 6 * nb_optim_cams

        if prior_info.intrinsics_srim is not None:
            dim = self.intrinsics_dim
            S.resize(curr_row + self.nb_sets * dim, self.size)
            for s in range(self.nb_sets):
                S[curr_row + s * dim:curr_row + (s + 1) * dim, self.intrinsics_indices(s)] = True
            curr_row += self.nb_sets * dim

        if prior_info.points_mean is not None:
            b = self.blocks['object_points']
            S.resize(curr_row + b.stop - b.start, self.size)
            S[curr_row + np.arange(b.stop - b.start), np.arange(b.start, b.stop)] = True

        return S.tocsr()

    def residual_labels(self, nb_rows: int, camera_names: Optional[Sequence[str]] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        (sections, groups) of the nb_rows residuals, in the order of the cost function and sparsity():
        reprojection (u, v) per camera and frame, depth barrier per camera, then priors.
        """

        C, P, N = self.nb_cams, self.nb_frames, self.nb_points
        nb_obs = C * P * N
        nb_priors = nb_rows - 3 * nb_obs
        if nb_priors < 0:
            raise ValueError(f"{nb_rows} residuals, expected at least {3 * nb_obs}")

        cams = np.array(list(camera_names) if camera_names is not None else [f'Cam {c}' for c in range(C)])
        c, p, _ = np.unravel_index(np.arange(nb_obs), (C, P, N))

        sections = np.concatenate([np.repeat(cams[c], 2), np.full(nb_obs, 'Depth'), np.full(nb_priors, 'Priors')])
        groups = np.concatenate([np.repeat(np.char.add('F', p.astype(str)), 2), cams[c], np.full(nb_priors, '')])

        return sections, groups

    def split_covariance(self, camera_cov: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Camera part of the covariance -> per-set intrinsics (sets, dim, dim) and per-camera extrinsics (C-1, 6, 6)
        (or (C, 6, 6) without origin camera), or None.
        """

        extr = None
        if 'extrinsics' in self:
            extr = np.zeros((len(self.optim_cams), 6, 6))
            for i in range(len(self.optim_cams)):
                idx = self.extrinsics_indices(i)
                extr[i] = camera_cov[np.ix_(idx, idx)]

        intr = None
        if 'K' in self or 'D' in self:
            intr = np.zeros((self.nb_sets, self.intrinsics_dim, self.intrinsics_dim))
            for s in range(self.nb_sets):
                idx = self.intrinsics_indices(s)
                intr[s] = camera_cov[np.ix_(idx, idx)]

        return intr, extr


def scene_scale(cameras_poses, object_points, object_poses, visibility_mask) -> Optional[float]:
    """
    Pure NumPy. Median distance between cameras and the points they see (or None).

    Args:
        cameras_poses: Camera-to-world poses (C, 4, 4)
        object_points: 3D points (N, 3), or (P * N, 3) in world coordinates
        object_poses: Object-to-world poses (P, 4, 4), or None if the points are in world coordinates
        visibility_mask: (C, P, N)
    """

    if object_points is None:
        return None

    X = np.asarray(object_points, dtype=np.float64)

    if object_poses is not None:
        X = np.asarray(transform_points(X, np.asarray(object_poses, dtype=np.float64)))
    else:
        X = X.reshape(-1, np.shape(visibility_mask)[-1], 3)

    centres = np.asarray(cameras_poses, dtype=np.float64)[:, :3, 3]
    dist = np.linalg.norm(X[None] - centres[:, None, None], axis=-1)
    dist = np.broadcast_to(dist, np.shape(visibility_mask))[np.asarray(visibility_mask) > 0]
    scale = float(np.median(dist)) if dist.size else 0.0

    return scale if scale > 0 else None
