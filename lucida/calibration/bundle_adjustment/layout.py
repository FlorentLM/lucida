"""
Layout of the optimisation vector: blocks, packing and unpacking, scales, bounds, Jacobian sparsity.
"""
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import csr_matrix, vstack as sparse_vstack

from lucida.core.commons import dist_coeffs_names, EXTRINSICS_NAMES
from lucida.core.intrinsics import Intrinsics
from lucida.geometry import transform_points, rotation_matrix, right_jacobian
from lucida.jaxconf import jnp

if TYPE_CHECKING:
    from lucida.calibration.profiles import DistortionBounds
    from .priors import PriorInfo


# A lens is considered 'long' if k1 = 1.0 moves the image corners by less than that
MIN_CORNER_EFFECT = 0.1     # 10% of distance to the centre


def long_lens_factor(K: ArrayLike, images_sizes_wh: ArrayLike) -> np.ndarray:
    """k1 grows as f^2 for the same distortion in the image."""
    r = 0.5 * np.hypot(*np.asarray(images_sizes_wh, dtype=np.float64).T) / np.asarray(K)[:, 0, 0]
    return np.maximum(1.0, MIN_CORNER_EFFECT / r ** 2)


class ParameterLayout:
    """
    Structure of the optimisation vector x in blocks (only the free parameters):
        [K (per intrinsics set) | D (per set) | extrinsics (rvecs, tvecs) | hand-eye (rvec, tvec) | object poses (rvecs, tvecs) | object points]

    Object poses is the only per-frame block.
    """

    def __init__(self,
             nb_cams: int,
             nb_frames: int,
             nb_points: int,
             nb_points_to_optim: int,
             origin_cam_idx: Optional[int],
             distortion_model: str,
             fixed: Union[str, Sequence[str]] = (),
             shared: Sequence[Tuple[Sequence[str], Optional[Sequence[int]]]] = (),  # (parameters, cameras or None: all)
             silent: bool = False,
             pixel_ratio: ArrayLike = 1.0,    # fx / fy where it is fixed (scalar, or one per camera)
             focals: Optional[ArrayLike] = None,         # (C,) Starting focals (= the ratios kept by 'lens_focal')
             nb_tied_points: int = 0,    # The first optimised points can depend on each other (known distances)
             hand_eye: bool = False      # Pose of the object on the robot that carries it
         ):

        fixed = {fixed} if isinstance(fixed, str) else set(fixed)

        self.nb_cams = nb_cams
        self.nb_frames = nb_frames
        self.nb_points = nb_points
        self.nb_tied_points = nb_tied_points
        self.origin_cam_idx = origin_cam_idx
        self.distortion_model = distortion_model
        self.silent = silent

        self.optim_cams = tuple(c for c in range(nb_cams) if origin_cam_idx is None or c != origin_cam_idx)

        self.dist_names = dist_coeffs_names(distortion_model)
        self.nb_dist = len(self.dist_names)
        self.k_names = ['f', 'cx', 'cy'] if 'pixel_ratio' in fixed else ['fx', 'fy', 'cx', 'cy']
        self.nb_k = len(self.k_names)

        self.fixed = self._resolve_fixed(fixed)
        self.k_free = np.array([i for i, n in enumerate(self.k_names) if n not in self.fixed], dtype=np.int64)
        self.d_free = np.array([i for i, n in enumerate(self.dist_names) if n not in self.fixed], dtype=np.int64)

        # BA layout -> stored layout (per camera) and vice versa
        n = self.nb_k + self.nb_dist
        to_stored = np.eye(n) if self.nb_k == 4 else np.eye(n)[[0, *range(n)]]

        self._from_stored = (to_stored / to_stored.sum(axis=0)).T
        self._to_stored = np.tile(to_stored, (nb_cams, 1, 1))

        if self.nb_k == 3:
            r = np.broadcast_to(pixel_ratio, nb_cams)
            self._to_stored[:, :2, 0] = 2.0 * np.column_stack([r, np.ones(nb_cams)]) / (1.0 + r)[:, None]  # fx/f, fy/f

        # Shared parameters: owner[c, j] = the camera whose slot camera c uses for its free intrinsic j
        names = [(self.k_names + self.dist_names)[i] for i in self.intr_free]
        f_names = self.k_names[:-2]

        self.owner = np.tile(np.arange(nb_cams)[:, None], (1, len(names)))

        taken = np.zeros(self.owner.shape, dtype=bool)
        ratios = np.ones(nb_cams)

        for params, cams in shared:
            params = {params} if isinstance(params, str) else set(params)

            cams = np.arange(nb_cams) if cams is None else np.unique(np.asarray(cams, dtype=np.int64))

            resolved = self._resolve_fixed(params - {'lens_focal'}) | (set(f_names) if 'lens_focal' in params else set())

            if resolved - set(self.k_names + self.dist_names):
                raise ValueError(f"Only intrinsics can be shared, got {sorted(params)}.")

            cols = [j for j, name in enumerate(names) if name in resolved]

            if len(cams) < 2 or not cols:
                continue

            if taken[np.ix_(cams, cols)].any():
                raise ValueError(f"A camera shares {sorted(params)} twice (cameras {cams.tolist()}).")

            taken[np.ix_(cams, cols)] = True
            self.owner[np.ix_(cams, cols)] = cams[0]

            if 'lens_focal' in params and any(names[j] in f_names for j in cols):
                f = np.asarray(focals, dtype=np.float64)[cams]
                ratios[cams] = f / f.mean()

        # 'lens_focal': BA focal = stored focal / ratio (stored -> BA layout per camera)
        self.focal_ratios = None

        if np.any(ratios != 1.0):
            self.focal_ratios = ratios

            f_cols = list(range(len(f_names)))

            self._to_stored[:, :, f_cols] *= ratios[:, None, None]
            self._from_stored = np.tile(self._from_stored, (nb_cams, 1, 1))
            self._from_stored[:, f_cols] /= ratios[:, None, None]

        # Slots in x: per camera in order, new one for each parameter not shared with an earlier camera
        nk = len(self.k_free)
        index = np.zeros(self.owner.shape, dtype=np.int64)

        sizes = {}
        for block, cols in (('K', range(nk)), ('D', range(nk, len(names)))):
            slots = {}

            for c in range(nb_cams):
                for j in cols:
                    index[c, j] = slots.setdefault((self.owner[c, j], j), len(slots))

            if slots:
                sizes[block] = len(slots)

        if 'extrinsics' not in self.fixed:
            sizes['extrinsics'] = 6 * len(self.optim_cams)

        if hand_eye:
            sizes['hand_eye'] = 6

        local = {}
        if 'poses' not in self.fixed and nb_frames > 0:
            local['object_poses'] = 6 * nb_frames

        if 'points' not in self.fixed and nb_points_to_optim > 0:
            local['object_points'] = 3 * nb_points_to_optim

        sizes.update(reversed(local.items()))

        self.blocks: Dict[str, slice] = {}

        offset = 0
        for name, size in sizes.items():
            self.blocks[name] = slice(offset, offset + size)
            offset += size
        self.size = offset

        self._k_index = index[:, :nk] + (self.blocks['K'].start if 'K' in self.blocks else 0)
        self._d_index = index[:, nk:] + (self.blocks['D'].start if 'D' in self.blocks else 0)

    def _resolve_fixed(self, names: set) -> frozenset:
        """
        Sanitised parameters names (BA layout). Distortion coefficients the model does not have are ignored.
        """
        f_names = self.k_names[:-2]
        groups = {
            'intrinsics': self.k_names + self.dist_names,
            'K': self.k_names,
            'D': self.dist_names,
            'f': f_names,
            'fx': f_names[:1],
            'fy': f_names[-1:]
        }

        all_coeffs = dist_coeffs_names('tilted')
        absent = set(all_coeffs) - set(self.dist_names)

        known = [*groups, 'extrinsics', 'points', 'poses', 'pixel_ratio', 'cx', 'cy', *all_coeffs]

        for name in names:
            if name not in known:
                raise ValueError(f"Unknown fixed parameter {name!r} (expected one of {known}).")

        return frozenset(n for name in names - absent for n in groups.get(name, [name]))

    @property
    def intr_free(self) -> np.ndarray:
        """Indices of the free parameters in one intrinsics set (BA layout)."""
        return np.concatenate([self.k_free, self.nb_k + self.d_free])

    @property
    def key(self) -> tuple:
        """
        Everything the structure (sparsity) depends on.
        """
        return (
            self.nb_cams, self.nb_frames, self.nb_points, self.size, self.origin_cam_idx, self.distortion_model,
            self.fixed, tuple((k, b.start, b.stop) for k, b in self.blocks.items()), self.owner.tobytes()
        )

    @property
    def trace_key(self) -> tuple:
        """
        Everything the traced cost depends on (compiled cost is reused for an equal key).
        Arrays that change with the data (to_stored, from_stored: pixel ratio, focal ratios) are arguments.
        """
        return self.key + (tuple(self.k_names), self.silent, self.focal_ratios is None, self._from_stored.ndim)

    def arrays(self) -> dict:
        """The layout's data-dependent arrays."""
        return {'to_stored': self._to_stored, 'from_stored': self._from_stored}

    def __contains__(self, block: str) -> bool:
        return block in self.blocks

    @property
    def intrinsics_dim(self) -> int:
        """Free intrinsics of one camera."""
        return len(self.k_free) + len(self.d_free)

    @property
    def nb_camera_params(self) -> int:
        """Size of the shared part (intrinsics, extrinsics, hand-eye) before per-frame / per-point blocks."""
        return min((self.blocks[k].start for k in ('object_poses', 'object_points') if k in self), default=self.size)

    # Index helpers

    def intrinsics_indices(self, c: int) -> List[int]:
        """Indices in x of camera c's free intrinsics ([K, D])."""
        return [int(i) for i in self._k_index[c]] + [int(i) for i in self._d_index[c]]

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
        intr_names = [(self.k_names + self.dist_names)[i] for i in self.intr_free]
        out = [None] * self.size

        users = {}

        for c in range(self.nb_cams):

            for i, name in zip(self.intrinsics_indices(c), intr_names):
                users.setdefault(i, (name, []))[1].append(cams[c])

        for i, (name, members) in users.items():
            entity = members[0] if len(members) == 1 else 'Shared' if len(members) == self.nb_cams else '+'.join(members)
            out[i] = ('Cameras', entity, name)

        if 'extrinsics' in self:
            for k, c in enumerate(self.optim_cams):
                for i, name in zip(self.extrinsics_indices(k), EXTRINSICS_NAMES):
                    out[i] = ('Cameras', cams[c], name)

        if 'hand_eye' in self:
            for i, name in enumerate(EXTRINSICS_NAMES):
                out[self.blocks['hand_eye'].start + i] = ('Robot', 'Hand-eye', name)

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

    def intrinsics_vector(self, K, D, xp=np, from_stored=None):
        """Free intrinsics of each camera (C, intrinsics_dim). NumPy or JAX."""

        from_stored = self._from_stored if from_stored is None else from_stored

        stored = xp.concatenate([
            xp.column_stack([K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]]),
            D[:, :self.nb_dist]
        ], axis=-1)

        if from_stored.ndim == 3:     # per camera
            return xp.einsum('sn,sbn->sb', stored, xp.asarray(from_stored[:, self.intr_free]))

        return stored @ from_stored[self.intr_free].T

    def from_stored(self, cov) -> Optional[np.ndarray]:
        """
        Intrinsics covariance(s) [fx, fy, ...] -> BA layout.
        None if size does not match distortion model.
        """
        cov = np.asarray(cov, dtype=np.float64)
        if cov.shape[-1] != self._to_stored.shape[1]:
            return None

        cov = self._from_stored @ cov @ self._from_stored.swapaxes(-1, -2)

        free = self.intr_free
        if len(free) == cov.shape[-1]:
            return cov

        return np.linalg.inv(np.linalg.inv(cov)[..., free[:, None], free])

    def to_stored(self, cov, prior=None) -> np.ndarray:
        """
        BA layout -> intrinsics covariance(s) [fx, fy, ...] (fx and fy fully correlated if 'pixel_ratio' is fixed).
        """

        B = self._to_stored[:, :, self.intr_free]
        cov = B @ np.asarray(cov, dtype=np.float64) @ B.swapaxes(-1, -2)

        idx = np.flatnonzero(~B[0].any(axis=1))    # fixed
        m = B.shape[1]

        if prior is not None and np.shape(prior)[-1] == m:
            prior = np.asarray(prior, dtype=np.float64).reshape(-1, m, m)

            if len(prior) == len(cov):
                cov[..., idx[:, None], idx] = prior[:, idx[:, None], idx]
            else:
                cov[..., idx[:, None], idx] = prior[0][idx[:, None], idx]

        else:
            cov[..., idx, idx] = Intrinsics.placeholder_variance

        return cov

    def pack(self, K, D, camera_rvecs, camera_tvecs, object_points, object_rvecs, object_tvecs, hand_eye=None) -> np.ndarray:
        """Initial parameters -> x0 (NumPy, once at setup)."""
        K, D, camera_rvecs, camera_tvecs, object_points, object_rvecs, object_tvecs = (
            None if a is None else np.asarray(a) for a in (K, D, camera_rvecs, camera_tvecs, object_points, object_rvecs,
                                                           object_tvecs))
        parts = []

        if 'K' in self or 'D' in self:
            intr = self.intrinsics_vector(K, D)

            for name, cols in (('K', slice(0, len(self.k_free))), ('D', slice(len(self.k_free), None))):

                if name in self:    # Shared parameters: mean of n cameras
                    k = (self._k_index if name == 'K' else self._d_index) - self.blocks[name].start
                    mean = np.bincount(k.ravel(), weights=intr[:, cols].ravel()) / np.bincount(k.ravel())
                    parts.append(mean)

        if 'extrinsics' in self:
            optim_cams = list(self.optim_cams)
            parts.append(camera_rvecs[optim_cams].ravel())
            parts.append(camera_tvecs[optim_cams].ravel())

        if 'hand_eye' in self:
            parts.append(np.asarray(hand_eye).ravel())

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
        to_stored = fixed_params.get('to_stored', self._to_stored)

        K = fixed_params['K']  # (C, 3, 3)
        D = fixed_params['D']  # (C, nb_dist_coeffs)

        if 'K' in self:
            block = x[self._k_index]    # (C, free params)

            entries = {'f': [(0, 0), (1, 1)], 'fx': [(0, 0)], 'fy': [(1, 1)], 'cx': [(0, 2)], 'cy': [(1, 2)]}
            for col, k in enumerate(self.k_free):
                for i, j in entries[self.k_names[k]]:
                    name = self.k_names[k]
                    if name == 'f':
                        scale = to_stored[:, i, 0]
                    elif name in ('fx', 'fy') and self.focal_ratios is not None:
                        scale = to_stored[:, i, k]
                    else:
                        scale = 1.0
                    K = K.at[:, i, j].set(block[:, col] * scale)

        if 'D' in self:
            D = D.at[:, self.d_free].set(x[self._d_index])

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

            for i in reversed(range(self.nb_cams)):     # Shared: first camera's
                w, h = images_sizes_wh[i]

                f_val = (K_init[i, 0, 0] + K_init[i, 1, 1]) / 2.0 if K_init is not None else 0.0

                if self.focal_ratios is not None:
                    f_val = f_val / self.focal_ratios[i]

                f_scale = max(float(f_val), 0.1 * max(w, h))

                per_param = [f_scale] * (self.nb_k - 2) + [w, h]
                scales[self._k_index[i]] = np.asarray(per_param, dtype=np.float64)[self.k_free]

        if 'extrinsics' in self:
            nb_optim_cams = len(self.optim_cams)
            t_scales = np.ones(3 * nb_optim_cams)

            # Spread of the cameras (unless very close together)
            if 'camera_tvecs' in initial_params:
                spread = float(np.mean(np.std(initial_params['camera_tvecs'], axis=0)))
                t_scales[:] = max(spread, 0.01 * depth)

            scales[self.blocks['extrinsics']] = np.concatenate([np.full(3 * nb_optim_cams, 0.1), t_scales])

        if 'hand_eye' in self:
            scales[self.blocks['hand_eye']] = np.repeat([0.1, 0.01 * depth], 3)

        if 'object_poses' in self:
            P = self.nb_frames
            scales[self.blocks['object_poses']] = np.concatenate([np.full(3 * P, 0.1), np.full(3 * P, 0.01 * depth)])

        if 'object_points' in self:
            scales[self.blocks['object_points']] = 0.01 * depth

        return scales

    def bounds(self, K, images_sizes_wh, distortion_bounds: 'DistortionBounds') -> Tuple[np.ndarray, np.ndarray]:

        lb = np.full(self.size, -np.inf)
        ub = np.full(self.size, np.inf)

        if 'K' in self:

            for i in reversed(range(self.nb_cams)):     # Shared: first camera's
                w, h = images_sizes_wh[i]

                nb_f = self.nb_k - 2
                lo, hi = [10.0] * nb_f + [-w, -h], [100000.0] * nb_f + [2 * w, 2 * h]

                lb[self._k_index[i]] = np.asarray(lo, dtype=np.float64)[self.k_free]
                ub[self._k_index[i]] = np.asarray(hi, dtype=np.float64)[self.k_free]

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

            bound = np.tile(np.asarray(per_coeff, dtype=np.float64), (self.nb_cams, 1))

            if self.distortion_model != 'fisheye':
                radial = [n in ('k1', 'k2', 'k3') for n in self.dist_names]
                bound[:, radial] *= long_lens_factor(K, images_sizes_wh)[:, None]

            for i in reversed(range(self.nb_cams)):     # Shared
                lb[self._d_index[i]] = -bound[i, self.d_free]
                ub[self._d_index[i]] = bound[i, self.d_free]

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

    def step_basis(self, x: np.ndarray, cameras_poses: np.ndarray) -> Optional[csr_matrix]:
        """
        Basis of the solver's steps where f and distance are decoupled.
        Origin camera doesn't move: object poses, points in world coordinates, and other cameras do.
        """

        f_free = [j for j, i in enumerate(self.k_free) if self.k_names[i] in ('f', 'fx', 'fy')]
        scene_block = next((name for name in ('object_poses', 'object_points') if name in self), None)
        if not f_free or 'extrinsics' not in self or scene_block is None:
            return None

        b = self.blocks[scene_block]
        start = b.start + 3 * self.nb_frames if scene_block == 'object_poses' else b.start
        objects = np.arange(start, b.stop).reshape(-1, 3)

        extr = {c: self.extrinsics_indices(k) for k, c in enumerate(self.optim_cams)}
        scene = x[objects].mean(axis=0)

        rows = [np.arange(self.size)]
        cols = [np.arange(self.size)]
        values = [np.ones(self.size)]

        for c in range(self.nb_cams):
            f_cols = np.array(self.intrinsics_indices(c))[f_free]

            if c in extr:
                axis, centre = np.asarray(rotation_matrix(x[extr[c][:3]]))[:, 2], x[extr[c][3:]]
                moved, sign = np.array([extr[c][3:]]), -1.0
            else:
                axis, centre = cameras_poses[c][:3, 2], cameras_poses[c][:3, 3]
                moved, sign = np.concatenate([objects, [idx[3:] for idx in extr.values()]]), 1.0

            # Displacement per px of focal length
            v = sign * axis * (axis @ (scene - centre)) / x[f_cols].mean()

            for col in f_cols:
                rows.append(moved.ravel())
                cols.append(np.full(moved.size, col))
                values.append(np.tile(v / len(f_cols), len(moved)))

        return csr_matrix((
            np.concatenate(values),
            (np.concatenate(rows), np.concatenate(cols))
        ), shape=(self.size, self.size))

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

        start = b.start + 3 * self.nb_tied_points  # tied points stay with the shared params

        return start, 3, np.arange(b.stop - start)    # [x, y, z] per point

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
        for index in (self._k_index, self._d_index):
            obs_rows.append(np.repeat(obs, index.shape[1]))
            obs_cols.append(index[c_idx].ravel())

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
            point_idx = n_idx if 'poses' not in self.fixed else p_idx * N + n_idx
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

            S.resize(curr_row + self.nb_cams * dim, self.size)
            for c in range(self.nb_cams):
                S[curr_row + c * dim:curr_row + (c + 1) * dim, self.intrinsics_indices(c)] = True

            curr_row += self.nb_cams * dim

        if prior_info.points_mean is not None:
            b = self.blocks['object_points']

            S.resize(curr_row + b.stop - b.start, self.size)
            S[curr_row + np.arange(b.stop - b.start), np.arange(b.start, b.stop)] = True

            curr_row += b.stop - b.start

        if prior_info.distances is not None:
            pairs = np.asarray(prior_info.distance_pairs)

            S.resize(curr_row + len(pairs), self.size)
            cols = self.blocks['object_points'].start + 3 * pairs[:, :, None] + np.arange(3)    # (M, 2, 3)
            S[curr_row + np.arange(len(pairs))[:, None], cols.reshape(len(pairs), 6)] = True

            curr_row += len(pairs)

        if prior_info.robot_std is not None:
            poses, b = self.blocks['object_poses'].start, self.blocks['hand_eye']

            S.resize(curr_row + 6 * P, self.size)
            for p in range(P):
                rows = slice(curr_row + 6 * p, curr_row + 6 * p + 6)
                S[rows, b] = True
                S[rows, poses + 3 * p:poses + 3 * p + 3] = True
                S[rows, poses + 3 * (P + p):poses + 3 * (P + p) + 3] = True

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
        Camera part of the covariance -> per-camera intrinsics (C, dim, dim) and per-camera extrinsics (C-1, 6, 6)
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
            intr = np.zeros((self.nb_cams, self.intrinsics_dim, self.intrinsics_dim))

            for c in range(self.nb_cams):
                idx = self.intrinsics_indices(c)
                intr[c] = camera_cov[np.ix_(idx, idx)]

        return intr, extr

    def camera_covariance(self, cov: np.ndarray, camera_rvecs: np.ndarray) -> np.ndarray:
        """
        Camera part of the covariance -> (C * n, C * n), with for each cam:
            [w, d, fx, fy, cx, cy, distortion] with w, d small camera motions in its own frame
        """

        n = 10 + self.nb_dist
        B = np.zeros((self.nb_cams, n, len(cov)))

        for c in range(self.nb_cams):
            B[c][6:, self.intrinsics_indices(c)] = self._to_stored[c][:, self.intr_free]

        if 'extrinsics' in self:
            for k, c in enumerate(self.optim_cams):

                idx = self.extrinsics_indices(k)

                r = np.asarray(camera_rvecs[c], dtype=np.float64)

                B[c, :3, idx[:3]] = -right_jacobian(r).T
                B[c, 3:6, idx[3:]] = -rotation_matrix(r)

        B = B.reshape(self.nb_cams * n, -1)
        return B @ cov @ B.T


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
