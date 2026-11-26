"""
Layout of the optimisation vector: spec, scales, bounds, packing and unpacking.
"""
from typing import Dict, Optional, Tuple

import numpy as np

from lucida.core.commons import dist_coeffs_names
from lucida.geometry import transform_points
from .backend import jnp


def _get_parameter_spec(
        nb_cams, nb_frames, nb_points,
        nb_points_to_optim, origin_cam_idx, distortion_model,
        fix_intrinsics, fix_extrinsics, fix_object_points,
        fix_object_poses, fix_aspect_ratio, shared_intrinsics
):
    """Pure NumPy. Defines the structure of the optimization vector X."""

    spec = {'config': locals()}
    spec['blocks'] = {}
    current_offset = 0

    optim_cam_indices = tuple(c for c in range(nb_cams) if origin_cam_idx is None or c != origin_cam_idx)
    spec['config']['optim_cam_indices'] = optim_cam_indices

    is_shared = shared_intrinsics and nb_cams > 1
    nb_intr_sets = 1 if is_shared else nb_cams

    # Determine size and index for JAX
    nb_dist_coeffs = len(dist_coeffs_names(distortion_model))
    spec['config']['n_d_size'] = nb_dist_coeffs

    # Internal JAX kernel dist_model_idx logic
    if distortion_model == 'fisheye':
        spec['config']['dist_model_idx'] = 99
    else:
        spec['config']['dist_model_idx'] = nb_dist_coeffs

    if not fix_intrinsics:
        size_per_set = 3 if fix_aspect_ratio else 4
        size_cam_mat = size_per_set * nb_intr_sets
        spec['blocks']['K'] = {'offset': current_offset, 'size': size_cam_mat}
        current_offset += size_cam_mat

        if nb_dist_coeffs > 0:
            size_dist = nb_dist_coeffs * nb_intr_sets
            spec['blocks']['D'] = {'offset': current_offset, 'size': size_dist}
            current_offset += size_dist

    if not fix_extrinsics:
        nb_optim_cams = len(optim_cam_indices)
        spec['blocks']['extrinsics'] = {'offset': current_offset, 'size': 6 * nb_optim_cams}
        current_offset += 6 * nb_optim_cams

    if not fix_object_poses and nb_frames > 0:
        spec['blocks']['object_poses'] = {'offset': current_offset, 'size': 6 * nb_frames}
        current_offset += 6 * nb_frames

    if not fix_object_points and nb_points_to_optim > 0:
        spec['blocks']['object_points'] = {'offset': current_offset, 'size': 3 * nb_points_to_optim}
        current_offset += 3 * nb_points_to_optim

    spec['total_size'] = current_offset
    return spec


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


def _get_parameter_scales(spec, initial_params, images_sizes_wh, depth: float):
    """Pure NumPy. Computes characteristic scales for optimiser."""

    cfg = spec['config']
    C = cfg['nb_cams']
    P = cfg['nb_frames']

    is_shared = cfg['shared_intrinsics'] and C > 1
    nb_intr_sets = 1 if is_shared else C
    scales = np.ones(spec['total_size'], dtype=np.float64)

    if 'K' in spec['blocks']:
        info = spec['blocks']['K']
        size_per_set = info['size'] // nb_intr_sets
        K_init = initial_params.get('K', None)

        for i in range(nb_intr_sets):
            cam_idx = 0 if is_shared else i
            w, h = images_sizes_wh[cam_idx]
            offset = info['offset'] + i * size_per_set
            f_val = (K_init[cam_idx, 0, 0] + K_init[cam_idx, 1, 1]) / 2.0 if K_init is not None else 0.0
            f_scale = max(float(f_val), 0.1 * max(w, h))

            if cfg['fix_aspect_ratio']:
                scales[offset:offset + 3] = [f_scale, w, h]
            else:
                scales[offset:offset + 4] = [f_scale, f_scale, w, h]

    if 'extrinsics' in spec['blocks']:
        info = spec['blocks']['extrinsics']
        nb_optim_cams = len(cfg['optim_cam_indices'])
        t_scales = np.ones(3 * nb_optim_cams)

        # Spread of the cameras (unless very close together)
        if 'camera_tvecs' in initial_params:
            spread = float(np.mean(np.std(initial_params['camera_tvecs'], axis=0)))
            t_scales[:] = max(spread, 0.01 * depth)

        scales[info['offset']:info['offset'] + info['size']] = np.concatenate(
            [np.full(3 * nb_optim_cams, 0.1), t_scales])

    if 'object_poses' in spec['blocks']:
        info = spec['blocks']['object_poses']
        scales[info['offset']:info['offset'] + info['size']] = np.concatenate([np.full(3 * P, 0.1),
                                                                               np.full(3 * P, 0.01 * depth)])

    if 'object_points' in spec['blocks']:
        info = spec['blocks']['object_points']
        scales[info['offset']:info['offset'] + info['size']] = 0.01 * depth

    return scales


def _get_bounds(spec, images_sizes_wh, k_lim: float = 0.1, k_higher: float = 0.05, p_lim: float = 0.05):
    """
    Pure NumPy. Computes bounds for optimiser.
    """
    cfg = spec['config']
    lb = np.full(spec['total_size'], -np.inf)
    ub = np.full(spec['total_size'], np.inf)

    if 'K' in spec['blocks']:
        info = spec['blocks']['K']
        is_shared = cfg['shared_intrinsics']
        nb_sets = 1 if is_shared else cfg['nb_cams']
        size_per_set = info['size'] // nb_sets

        for i in range(nb_sets):
            offset = info['offset'] + i * size_per_set
            w, h = images_sizes_wh[0 if is_shared else i]

            # Intrinsic bounds (fx, fy, cx, cy)
            if cfg['fix_aspect_ratio']:
                lb[offset:offset + 3] = [10.0, -w, -h]
                ub[offset:offset + 3] = [100000.0, 2 * w, 2 * h]
            else:
                lb[offset:offset + 4] = [10.0, 10.0, -w, -h]
                ub[offset:offset + 4] = [100000.0, 100000.0, 2 * w, 2 * h]

    # Distortion bounds
    if 'D' in spec['blocks']:
        info = spec['blocks']['D']
        nb_dist_coeffs = cfg['n_d_size']
        nb_sets = 1 if cfg['shared_intrinsics'] else cfg['nb_cams']
        model = cfg['distortion_model']

        if model == 'fisheye':
            # k1, k2, k3, k4
            dist_bounds_map = [(-k_lim, k_lim)] * 4
        else:
            # k1, k2, p1, p2, k3, k4, k5, k6
            dist_bounds_map = [
                (-k_lim, k_lim), (-k_lim, k_lim),
                (-p_lim, p_lim), (-p_lim, p_lim),
                (-k_lim, k_lim),
                (-k_higher, k_higher), (-k_higher, k_higher), (-k_higher, k_higher)
            ]

        # Slice to current model size
        bounds_to_use = dist_bounds_map[:nb_dist_coeffs]

        dist_lb = [b[0] for b in bounds_to_use]
        dist_ub = [b[1] for b in bounds_to_use]

        # Tile for all cameras
        dist_lb = np.tile(dist_lb, nb_sets)
        dist_ub = np.tile(dist_ub, nb_sets)

        lb[info['offset']:info['offset'] + info['size']] = dist_lb
        ub[info['offset']:info['offset'] + info['size']] = dist_ub

    return lb, ub


def _distortion_near_bounds(spec, x, lb, ub, near_bound_fraction=0.8):
    """
    Pure NumPy. Lists the distortion coefficients that ended up close to their bounds.
    """

    if 'D' not in spec['blocks']:
        return []

    cfg = spec['config']
    info = spec['blocks']['D']
    nb_sets = 1 if cfg['shared_intrinsics'] else cfg['nb_cams']
    nb_coeffs = info['size'] // nb_sets
    coeff_names = dist_coeffs_names(cfg['distortion_model'])

    messages = []
    for s in range(nb_sets):
        label = 'shared' if (nb_sets == 1 and cfg['nb_cams'] > 1) else f'cam {s}'

        for j in range(nb_coeffs):
            idx = info['offset'] + s * nb_coeffs + j
            lo, hi = lb[idx], ub[idx]
            frac = abs(x[idx] - 0.5 * (hi + lo)) / (0.5 * (hi - lo))  # 0 at centre, 1 at a bound

            if frac >= near_bound_fraction:
                messages.append(f"{label}: {coeff_names[j]}={x[idx]:+.4f} "
                                f"at {100 * frac:.0f}% of its bounds [{lo:g}, {hi:g}]")
    return messages


def _pack_params_numpy(spec, K, D, camera_rvecs, camera_tvecs, object_points, object_rvecs, object_tvecs):
    """
    Packs initial parameters into the optimization vector x0 using NumPy.
    This runs once at setup.
    """
    cfg = spec['config']
    parts = []
    is_shared = cfg['shared_intrinsics'] and cfg['nb_cams'] > 1

    if 'K' in spec['blocks']:
        # Extract f, cx, cy
        if cfg['fix_aspect_ratio']:
            f = (K[:, 0, 0] + K[:, 1, 1]) * 0.5
            block = np.column_stack([f, K[:, 0, 2], K[:, 1, 2]])
        else:
            block = np.column_stack([K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]])

        parts.append(np.mean(block, axis=0) if is_shared else block.ravel())

    if 'D' in spec['blocks']:
        nb_dist_coeffs = cfg['n_d_size']
        block = D[:, :nb_dist_coeffs]
        parts.append(np.mean(block, axis=0) if is_shared else block.ravel())

    if 'extrinsics' in spec['blocks']:
        optim_cams = list(cfg['optim_cam_indices'])
        parts.append(camera_rvecs[optim_cams].ravel())
        parts.append(camera_tvecs[optim_cams].ravel())

    if 'object_poses' in spec['blocks']:
        parts.append(object_rvecs.ravel())
        parts.append(object_tvecs.ravel())

    if 'object_points' in spec['blocks']:
        parts.append(object_points.ravel())

    return np.concatenate(parts) if parts else np.array([])


def _unpack_params_jax(spec, x, fixed_params):
    """Unpacks parameters inside the cost function using JAX."""

    cfg = spec['config']
    C, P = cfg['nb_cams'], cfg['nb_frames']
    is_shared = cfg['shared_intrinsics'] and C > 1

    # Start with fixed defaults
    K = fixed_params['K']  # (C, 3, 3)
    D = fixed_params['D']  # (C, nb_dist_coeffs)

    # Intrinsics
    if 'K' in spec['blocks']:
        info = spec['blocks']['K']
        vals = x[info['offset']:info['offset'] + info['size']]

        size_set = 3 if cfg['fix_aspect_ratio'] else 4
        block = vals.reshape(-1, size_set)  # (sets, params)

        if is_shared:
            block = jnp.tile(block, (C, 1))

        if cfg['fix_aspect_ratio']:
            K = K.at[:, 0, 0].set(block[:, 0])
            K = K.at[:, 1, 1].set(block[:, 0])
            K = K.at[:, 0, 2].set(block[:, 1])
            K = K.at[:, 1, 2].set(block[:, 2])
        else:
            K = K.at[:, 0, 0].set(block[:, 0])
            K = K.at[:, 1, 1].set(block[:, 1])
            K = K.at[:, 0, 2].set(block[:, 2])
            K = K.at[:, 1, 2].set(block[:, 3])

    if 'D' in spec['blocks']:
        info = spec['blocks']['D']
        vals = x[info['offset']:info['offset'] + info['size']]
        nb_dist_coeffs = cfg['n_d_size']
        block = vals.reshape(-1, nb_dist_coeffs)
        if is_shared:
            block = jnp.tile(block, (C, 1))
        D = D.at[:, :nb_dist_coeffs].set(block)

    # Extrinsics
    camera_rvecs = fixed_params['camera_rvecs']
    camera_tvecs = fixed_params['camera_tvecs']

    if 'extrinsics' in spec['blocks']:
        info = spec['blocks']['extrinsics']
        vals = x[info['offset']:info['offset'] + info['size']]
        nb_opt = len(cfg['optim_cam_indices'])
        r_opt = vals[:3 * nb_opt].reshape(nb_opt, 3)
        t_opt = vals[3 * nb_opt:].reshape(nb_opt, 3)

        optim_indices = jnp.array(cfg['optim_cam_indices'], dtype=jnp.int32)
        camera_rvecs = camera_rvecs.at[optim_indices].set(r_opt)
        camera_tvecs = camera_tvecs.at[optim_indices].set(t_opt)

    # Object poses
    object_rvecs = fixed_params.get('object_rvecs')
    object_tvecs = fixed_params.get('object_tvecs')

    if 'object_poses' in spec['blocks']:
        info = spec['blocks']['object_poses']
        vals = x[info['offset']:info['offset'] + info['size']]
        object_rvecs = vals[:3 * P].reshape(P, 3)
        object_tvecs = vals[3 * P:].reshape(P, 3)

    # Points
    object_points = fixed_params.get('object_points')
    if 'object_points' in spec['blocks']:
        info = spec['blocks']['object_points']
        vals = x[info['offset']:info['offset'] + info['size']]
        object_points = vals.reshape(-1, 3)

    return K, D, camera_rvecs, camera_tvecs, object_points, object_rvecs, object_tvecs


def _extract_current_intrinsics_vector(K, D, spec):
    """
    Extracts the current intrinsics as a flat vector matching the prior mean format.
    Used for computing intrinsics prior residuals.
    """
    cfg = spec['config']
    is_shared = cfg['shared_intrinsics'] and cfg['nb_cams'] > 1
    K_use = K[:1] if is_shared else K
    D_use = D[:1] if is_shared else D
    parts = []

    if 'K' in spec['blocks']:
        if cfg['fix_aspect_ratio']:
            f = K_use[:, 0, 0]
            parts.append(jnp.column_stack([f, K_use[:, 0, 2], K_use[:, 1, 2]]))
        else:
            parts.append(jnp.column_stack([
                K_use[:, 0, 0], K_use[:, 1, 1],
                K_use[:, 0, 2], K_use[:, 1, 2]
            ]))

    if 'D' in spec['blocks']:
        nb_dist_coeffs = cfg['n_d_size']
        parts.append(D_use[:, :nb_dist_coeffs])

    return jnp.concatenate(parts, axis=-1)  # (nb_sets, dim)


def _local_block_layout(spec: Dict) -> Optional[Tuple[int, int, np.ndarray]]:
    """
    Per-frame / per-point parameters that can be eliminated with Schur complement.

    A single such block (object poses or object points) placed after all the camera parameters.
    Returns (offset, block size, order), where order groups each frame's (or point's) parameters together.
    """
    blocks = spec['blocks']
    local = [name for name in ('object_poses', 'object_points') if name in blocks]
    if len(local) != 1:
        return None
    info = blocks[local[0]]
    if info['offset'] + info['size'] != spec['total_size']:
        return None

    if local[0] == 'object_poses':
        # all rvecs, all tvecs -> [rvec_p, tvec_p] per frame
        P = info['size'] // 6
        first = np.concatenate([3 * np.arange(P)[:, None], 3 * P + 3 * np.arange(P)[:, None]], axis=1)   # (P, 2)
        order = (first[:, :, None] + np.arange(3)[None, None, :]).ravel()
        return info['offset'], 6, order

    return info['offset'], 3, np.arange(info['size'])     # [x, y, z] per point
