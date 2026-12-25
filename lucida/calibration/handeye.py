import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from lucida.core.camera_rig import CameraRig
from lucida.calibration.boards import CalibrationTarget
from lucida.calibration.bundle_adjustment import run_bundle_adjustment, Priors, SolverSettings, loose_priors
from lucida.calibration.covariance import valid_prior
from lucida.calibration.pnp import solve_pnp
from lucida.calibration.profiles import Profile
from lucida.geometry import (
    invert_transform, project_to_views, project_to_views_multi, reprojection_metrics, rotation_vector, transform_points
)
from lucida.utils import read_text_table


logger = logging.getLogger(__name__)

MIN_POINTS = 6              # Per view
MIN_VIEWS = 6               # Per camera
MIN_AXES_ANGLE = 5.0        # Spread of the robot's rotation axes x rotation (degrees)
MAX_START_ERROR = 0.02      # of the focal length (median error of a usable start)


def _match_labels(labels: Sequence[str], images: Sequence[Sequence[Optional[Path]]]) -> np.ndarray:
    """
    Position of each label (name of an image, or the (last) number in that name) in the matched images, or -1."""

    names = {}
    numbers = {}

    for files in images:
        for i, file in enumerate(files):
            if file is not None:
                names[file.stem] = i

                for number in re.findall(r'\d+', file.stem)[-1:]:
                    numbers.setdefault(int(number), set()).add(i)

    def find(label):
        name = re.split(r'[/\\]', label)[-1]

        for candidate in (name, Path(name).stem):
            if candidate in names:
                return names[candidate]
            try:
                found = numbers.get(float(candidate), ())
            except ValueError:
                continue

            if len(found) > 1:
                raise ValueError(f"several images have the number {label}")
            if found:
                return next(iter(found))

        return -1

    return np.array([find(label) for label in labels])


def load_robot_poses(
        path: Union[str, Path],
        nb_frames: int,
        images: Optional[List[List[Optional[Path]]]] = None
) -> np.ndarray:
    """
    Load the robot's poses (end effector to base) from a file.

    Formats:
        - NPY: (P, 4, 4) or (P, 3, 4)
        - CSV / TXT without header: one matrix per line, row by row (12 or 16 values)
        - CSV / TXT with header: x, y, z, qx, qy, qz, qw, and optionally a column indicating which frame each pose is for:
            - for videos: 'frame' number
            - for images: 'image' (or 'frame') with the image's name and/or number

    Without this column, there must be exactly one pose per frame (in order).

    Args:
        path: The file path
        nb_frames: Number of frames in the videos, or of matched images
        images: Only for images, from match_images

    Returns:
        Poses (nb_frames, 4, 4), NaN for frames without a pose
    """

    path = Path(path)
    frames = None

    if path.suffix.lower() == '.npy':
        values = np.asarray(np.load(path), dtype=np.float64)

        if values.ndim != 3 or values.shape[1:] not in ((3, 4), (4, 4)):
            raise ValueError(f"{path.name}: expected (P, 4, 4) or (P, 3, 4), got {values.shape}")

    else:
        header, rows = read_text_table(path, spaces=True)

        if not rows or any(len(row) != len(header or rows[0]) for row in rows):
            raise ValueError(f"{path.name}: empty, or uneven lines")

        labels = None

        column = next((name for name in ('image', 'frame') if name in (header or ())), None) if images else None
        if column:
            labels = [row.pop(header.index(column)) for row in rows]
            header.remove(column)

        values = np.array(rows, dtype=np.float64)

        if header is not None:
            missing = [name for name in ('x', 'y', 'z', 'qx', 'qy', 'qz', 'qw') if name not in header]

            if missing:
                raise ValueError(f"{path.name}: no column {', '.join(missing)}")

            if labels is not None:
                frames = _match_labels(labels, images)

            elif 'frame' in header:
                frames = values[:, header.index('frame')]
                if frames.min() == 1 or (frames.min() > 0 and frames.max() == nb_frames):
                    frames = frames - 1     # count from 1
                elif frames.min() > 0:
                    logger.warning(f"[HandEye] {path.name}: frames assumed to count from 0.")

            quats = values[:, [header.index(name) for name in ('qx', 'qy', 'qz', 'qw')]]
            if (np.abs(np.linalg.norm(quats, axis=1) - 1) > 0.01).any():
                raise ValueError(f"{path.name}: quaternions not normalised")

            valid = np.isfinite(quats).all(axis=1)
            rotations = np.full((len(values), 3, 3), np.nan)
            rotations[valid] = Rotation.from_quat(quats[valid]).as_matrix()
            values = np.concatenate([rotations, values[:, [header.index(name) for name in 'xyz'], None]], axis=2)

        elif values.shape[1] in (12, 16):
            values = values.reshape(len(values), -1, 4)
        else:
            raise ValueError(f"{path.name}: no header, and {values.shape[1]} values per line (not 12 or 16)")

    if frames is None:
        if len(values) != nb_frames:
            raise ValueError(f"{len(values)} robot poses for {nb_frames} {'images' if images else 'frames'}")
        frames = np.arange(nb_frames)

    elif images:

        found = frames >= 0
        if not found.any():
            raise ValueError(f"{path.name}: no pose has the name (or number) as an image")

        alone = nb_frames - len(np.unique(frames[found]))
        if alone or not found.all():
            logger.warning(f"[HandEye] {(~found).sum()} poses without an image, {alone} images without a pose.")

        frames = frames[found]
        values = values[found]

    if not (np.isin(frames, np.arange(nb_frames)).all() and len(np.unique(frames)) == len(frames)):
        raise ValueError(f"{path.name}: duplicate frames, or not in the video ({nb_frames} frames)")

    valid = np.isfinite(values).all(axis=(1, 2))
    U, _, Vt = np.linalg.svd(values[valid, :3, :3])
    R = U @ Vt      # Often rounded

    if (np.abs(R - values[valid, :3, :3]) > 0.01).any() or (np.linalg.det(R) < 0).any() \
            or (np.abs(values[valid, 3:] - [0, 0, 0, 1]) > 1e-6).any():
        raise ValueError(f"{path.name}: not valid pose matrices")

    poses = np.full((nb_frames, 4, 4), np.nan)
    poses[frames[valid].astype(int)] = np.eye(4)
    poses[frames[valid].astype(int), :3, :3] = R
    poses[frames[valid].astype(int), :3, 3] = values[valid, :3, 3]

    return poses


class HandEyeCalibrationTool:
    """
    Calibrates cameras with a board moved by a robot arm.
    The camera poses end up in the robot's frame.
    Needs initial intrinsics.
    """

    def __init__(self, rig: CameraRig, board: CalibrationTarget, profile: Optional[Profile] = None):

        self.rig = rig
        self.board = board
        self.profile = profile if profile is not None else Profile.load('generic')

        self._nb_attempts = 100     # Random views subsets (to find the start)
        self._subset_size = 5

        self._hand_eye: Optional[np.ndarray] = None         # (4, 4)
        self._object_poses: Optional[np.ndarray] = None     # (P, 4, 4)
        self._frames: Optional[np.ndarray] = None           # (P,)

        self._metrics: Dict[str, Any] = {}

    def __repr__(self) -> str:
        status = f"RMS={self._metrics['rms']:.3f}" if self.refined else "Init"
        return f"<{self.__class__.__name__} ({status}, {len(self.rig)} cameras)>"

    def calibrate(self,
            points2d: np.ndarray,
            robot_poses: np.ndarray,
            robot_std: Optional[Tuple[float, float]] = None,
            refine_intrinsics: bool = True,
            silent: bool = False
    ) -> bool:
        """
        Calibrate the rig.

        Args:
            points2d: Board points (C, P, N, 2). NaN when missing
            robot_poses: End effector to robot base (P, 4, 4), in board units
            robot_std: Accuracy of robot_poses (degrees, board units). Default: 0.1 deg, 0.1% of the distance to the cameras
            refine_intrinsics: Also refine the intrinsics. Their covariance is the prior. Without one they are only a
                               starting guess. False: they are kept unchanged.
            silent: Silence the progress report

        Returns:
            True on success. Otherwise the rig is left unchanged.
        """

        C = len(self.rig)
        board_points = np.asarray(self.board.object_points, dtype=np.float64)

        uv = np.array(points2d, dtype=np.float64)
        A = np.array(robot_poses, dtype=np.float64)

        missing = [cam.name for cam in self.rig if not cam.intrinsics.is_set]

        if missing:
            raise ValueError(f"Cameras without intrinsics: {missing}.")
        if uv.ndim != 4 or uv.shape[0] != C or uv.shape[2:] != (len(board_points), 2):
            raise ValueError(f"points2d must have shape ({C}, P, {len(board_points)}, 2), got {uv.shape}.")
        if A.shape != (uv.shape[1], 4, 4):
            raise ValueError(f"robot_poses must have shape ({uv.shape[1]}, 4, 4), got {A.shape}.")
        if robot_std is not None and not (len(robot_std) == 2 and min(robot_std) > 0):
            raise ValueError(f"robot_std must be two positive values, got {robot_std}.")

        # Usable views
        vis = np.isfinite(uv).all(axis=-1)      # (C, P, N)
        vis &= (vis.sum(axis=-1) >= MIN_POINTS)[..., None] & np.isfinite(A).all(axis=(1, 2))[None, :, None]

        views = vis.any(axis=-1).sum(axis=1)
        if (views < MIN_VIEWS).any():
            few = ', '.join(f"'{cam.name}' {n}" for cam, n in zip(self.rig, views) if n < MIN_VIEWS)
            logger.error(f"[HandEye] Not enough views of the board ({few}, needs {MIN_VIEWS}).")
            return False

        frames = np.flatnonzero(vis.any(axis=(0, 2)))
        uv, vis, A = uv[:, frames], vis[:, frames], A[frames]

        # If the robot only turns around 1 axis, camera positions along that axis can't be determined
        rvecs = np.asarray(rotation_vector(A[0, :3, :3].T @ A[:, :3, :3]), dtype=np.float64).reshape(-1, 3)
        spread = np.linalg.svd(rvecs, compute_uv=False)[1] / np.sqrt(len(rvecs))

        if not np.rad2deg(spread) >= MIN_AXES_ANGLE:
            logger.error("[HandEye] The robot only turns around one axis.")
            return False

        K = np.array(self.rig.K, dtype=np.float64)
        D = np.array(self.rig.D, dtype=np.float64)

        start = self._find_start(uv, vis, A, board_points, K, D)
        if start is None:
            return False
        T_w2c, X = start

        depth = float(np.median(np.linalg.norm(
            np.asarray(invert_transform(T_w2c))[:, None, :3, 3] - (A @ X)[None, :, :3, 3], axis=-1
        )[vis.any(axis=-1)]))

        if robot_std is None:
            robot_std = (0.1, 1e-3 * depth)
        robot_std = (np.deg2rad(robot_std[0]), robot_std[1])

        # First poses, then with the intrinsics, then with the measured noise
        free = set(self.profile.fixed.multiview) | {'points'}
        intrinsics = [cam.intrinsics.copy() for cam in self.rig]

        if refine_intrinsics and not {'f', 'K', 'intrinsics'} & free and self.profile.fix_pixel_ratio(*intrinsics):
            free.add('pixel_ratio')
            K = np.stack([i.K for i in intrinsics]).astype(np.float64)

        sizes = np.stack([cam.image_size for cam in self.rig]).astype(np.int32)

        prior = None
        pp_std = None

        if refine_intrinsics:
            covs = [i.covariance for i in intrinsics]
            if all(cov is not None for cov in covs) and valid_prior(covs):
                prior = np.stack(covs).astype(np.float64)

            logger.info(f"[HandEye] Refining intrinsics {'with' if prior is not None else 'without'} a prior.")

            if prior is None:
                _, prior, pp_std = loose_priors(
                    settings=self.profile.refine.from_scratch,
                    K=K,
                    images_sizes_wh=sizes,
                    distortion_model=self.rig.distortion_model,
                    fix_pixel_ratio='pixel_ratio' in free
                )

        poses_only = {'points', 'intrinsics'}
        stages = [('poses', poses_only)] + [('intrinsics', free)] * refine_intrinsics
        stages.append(('measured noise', stages[-1][1]))

        T_c2w = np.asarray(invert_transform(T_w2c))
        T_o2w = A @ X
        noise = 1.0

        for title, fixed in stages:

            ok, res = run_bundle_adjustment(
                K=K, D=D,
                cameras_poses=T_c2w,
                images_sizes_wh=sizes,
                points2d_observed=np.where(vis[..., None], uv, 0.0),
                visibility_mask=vis,
                object_points=board_points,
                object_poses=T_o2w,
                hand_eye=X,
                origin_cam_idx=None,
                distortion_model=self.rig.distortion_model,
                fixed=fixed,
                priors=Priors(intrinsics=None if fixed is poses_only else prior, pp_std=pp_std, robot=(A, robot_std)),
                noise=noise,
                settings=SolverSettings(edge_weight=1.0),
                bounds=self.profile.distortion_bounds,
                title=f'Hand-eye: {title}',
                silent=silent
            )
            if not ok:
                logger.warning(f"[HandEye] '{title}' did not converge.")

            K, D, T_c2w, T_o2w, X = (np.asarray(res[k], dtype=np.float64) for k in (
                'K_opt', 'D_opt', 'camera_poses_opt', 'object_poses_opt', 'hand_eye_opt'))

            if not all(np.isfinite(v).all() for v in (K, D, T_c2w, T_o2w, X)):
                logger.error("[HandEye] Invalid values from the BA. Rig unchanged.")
                return False

            # Image noise (per axis) from the board. Robot's errors don't count.
            variances = []
            for c, p in np.argwhere(vis.any(axis=-1)):

                ok, _, pnp = solve_pnp(
                    points3d=board_points[vis[c, p]],
                    points2d=uv[c, p][vis[c, p]],
                    K=K[c],
                    D=D[c],
                    refine_method='VVS',
                    distortion_model=self.rig.distortion_model
                )
                if ok:
                    n = pnp['inliers'].sum()
                    variances.append(pnp['rms'] ** 2 * n / (2 * n - 6))

            noise = max(float(np.sqrt(np.median(variances))), 1e-3)

        points = np.asarray(transform_points(board_points, T_o2w), dtype=np.float64)   # (P, N, 3)

        reprojected = np.asarray(project_to_views_multi(
            points_world=points,
            T_w2c=np.asarray(invert_transform(T_c2w)),
            K=K,
            D=D,
            distortion_model=self.rig.distortion_model
        ), dtype=np.float64)

        errors = np.linalg.norm(reprojected - uv, axis=-1)
        median = float(np.median(np.where(np.isfinite(errors[vis]), errors[vis], np.inf)))

        max_error = self.profile.multiview.max_sample_rms
        if not median <= max_error:
            logger.error(f"[HandEye] Rejected: median error {median:.3g} px > {max_error:.2f} px. Rig unchanged.")
            return False

        # the robust loss ignored them
        outliers = vis & ~(errors <= max(SolverSettings.outlier_scale, 5.0 * median))
        if outliers.any():
            logger.warning(f"[HandEye] {int(outliers.sum())} of {int(vis.sum())} points are outliers.")
        vis = vis & ~outliers

        # How far is the board from where robot says?
        off = np.linalg.inv(A @ X) @ T_o2w
        rotation = np.linalg.norm(np.asarray(rotation_vector(off[:, :3, :3])).reshape(-1, 3), axis=1)
        distance = np.linalg.norm(off[:, :3, 3], axis=1)

        robot_rms = np.array([np.sqrt(np.mean(rotation ** 2) / 3), np.sqrt(np.mean(distance ** 2) / 3)])
        if (robot_rms > 2 * np.array(robot_std)).any():
            logger.warning(f"[HandEye] Robot off by {np.rad2deg(robot_rms[0]):.3f} deg, {robot_rms[1]:.3g} (> 2 robot_std).")

        cov_intr = res.get('covariance_intrinsics')
        cov_extr = res.get('covariance_extrinsics')

        with self.rig.locked():

            for i, cam in enumerate(self.rig):
                if refine_intrinsics:
                    cam.intrinsics.K = K[i]
                    cam.intrinsics.D = D[i]

                    if cov_intr is not None:
                        cam.intrinsics.covariance = cov_intr[i]
                        _ = cam.intrinsics.std_err  # trigger std update

                cam.extrinsics.T_c2w = T_c2w[i]
                cam.extrinsics.covariance = None if cov_extr is None else cov_extr[i]

                if cov_extr is not None:
                    _ = cam.extrinsics.std_err

        self.rig.set_uncertainty(res.get('covariance_cameras'), None)
        self.rig.metadata['origin'] = 'robot'

        observed = np.where(vis[..., None], uv, np.nan)

        metrics = reprojection_metrics(
            points_observed=observed,
            points_reprojected=reprojected,
            visibility_mask=vis,
            per_view_errors=True,
            per_point_errors=True,
            view_axis=0
        )

        metrics.update({
            'scale_is_known': True,
            'nb_outliers': int(outliers.sum()),
            'robot_rotation_rms': float(np.rad2deg(robot_rms[0])),
            'robot_translation_rms': float(robot_rms[1])
        })

        self.rig.update_stats(
            global_metrics=metrics,
            per_camera_metrics=[
                {'rms': float(rms), 'mre': float(mre)} for rms, mre in zip(metrics['rms_per_view'], metrics['mre_per_view'])
            ]
        )

        try:
            self.rig.set_working_volume(
                points2d=observed.reshape(len(self.rig), -1, 2),
                points3d=points.reshape(-1, 3),
                errors=np.asarray(metrics['mre_per_point']).ravel(),
                error_threshold=2.5
            )
        except ValueError as e:
            logger.warning(f"[HandEye] Could not estimate the working volume: {e}")

        self._hand_eye = X
        self._object_poses = T_o2w
        self._frames = frames
        self._metrics = metrics

        logger.info(f"[HandEye] Calibrated {len(self.rig)} cameras from {len(frames)} poses (RMS {metrics['rms']:.2f} px).")

        return True

    def _find_start(self, uv, vis, A, board_points, K, D) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """
        Initial camera poses (and of the end effector and board).

        Each camera estimates where the board is on the end effector, cameras are then placed from that estimate,
        and the estimate with the lowest reprojection error is kept.

        Returns:
            T_w2c (C, 4, 4) and board to end effector (4, 4), or None if it failed
        """

        model = self.rig.distortion_model
        rng = np.random.default_rng(0)

        best, best_error = None, np.inf

        for c, cam in enumerate(self.rig):

            X = self._solve_camera(uv[c], vis[c], A, board_points, K[c], D[c], rng)
            if X is None:
                logger.debug(f"[HandEye] No start from '{cam.name}'.")
                continue

            points = np.asarray(transform_points(board_points, A @ X), dtype=np.float64)     # (P, N, 3)

            T_w2c = np.zeros((len(self.rig), 4, 4))
            errors = np.full(len(self.rig), np.inf)

            for i in range(len(self.rig)):
                ok, T, _ = solve_pnp(
                    points[vis[i]], uv[i][vis[i]], K[i], D[i],
                    refine_method='LM', distortion_model=model, collinearity_tolerance=0.0
                )
                if not ok:
                    break

                T_w2c[i] = T

                projected = np.asarray(project_to_views(
                    points_world=points[vis[i]],
                    T_w2c=T[None],
                    K=K[i][None],
                    D=D[i][None],
                    distortion_model=model
                ))[0]

                distances = np.linalg.norm(projected - uv[i][vis[i]], axis=-1)
                errors[i] = np.median(np.where(np.isfinite(distances), distances, np.inf)) / K[i, 0, 0]

            if errors.max() < best_error:
                best, best_error = (T_w2c, X), float(errors.max())

        if best is None or best_error > MAX_START_ERROR:
            logger.error("[HandEye] Robot poses don't match the views.")
            return None

        logger.info(f"[HandEye] Cameras placed ({best_error * K[:, 0, 0].mean():.2f} px).")

        return best

    def _solve_camera(self, uv, vis, A, board_points, K, D, rng) -> Optional[np.ndarray]:
        """
        Pose of the board on the end effector (4, 4) from one camera.

        Some board poses can be mirrored, so this works like RANSAC: random subsets of views, then all the views
        that agree with the best one.
        """

        frames = []
        T_o2c = []

        for p in np.flatnonzero(vis.any(axis=-1)):
            ok, T, _ = solve_pnp(
                points3d=board_points[vis[p]],
                points2d=uv[p][vis[p]],
                K=K,
                D=D,
                refine_method='VVS',
                distortion_model=self.rig.distortion_model
            )
            if ok:
                frames.append(p)
                T_o2c.append(T)

        if len(frames) < MIN_VIEWS:
            return None

        T_o2c = np.stack(T_o2c)
        A = A[frames]

        corners = board_points[[0, -1, len(board_points) // 2]]
        seen = np.asarray(transform_points(corners, T_o2c))      # (V, 3, 3)
        depths = np.median(seen[..., 2], axis=1)

        best = None
        off = None
        best_score = np.inf

        for attempt in range(self._nb_attempts + 3):

            is_random = attempt < self._nb_attempts

            if is_random:
                idx = rng.choice(len(A), min(self._subset_size, len(A)), replace=False)
            elif best is not None:
                idx = np.flatnonzero(off <= 3.0 * np.median(off))
            else:
                return None

            # AX = ZB with the board as the fixed frame
            R_e2o, t_e2o, R_b2c, t_b2c = cv2.calibrateRobotWorldHandEye(
                R_world2cam=list(T_o2c[idx, :3, :3]),
                t_world2cam=list(T_o2c[idx, :3, 3:]),
                R_base2gripper=list(A[idx, :3, :3]),
                t_base2gripper=list(A[idx, :3, 3:]),
                method=cv2.CALIB_ROBOT_WORLD_HAND_EYE_SHAH
            )

            T_e2o = np.eye(4)
            T_b2c = np.eye(4)
            T_e2o[:3] = np.hstack([R_e2o, t_e2o])
            T_b2c[:3] = np.hstack([R_b2c, t_b2c])

            if not (np.isfinite(T_e2o).all() and np.isfinite(T_b2c).all()):
                continue

            # Between the board's corners seen by the camera and by the robot (relative to the depth)
            X = np.linalg.inv(T_e2o)
            predicted = np.asarray(transform_points(corners, T_b2c @ A @ X))
            distances = np.linalg.norm(predicted - seen, axis=-1).mean(axis=1) / depths

            score = float(np.median(distances))
            if not is_random or score < best_score:
                best, off, best_score = X, distances, score

        return best

    @property
    def refined(self) -> bool:
        return self._hand_eye is not None

    @property
    def metrics(self) -> Dict[str, Any]:
        """Reprojection errors, and RMS difference with the robot's poses (per axis)."""
        return self._metrics

    @property
    def hand_eye(self) -> Optional[np.ndarray]:
        """Board to end effector (4, 4)."""
        return self._hand_eye

    @property
    def object_poses(self) -> Optional[np.ndarray]:
        """Board to robot base, for each pose in `frames` (P, 4, 4)."""
        return self._object_poses

    @property
    def frames(self) -> Optional[np.ndarray]:
        """Indices of the robot poses used."""
        return self._frames
