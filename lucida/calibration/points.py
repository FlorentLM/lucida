import logging
from typing import Any, Dict, Optional, Tuple
import cv2
import numpy as np

from lucida.core.camera_rig import CameraRig
from lucida.calibration.profiles import Profile
from lucida.calibration.bundle_adjustment import run_bundle_adjustment, Priors, SolverSettings
from lucida.calibration.pnp import solve_pnp
from lucida.calibration.covariance import valid_prior, rescale_covariance
from lucida.geometry import (
    align_rigid, are_collinear, reprojection_metrics, undistort_to_norm, invert_transform, triangulate_linear, transform_points, project_to_views
)

logger = logging.getLogger(__name__)

# To check whether every focal length is well determined (std dev %)
MAX_FOCAL_STD = 1.0

DISTANCE_STD = 0.005    # fallback std dev for known distances given with no std dev (fraction of the distance)


class PointsCalibrationTool:
    """
    Multi-camera calibration from synchronised point observations (no calibration board).
    Needs initial intrinsics.

        - Unknown 3D points: poses only from the observations (arbitrary scale, unless 'distances' given)
        - Known 3D points (e.g. motion captured): rig ends up in the points' coordinate system
        - Both together: known points hold the rig, the others help
        - Static points (e.g. manually clicked in the scene), known or not, with known distances measured between
    """

    def __init__(
        self,
        rig: CameraRig,
        profile: Optional[Profile] = None,
    ):

        self.profile = profile if profile is not None else Profile.load('generic')

        self.rig = rig
        self._nb_cameras = len(self.rig)

        self._min_pnp_points = 6
        self._min_pair_points = 8
        self._nb_seed_pairs = 3
        self._nb_attempts = 4          # For from scratch: retries on a random 75 % of the frames
        self._max_error = self.profile.multiview.max_sample_rms    # px, median reprojection error of a kept result

        # Results state
        self._final_points3d: Optional[np.ndarray] = None    # (P, N, 3)
        self._final_points2d: Optional[np.ndarray] = None    # (C, P, N, 2)
        self._static_points3d: Optional[np.ndarray] = None   # (M, 3)
        self._final_residuals: Optional[np.ndarray] = None   # (C, P, N, 2)
        self._frames: Optional[np.ndarray] = None            # (P,)
        self._metrics: Dict[str, Any] = {}
        self._is_refined = False

    def __repr__(self) -> str:
        status = f"RMS={self._metrics['rms']:.3f}" if self._is_refined else "Init"
        return f"<{self.__class__.__name__} ({status}, {self._nb_cameras} cameras)>"

    def calibrate(self,
            points2d: np.ndarray,
            points3d: Optional[np.ndarray] = None,
            distances: Optional[Dict[Tuple[int, int], Any]] = None,
            refine_intrinsics: bool = False,
            tolerance: float = 1e-8,
            max_nfev: int = 500,
            silent: bool = False,
            start: str = 'scratch',
            points3d_std: float = 0.0,
            static_points2d: Optional[np.ndarray] = None,
            static_points3d: Optional[np.ndarray] = None,
            static_distances: Optional[Dict[Tuple[int, int], Any]] = None
    ) -> bool:
        """
        Calibrate the rig from point observations.

        Args:
            points2d: 2D observations (C, P, N, 2), or (C, P, 2) for one point per frame. NaN when missing
                      (None: static points only)
            points3d: Optional, known 3D points (P, N, 3) or (P, 3). NaN when unknown
            distances: Optional, known 3D distances between points that move together:
                       {(i, j): distance} or {(i, j): (distance, std dev)} (default std dev: 0.5%)
                       Ignored if known 3D points are given.
            refine_intrinsics: Also refine the intrinsics, with their covariance as prior. For unknown points without
                               the prior, the refined intrinsics are only kept if all their focal lengths are well
                               determined.
            tolerance: BA convergence tolerance
            max_nfev: BA max function evaluations
            silent: Silence the progress report
            start: 'scratch': initial poses from the observations (unknown points) or by PnP (known points).
                   'current': from the rig's current poses (refines an existing calibration on new points)
            points3d_std: Standard dev of the known 3D points (0 = exact)
            static_points2d: Optional, 2D observations of M points that don't move (C, M, 2). NaN when missing
            static_points3d: Optional, known 3D positions (M, 3) between static points. NaN when unknown
            static_distances: Optional, known 3D distances between static points:
                              {(i, j): distance} or {(i, j): (distance, std dev)} (default std dev: 0.5%)
                              Ignored if known 3D points are given.

        Returns:
            True on success. Otherwise the rig is left unchanged.
        """

        if start not in ('scratch', 'current'):
            raise ValueError(f"start must be 'scratch' or 'current', got {start!r}.")

        if start == 'current' and not all(cam.extrinsics.is_set for cam in self.rig):
            raise ValueError("start='current' needs the poses of all the cameras.")

        uv, X, nb_static, nb_static_frames, distances, static_distances = self._check_inputs(
            points2d, points3d, distances,
            static_points2d, static_points3d, static_distances)

        args = (nb_static, nb_static_frames, distances, static_distances, points3d_std, refine_intrinsics, tolerance, max_nfev, silent)

        ok = self._calibrate(uv, X, start, *args)
        if ok or start == 'current' or (X is not None and np.isfinite(X).all()):
            return ok

        # A wrong start can survive all the pose candidates: try from subsets of the frames, then refine on all
        rng = np.random.default_rng(0)
        for attempt in range(1, self._nb_attempts):
            logger.info(f"[PointsTool] Retrying from a random 75 % of the frames ({attempt + 1}/{self._nb_attempts}).")

            keep = rng.random(uv.shape[1]) < 0.75
            keep[:nb_static_frames] = True
            subset = np.where(keep[None, :, None, None], uv, np.nan)

            if self._calibrate(subset, X, 'scratch', *args):
                self._calibrate(uv, X, 'current', *args)
                return True

        return False

    def _calibrate(self,
            uv,
            X,
            start,
            nb_static,
            nb_static_frames,
            distances,
            static_distances,
            points3d_std,
            refine_intrinsics,
            tolerance,
            max_nfev,
            silent
        ) -> bool:

        C = self._nb_cameras
        _, P, N, _ = uv.shape

        K = np.array(self.rig.K, dtype=np.float64)
        D = np.array(self.rig.D, dtype=np.float64)

        # Two views near-affine: rotation / depth tradeoff (epilines are fine, metric depth is not)
        fov = np.degrees(2 * np.arctan(np.stack([cam.image_size for cam in self.rig])[:, 0] / (2 * K[:, 0, 0])))
        if C == 2 and X is None and fov.max() < 10:
            logger.warning(f"[PointsTool] Only 2 cameras with a narrow FOV ({fov.max():.1f}°): depth may be poor.")

        vis = np.isfinite(uv).all(axis=-1)  # (C, P, N)

        norm = np.stack([
            np.asarray(undistort_to_norm(uv[c], K[c], D[c], self.rig.distortion_model), dtype=np.float64)
                for c in range(C)
        ])
        norm = np.where(vis[..., None], norm, np.nan).reshape(C, P * N, 2)
        uv_flat = uv.reshape(C, P * N, 2)

        absolute = X is not None    # known points define the world frame
        known_mask = np.isfinite(X).all(axis=-1) if absolute else np.zeros((P, N), dtype=bool)

        # Initial poses
        if absolute:
            seen = known_mask & vis.any(axis=0)
            if are_collinear(X[seen], tolerance=1e-3):
                logger.error(f"[PointsTool] Not enough known 3D points ({int(seen.sum())}).")
                return False

            T_w2c = np.array(self.rig.T, dtype=np.float64) if start == 'current' else self._init_from_known_points(
                norm, uv_flat, X.reshape(P * N, 3), known_mask.ravel(), K, D
            )
            if T_w2c is None:
                return False

            anchor_idx = None

        else:
            if start == 'current':      # Camera seeing the most points is fixed
                init = np.array(self.rig.T, dtype=np.float64), int(np.argmax(vis.sum(axis=(1, 2))))
            else:
                init = self._init_from_observations(norm, uv_flat, K, D)

            if init is None:
                return False

            T_w2c, anchor_idx = init

        # Initial points
        X_free = np.asarray(triangulate_linear(points_norm=norm, T_w2c=T_w2c), dtype=np.float64).reshape(P, N, 3)
        X = np.where(known_mask[..., None], X, X_free) if absolute else X_free

        X_ok = known_mask | (np.isfinite(X).all(axis=-1) & (vis.sum(axis=0) >= 2))
        vis &= X_ok[None]

        if static_distances is not None:
            pairs, values = static_distances
            ok = X_ok.ravel()[pairs].all(axis=1)
            if not ok.all():
                logger.warning(f"[PointsTool] {len(pairs[~ok])} distances ignored (not seen by 2 cameras).")

            static_distances = (pairs[ok], values[ok]) if ok.any() else None

            if not absolute:
                if static_distances is None:
                    logger.error("[PointsTool] No scale: no usable distance.")
                    return False

                scale = float(np.median(static_distances[1][:, 0] / self._lengths(X, static_distances[0])))
                T_w2c[:, :3, 3] *= scale
                X = X * scale

        # Only keep frames with usable points
        frames = np.flatnonzero(X_ok.any(axis=1) | (np.arange(P) < nb_static_frames))

        min_obs = (1 if absolute else 2) * self._min_pnp_points * C
        if vis.sum() < min_obs:
            logger.error(f"[PointsTool] Not enough usable observations ({int(vis.sum())}, needs {min_obs}).")
            return False

        known_mask = known_mask[frames]
        uv, vis, X, X_ok = uv[:, frames], vis[:, frames], X[frames], X_ok[frames]
        P = len(frames)

        # Std dev of the points around their positions (None: all the same, exact or free)
        points_std = None
        if absolute and (points3d_std > 0 or not known_mask[X_ok].all()):
            points_std = np.where(known_mask, points3d_std, np.where(X_ok, np.inf, 0.0))

        success, results = self._run_ba(
            uv, vis, X, X_ok, K, D, T_w2c,
            anchor_idx, absolute, points_std, static_distances,
            refine_intrinsics, tolerance, max_nfev, silent
        )
        if not success:
            return False

        refine_intrinsics = results['intrinsics_refined']

        K, D, T_c2w = (results[k].astype(np.float64) for k in ('K_opt', 'D_opt', 'camera_poses_opt'))
        if not absolute or points_std is not None:
            X = results['object_points_opt'].astype(np.float64).reshape(P, N, 3)

        # A result that does not explain the observations is refused
        reproj = np.asarray(project_to_views(
            X.reshape(P * N, 3), invert_transform(T_c2w), K, D,
            self.rig.distortion_model
        ), dtype=np.float64).reshape(C, P, N, 2)

        errors = np.linalg.norm(reproj - uv, axis=-1)
        median_error = float(np.median(np.where(np.isfinite(errors[vis]), errors[vis], np.inf)))

        if not median_error <= self._max_error:
            logger.error(f"[PointsTool] Rejected: median error {median_error:.3g} px > {self._max_error:.2f} px. Rig unchanged.")
            return False

        # Excluding obvious outliers (BA robust loss ignores them and so should the metrics)
        max_error = max(SolverSettings.outlier_scale, 5.0 * median_error)
        outliers = vis & ~(errors <= max_error)
        if outliers.any():
            per_cam = ', '.join(f"'{cam.name}': {int(n)}" for cam, n in zip(self.rig, outliers.sum(axis=(1, 2))) if n)
            logger.warning(f"[PointsTool] {int(outliers.sum())} of {int(vis.sum())} observations are outliers ({per_cam}).")
            vis = vis & ~outliers

        X = np.where(X_ok[..., None], X, np.nan)

        scale = 1.0
        distance_stats = {}
        checks = None
        if not absolute and distances is not None:

            pairs, values = distances
            moving = X[nb_static_frames:]
            lengths = np.linalg.norm(moving[:, pairs[:, 0]] - moving[:, pairs[:, 1]], axis=-1)      # (P, K)

            measured = np.isfinite(lengths).any(axis=0)
            if not measured.all():
                logger.warning(f"[PointsTool] {len(pairs[~measured])} distances ignored (never seen).")

            pairs, values, lengths = pairs[measured], values[measured], lengths[:, measured]

            medians = np.nanmedian(lengths, axis=0)
            if not measured.any() or not (medians > 0).all():
                logger.error("[PointsTool] No scale: no usable distance.")
                return False

            scale = float(np.average(values[:, 0] / medians, weights=(values[:, 0] / values[:, 1]) ** 2))

            ratios = lengths / medians

            distance_stats = {
                'distance_cv': float(np.nanstd(ratios) / np.nanmean(ratios)),  # 0 if perfectly rigid
                'nb_distances': int(np.isfinite(lengths).sum())
            }

            T_c2w[:, :3, 3] *= scale
            X *= scale
            checks = pairs, values, scale * medians

        elif not absolute and static_distances is None:
            logger.warning("[PointsTool] No known distance: the rig's scale is arbitrary.")

        if static_distances is not None:
            checks = *static_distances, self._lengths(X, static_distances[0])

        if checks is not None:
            pairs, values, lengths = checks
            errors = lengths - values[:, 0]
            distance_stats['distance_errors'] = {f'{i}-{j}': float(e) for (i, j), e in zip(pairs, errors)}

            nb_off = int((np.abs(errors) > 3 * values[:, 1]).sum())
            if nb_off:
                logger.warning(f"[PointsTool] {nb_off} of {len(pairs)} distances don't fit (> 3 std).")

        cov_intr_final = results.get('covariance_intrinsics')
        cov_extr_final = results.get('covariance_extrinsics')

        if cov_extr_final is not None:
            S = np.diag([1.0, 1.0, 1.0, scale, scale, scale])  # rvec, tvec
            cov_extr_final = S @ cov_extr_final @ S

        self._apply_results(
            K_stack=K if refine_intrinsics else None,
            D_stack=D if refine_intrinsics else None,
            T_c2w_stack=T_c2w,
            anchor_idx=anchor_idx,
            cov_intr_stack=cov_intr_final if refine_intrinsics else None,
            cov_extr_stack=cov_extr_final,
        )

        cov_cameras = results.get('covariance_cameras')
        if cov_cameras is not None:
            cov_cameras = rescale_covariance(cov_cameras, C, scale)

        self.rig.set_uncertainty(cov_cameras, None if absolute else X)

        if absolute:
            self.rig.metadata['origin'] = 'points'
        else:
            # move from 'mathematical anchor' to 'logical origin
            T_old2new = np.asarray(self.rig.set_origin(return_transform=True), dtype=np.float64)
            X = np.asarray(transform_points(X, T_old2new), dtype=np.float64)
            self.rig.metadata['refinement_anchor'] = self.rig.get_name(anchor_idx)

        uv_nan = np.where(vis[..., None], uv, np.nan)
        reproj = np.asarray(self.rig.project(X.reshape(P * N, 3))).reshape(C, P, N, 2)

        metrics = reprojection_metrics(
            points_observed=uv_nan,
            points_reprojected=reproj,
            visibility_mask=vis,
            per_view_errors=True,
            per_point_errors=True,
            return_residuals=True,
            view_axis=0,
            points3d=X,
            camera_centers=np.asarray(self.rig.centers)
        )
        metrics.update(distance_stats)
        metrics['scale_is_known'] = absolute or distances is not None or static_distances is not None
        metrics['nb_outliers'] = int(outliers.sum())

        self.rig.update_stats(
            global_metrics=metrics,
            per_camera_metrics=[
                {'rms': float(metrics['rms_per_view'][c]), 'mre': float(metrics['mre_per_view'][c])}
                    for c in range(C)
            ]
        )

        try:
            self.rig.set_working_volume(
                points2d=uv_nan[:, X_ok],
                points3d=X[X_ok],
                errors=np.asarray(metrics['mre_per_point'])[X_ok],
                error_threshold=2.5
            )
        except ValueError as e:
            logger.warning(f"[PointsTool] Could not estimate the working volume: {e}")

        self._static_points3d = X[:nb_static_frames].reshape(-1, 3)[:nb_static]

        self._final_points3d = X[nb_static_frames:]
        self._final_points2d = uv_nan[:, nb_static_frames:]
        self._final_residuals = metrics['residuals'][:, nb_static_frames:]

        self._frames = frames[nb_static_frames:] - nb_static_frames
        self._metrics = metrics
        self._is_refined = True

        logger.info(f"[PointsTool] Calibrated {C} cameras from {int(X_ok.sum())} points "
                    f"(RMS {metrics['rms']:.3f} px).")
        return True

    @staticmethod
    def _lengths(X, pairs) -> np.ndarray:
        """Distances between pairs of points (indices in flattened arrays)."""
        ends = X.reshape(-1, 3)[pairs]
        return np.linalg.norm(ends[:, 0] - ends[:, 1], axis=-1)

    def _check_inputs(self,
            points2d,
            points3d,
            distances,
            static_points2d,
            static_points3d,
            static_distances
    ) -> Tuple[np.ndarray, Optional[np.ndarray], int, int, Optional[Tuple], Optional[Tuple]]:
        """
        Validates and reshapes the inputs.
        Returns uv (C, P, N, 2), X (P, N, 3) or None (no positions given), number of static points and of the frames they fill,
        and the parsed 'distances' and 'static_distances'.
        """
        C = self._nb_cameras

        missing = [cam.name for cam in self.rig if not cam.intrinsics.is_set]
        if missing:
            raise ValueError(f"Cameras without intrinsics: {missing}. Calibrating from points needs initial intrinsics.")

        if static_points2d is None and (points2d is None or static_points3d is not None or static_distances is not None):
            raise ValueError("static_points2d is missing.")

        static = np.zeros((C, 0, 2)) if static_points2d is None else np.array(static_points2d, dtype=np.float64)
        if static.ndim != 3 or static.shape[0] != C or static.shape[-1] != 2:
            raise ValueError(f"static_points2d must have shape ({C}, M, 2), got {np.shape(static_points2d)}.")

        M = static.shape[1]

        uv = np.zeros((C, 0, M, 2)) if points2d is None else np.array(points2d, dtype=np.float64)
        if uv.ndim == 3:
            uv = uv[:, :, None, :]

        if uv.ndim != 4 or uv.shape[0] != C or uv.shape[-1] != 2:
            raise ValueError(f"points2d must have shape ({C}, P, N, 2) or ({C}, P, 2), got {np.shape(points2d)}.")

        _, P, N, _ = uv.shape

        X = None
        if points3d is not None:
            X = np.array(points3d, dtype=np.float64)

            if X.ndim == 2:
                X = X[:, None, :]
            if X.shape != (P, N, 3):
                raise ValueError(f"points3d must have shape ({P}, {N}, 3), got {np.shape(points3d)}.")

        elif static_points3d is not None:
            X = np.full((P, N, 3), np.nan)

        if M:
            # N static points per frame, last one padded
            X_static = np.full((M, 3), np.nan) if static_points3d is None else np.array(static_points3d, dtype=np.float64)
            if X_static.shape != (M, 3):
                raise ValueError(f"static_points3d must have shape ({M}, 3), got {np.shape(static_points3d)}.")

            pad = ((0, -M % N), (0, 0))
            uv = np.concatenate([
                np.pad(static, ((0, 0), *pad), constant_values=np.nan).reshape(C, -1, N, 2), uv
            ], axis=1)

            if X is not None:
                X = np.concatenate([np.pad(X_static, pad, constant_values=np.nan).reshape(-1, N, 3), X])

        if distances and static_distances:
            raise ValueError("'distances' and 'static_distances' can't be used together.")

        return uv, X, M, uv.shape[1] - P, self._parse_distances(distances, N), self._parse_distances(static_distances, M)

    @staticmethod
    def _parse_distances(distances, nb_points) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """
        Points indices (K, 2) and distances with their std devs (K, 2). Or None.
        """

        if not distances:
            return None

        pairs = np.array(list(distances), dtype=np.int64).reshape(-1, 2)
        values = np.array([d if np.ndim(d) else (d, DISTANCE_STD * d) for d in distances.values()], dtype=np.float64)

        if (pairs < 0).any() or (pairs >= nb_points).any() or (pairs[:, 0] == pairs[:, 1]).any():
            raise ValueError(f"Invalid pairs in the distances (for {nb_points} points).")

        if values.shape != pairs.shape or not (values > 0).all():
            raise ValueError("Distances must be positive, or (distance, std dev) pairs.")

        return pairs, values

    def _solve_camera_pose(self, points3d, points2d, K, D) -> Tuple[Optional[np.ndarray], float]:

        if len(points3d) < self._min_pnp_points:
            return None, np.inf

        success, T, metrics = solve_pnp(
            points3d, points2d,
            K, D,
            refine_method='LM',
            distortion_model=self.rig.distortion_model,
            collinearity_tolerance=0.0      # (a trajectory can be long and thin)
        )
        if not success:
            return None, np.inf

        return np.asarray(T, dtype=np.float64), float(metrics['rms_euclidean'])

    def _init_from_known_points(self, norm, uv, X, known_mask, K, D) -> Optional[np.ndarray]:
        """
        PnP of each camera against the known points.
        Cameras that don't see enough are positioned from the other points (seen by the other cameras).
        Returns T_w2c (C, 4, 4), or None.
        """

        T_w2c = np.zeros((self._nb_cameras, 4, 4))
        vis = np.isfinite(norm).all(axis=-1)

        placed = []

        for c, cam in enumerate(self.rig):
            m = vis[c] & known_mask
            T, rms = self._solve_camera_pose(X[m], uv[c][m], K[c], D[c])
            if T is None:
                logger.info(f"[PointsTool] Camera '{cam.name}': too few known points ({int(m.sum())}).")
                continue

            logger.info(f"[PointsTool] Camera '{cam.name}' positioned from {int(m.sum())} points (RMS {rms:.2f} px).")

            T_w2c[c] = T
            placed.append(c)

        if placed:
            T_chained = self._chain(T_w2c, placed, norm, uv, K, D, vis, np.where(known_mask[:, None], X, np.nan))
            if T_chained is not None:
                return T_chained

        # Fallback: position the cameras without the known points (arbitrary frame and scale)
        init = self._init_from_observations(norm, uv, K, D)
        if init is None:
            return None

        T_w2c = init[0]

        X_free = np.asarray(triangulate_linear(norm, T_w2c), dtype=np.float64)

        # and align the rig to known points
        m = known_mask & np.isfinite(X_free).all(axis=-1)
        if are_collinear(X[m], tolerance=1e-3):
            logger.error(f"[PointsTool] Not enough known 3D points seen by 2 cameras ({int(m.sum())}).")
            return None

        A = X_free[m]
        B = X[m]

        scale = float(np.sqrt(np.sum((B - B.mean(axis=0)) ** 2) / np.sum((A - A.mean(axis=0)) ** 2)))
        R, t = align_rigid(scale * A, B)

        T_w2c[:, :3, 3] = scale * T_w2c[:, :3, 3] - T_w2c[:, :3, :3] @ R.T @ t
        T_w2c[:, :3, :3] = T_w2c[:, :3, :3] @ R.T

        return T_w2c

    def _init_from_observations(self, norm, uv, K, D) -> Optional[Tuple[np.ndarray, int]]:
        """
        Relative pose of camera pair (essential matrix) then PnP of the others using triangulated points.
        Arbitrary scale.
        Returns (T_w2c (C, 4, 4), anchor camera index), or None.
        """
        C = self._nb_cameras

        vis = np.isfinite(norm).all(axis=-1)
        seen = vis.sum(axis=0) >= 2

        common = (vis[:, None] & vis[None]).sum(axis=-1)
        pairs = sorted(((int(common[a, b]), a, b) for a in range(C) for b in range(a + 1, C)), reverse=True)

        if pairs[0][0] < self._min_pair_points:
            logger.error(f"[PointsTool] No camera pair shares enough points (min {self._min_pair_points}).")
            return None

        best, best_score = None, np.inf
        for count, a, b in pairs[:self._nb_seed_pairs]:
            if count < self._min_pair_points:
                break

            # USAC threshold ~1.5 px
            m = vis[a] & vis[b]
            threshold = 1.5 / float(np.mean([K[a, 0, 0], K[a, 1, 1], K[b, 0, 0], K[b, 1, 1]]))

            poses = []
            try:
                E, _ = cv2.findEssentialMat(
                    points1=norm[a][m],
                    points2=norm[b][m],
                    cameraMatrix=np.eye(3),
                    method=cv2.USAC_DEFAULT,
                    prob=0.999,
                    threshold=threshold
                )

                for E1 in (E.reshape(-1, 3, 3) if E is not None else ()):
                    R1, R2, t = cv2.decomposeEssentialMat(E1)
                    poses += [(R1, t), (R1, -t), (R2, t), (R2, -t)]

                H, _ = cv2.findHomography(
                    srcPoints=norm[a][m],
                    dstPoints=norm[b][m],
                    method=cv2.USAC_DEFAULT,
                    ransacReprojThreshold=threshold
                )

                if H is not None:
                    _, Rs, ts, _ = cv2.decomposeHomographyMat(H, K=np.eye(3))
                    poses += list(zip(Rs, ts))

            except cv2.error:
                pass

            for R, t in poses:
                T_w2c = np.tile(np.eye(4), (C, 1, 1))
                T_w2c[b, :3, :3], T_w2c[b, :3, 3] = R, t.ravel()

                # Most points in front of both cameras
                X = np.asarray(triangulate_linear(norm[[a, b]][:, m], T_w2c[[a, b]]), dtype=np.float64)
                if not np.mean((X[:, 2] > 0) & ((X @ R.T + t.ravel())[:, 2] > 0)) >= 0.6:
                    continue

                T_w2c = self._chain(T_w2c, [a, b], norm, uv, K, D, vis)
                if T_w2c is None:
                    continue

                # MRE over all cameras for all the points seen twice
                X = np.asarray(triangulate_linear(norm[:, seen], T_w2c), dtype=np.float64)
                reproj = np.asarray(project_to_views(X, T_w2c, K, D, self.rig.distortion_model), dtype=np.float64)
                errors = np.linalg.norm(reproj - uv[:, seen], axis=-1)[vis[:, seen]]

                score = float(np.median(np.where(np.isfinite(errors), errors, np.inf)))

                if score < best_score:
                    best, best_score = (T_w2c, a, b), score

        if best is None:
            logger.error("[PointsTool] No seed pair: too few shared points?")
            return None

        T_w2c, a, b = best
        logger.info(f"[PointsTool] Seed pair '{self.rig.get_name(a)}' / '{self.rig.get_name(b)}': {best_score:.2f} px.")

        return T_w2c, a

    def _chain(self, T_w2c, placed, norm, uv, K, D, vis, X_known=None) -> Optional[np.ndarray]:
        """
        Position other cameras one by one using PnP on the points that can be triangulated
        Returns T_w2c (C, 4, 4), or None if camera can't be positioned.
        """
        T_w2c = T_w2c.copy()
        placed = list(placed)

        while len(placed) < self._nb_cameras:
            X = np.asarray(triangulate_linear(points_norm=norm[placed], T_w2c=T_w2c[placed]), dtype=np.float64)

            if X_known is not None:
                X = np.where(vis[placed].sum(axis=0)[:, None] >= 2, X, np.nan)
                X = np.where(np.isfinite(X_known), X_known, X)

            X_ok = np.isfinite(X).all(axis=-1)

            # Next: camera that sees the most triangulated points
            nxt = max((c for c in range(self._nb_cameras) if c not in placed), key=lambda c: int((vis[c] & X_ok).sum()))
            m = vis[nxt] & X_ok

            T, _ = self._solve_camera_pose(X[m], uv[nxt][m], K[nxt], D[nxt])
            if T is None:
                logger.debug(f"[PointsTool] Could not position '{self.rig.get_name(nxt)}' ({int(m.sum())} shared points).")
                return None

            T_w2c[nxt] = T
            placed.append(nxt)

        return T_w2c

    def _run_ba(self,
        uv,
        vis,
        X,
        X_ok,
        K,
        D,
        T_w2c,
        anchor_idx,
        absolute,
        points_std,
        distances,
        refine_intrinsics,
        tolerance,
        max_nfev,
        silent
    ) -> Tuple[bool, Dict]:
        """
        Extrinsics (and unknown points) first, then optionally intrinsics.
        """

        C, P, N, _ = uv.shape
        points_exact = absolute and points_std is None

        # BA needs finite values everywhere -> put masked points at the centroid
        X_ba = np.where(X_ok[..., None], X, np.mean(X[X_ok], axis=0))
        uv_ba = np.where(vis[..., None], uv, 0.0)

        T_c2w = np.asarray(invert_transform(T_w2c))
        img_sizes_wh = np.stack([cam.image_size for cam in self.rig]).astype(np.int32)

        prior_intr = self._intrinsics_prior() if refine_intrinsics else None

        if refine_intrinsics:
            logger.info(f"[PointsTool] Refining intrinsics {'with' if prior_intr is not None else 'without'} a prior.")

        stages = {'Points: extrinsics': True}
        if refine_intrinsics:
            stages = {'Points 1/2: extrinsics': True, 'Points 2/2: extrinsics + intrinsics': False}

        results = {}
        fixed_results = None

        for title, fix_intrinsics in stages.items():

            if not fix_intrinsics:
                fixed_results = results

            fixed = {'poses', 'points'} if points_exact else {'poses'}
            fixed |= {'intrinsics'} if fix_intrinsics else set(self.profile.fixed.multiview)

            intrinsics = [cam.intrinsics.copy() for cam in self.rig]
            if not {'f', 'K', 'intrinsics'} & fixed and self.profile.fix_pixel_ratio(*intrinsics):
                fixed.add('pixel_ratio')
                K = np.stack([i.K for i in intrinsics])

            success, results = run_bundle_adjustment(
                K=K, D=D,
                cameras_poses=T_c2w,
                images_sizes_wh=img_sizes_wh,
                points2d_observed=uv_ba, visibility_mask=vis,
                object_points=X_ba.reshape(P * N, 3), object_poses=None,
                origin_cam_idx=anchor_idx,
                distortion_model=self.rig.distortion_model,
                fixed=fixed,
                priors=Priors(
                    intrinsics=None if fix_intrinsics else prior_intr,
                    points_std=None if points_std is None else np.repeat(points_std.reshape(-1, 1), 3, axis=1),
                    distances=None if points_exact else distances
                ),
                settings=SolverSettings(edge_weight=1.0, tolerance=tolerance, max_evaluations=max_nfev),
                bounds=self.profile.distortion_bounds,
                title=title, silent=silent
            )
            if not success:
                logger.warning(f"[PointsTool] '{title}' reported failure/no-convergence.")

            K, D, T_c2w = (results[k].astype(np.float64) for k in ('K_opt', 'D_opt', 'camera_poses_opt'))
            if not points_exact:
                X_ba = results['object_points_opt'].astype(np.float64).reshape(P, N, 3)

        if not (np.isfinite(K).all() and np.isfinite(D).all() and np.isfinite(T_c2w).all()):
            logger.error("[PointsTool] Bundle adjustment produced invalid values. Rig unchanged.")
            return False, results

        results['intrinsics_refined'] = refine_intrinsics

        # Unknown points and no prior: intrinsics can drift at a lower RMS, their std should show it
        if refine_intrinsics and prior_intr is None and not points_exact and not {'f', 'K', 'intrinsics'} & fixed:

            cov = results.get('covariance_intrinsics')
            f_std = 100 * np.sqrt(np.asarray(cov)[:, 0, 0]) / K[:, 0, 0] if cov is not None else np.full(C, np.inf)

            if not np.all(f_std <= MAX_FOCAL_STD):
                logger.warning(
                    "[PointsTool] Intrinsics not refined: f undetermined ("
                    + ', '.join(f"'{cam.name}' {s:.1f}%" for cam, s in zip(self.rig, f_std)) + ")."
                )
                results = {**fixed_results, 'intrinsics_refined': False}

        return True, results

    def _intrinsics_prior(self) -> Optional[np.ndarray]:
        """(C, n, n) intrinsics covariances, if all the cameras have a valid one."""
        if any(cam.intrinsics.covariance is None for cam in self.rig):
            return None

        prior = np.stack([cam.intrinsics.covariance for cam in self.rig]).astype(np.float64)

        return prior if valid_prior(prior) else None

    def _apply_results(self,
        K_stack,
        D_stack,
        T_c2w_stack,
        anchor_idx: Optional[int],
        cov_intr_stack=None,
        cov_extr_stack=None
    ):
        """
        Updates the CameraRig with optimised parameters (intrinsics only if K_stack is given).
        """
        optim_indices = [i for i in range(self._nb_cameras) if i != anchor_idx]

        with self.rig.locked():

            for i, cam in enumerate(self.rig):
                if K_stack is not None:
                    cam.intrinsics.K = K_stack[i]
                    cam.intrinsics.D = D_stack[i]

                    if cov_intr_stack is not None:
                        cam.intrinsics.covariance = cov_intr_stack[i]
                        _ = cam.intrinsics.std_err  # trigger std update

                cam.extrinsics.T_c2w = T_c2w_stack[i]
                if cov_extr_stack is not None and i != anchor_idx:
                    cam.extrinsics.covariance = cov_extr_stack[optim_indices.index(i)]
                    _ = cam.extrinsics.std_err   # trigger std update

                else:
                    cam.extrinsics.covariance = None    # anchor has no uncertainty relative to itself

    @property
    def refined(self) -> bool:
        return self._is_refined

    @property
    def metrics(self) -> Dict[str, Any]:
        """Reprojection metrics of the last calibration."""
        return self._metrics

    @property
    def frames(self) -> Optional[np.ndarray]:
        """Indices of the frames (in the input points2d) that were used."""
        return self._frames

    @property
    def observed_points(self) -> Optional[np.ndarray]:
        """2D observations (C, P, N, 2) used. Missing points are NaN."""
        return self._final_points2d

    @property
    def triangulated_points(self) -> Optional[np.ndarray]:
        """3D points (P, N, 3) in the rig's coordinate system. Unknown points are NaN."""
        return self._final_points3d

    @property
    def static_points(self) -> Optional[np.ndarray]:
        """3D positions of the static points (M, 3) in the rig's coordinate system. Unknown points are NaN."""
        return self._static_points3d

    @property
    def residuals(self) -> Optional[np.ndarray]:
        """Reprojection residuals (C, P, N, 2). Invalid observations are NaN."""
        return self._final_residuals
