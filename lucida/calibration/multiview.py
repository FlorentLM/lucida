import logging
from collections import deque
from dataclasses import dataclass
from typing import Dict, Optional, List, Union, Tuple
import gc
import numpy as np

from lucida.geometry.backend import xp
from lucida.core.camera_rig import CameraRig
from lucida.core.intrinsics import DistortionModel
from lucida.calibration.boards import ChessBoard, CharucoBoard
from lucida.calibration.detectors import ChessboardDetector, CharucoDetector
from lucida.calibration.covariance import covariance_from_std
from lucida.calibration.bundle_adjustment import run_bundle_adjustment
from lucida.calibration.calib_commons import solve_pnp, CoverageMonitor, Detection
from lucida.geometry import (project_to_cameras, project_object_to_cameras, triangulate,
                             reprojection_metrics, quaternion_average, average_qtposes,
                             flip_transform_180, compose_transform_matrix, decompose_transform_matrix,
                             quaternion_from_vector, quaternion_from_matrix, vector_from_quaternion,
                             invert_transform, quaternion_distance, transform_points)

logger = logging.getLogger(__name__)


@dataclass
class Observation:
    """
    Represents a single camera's observation of the calibration object at a specific time.
    Contains the solved pose and the detection data.
    """
    frame_idx: int
    cam_index: int
    T_o2c: xp.ndarray  # (4, 4)
    detection: Detection
    pnp_rms: float  # Euclidian RMSE from solve_pnp


@dataclass
class MultiviewSample:
    """
    Represents a synchronized multi-camera observation of the calibration object.
    Stores the data in dense arrays (consistent with the Detection class), where
    missing points are represented by NaNs.
    """
    frame_idx: int
    cam_indices: xp.ndarray      # Indices of the subset of cameras that saw the board (C,)
    T_o2c: xp.ndarray            # Poses in those cameras (C, 4, 4)

    image_points: xp.ndarray     # Dense array of observations (C, N, 2). Missing points are NaN.

    @property
    def visibility_mask(self) -> xp.ndarray:
        """Boolean mask (C, N) where True indicates a valid point."""
        return ~xp.isnan(self.image_points).any(axis=-1)


@dataclass
class BundleAdjustmentConfig:
    distortion_model: DistortionModel

    # Flags
    fix_intrinsics: bool
    fix_extrinsics: bool
    fix_object_points: bool
    fix_object_poses: bool
    fix_aspect_ratio: bool
    shared_intrinsics: bool

    # Penalties
    radial_penalty: float

    # Covariance parameters
    sigma_f: float
    sigma_c: float
    sigma_d: float
    sigma_r: float
    sigma_t: float

    # Solver params
    max_nfev: int = 200
    threshold: float = 1e-6


class MultiviewCalibrationTool:
    """
    Multi-camera calibration tool.
    - Online extrinsics estimation (CameraRig is updated live)
    - Bundle Adjustment (CameraRig is refined in batch)
    """

    def __init__(
            self,
            rig: CameraRig,
            calibration_board: Union['ChessBoard', 'CharucoBoard'],
            anchor_cam: Optional[Union[int, str]] = None,
            min_samples: int = 100,
            max_samples: int = 300,
            angular_thresh_deg: float = 10.0,
            translational_thresh: float = 30.0,  # in object_points' units
    ):
        """
        Args:
            rig: The CameraRig instance to calibrate
            calibration_board: The target board definition
            anchor_cam: Optional, the name or index of the camera to use as anchor during the online estimation
            min_samples: Minimum number of frames required to run the final Bundle Adjustment
            max_samples: Maximum size of the rolling buffer for samples
            angular_thresh_deg: Consistency threshold for rotation consensus
            translational_thresh: Consistency threshold for translation consensus
        """

        self.rig = rig
        self._nb_cameras = len(self.rig)
        self._anchor_cam_idx = self.rig.get_index(anchor_cam) if anchor_cam is not None else None

        self.calibration_board = calibration_board

        if type(self.calibration_board) == CharucoBoard:
            self.detectors = [CharucoDetector(calibration_board) for _ in range(self._nb_cameras)]
        elif type(self.calibration_board) == ChessBoard:
            self.detectors = [ChessboardDetector(calibration_board) for _ in range(self._nb_cameras)]
        else:
            raise AttributeError('Unknown board type!')

        self.coverage_monitors = [CoverageMonitor(grid_cells=20, image_size=cam.image_size) for cam in self.rig]
        self._min_new_area = -1.0

        self._angular_thresh_rad = np.deg2rad(angular_thresh_deg)
        self._translational_thresh = translational_thresh

        # 3D object model (pushed to backend)
        self._object_points = xp.asarray(calibration_board.object_points, dtype=xp.float32)

        # Object pose tracking (for 180 flip disambiguation)
        self._current_object_pose: Optional[xp.ndarray] = None  # latest object pose as a T mat, in o2w
        self._object_poses_stack = deque(maxlen=20)

        # Buffers
        self._detection_buffer: List[Dict[int, Observation]] = [{} for _ in range(self._nb_cameras)]
        self._current_frame_indices = np.full(self._nb_cameras, -1, dtype=int)

        # Samples for BA
        self._min_samples = min_samples
        self._max_samples = max_samples
        self._samples_stack = deque(maxlen=self._max_samples)

        # Temporary attributes to run the BA
        self._ba_points2d: Optional[xp.ndarray] = None
        self._ba_visibility: Optional[xp.ndarray] = None
        self._ba_object_poses: Optional[xp.ndarray] = None

        # Same thing but for post-BA (for debug, diagnostics, whatever)
        self._final_points2d: Optional[xp.ndarray] = None
        self._refined_object_poses: Optional[xp.ndarray] = None  # (P, 4, 4)
        self._final_residuals: Optional[xp.ndarray] = None  # (C, P, N, 2)
        self._final_parallax: Optional[xp.ndarray] = None  # (P, N)
        self._final_points3d: Optional[xp.ndarray] = None  # (P, N, 3)

        # Results state
        self._is_refined = False
        self._volume_of_trust = None
        self._max_frame_rms_threshold = 5.0

    def __repr__(self) -> str:
        refined = "Refined" if self._is_refined else "Online"
        return f"<{self.__class__.__name__} ({refined}, {len(self.rig)} cameras, samples={self.samples_count}/{self.max_samples})>"

    def rebase_to_anchor(self, new_origin_cam: Union[str, int]):
        """
        Moves the world origin to a specific camera and transforms all
        buffered samples/poses to be relative to this new anchor.
        """

        new_origin_name = self.rig.get_name(new_origin_cam)
        new_orig_idx = self.rig.get_index(new_origin_cam) if isinstance(new_origin_cam, str) else new_origin_cam

        if new_orig_idx == self._anchor_cam_idx:
            return

        # Call rig set_origin and get the transform matrix used (old world -> new world)
        T_old2new = self.rig.set_origin(new_origin_cam, return_transform=True)

        self._anchor_cam_idx = new_orig_idx

        # Update current pose
        if self._current_object_pose is not None:
            self._current_object_pose = T_old2new @ self._current_object_pose

        # Update the history stack
        new_stack = deque(maxlen=self._object_poses_stack.maxlen)
        for pose in self._object_poses_stack:
            new_stack.append(T_old2new @ pose)
        self._object_poses_stack = new_stack

        # Update refined poses if they exist
        if self._refined_object_poses is not None:
            self._refined_object_poses = T_old2new @ self._refined_object_poses

            # Recompute VoT with new world coordinates
            if self._final_points2d is not None:
                # Use previous threshold from metadata if available, else default
                thresh = self.rig.metadata.get('volume_err_thresh', 1.5)
                self._compute_working_volume(threshold=thresh)
        else:
            self._volume_of_trust = None

        logger.info(f"[MultiviewTool] Origin updated to {new_origin_name}. Transformed {len(new_stack)} poses.")

    def register_detection(
            self,
            cam_idx: int,
            frame_idx: int,
            detection: Union[Detection, np.ndarray],
            min_area=0.1  # 10% of a grid cell
        ) -> bool:
        """
        Registers a detection for a specific camera and frame.

        Behaviour:
            1. Solves PnP for this single view to verify geometry.
            2. If valid, buffers the frame in the synchronisation queue.
            3. Attempts to match this frame with buffered frames from other cameras.

        Returns:
            bool: True if the detection was valid and successfully *buffered*.
                  False if the detection failed PnP or had no points.

        Note:
            Returning True does *not* mean the frame will be used in Bundle Adjustment yet.
            It only means it is a valid candidate waiting for a stereo match.
        """
        # TODO: Maybe the register_detection methods (this one and the monocular one) should return more info than a bool

        if isinstance(detection, np.ndarray):
            detection = Detection(detection)

        if not detection.valid or detection.nb_detected < 4:
            return False

        detected_points = detection.detected_points

        # Fetch intrinsics from the Rig
        cam = self.rig[cam_idx]

        object_points_subset, image_points_subset = detection.get_correspondences(self.calibration_board.object_points)

        pose_success, T_o2c, errors_dict = solve_pnp(
            points3d=object_points_subset,
            points2d=image_points_subset,
            K=cam.K,
            D=cam.D,
            refine_method='VVS'
        )

        if not pose_success:
            return False

        self._current_frame_indices[cam_idx] = frame_idx

        # Buffer
        self._detection_buffer[cam_idx][frame_idx] = Observation(
            frame_idx=frame_idx,
            cam_index=cam_idx,
            T_o2c=T_o2c,
            detection=detection,
            pnp_rms=float(errors_dict['rms_euclidean'])
        )

        self._min_new_area = min_area   # TODO: having to set this here is not ideal

        self._flush_frames()

        return True

    def _flush_frames(self):
        """Process stale frames with overlap."""
        for frame_num in self._find_stale_frames():
            # Collect all cameras that detected this frame
            detections = []
            for i in range(self._nb_cameras):
                if frame_num in self._detection_buffer[i]:
                    detections.append(self._detection_buffer[i].pop(frame_num))

            # Need at least 2 cameras to do stereo consensus
            if len(detections) >= 2:
                self._estimate_poses(detections)

    def _find_stale_frames(self) -> List[int]:
        valid_indices = self._current_frame_indices[self._current_frame_indices >= 0]

        # no camera has seen anything, so nothing is stale
        if len(valid_indices) == 0:
            return []

        global_min = int(valid_indices.min())

        pending_frames = set()
        for buf in self._detection_buffer:
            pending_frames.update(buf.keys())

        return [f for f in pending_frames if f < global_min]

    def _update_monitors(self, sample: MultiviewSample, remove: bool):
        """
        Updates (increments/decrements) the coverage monitors for all cameras involved in a detection.
        """
        for i, cam_idx in enumerate(sample.cam_indices):
            points = sample.image_points[i]
            self.coverage_monitors[cam_idx].update(points, remove=remove)

    def _estimate_poses(self, detections: List[Observation]):
        """
        Estimates object pose from consensus and updates CameraRig.
        Syncs with coverage monitors/stack.
        """
        positioned_cams = self.positioned_mask

        if not np.any(positioned_cams):
            self._anchor_cam_idx = detections[0].cam_index

            with self.rig.locked():
                self.rig[self._anchor_cam_idx].extrinsics.T = xp.eye(4)

            # Re-fetch positioned_mask now that _origin_cam_idx is set
            positioned_cams = self.positioned_mask
            logger.info(f"Tool bootstrapped origin using camera: {self.rig.get_name(self._anchor_cam_idx)}")

        sample = self._pack_observations(detections)
        # Identify which detecting cameras are already positioned in the rig
        # (we only use 'positioned' cameras to vote for the object pose)
        active_indices = sample.cam_indices
        is_known = positioned_cams[active_indices]  # this mask is relative to active_indices

        if not xp.any(is_known):
            return

        # Get votes for object-to-world (T_o2w)
        T_c2w_known = self.rig.T_c2w[active_indices[is_known]]
        T_o2c_known = sample.T_o2c[is_known]

        T_o2w_votes = T_c2w_known @ T_o2c_known

        # Consensus & disambiguation
        T_o2w_votes = self._disambiguate_poses(T_o2w_votes, T_c2w_known, T_o2c_known)
        T_o2w = self._consensus_poses_strict(T_o2w_votes)

        if T_o2w is None:
            return

        # Calculate new camera extrinsics (T_c2w) based on the agreed object pose
        T_c2o_detected = invert_transform(sample.T_o2c)
        T_c2w_detected = T_o2w @ T_c2o_detected

        # Quality control
        if not self._validate_frame_quality(sample, T_o2w, T_c2w_detected):
            self._current_object_pose = None
            return

        # Coverage Filter: Only keep this frame if it adds new info to at least one camera
        should_add = False

        for i, cam_idx in enumerate(sample.cam_indices):
            points = sample.image_points[i]
            predicted_gain = self.coverage_monitors[cam_idx].predict_gain(points)

            should_add = (self._min_new_area < 0) or (predicted_gain >= self._min_new_area)

            if should_add:
                break  # found a camera that benefits, so the whole frame is kept

        self._current_object_pose = T_o2w  # current object pose is updated in all cases

        if not should_add:
            return

        self._object_poses_stack.append(T_o2w)  # only added to the stack if novel enough

        # Update CameraRig extrinsics
        with self.rig.locked():
            for i, cam_idx in enumerate(active_indices):
                if cam_idx == self._anchor_cam_idx:
                    continue  # dont update origin

                # T_c2w_detected[i] is the new world position for camera cam_idx
                self.rig[cam_idx].extrinsics.T_c2w = T_c2w_detected[i]

        # Store for BA with rolling buffer management
        if len(self._samples_stack) == self._samples_stack.maxlen:
            # Buffer full: remove oldest and decrement coverage
            popped = self._samples_stack.popleft()
            self._update_monitors(popped, remove=True)

        self._samples_stack.append(sample)  # TODO: Maybe only store the disambiguated poses???
        self._update_monitors(sample, remove=False)

    def _get_priors(self) -> Tuple[Optional[xp.ndarray], Optional[xp.ndarray]]:
        """
        Extracts existing covariance matrices from the Rig to use as priors.
        Returns:
            cov_intr: (nb_sets, dim, dim)
            cov_extr: (C - 1, 6, 6) -> origin excluded
        """

        # Extrinsics
        extr_covs = []
        has_extr_prior = True

        for i, cam in enumerate(self.rig):
            if i == self._anchor_cam_idx:
                continue

            if cam.extrinsics.covariance is None:
                has_extr_prior = False
                break
            extr_covs.append(cam.extrinsics.covariance)

        prior_cov_extr = None
        if has_extr_prior and len(extr_covs) > 0:
            prior_cov_extr = xp.stack(extr_covs)

        # Intrinsics
        # TODO: Shared intrinsics?? Need to average
        intr_covs = []
        has_intr_prior = True

        for cam in self.rig:
            if cam.intrinsics.covariance is None:
                has_intr_prior = False
                break
            intr_covs.append(cam.intrinsics.covariance)

        prior_cov_intr = None
        if has_intr_prior and len(intr_covs) > 0:
            prior_cov_intr = xp.stack(intr_covs)

        return prior_cov_intr, prior_cov_extr

    def refine(self, trust_intrinsics: bool = False, trust_extrinsics: bool = False) -> bool:
        """
        Runs Bundle Adjustment.

        Args:
            trust_intrinsics: If True, uses existing intrinsics covariance (if available) as a strong prior
                              and forces the use of the Rig's current distortion model for all stages.
            trust_extrinsics: If True, uses existing extrinsics covariance (if available) as a strong prior.
        """

        if not np.all(self.positioned_mask):
            logger.error("[BA] Not all cameras are positioned yet.")
            return False

        if len(self._samples_stack) < self._min_samples:
            logger.error(f"[BA] Not enough samples ({len(self._samples_stack)}/{self._min_samples}).")
            return False

        logger.debug(f"[BA] Starting refinement with {len(self._samples_stack)} samples...")

        # Extract priors
        real_cov_intr, real_cov_extr = self._get_priors()

        # Filter based on passed flags
        prior_intr = real_cov_intr if trust_intrinsics else None
        prior_extr = real_cov_extr if trust_extrinsics else None

        # Determine strategy
        if prior_intr is not None and prior_extr is not None:
            # Scenario 1: Full trust (fine-tuning)
            logger.info("[BA] Full priors detected. Running single-stage refinement.")
            configs = [self._create_refinement_config()]

        elif prior_intr is not None:
            # Scenario 2: Perfect intrinsics, unknown extrinsics
            # We need warm-up steps for T but we lock K/D to the prior model immediately
            logger.info("[BA] Trusted Intrinsics. Running constrained warm-up.")
            configs = self._create_constrained_intr_config()

        else:
            # Scenario 3: Standard (trust nothing)
            # Graduated non-convexity mode in 3 stages (none -> simple -> target)
            logger.info("[BA] No priors. Running standard 3-stage.")
            configs = self._create_gnc_config()

        current_P = len(self._samples_stack)

        # Switch from the temporary anchor to the highest-quality one
        best_anchor_idx = self._identify_best_anchor()
        ba_anchor_name = self.rig.get_name(best_anchor_idx)

        # Re-base the rig to this anchor
        self.rebase_to_anchor(best_anchor_idx)

        # try loop to avoid crashes on low memory
        while current_P >= self._min_samples:
            try:
                # Prepare data
                self._prepare_ba_data(current_P)

                current_K = self.rig.K
                current_D = self.rig.D
                current_T_c2w = self.rig.T_c2w
                current_obj_poses = self._ba_object_poses
                img_sizes_wh = np.stack([c.image_size for c in self.rig], dtype=np.int32)

                cov_intr_final = None
                cov_extr_final = None

                # Run BA
                for s, config in enumerate(configs):
                    logger.debug(f"[BA] Stage {s + 1}...")

                    # Calculate synthetic covariance as fallback
                    synth_cov_extr, synth_cov_intr = covariance_from_std(
                        nb_cameras=self._nb_cameras,
                        distortion_model=config.distortion_model,
                        fix_aspect_ratio=config.fix_aspect_ratio,
                        shared_intrinsics=config.shared_intrinsics,
                        sigma_f=config.sigma_f,
                        sigma_c=config.sigma_c,
                        sigma_d=config.sigma_d,
                        sigma_r=config.sigma_r,
                        sigma_t=config.sigma_t
                    )

                    # Select covariance to use
                    # We only use the prior if the config matches the rig's model
                    # Scenario 2 guarantees this match. Scenario 3 does not, so it falls back to synthetic

                    cov_intr = synth_cov_intr
                    if prior_intr is not None and config.distortion_model == self.rig.distortion_model:
                        # Check dims just in case
                        if prior_intr.shape[-1] == synth_cov_intr.shape[-1]:
                            cov_intr = prior_intr

                    cov_extr = synth_cov_extr
                    if prior_extr is not None:
                        cov_extr = prior_extr

                    success, results = run_bundle_adjustment(
                        K=current_K,
                        D=current_D,
                        cameras_poses=current_T_c2w,
                        images_sizes_wh=img_sizes_wh,
                        points2d_observed=self._ba_points2d,
                        visibility_mask=self._ba_visibility,
                        object_points=self._object_points,
                        object_poses=current_obj_poses,
                        origin_cam_idx=self._anchor_cam_idx,
                        distortion_model=config.distortion_model,
                        fix_intrinsics=config.fix_intrinsics,
                        fix_extrinsics=config.fix_extrinsics,
                        fix_object_points=config.fix_object_points,
                        fix_object_poses=config.fix_object_poses,
                        fix_aspect_ratio=config.fix_aspect_ratio,
                        shared_intrinsics=config.shared_intrinsics,
                        covariance_intrinsics=cov_intr,
                        covariance_extrinsics=cov_extr,
                        radial_penalty=config.radial_penalty,
                        stage=s + 1
                    )

                    if not success:
                        logger.warning(f"[BA] Stage {s + 1} reported failure/no-convergence.")

                    current_K = results['K_opt']
                    current_D = results['D_opt']
                    current_T_c2w = results['camera_poses_opt']
                    current_obj_poses = results['object_poses_opt']
                    cov_intr_final = results.get('covariance_intrinsics')
                    cov_extr_final = results.get('covariance_extrinsics')

                # Get the world-to-camera transforms from the optimised c2w poses
                current_T_w2c = invert_transform(current_T_c2w)

                # Camera centers in world coordinates (for parallax computation)
                camera_centers = current_T_c2w[:, :3, 3]  # (C, 3)

                # Project object points through optimised poses into optimised cameras
                reproj_object = project_object_to_cameras(
                    object_points3d=self._object_points,
                    T_w2c=current_T_w2c,
                    T_o2w=current_obj_poses,
                    K=current_K,
                    D=current_D,
                    distortion_model=self.rig.distortion_model
                )

                # Triangulate 3D points from observed 2D points
                # Reshape observed points from (C, P, N, 2) to (C, P*N, 2) for triangulation
                C, P, N, _ = self._ba_points2d.shape
                pts2d_flat = self._ba_points2d.reshape(C, P * N, 2)

                points3d_flat = triangulate(
                    points2d=pts2d_flat,
                    T_w2c=current_T_w2c,
                    K=current_K,
                    D=current_D,
                    distortion_model=self.rig.distortion_model
                )
                points3d = points3d_flat.reshape(P, N, 3)  # (P, N, 3)

                # Compute comprehensive metrics with residuals and parallax
                metrics = reprojection_metrics(
                    points2d_observed=self._ba_points2d,
                    points2d_reprojected=reproj_object,
                    visibility_mask=self._ba_visibility,
                    per_view_errors=True,
                    per_point_errors=True,
                    return_residuals=True,
                    view_axis=0,
                    points3d=points3d,
                    camera_centers=camera_centers
                )

                # Extract per-view metrics
                rms_per_view = metrics['rms_per_view']
                mre_per_view = metrics.get('mre_per_view')

                # Build per-camera RMS dict for metadata
                def _safe_mean(arr, idx):
                    """Extract mean for camera idx, handling both 1D and 2D arrays."""
                    if arr.ndim > 1:
                        return float(xp.nanmean(arr[idx]))
                    return float(arr[idx])

                rms_per_camera = {
                    self.rig[i].name: _safe_mean(rms_per_view, i)
                    for i in range(self._nb_cameras)
                }
                mre_per_camera = {
                    self.rig[i].name: _safe_mean(mre_per_view, i)
                    for i in range(self._nb_cameras)
                } if mre_per_view is not None else None

                # Compute parallax statistics if available
                parallax_stats = None
                if 'parallax_score' in metrics:
                    parallax = metrics['parallax_score']
                    valid_parallax = parallax[xp.isfinite(parallax)]
                    if len(valid_parallax) > 0:
                        parallax_stats = {
                            'mean': float(xp.mean(valid_parallax)),
                            'min': float(xp.min(valid_parallax)),
                            'max': float(xp.max(valid_parallax)),
                            'median': float(xp.median(valid_parallax)),
                        }

                # Build calibration metrics dict for rig metadata
                calibration_metrics = {
                    'global_rms': float(metrics['rms']),
                    'global_rms_component': float(metrics['rms_component']),
                    'global_mre': float(metrics['mre']),
                    'global_std': float(metrics['std']),
                    'rms_per_camera': rms_per_camera,
                    'mre_per_camera': mre_per_camera,
                    'parallax': parallax_stats,
                    'observations_count': int(xp.sum(self._ba_visibility)),
                    'frames_count': int(self._ba_points2d.shape[1]),
                    'points_per_frame': int(self._ba_points2d.shape[2]),
                }

                # Store residuals and parallax for later diagnostics
                self._final_residuals = metrics.get('residuals')  # (C, P, N, 2)
                self._final_parallax = metrics.get('parallax_score')  # (P, N)
                self._final_points3d = points3d  # (P, N, 3)

                self._apply_results_to_rig(
                    K_stack=current_K,
                    D_stack=current_D,
                    T_c2w_stack=current_T_c2w,
                    cov_intr_stack=cov_intr_final,
                    cov_extr_stack=cov_extr_final,
                    rms_per_view=rms_per_view
                )

                # Store metrics in rig metadata
                self.rig.metadata['calibration_metrics'] = calibration_metrics

                # Normalise: move from the 'mathematical anchor' to a 'logical origin'
                self.rig.set_origin()
                self._anchor_cam_idx = None  # no more temporary anchor
                self.rig.metadata['refinement_anchor'] = ba_anchor_name

                # Persist data used for this successful refinement
                self._refined_object_poses = current_obj_poses
                self._final_points2d = self._ba_points2d
                self._final_points2d[~self._ba_visibility] = np.nan

                self._is_refined = True

                self._compute_working_volume()

                self.clear_samples()

                return True

            except MemoryError:
                gc.collect()
                current_P = int(current_P * 0.9)
            except RuntimeError as e:
                logger.error(str(e))
                return False

        return False

    def _apply_results_to_rig(
            self,
            K_stack,
            D_stack,
            T_c2w_stack,
            cov_intr_stack=None,
            cov_extr_stack=None,
            rms_per_view=None
        ):
        """
        Updates the CameraRig with optimised parameters, covariances, and final RMS.
        """
        with self.rig.locked():
            # Map optimization indices (0 ... N-1) back to rig indices
            # (the BA removes the anchor camera from the optimization vector)
            optim_indices = [i for i in range(self._nb_cameras) if i != self._anchor_cam_idx]

            for i, cam in enumerate(self.rig):
                cam.intrinsics.K = K_stack[i]
                cam.intrinsics.D = D_stack[i]
                cam.extrinsics.T_c2w = T_c2w_stack[i]

                if rms_per_view is not None:
                    val = float(xp.nanmean(rms_per_view[i]))
                    cam.intrinsics.rms = val
                    cam.extrinsics.rms = val

                if cov_intr_stack is not None:
                    # If shared, cov_intr_stack is (1, dim, dim), use index 0
                    # If not shared, cov_intr_stack is (C, dim, dim), use index i
                    idx = 0 if cov_intr_stack.shape[0] == 1 else i
                    cam.intrinsics.covariance = cov_intr_stack[idx]

                if cov_extr_stack is not None:
                    if i == self._anchor_cam_idx:
                        # The anchor is fixed, so 0 variance
                        cam.extrinsics.covariance = None
                    else:
                        # Find which index this camera had in the optimization vector
                        try:
                            opt_idx = optim_indices.index(i)
                            cam.extrinsics.covariance = cov_extr_stack[opt_idx]
                        except ValueError:
                            pass

    def _pack_observations(self, observations: List[Observation]) -> MultiviewSample:
        """
        Packs single view observations into a dense MultiviewSample.
        """
        n_C = len(observations)

        frame_indices = np.zeros(n_C, dtype=np.int32)
        cam_indices = np.zeros(n_C, dtype=np.int32)
        T_o2c = np.zeros((n_C, 4, 4), dtype=np.float32)

        pts_list = []
        for i, obs in enumerate(observations):
            frame_indices[i] = obs.frame_idx
            cam_indices[i] = obs.cam_index
            T_o2c[i, :, :] = obs.T_o2c
            pts_list.append(xp.asarray(obs.detection.image_points))

        image_points = xp.stack(pts_list, axis=0)  # (n_C, N, 2)

        return MultiviewSample(
            frame_idx=int(frame_indices[0]),
            cam_indices=cam_indices,
            T_o2c=T_o2c,
            image_points=image_points
        )

    def _disambiguate_poses(self, T_o2w_votes, T_c2w_known, T_o2c_known):

        if len(self._object_poses_stack) == 0:
            return T_o2w_votes

        # Get consensus from history
        q_ref = quaternion_average(quaternion_from_matrix(xp.stack(list(self._object_poses_stack))))

        # Calculate flipped alternatives
        T_o2c_alt = flip_transform_180(T_o2c_known)
        T_o2w_alt = T_c2w_known @ T_o2c_alt

        # Distances
        d_orig = quaternion_distance(quaternion_from_matrix(T_o2w_votes), q_ref)
        d_alt = quaternion_distance(quaternion_from_matrix(T_o2w_alt), q_ref)

        use_alt_mask = d_alt < d_orig
        mask = xp.expand_dims(d_alt < d_orig, axis=(-1, -2))  # expand for (N, 1, 1) to match (N, 4, 4)

        nb_corrected = xp.sum(use_alt_mask)
        if nb_corrected > 0:
            logger.debug(f"[FLIP_CORRECTED] Corrected {nb_corrected} PnP results using stable reference.")

        return xp.where(mask, T_o2w_alt, T_o2w_votes)

    def _consensus_poses_lenient(self, T_o2w_votes: xp.ndarray) -> xp.ndarray:

        r, t = decompose_transform_matrix(T_o2w_votes)
        q_stack = quaternion_from_vector(r)

        # Rough reference (median for T, eigen mean for Q)
        t_ref = xp.median(t, axis=0)
        q_ref = quaternion_average(q_stack)

        d_trans = xp.linalg.norm(t - t_ref, axis=1)
        d_rot = quaternion_distance(q_stack, q_ref)

        # Bit larger thresholds
        is_inlier = (d_trans < self._translational_thresh * 1.5) & (d_rot < self._angular_thresh_rad * 1.5)

        # Re-calculate average using only inliers
        if xp.sum(is_inlier) >= 2:
            q_avg = quaternion_average(q_stack[is_inlier])
            t_avg = xp.mean(t[is_inlier], axis=0) # mean is more precise than median for clean data
        else:
            # Fallback: data is noisy, just return the rough estimate
            q_avg = q_ref
            t_avg = t_ref

        return compose_transform_matrix(vector_from_quaternion(q_avg), t_avg)

    def _consensus_poses_strict(self, T_o2w_votes: xp.ndarray) -> Optional[xp.ndarray]:

        r, t = decompose_transform_matrix(T_o2w_votes)
        qt = xp.concatenate([quaternion_from_vector(r), t], axis=1)

        q_avg, t_avg, success = average_qtposes(
            qt_stack=qt,
            thresh_radians=self._angular_thresh_rad,
            thresh_distance=self._translational_thresh,
            iters=3
        )

        if not success:
            logger.debug(f"[CONSENSUS_FAIL] Frame rejected. Could not find a consistent"
                         f" object pose among {qt.shape[0]} views.")
            return None
        return compose_transform_matrix(vector_from_quaternion(q_avg), t_avg)

    def _validate_frame_quality(self, sample: MultiviewSample, T_o2w: xp.ndarray, T_c2w_new: xp.ndarray) -> bool:
        """
        Validates the frame by projecting the object (at estimated T_o2w) into the cameras (at inferred T_c2w_new).
        """

        world_pts = transform_points(self._object_points, T_o2w)

        # Subset of cameras involved
        cams = sample.cam_indices
        K_subset = self.rig.K[cams]
        D_subset = self.rig.D[cams]

        T_w2c_new = invert_transform(T_c2w_new)

        model = self.rig.distortion_model

        reproj = project_to_cameras(
            points3d=world_pts,
            T_w2c=T_w2c_new,
            K=K_subset,
            D=D_subset,
            distortion_model=model
        )

        # Calculate mask from the dense array of NaNs
        metrics_dict = reprojection_metrics(
            sample.image_points,
            reproj,
            visibility_mask=sample.visibility_mask.astype(bool)
        )
        frame_rms = metrics_dict['rms_euclidean']

        if frame_rms > self._max_frame_rms_threshold:
            logger.debug(f"[QUALITY_REJECT] Frame {sample.frame_idx} rejected. High Euclidean RMS: {frame_rms:.2f}px")
            return False

        logger.debug(f"[ACCEPTED] Frame {sample.frame_idx} Euclidean RMS: {frame_rms:.2f} px.")
        return True

    def _identify_best_anchor(self) -> int:
        """Finds the camera best suited to be the BA anchor based on connectivity and quality."""
        scores = np.zeros(self._nb_cameras)

        for cam_idx in range(self._nb_cameras):
            # Connectivity: How many multi-view samples included this camera?
            visibility_count = sum(1 for s in self._samples_stack if cam_idx in s.cam_indices)

            # Quality: Average PnP error from the buffer for this camera
            relevant_obs = [
                obs for buf in self._detection_buffer
                for obs in buf.values() if obs.cam_index == cam_idx
            ]

            if visibility_count == 0:
                scores[cam_idx] = -1
                continue

            avg_pnp_rms = np.mean([obs.pnp_rms for obs in relevant_obs]) if relevant_obs else 1.0

            # Scoring: High count is good, high RMS is bad
            # 1.0 added to avg_rms to avoid division by very small numbers
            scores[cam_idx] = visibility_count / (1.0 + avg_pnp_rms)

        best_idx = int(np.argmax(scores))
        logger.info(f"Selected camera {self.rig.get_name(best_idx)} as BA anchor (Score: {scores[best_idx]:.2f})")
        return best_idx

    def _prepare_ba_data(self, P):
        """Unpacks sample deque into dense arrays for backend."""
        C = self._nb_cameras
        N = self._object_points.shape[0]
        samples = list(self._samples_stack)[-P:]

        pts = np.zeros((C, P, N, 2), dtype=np.float32)
        vis = np.zeros((C, P, N), dtype=bool)
        poses = []

        for p, sample in enumerate(samples):
            # Fill padded arrays
            for i, c_idx in enumerate(sample.cam_indices):
                raw_points = sample.image_points[i]
                mask = sample.visibility_mask[i]

                # Sanitize NaNs to 0.0
                clean_points = xp.where(xp.isnan(raw_points), 0.0, raw_points)

                pts[c_idx, p, :, :] = clean_points
                vis[c_idx, p, :] = mask

            T_c2w = self.rig.T_c2w[sample.cam_indices]
            votes = T_c2w @ sample.T_o2c
            avg_pose = self._consensus_poses_lenient(votes)

            poses.append(avg_pose)

        self._ba_points2d = xp.asarray(pts)
        self._ba_visibility = xp.asarray(vis)
        self._ba_object_poses = xp.stack(poses)

    def _create_refinement_config(self) -> BundleAdjustmentConfig:
        """Scenario 1: Single stage, trust everything."""
        return BundleAdjustmentConfig(
            distortion_model=self.rig.distortion_model,
            fix_intrinsics=False,
            fix_extrinsics=False,
            fix_object_points=True,
            fix_object_poses=False,
            fix_aspect_ratio=True,
            shared_intrinsics=False,
            radial_penalty=0.0,  # No synthetic penalty, we have real covariance

            # Synthetic sigmas (used as fallback or scale reference)
            sigma_f=0.5, sigma_c=0.5, sigma_d=0.01, sigma_r=0.01, sigma_t=0.5
        )

    def _create_constrained_intr_config(self) -> List[BundleAdjustmentConfig]:
        """
        Scenario 2: Trusted intrinsics, unknown extrinsics.
        We run 2 stages. Both use the target distortion model (to apply the prior),
        but we relax the Extrinsics sigma significantly in the first stage.
        """
        model = self.rig.distortion_model

        # Stage 1: Find consensus geometry
        # High sigma_t/sigma_r allows cameras to move.
        # Prior on K/D keeps intrinsics locked.
        cfg_1 = BundleAdjustmentConfig(
            distortion_model=model,
            fix_intrinsics=False,
            fix_extrinsics=False,
            fix_object_points=True,
            fix_object_poses=False,
            fix_aspect_ratio=True,
            shared_intrinsics=False,
            radial_penalty=4.0,  # Keep radial penalty to prevent runaway if prior is weak

            sigma_f=0.5, sigma_c=0.5, sigma_d=0.01,  # Tight intrinsics
            sigma_r=10.0, sigma_t=1000.0  # Loose extrinsics (Find T)
        )

        # Stage 2: Final polish
        cfg_2 = BundleAdjustmentConfig(
            distortion_model=model,
            fix_intrinsics=False,
            fix_extrinsics=False,
            fix_object_points=True,
            fix_object_poses=False,
            fix_aspect_ratio=True,
            shared_intrinsics=False,
            radial_penalty=4.0,

            sigma_f=0.5, sigma_c=0.5, sigma_d=0.01,
            sigma_r=0.05, sigma_t=10.0  # Tighten up extrinsics
        )
        return [cfg_1, cfg_2]

    def _create_gnc_config(self) -> List[BundleAdjustmentConfig]:
        return [
            # Stage 1: Lock intrinsics to force geometry
            BundleAdjustmentConfig(
                distortion_model='none',
                fix_intrinsics=False,
                # fix_intrinsics=True,  # Locked to datasheet/initial guess
                fix_extrinsics=False,
                fix_object_points=True,
                fix_object_poses=False,
                fix_aspect_ratio=True,
                shared_intrinsics=True,
                radial_penalty=0.0,

                sigma_f=10.0,  # Allow 10px deviation from datasheet
                sigma_c=0.2,  # Lock principal point to center
                sigma_d=1.0,  # Unused (distortion 'none')
                sigma_r=10.0,  # Loose extrinsics (finding the pose)
                sigma_t=1000.0,  # Loose translation

                # sigma_f=0.1,
                # sigma_c=0.2,
                # sigma_d=1.0,
                # sigma_r=10.0,   # Loose rotation to find consensus
                # sigma_t=1000.0  # Loose translation to find consensus
            ),
            # Stage 2: Learn distortion, relax F slightly
            BundleAdjustmentConfig(
                distortion_model='simple',
                fix_intrinsics=False,
                fix_extrinsics=False,
                fix_object_points=True,
                fix_object_poses=False,
                fix_aspect_ratio=True,
                shared_intrinsics=False,
                radial_penalty=2.0,

                sigma_f=1.0,  # Keep close to global average from Stage 1
                sigma_c=1.0,  # Allow slight PP shift per camera
                sigma_d=0.1,  # Allow small distortion (prevent overfitting)
                sigma_r=1.0,  # Allow extrinsics to adjust
                sigma_t=50.0,

                # sigma_f=0.5,  # Dont let f drift too far from the Stage 1 geometric lock
                # sigma_c=1.0,
                # sigma_d=0.05,
                # sigma_r=0.1,  # Extrinsics should be mostly good now
                # sigma_t=10.0
            ),
            # Stage 3: Final polish
            BundleAdjustmentConfig(
                distortion_model=self.rig.distortion_model,  # Finally use the rig's desired model
                fix_intrinsics=False,
                fix_extrinsics=False,
                fix_object_points=True,
                fix_object_poses=False,
                fix_aspect_ratio=True,
                shared_intrinsics=False,
                radial_penalty=4.0,

                sigma_f=1.0,
                sigma_c=1.0,
                sigma_d=0.05,  # Tighten distortion further
                sigma_r=0.05,  # Approx 2.8 degrees
                sigma_t=10.0,

                # sigma_f=0.5,  # Keep tight
                # sigma_c=0.5,
                # sigma_d=0.05,
                # sigma_r=0.01,
                # sigma_t=1.0,
            )
        ]

    def _compute_working_volume(self, threshold: float = 1.5, iqr_factor: float = 1.5):
        """
        Calculates the working volume bounds based on final triangulated points and commits them to the CameraRig.
        """

        if not self._is_refined:
            return

        self.rig.set_working_volume(
            points2d=self._final_points2d.reshape(self._nb_cameras, -1, 2),
            error_threshold=threshold,
            iqr_factor=iqr_factor
        )

    def reproject(self, cam_id: int) -> Optional[xp.ndarray]:
        """
        Reprojects the calibration board points onto a specific camera view
        based on the current consensus object pose.

        Args:
            cam_id: The index or name of the camera to project into.
        """

        # If we haven't found the object recently, we can't draw it
        if self._current_object_pose is None:
            return None

        points_in_world = transform_points(self._object_points, self._current_object_pose)

        # Project world -> image
        proj_points = self.rig[cam_id].project(points_in_world)

        return proj_points

    def clear_samples(self):
        for m in self.coverage_monitors:
            m.reset()
        self._samples_stack.clear()
        self._object_poses_stack.clear()

    @property
    def sample_count(self) -> int:
        """Number of multiview frames accepted for Bundle Adjustment."""
        return len(self._samples_stack)

    @property
    def min_samples(self):
        return self._min_samples

    @property
    def max_samples(self):
        return self._max_samples

    @property
    def positioned_mask(self) -> np.ndarray:
        """
        Dynamically check which cameras have valid extrinsics.
        The current origin/anchor is always considered positioned.
        """
        mask = np.array([cam.extrinsics.is_set for cam in self.rig], dtype=bool)

        # If the tool has designated an origin, force it to True in the mask
        if self._anchor_cam_idx is not None:
            mask[self._anchor_cam_idx] = True

        return mask

    @property
    def buffered_count(self) -> int:
        """Total number of frames currently buffered waiting for synchronisation."""
        return sum(len(buf) for buf in self._detection_buffer)

    @property
    def current_coverage(self) -> List[float]:
        """List of coverage percentages (0 - 100) for each camera."""
        return [m.coverage_percentage for m in self.coverage_monitors]

    @property
    def coverage_grids(self) -> List[np.ndarray]:
        """List of raw accumulation grids for visualisation for each camera."""
        return [m.grid for m in self.coverage_monitors]

    ## TODO: Decide whether these are needed or not

    @property
    def current_object_pose(self) -> Optional[xp.ndarray]:
        """Most recent object pose in world coordinates."""
        return self._current_object_pose

    @property
    def object_poses(self) -> Optional[xp.ndarray]:
        """
        Returns object poses history.
        If refined, returns the full BA optimised history.
        If not, returns the recent online stack.
        """
        if self._is_refined and self._refined_object_poses is not None:
            return self._refined_object_poses

        if len(self._object_poses_stack) > 0:
            return xp.stack(list(self._object_poses_stack))

        return None

    @property
    def camera_poses(self) -> xp.ndarray:
        """Returns the current world-to-camera transforms of the rig."""
        return self.rig.T_w2c

    @property
    def refined(self) -> bool:
        return self._is_refined

    @property
    def observed_points(self) -> Optional[xp.ndarray]:
        if self._is_refined:
            return self._final_points2d
        else:
            return self._ba_points2d

    @property
    def triangulated_points(self) -> Optional[xp.ndarray]:
        """
        Returns the triangulated 3D points from the final refinement.
        Shape: (P, N, 3) where P is number of frames and N is points per frame.
        Only available after successful refinement.
        """
        return self._final_points3d

    @property
    def residuals(self) -> Optional[xp.ndarray]:
        """
        Returns the reprojection residuals (observed - reprojected) from final refinement.
        Shape: (C, P, N, 2) where C is cameras, P is frames, N is points.
        Invalid observations are NaN.
        Only available after successful refinement.
        """
        return self._final_residuals

    @property
    def parallax_scores(self) -> Optional[xp.ndarray]:
        """
        Returns per-point parallax scores from the final refinement.
        Shape: (P, N) where P is frames and N is points.
        Values range from 0.0 (poor parallax) to 1.0 (excellent parallax).
        Only available after successful refinement.
        """
        return self._final_parallax