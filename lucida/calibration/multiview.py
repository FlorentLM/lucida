import copy
import logging
from collections import deque
from dataclasses import dataclass, replace
from typing import Dict, Optional, List, Union, Tuple, Any
import gc
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree, connected_components


from lucida.core.camera_rig import CameraRig
from lucida.core.extrinsics import Extrinsics
from lucida.core.commons import dist_coeffs_names
from lucida.calibration.boards import ChessBoard, CharucoBoard
from lucida.calibration.covariance import synthetic_prior_covariances, valid_prior, rescale_covariance
from lucida.calibration.profiles import Profile, RefineSettings
from lucida.calibration.bundle_adjustment import (
    run_bundle_adjustment, SolverSettings, scene_scale, long_lens_factor, DEFAULT_TOLERANCE
)
from lucida.calibration.detectors import Detection
from lucida.calibration.pnp import solve_pnp
from lucida.calibration.focus import fit_focus, fit_blur_noise
from lucida.calibration.coverage import CoverageMonitor
from lucida.calibration.intrinsics import plausible_intrinsics, normalize_board, focal_px
from lucida.geometry import (triangulate, reprojection_metrics, quaternion_average, average_qtposes,
                             compose_transform_matrix, decompose_transform_matrix,
                             quaternion_from_vector, quaternion_from_matrix, vector_from_quaternion,
                             invert_transform, quaternion_distance, transform_points, project_to_views,
                             project_object_to_views, mirror_transform, refine_poses, undistort_to_norm,
                             weighted_median)

logger = logging.getLogger(__name__)


@dataclass
class Observation:
    """
    Represents a single camera's observation of the calibration object at a specific time.
    Contains the solved pose and the detection data.
    """
    frame_idx: int
    cam_index: int
    T_o2c: np.ndarray  # (4, 4)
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
    cam_indices: np.ndarray      # Indices of the subset of cameras that saw the board (C,)
    T_o2c: np.ndarray            # Poses in those cameras (C, 4, 4)
    image_points: np.ndarray     # Dense array of observations (C, N, 2). Missing points are NaN.
    rms: float = np.inf          # RMS against the rig when sample was taken
    blur: Optional[np.ndarray] = None    # Blur of these points in px (C, N). NaN where unknown
    cells: Optional[np.ndarray] = None   # Coverage grid cells of its points (index across all cameras' grids)

    @property
    def visibility_mask(self) -> np.ndarray:
        """Boolean mask (C, N) where True indicates a valid point."""
        return ~np.isnan(self.image_points).any(axis=-1)


# Relative focal length change above which a camera is repositioned
MAX_FOCAL_JUMP = 0.05

# Errors above this many times the median (and above the BA's default outlier scale) are outliers
MAX_ERROR_RATIO = 5.0

# Samples used for the relative pose of two cameras (for speed)
MAX_PAIR_SAMPLES = 100

# Online: cameras are placed again if one had more than this share of its last poses mirrored to agree with the others
MAX_MIRRORED = 0.6
NB_LAST_POSES = 20
MIN_PLACING_SAMPLES = 10

# Standard dev of the principal points around the image centre or a first guess (% of largest image side)
PP_STD = 1.0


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
            min_samples: Optional[int] = None,
            max_samples: Optional[int] = None,
            profile: Optional[Profile] = None,
    ):
        """
        Args:
            rig: The CameraRig instance to calibrate
            calibration_board: The target board definition
            anchor_cam: Optional, the name or index of the camera to use as anchor during the online estimation
            min_samples: Minimum number of frames required to run the final Bundle Adjustment
            max_samples: Maximum number of samples kept (above this, the most redundant ones are dropped)
            profile: Calibration profile. Defaults to 'generic'.
        """

        self.profile = profile if profile is not None else Profile.load('generic')

        self.rig = rig
        self._nb_cameras = len(self.rig)
        self._anchor_cam_idx = self.rig.get_index(anchor_cam) if anchor_cam is not None else None

        self.calibration_board = calibration_board

        self.detectors = [calibration_board.get_detector() for _ in range(self._nb_cameras)]

        self.coverage_monitors = [CoverageMonitor(grid_cells=20, image_size=cam.image_size) for cam in self.rig]
        self._min_new_area = -1.0

        # Number of samples shared by each camera pair
        self._link_counts = np.zeros((self._nb_cameras, self._nb_cameras), dtype=int)
        settings = self.profile.multiview
        self._min_shared_samples = int(settings.min_shared_samples)
        self._protected_links = int(settings.protected_links)

        # Online consensus thresholds
        self._max_rotation_disagreement_rad = np.deg2rad(settings.max_rotation_disagreement)
        self._max_position_disagreement = settings.max_position_disagreement / 100 * calibration_board.diagonal
        self._max_depth_ratio = settings.max_depth_ratio

        # 3D object model (pushed to backend)
        self._object_points = np.asarray(calibration_board.object_points, dtype=np.float32)

        # Object pose tracking
        self._current_object_pose: Optional[np.ndarray] = None  # latest object pose as a T mat, in o2w
        self._object_poses_stack = deque(maxlen=20)

        # Buffers
        self._detection_buffer: List[Dict[int, Observation]] = [{} for _ in range(self._nb_cameras)]
        self._current_frame_indices = np.full(self._nb_cameras, -1, dtype=int)

        # In-plane board turns the detector can't disinguish (R, 4, 4)
        cx, cy = calibration_board.width / 2, calibration_board.height / 2
        quarter = np.array([
            [0.0, -1.0,  0.0, cx + cy],
            [1.0,  0.0,  0.0, cy - cx],
            [0.0,  0.0,  1.0, 0.0],
            [0.0,  0.0,  0.0, 1.0]
        ])
        self._turns = np.stack([np.linalg.matrix_power(quarter, k) for k in ((0,), (0, 2), (0, 1, 2, 3))[calibration_board.ambiguities]])

        points = np.asarray(calibration_board.object_points, dtype=np.float64)
        turned = transform_points(points, self._turns)
        self._turn_orders = np.argmin(np.linalg.norm(turned[:, :, None] - points, axis=-1), axis=-1)

        # First-sighting poses of cameras (not yet positioned) waiting for confirmation: one per turn (R, 4, 4)
        self._pending_positions: Dict[int, np.ndarray] = {}

        # Keep track of whether the poses had to be mirrored (and keep samples needed to place the cameras again)
        self._mirrored = [deque(maxlen=NB_LAST_POSES) for _ in range(self._nb_cameras)]
        self._placing_samples = MIN_PLACING_SAMPLES

        # Samples for BA
        self._min_samples = min_samples if min_samples is not None else settings.min_samples
        self._max_samples = max_samples if max_samples is not None else settings.max_samples
        self._samples_stack = deque()

        needed = (self._nb_cameras - 1) * self._min_shared_samples
        if self._max_samples < needed:
            logger.warning(f"max_samples = {self._max_samples} is too small for {self._nb_cameras} cameras (needs ~{needed}).")

        # Temporary attributes to run the BA
        self._ba_points2d: Optional[np.ndarray] = None
        self._ba_visibility: Optional[np.ndarray] = None
        self._ba_object_poses: Optional[np.ndarray] = None

        # Same thing but for post-BA (for debug, diagnostics, whatever)
        self._final_points2d: Optional[np.ndarray] = None
        self._refined_object_poses: Optional[np.ndarray] = None  # (P, 4, 4)
        self._final_residuals: Optional[np.ndarray] = None  # (C, P, N, 2)
        self._final_parallax: Optional[np.ndarray] = None  # (P, N)
        self._final_points3d: Optional[np.ndarray] = None  # (P, N, 3)

        # Results state
        self._is_refined = False
        self._volume_of_trust = None
        self._max_sample_rms = settings.max_sample_rms

        self.keep_poses = False     # Only place cameras that have no pose

        self._f_seen: Dict[int, float] = {}     # Focal lengths the samples agree with
        self._follow_focals()

    def __repr__(self) -> str:
        refined = "Refined" if self._is_refined else "Online"
        return f"<{self.__class__.__name__} ({refined}, {len(self.rig)} cameras, samples={self.sample_count}/{self.max_samples})>"

    def rebase_to_anchor(self, new_origin_cam: Union[str, int]):
        """Moves the world origin to a specific camera."""

        new_orig_idx = self.rig.get_index(new_origin_cam)
        if new_orig_idx == self._anchor_cam_idx:
            return

        # This transforms the cameras and the working_volume AABB in metadata
        unplaced = [cam for cam, placed in zip(self.rig, self.positioned_mask) if not placed]
        T_old2new = self.rig.set_origin(new_origin_cam, return_transform=True)
        for cam in unplaced:
            cam.extrinsics = Extrinsics()

        self._anchor_cam_idx = new_orig_idx

        if self._current_object_pose is not None:
            self._current_object_pose = T_old2new @ self._current_object_pose

        # Update the history stack
        self._object_poses_stack = deque(
            [T_old2new @ p for p in self._object_poses_stack],
            maxlen=self._object_poses_stack.maxlen
        )

        if self._refined_object_poses is not None:
            self._refined_object_poses = T_old2new @ self._refined_object_poses

        self._pending_positions = {idx: T_old2new @ T for idx, T in self._pending_positions.items()}

        logger.info("[MultiviewTool] Origin updated. Rig metadata volume was transformed.")

    def register_detection(
            self,
            cam_idx: int,
            frame_idx: int,
            detection: Union[Detection, np.ndarray],
            min_area: Optional[float] = None    # % of weighted image area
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

        self._follow_focals([cam_idx])

        if isinstance(detection, np.ndarray):
            detection = Detection(detection)

        if not detection.valid or detection.nb_detected < 4:
            return False

        cam = self.rig[cam_idx]
        object_points, image_points = detection.get_correspondences(self._object_points)

        ok, T_o2c, metrics = solve_pnp(
            points3d=object_points,
            points2d=image_points,
            K=cam.K,
            D=cam.D,
            refine_method='VVS',
            distortion_model=cam.distortion_model
        )
        if not ok:
            return False

        self._current_frame_indices[cam_idx] = frame_idx

        # Buffer
        self._detection_buffer[cam_idx][frame_idx] = Observation(
            frame_idx=frame_idx,
            cam_index=cam_idx,
            T_o2c=T_o2c,
            detection=detection,
            pnp_rms=float(metrics['rms_euclidean'])
        )

        self._min_new_area = min_area if min_area is not None else self.profile.multiview.min_area

        self._flush_frames()

        return True

    def _flush_frames(self):
        """
        Process stale frames with overlap.
        """
        for frame_num in sorted(self._find_stale_frames()):
            self._process_frame(frame_num)

    def _process_frame(self, frame_num: int):

        # Collect all cameras that detected this frame
        detections = []
        for i in range(self._nb_cameras):
            if frame_num in self._detection_buffer[i]:
                detections.append(self._detection_buffer[i].pop(frame_num))

        # Need at least 2 cameras to do stereo consensus
        if len(detections) >= 2:
            self._estimate_poses(detections)

    def flush(self, up_to: Optional[int] = None):
        """
        Processes buffered detections (optionally up to a frame).
        """
        pending = {f for buf in self._detection_buffer for f in buf if up_to is None or f <= up_to}
        for frame_num in sorted(pending):
            self._process_frame(frame_num)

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

        cams = np.asarray(sample.cam_indices)
        self._link_counts[np.ix_(cams, cams)] += -1 if remove else 1

    def _weakest_pair_link(self, cam_indices) -> float:
        """
        Smallest number of samples shared by a pair of these cameras (or inf).
        """

        cams = np.asarray(cam_indices)
        if self._min_shared_samples <= 0 or len(cams) < 2:
            return np.inf

        counts = self._link_counts[np.ix_(cams, cams)]
        return counts[~np.eye(len(cams), dtype=bool)].min()

    def _evict_one_sample(self):
        """
        Drops the sample that adds the least image coverage.

        A sample whose cells are all crowded is evicted first. Among equal samples, the one that
        fitted the rig worst is evicted.

        Samples of a camera pair that shares protected_links samples or fewer are kept.
        """
        samples = self._samples_stack
        grids = np.concatenate([monitor.grid.ravel() for monitor in self.coverage_monitors])

        # Gain brought by each sample: sum over the sample's cells of 1 / (samples covering the cell)
        flat = np.concatenate([s.cells for s in samples])
        owner = np.repeat(np.arange(len(samples)), [len(s.cells) for s in samples])
        gain = np.round(np.bincount(owner, weights=1.0 / np.maximum(grids[flat], 1), minlength=len(samples)), 9)
        rms = np.array([s.rms for s in samples], dtype=np.float64)

        # Protected: weakest pair link of the sample's cameras (one test per camera subset)
        protected = np.zeros(len(samples), dtype=bool)
        if self._protected_links > 0:
            weak = {}
            for i, s in enumerate(samples):
                key = np.asarray(s.cam_indices).tobytes()
                if key not in weak:
                    cams = np.asarray(s.cam_indices)
                    counts = self._link_counts[np.ix_(cams, cams)]
                    weak[key] = len(cams) >= 2 and counts[~np.eye(len(cams), dtype=bool)].min() <= self._protected_links
                protected[i] = weak[key]

        # Least gain, then worst rms, then oldest
        free = np.flatnonzero(~protected) if not protected.all() else np.arange(len(samples))
        victim = int(free[np.lexsort((-rms[free], gain[free]))[0]])

        popped = self._samples_stack[victim]
        del self._samples_stack[victim]

        self._update_monitors(popped, remove=True)

    @property
    def link_strength(self) -> Tuple[int, Optional[Tuple[int, int]]]:
        """
        How strongly the samples link cameras.
        Returns the weakest link of the maximum spanning tree of shared samples counts, and the camera pair.
        """
        if self._nb_cameras < 2 or len(self.link_groups()) > 1:
            return 0, None
        tree = minimum_spanning_tree(-self._link_counts).tocoo()
        k = int(np.argmax(tree.data))
        return int(-tree.data[k]), (int(tree.row[k]), int(tree.col[k]))

    @property
    def missing(self) -> List[str]:
        """
        What is still needed before refinement.
        """
        names = np.array([cam.name for cam in self.rig])
        unset = np.array([not cam.intrinsics.is_set for cam in self.rig])

        missing = []
        if unset.any():
            missing.append(f"no intrinsics yet: {', '.join(names[unset])}")
        if not self.positioned_mask.all():
            missing.append(f"not placed yet: {', '.join(names[~self.positioned_mask])}")
        if self.sample_count < self._min_samples:
            missing.append(f"not enough samples ({self.sample_count}/{self._min_samples})")

        if self._nb_cameras > 1:
            strength, weakest = self.link_strength
            if weakest is None:
                missing.append(f"never see the board together: {' | '.join(', '.join(names[g]) for g in self.link_groups())}")
            elif self._min_shared_samples > 0 and strength < self._protected_links:
                missing.append(f"{' and '.join(names[list(weakest)])} share only {strength} samples "
                               f"(protected_links = {self._protected_links})")
        return missing

    def link_groups(self) -> List[List[int]]:
        """
        Groups of cameras connected through shared samples.
        """
        nb_groups, labels = connected_components(self._link_counts > 0, directed=False)
        return [np.flatnonzero(labels == g).tolist() for g in range(nb_groups)]

    def _estimate_poses(self, detections: List[Observation]):
        """
        Estimates object pose from consensus and updates CameraRig.
        Syncs with coverage monitors/stack.
        """
        positioned_cams = self.positioned_mask

        if not np.any(positioned_cams):
            self._anchor_cam_idx = detections[0].cam_index

            with self.rig.locked():
                self.rig[self._anchor_cam_idx].extrinsics.T = np.eye(4)

            # Re-fetch positioned_mask now that _origin_cam_idx is set
            positioned_cams = self.positioned_mask
            logger.info(f"Tool bootstrapped origin using camera: {self.rig.get_name(self._anchor_cam_idx)}")

        self._fix_placement()

        sample = self._pack_observations(detections)

        # Only positioned cameras vote for object pose
        active_indices = sample.cam_indices
        is_known = positioned_cams[active_indices]  # this mask is relative to active_indices

        if not np.any(is_known):
            return

        # Get votes for object-to-world (T_o2w)
        T_c2w = self.rig.T_c2w[active_indices]
        corrected = self._disambiguate_poses(sample, T_c2w, is_known)

        for i in np.flatnonzero(is_known) if np.sum(is_known) > 1 else ():
            turned = not np.array_equal(corrected.image_points[i], sample.image_points[i], equal_nan=True)
            self._mirrored[active_indices[i]].append(not turned and not np.array_equal(corrected.T_o2c[i], sample.T_o2c[i]))

        # Consensus
        T_o2w = self._consensus_poses(T_c2w[is_known] @ corrected.T_o2c[is_known])
        if T_o2w is None:
            self._keep_if_linking(sample)
            return

        sample = corrected

        # Calculate new camera extrinsics (T_c2w) based on agreed object pose
        T_c2o_detected = invert_transform(sample.T_o2c)
        T_c2w_detected = T_o2w @ T_c2o_detected

        # Quality control
        if not self._validate_frame_quality(sample, T_o2w, T_c2w_detected):
            self._current_object_pose = None
            self._keep_if_linking(sample)
            return

        # Depth consistency: assume all cameras are within max_depth_ratio from the board. PnP distance scales
        # with f so it only tells something for cameras with trusted intrinsics (a covariance)
        board_distances = np.linalg.norm(sample.T_o2c[:, :3, 3], axis=-1)

        trusted = np.array([self.rig[int(i)].intrinsics.covariance is not None for i in active_indices])
        depth_plausible = np.ones(len(active_indices), dtype=bool)

        if np.any(trusted & np.asarray(is_known)):
            ref_distance = np.median(board_distances[trusted & np.asarray(is_known)])
            depth_plausible = ~trusted | np.asarray(
                (board_distances >= ref_distance / self._max_depth_ratio) &
                (board_distances <= ref_distance * self._max_depth_ratio)
            )

        # Only keep sample if it strengthens a weak link or adds new info to at least 1 camera
        should_add = self._weakest_pair_link(sample.cam_indices) < self._min_shared_samples

        if not should_add:
            for i, cam_idx in enumerate(sample.cam_indices):
                points = sample.image_points[i]
                predicted_gain = self.coverage_monitors[cam_idx].predict_gain(points)

                should_add = (self._min_new_area < 0) or (predicted_gain >= self._min_new_area)

                if should_add:
                    break  # found a camera that benefits, so the whole frame is kept

        self._current_object_pose = T_o2w  # current object pose is updated in all cases

        with self.rig.locked():
            for i, cam_idx in enumerate(active_indices):
                if cam_idx == self._anchor_cam_idx:
                    continue  # dont update origin

                if is_known[i] and (self.keep_poses or not should_add):
                    continue

                if not depth_plausible[i]:
                    logger.debug(f"[DEPTH_REJECTED] '{self.rig.get_name(cam_idx)}': inconsistent distance to the board.")
                    continue

                candidates = T_o2w @ invert_transform(sample.T_o2c[i] @ self._turns)
                self._commit_camera_position(cam_idx, candidates, positioned_cams[cam_idx])

        if not should_add:
            return

        self._object_poses_stack.append(T_o2w)  # only added to the stack if novel enough
        self._store_sample(sample)

    def _fix_placement(self):
        """
        Place the cameras again from all the samples if one was (wrongly) placed from a mirrored board pose.
        Most of its next (good) poses are then mirrored to agree with it.
        """

        if self.keep_poses or self._anchor_cam_idx is None or self.sample_count < self._placing_samples:
            return

        if not any(len(m) == NB_LAST_POSES and np.mean(m) > MAX_MIRRORED for m in self._mirrored):
            return

        self._placing_samples = 2 * self.sample_count      # less and less often because it takes longer with more samples

        if self._init_poses_from_samples():
            self._forget_poses()

        for m in self._mirrored:
            m.clear()

    def _store_sample(self, sample: MultiviewSample):
        offsets = np.cumsum([0] + [monitor.grid.size for monitor in self.coverage_monitors])
        sample.cells = np.concatenate([offsets[c] + self.coverage_monitors[c].cells(np.asarray(sample.image_points[i]))
                                       for i, c in enumerate(sample.cam_indices)])

        self._samples_stack.append(sample)
        self._update_monitors(sample, remove=False)

        if len(self._samples_stack) > self._max_samples:
            self._evict_one_sample()

    def _keep_if_linking(self, sample: MultiviewSample):
        """
        Stores a sample that disagrees with current camera poses if it links weakly linked cameras.
        """
        cams = np.asarray(sample.cam_indices)
        if np.all(self.positioned_mask[cams]) and self._weakest_pair_link(cams) < self._min_shared_samples:
            logger.debug(f"[LINK_KEPT] Frame {sample.frame_idx} disagrees with the camera poses, kept for the BA.")
            self._store_sample(sample)

    def _commit_camera_position(self, cam_idx: int, candidates: np.ndarray, already_positioned: bool):
        """
        Apply a camera position (unless it jumps further than max_position_disagreement).

        A camera positioned for the first time needs 2 consistent sightings.
        One candidate per turn of the board (R, 4, 4). wrong ones follow the board so
        the camera waits until it has moved enough.
        """
        limit = self._max_position_disagreement

        if already_positioned:
            current_center = self.rig[cam_idx].extrinsics.T_c2w[:3, 3]
            if float(np.linalg.norm(candidates[0, :3, 3] - current_center)) > limit:
                logger.debug(f"[DEPTH_REJECTED] '{self.rig.get_name(cam_idx)}': position jump above threshold.")
                return

            self._pending_positions.pop(cam_idx, None)
            self.rig[cam_idx].extrinsics.T_c2w = candidates[0]
            return

        pending = self._pending_positions.get(cam_idx)
        if pending is None:
            self._pending_positions[cam_idx] = candidates
            return

        jumps = np.linalg.norm(candidates[:, None, :3, 3] - pending[None, :, :3, 3], axis=-1).min(axis=1)
        best = np.argmin(jumps)

        if jumps[best] > limit:
            logger.debug(f"[DEPTH_PENDING] '{self.rig.get_name(cam_idx)}': first sightings disagree.")
            self._pending_positions[cam_idx] = candidates
            return

        if (np.delete(jumps, best) <= 2 * limit).any():
            return      # board has not moved enough to know

        self.rig[cam_idx].extrinsics.T_c2w = candidates[best]
        del self._pending_positions[cam_idx]

        logger.info(f"Camera '{self.rig.get_name(cam_idx)}' positioned.")

    def _get_priors(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Extracts existing covariance matrices from the Rig to use as priors.
        Returns:
            cov_intr: (C, dim, dim)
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
            prior_cov_extr = np.stack(extr_covs)

        # Intrinsics
        intr_covs = []
        has_intr_prior = True

        for cam in self.rig:
            if cam.intrinsics.covariance is None:
                has_intr_prior = False
                break
            intr_covs.append(cam.intrinsics.covariance)

        prior_cov_intr = None
        if has_intr_prior and len(intr_covs) > 0:
            prior_cov_intr = np.stack(intr_covs)

        return prior_cov_intr, prior_cov_extr

    def refine(self, trust_intrinsics: Optional[bool] = None, trust_extrinsics: bool = False) -> bool:
        """
        Runs Bundle Adjustment.

        Args:
            trust_intrinsics: If True, uses existing intrinsics covariance (if available) as a strong prior.
                              Trusted by default if all cameras have a covariance.
            trust_extrinsics: If True, uses existing extrinsics covariance (if available) as a strong prior.

        Returns:
            True if the result was kept. Otherwise the rig, the board (and the tool) are left unchanged.
        """

        self._follow_focals()

        missing = self.missing
        if missing:
            logger.error(f"[BA] Cannot refine: {'; '.join(missing)}.")
            return False

        if trust_intrinsics is None:
            trust_intrinsics = all(cam.intrinsics.covariance is not None for cam in self.rig)

        if self._nb_cameras > 1:
            strength, weakest = self.link_strength
            if strength < self._min_shared_samples:
                a, b = (self.rig.get_name(i) for i in weakest)
                logger.warning(f"[BA] Weakly linked: '{a}' and '{b}' share only {strength} samples.")

        logger.debug(f"[BA] Starting refinement with {len(self._samples_stack)} samples...")

        # Switch from temporary anchor to highest-quality one (the priors depend on it)
        best_anchor_idx = self._identify_best_anchor()
        ba_anchor_name = self.rig.get_name(best_anchor_idx)

        snapshot = self._snapshot_state()
        self.rebase_to_anchor(best_anchor_idx)
        real_cov_intr, real_cov_extr = self._get_priors()

        prior_intr = real_cov_intr if trust_intrinsics else None
        prior_extr = real_cov_extr if trust_extrinsics else None

        if prior_intr is not None and prior_extr is not None:
            scenario = self.profile.refine.trusted_all            # intrinsics and extrinsics trusted: fine-tuning
        elif prior_intr is not None:
            scenario = self.profile.refine.trusted_intrinsics     # intrinsics trusted, extrinsics free
        else:
            scenario = self.profile.refine.from_scratch           # nothing trusted, from scratch

        scenario_label = scenario.label or 'Bundle adjustment'
        logger.info(f"[BA] {scenario_label}.")

        current_P = len(self._samples_stack)

        versions = None     # v of the cameras once ready for BA

        def give_up(message: str) -> bool:
            logger.error(f"[BA] {message} Rig unchanged.")
            self._restore_state(snapshot, versions)
            return False

        # try loop to avoid crashes on low memory
        while current_P >= self._min_samples:
            try:
                if versions is not None and self._versions() != versions:
                    return give_up("Rig modified during the BA.")

                self._restore_state(snapshot)
                self.rebase_to_anchor(best_anchor_idx)

                self._prepare_ba_data(current_P)
                rms_start = self._ba_data_rms()
                median_start = float(np.median(self._ba_data_rms(per_sample=True)))

                prior_K = None
                if prior_intr is None and not {'f', 'K'} & set(self.profile.fixed.multiview):
                    prior_K = self._init_focals()

                if (prior_extr is None and self._init_poses_from_samples()) or prior_K is not None:
                    self._prepare_ba_data(current_P)

                versions = self._versions()

                img_sizes_wh = np.stack([c.image_size for c in self.rig], dtype=np.int32)
                initial_K = np.array(self.rig.K)    # reference for the plausibility guard

                success, results = self._run_ba(scenario, scenario_label, prior_intr, prior_extr, prior_K)
                if not success:
                    logger.warning("[BA] The bundle adjustment reported failure/no-convergence.")

                current_K = results['K_opt']
                current_D = results['D_opt']

                current_T_c2w = results['camera_poses_opt']
                current_obj_poses = results['object_poses_opt']
                self._object_points = np.asarray(results['object_points_opt'], dtype=np.float32)

                cov_extr_final = results.get('covariance_extrinsics')
                cov_intr_final = results.get('covariance_intrinsics')

                current_T_w2c = invert_transform(current_T_c2w)

                # Camera centers in world coordinates (for parallax computation)
                camera_centers = current_T_c2w[:, :3, 3]

                # Project object points through optimised poses into optimised cameras
                reproj_object = project_object_to_views(
                    object_points=self._object_points,
                    T_w2c=current_T_w2c,
                    T_o2w=current_obj_poses,
                    K=current_K,
                    D=current_D,
                    distortion_model=self.rig.distortion_model
                )

                # Triangulate 3D points from observed 2D points
                C, P, N, _ = self._ba_points2d.shape
                points2d = np.where(np.asarray(self._ba_visibility)[..., None], self._ba_points2d, np.nan)
                pts2d_flat = points2d.reshape(C, P * N, 2)

                points3d_flat = triangulate(
                    points_dist=pts2d_flat,
                    T_w2c=current_T_w2c,
                    K=current_K,
                    D=current_D,
                    distortion_model=self.rig.distortion_model
                )
                points3d = points3d_flat.reshape(P, N, 3)  # (P, N, 3)

                # A camera started from the focal search has a range of focals (not a single value):
                # measure the focal against the nearest point of that range. A guess (lens specs: no
                # covariance, no rms, no range) counts as the range guess / max_focal_ratio to guess x max_focal_ratio
                ref_K = initial_K.copy()
                max_ratio = self.profile.sanity_checks.max_focal_ratio

                for i, cam in enumerate(self.rig):
                    lo = cam.intrinsics.stats.get('focal_range_min')
                    hi = cam.intrinsics.stats.get('focal_range_max', np.inf)

                    if lo is None and cam.intrinsics.covariance is None and cam.intrinsics.rms is None:
                        f_guess = 0.5 * (ref_K[i, 0, 0] + ref_K[i, 1, 1])
                        lo, hi = f_guess / max_ratio, f_guess * max_ratio

                    if lo is not None:
                        f_now = 0.5 * (float(current_K[i][0, 0]) + float(current_K[i][1, 1]))
                        f_ref = 0.5 * (ref_K[i, 0, 0] + ref_K[i, 1, 1])
                        f_near = float(np.clip(f_now, lo, hi))
                        ref_K[i, 0, 0] *= f_near / f_ref
                        ref_K[i, 1, 1] *= f_near / f_ref

                plausible = plausible_intrinsics(
                    K=current_K,
                    K_ref=ref_K,
                    image_size_wh=img_sizes_wh,
                    max_focal_ratio=self.profile.sanity_checks.max_focal_ratio,
                    max_pp_drift=self.profile.sanity_checks.max_pp_drift
                )

                if not np.all(plausible):
                    bad = [self.rig.get_name(i) for i, ok in enumerate(np.atleast_1d(plausible)) if not ok]
                    return give_up(f"Rejected: implausible intrinsics for {bad}.")

                metrics = reprojection_metrics(
                    points_observed=self._ba_points2d,
                    points_reprojected=reproj_object,
                    visibility_mask=self._ba_visibility,
                    per_view_errors=True,
                    per_point_errors=True,
                    return_residuals=True,
                    view_axis=0,
                    points3d=points3d,
                    camera_centers=camera_centers
                )

                # Result only kept if it explains the samples better than the starting point
                final = dict(K=current_K, D=current_D, T_c2w=current_T_c2w, T_o2w=current_obj_poses)
                rms_final = self._ba_data_rms(**final)

                rms_per_sample = self._ba_data_rms(**final, per_sample=True)
                median_sample_rms = float(np.median(rms_per_sample))

                if not np.isfinite(rms_final) or not (rms_final < rms_start or median_sample_rms < median_start):
                    return give_up(f"Rejected: RMS {rms_start:.2f} -> {rms_final:.2f} px.")

                if not median_sample_rms <= self._max_sample_rms:
                    return give_up(f"Rejected: median sample RMS {median_sample_rms:.2f} px > {self._max_sample_rms:.2f} px.")

                if prior_K is not None:
                    off = 100 * (np.asarray(current_K)[:, 0, 0] / prior_K[:, 0, 0] - 1)
                    tolerance = self.profile.multiview.lens_tolerance
                    level = logging.WARNING if np.abs(off).max() > 3 * tolerance else logging.INFO

                    logger.log(level, "[BA] f vs. lens specs: " + ', '.join(
                        f"{self.rig.get_name(i)} {o:+.1f}%" for i, o in enumerate(off))
                        + (". Wrong specs?" if level == logging.WARNING else "."))

                nb_off = int(np.sum(~(rms_per_sample <= self._max_sample_rms)))
                logger.info(
                    f"[BA] RMS {rms_start:.2f} -> {rms_final:.2f} px (median sample {median_sample_rms:.2f} px, "
                    f"{nb_off} of {len(rms_per_sample)} bad)."
                )


                with self.rig.locked():

                    if self._versions() != versions:
                        return give_up("Rig modified during the BA.")

                    self._apply_results(
                        K_stack=current_K,
                        D_stack=current_D,
                        T_c2w_stack=current_T_c2w,
                        metrics=metrics,
                        cov_intr_stack=cov_intr_final,
                        cov_extr_stack=cov_extr_final,
                    )

                    self.rig.set_uncertainty(results.get('covariance_cameras'), points3d)
                    self._fit_focus(current_T_w2c, current_obj_poses, metrics['residuals'])

                    # Store for diagnostics
                    self._final_residuals = metrics.get('residuals')
                    self._final_parallax = metrics.get('parallax_score')
                    self._final_points3d = points3d

                    try:
                        self.rig.set_working_volume(
                            points2d=points2d,
                            points3d=points3d,
                            errors=metrics.get('mre_per_point'),
                            error_threshold=2.5
                        )
                    except ValueError as e:
                        logger.warning(f"[BA] Could not estimate the working volume: {e}")

                    # Normalise: move from 'mathematical anchor' to 'logical origin'
                    self.rig.set_origin()
                    self._anchor_cam_idx = None  # no more temporary anchor
                    self.rig.metadata['refinement_anchor'] = ba_anchor_name

                    # Persist data for this successful refinement
                    if self.profile.board.tolerance > 0 or self.profile.board.flatness > 0:
                        self.calibration_board.object_points = np.asarray(self._object_points)
                    self._refined_object_poses = current_obj_poses
                    self._final_points2d = points2d

                    self._is_refined = True
                    self.keep_poses = True

                    # Intrinsics now refined: focal search range no longer describes them
                    for cam in self.rig:
                        cam.intrinsics.stats.pop('focal_range_min', None)
                        cam.intrinsics.stats.pop('focal_range_max', None)

                    self.clear_samples()

                    return True

            except MemoryError:
                gc.collect()
                current_P = int(current_P * 0.9)

            except RuntimeError as e:
                return give_up(str(e))

        return give_up(f"Not enough memory, even with {self._min_samples} samples.")

    def _fit_focus(self, T_w2c: np.ndarray, T_o2w: np.ndarray, residuals: np.ndarray):
        """
        Focus and aperture of each camera, estimated from the blur of the board's points.
        Also stores the median distance of the board's points.
        """
        blurs = []
        points = np.asarray(self._object_points, dtype=np.float64)

        for c, cam in enumerate(self.rig):
            T_o2c = np.asarray(T_w2c[c], dtype=np.float64) @ np.asarray(T_o2w, dtype=np.float64)    # (P, 4, 4)
            depth = points @ T_o2c[:, 2, :3].T + T_o2c[:, 2, 3]      # (N, P)

            focus = fit_focus(depth.T, np.where(self._ba_visibility[c], self._ba_blur[c], np.nan), cam.intrinsics.f)

            cam.intrinsics.stats.pop('board_distance', None)
            if self._ba_visibility[c].any():
                cam.intrinsics.stats['board_distance'] = float(np.median(depth.T[self._ba_visibility[c]]))

            cam.intrinsics.stats.pop('focus', None)
            if focus is not None:
                cam.intrinsics.stats['focus'] = focus

            blurs.append(cam.intrinsics.blur(depth.T))

        errors = np.where(self._ba_visibility, np.linalg.norm(residuals, axis=-1), np.nan)
        noise = fit_blur_noise(np.stack(blurs), errors)
        if noise is not None:
            for cam in self.rig:
                if cam.intrinsics.has_focus:
                    cam.intrinsics.stats['focus']['noise'] = noise

    def _init_focals(self) -> Optional[np.ndarray]:
        """
        Set the focals (px) from the lens specs (mm) and magnification (board size in mm).
        """

        if not self.profile.multiview.lens_tolerance > 0:
            return None

        ratios = []
        for c, cam in enumerate(self.rig):
            specs = [cam.intrinsics.metadata.get(k) for k in ('lens_focal', 'pixel_pitch')]
            views = [s.image_points[i] for s in self._samples_stack for i, idx in enumerate(s.cam_indices) if idx == c]

            f = focal_px([self._object_points] * len(views), views, *specs) if None not in specs else None
            if f is None:
                return None

            ratios.append(f / (0.5 * (cam.K[0, 0] + cam.K[1, 1])))

        with self.rig.locked():
            for cam, ratio in zip(self.rig, ratios):
                K = np.array(cam.intrinsics.K, dtype=np.float64)
                K[[0, 1], [0, 1]] *= ratio
                cam.intrinsics.K = K

        # Same views with another focal length: boards proportionally further away
        for p, s in enumerate(self._samples_stack):
            T_o2c = np.array(s.T_o2c)
            T_o2c[:, 2, 3] *= np.asarray(ratios)[np.asarray(s.cam_indices)]
            self._samples_stack[p] = replace(s, T_o2c=T_o2c)

        K = np.array(self.rig.K, dtype=np.float64)
        logger.info("[BA] Focal lengths predicted from the lenses: " + ', '.join(
            f"{self.rig.get_name(c)} {K[c, 0, 0]:.0f} px" for c in range(self._nb_cameras)) + ".")

        return K

    def _run_ba(self,
            scenario: RefineSettings,
            label: str,
            prior_intr: Optional[np.ndarray],
            prior_extr: Optional[np.ndarray],
            prior_K: Optional[np.ndarray] = None
        ) -> Tuple[bool, Dict]:
        """
        Bundle adjustment for one refine() scenario.

        Args:
            scenario: Settings of the BA
            label: Name of the scenario, for the logs
            prior_intr: Intrinsics covariance (C, dim, dim), None if not trusted
            prior_extr: Extrinsics covariance (C-1, 6, 6), None if not trusted
            prior_K: Expected camera matrices (C, 3, 3), that the result should stay close to. Default: the initial ones

        Returns whether it converged, and the results.
        """

        model = self.rig.distortion_model
        fixed = set(self.profile.fixed.multiview)

        intrinsics = [cam.intrinsics.copy() for cam in self.rig]
        if not {'f', 'K'} & fixed and self.profile.fix_pixel_ratio(*intrinsics):
            fixed.add('pixel_ratio')

        start = dict(K=np.stack([i.K for i in intrinsics]), cameras_poses=self.rig.T_c2w, object_poses=self._ba_object_poses)
        img_sizes_wh = np.stack([c.image_size for c in self.rig], dtype=np.int32)

        # Synthetic prior sigmas (relative to starting focals and camera-to-board distance)
        K0 = np.asarray(start['K'])
        depth = scene_scale(start['cameras_poses'], self._object_points, start['object_poses'],
                            self._ba_visibility) or 1.0
        sigma_f = scenario.focal_change / 100 * (K0[:, 0, 0] + K0[:, 1, 1]) / 2
        if prior_K is not None:
            sigma_f = self.profile.multiview.lens_tolerance / 100 * (prior_K[:, 0, 0] + prior_K[:, 1, 1]) / 2

        sigma_c = scenario.pp_change / 100 * img_sizes_wh.max(axis=1)

        # Shared intrinsics: camera names -> indices
        names = [self.rig.get_name(c) for c in range(self._nb_cameras)]
        shared = []

        for entry in scenario.shared:
            unknown = [n for n in entry['cameras'] or () if n not in names]

            if unknown:
                raise ValueError(f"[refine] shared: no camera {unknown} in the rig ({names}).")

            params = entry['params']

            if 'lens_focal' in params and prior_K is None and prior_intr is None:
                params = tuple('f' if n == 'lens_focal' else n for n in params)

                logger.warning(f"[BA] {label}: no lens specs, cameras sharing 'lens_focal' get the same f in px.")

            shared.append((params, None if entry['cameras'] is None else [names.index(n) for n in entry['cameras']]))

            logger.info(f"[BA] {label}: {', '.join(entry['cameras'] or ['all cameras'])} share {', '.join(params)}.")

        tolerance = scenario.solver_tolerance if scenario.solver_tolerance is not None else DEFAULT_TOLERANCE


        common = dict(
            images_sizes_wh=img_sizes_wh,
            points2d_observed=self._ba_points2d,
            visibility_mask=self._ba_visibility,
            object_points=self._object_points,
            origin_cam_idx=self._anchor_cam_idx,
            shared=shared,
            prior_K=prior_K,
            bounds=self.profile.distortion_bounds,
        )

        # Priors and outlier scale given for 1 px of noise: with s px (from an earlier solve), sigmas / s, scale * s
        def ba_args(fit_model: str, start: dict, title: str, noise: float = 1.0) -> dict:

            sigma_d = np.full((self._nb_cameras, len(dist_coeffs_names(fit_model))), scenario.distortion_change)
            if fit_model != 'fisheye':
                sigma_d[:, 0] *= long_lens_factor(K0, img_sizes_wh)     # k1

            synth_extr, synth_intr = synthetic_prior_covariances(
                nb_cameras=self._nb_cameras,
                distortion_model=fit_model,
                fix_pixel_ratio='pixel_ratio' in fixed,
                sigma_f=sigma_f,
                sigma_c=sigma_c,
                sigma_d=sigma_d,
                sigma_r=np.deg2rad(scenario.rotation_change),
                sigma_t=scenario.position_change / 100 * depth
            )

            cov_intr, pp_std = synth_intr, PP_STD / 100 * img_sizes_wh.max(axis=1)

            # the rig's covariance if usable (same shape and f and pp estimated)
            if (fit_model == model and prior_intr is not None and np.shape(prior_intr) == np.shape(cov_intr)
                    and valid_prior(prior_intr)):
                cov_intr, pp_std = np.asarray(prior_intr, dtype=np.float64), None

            cov_extr = np.asarray(prior_extr, dtype=np.float64) if prior_extr is not None else synth_extr

            return dict(
                **common, **start,
                fixed={'points'} | fixed,
                settings=SolverSettings(
                    edge_weight=scenario.edge_weight,
                    edge_falloff=scenario.edge_falloff,
                    outlier_scale=scenario.outlier_scale * noise,
                    tolerance=tolerance,
                    max_evaluations=scenario.solver_max_evaluations
                ),
                covariance_intrinsics=cov_intr / noise ** 2,
                covariance_extrinsics=cov_extr / noise ** 2,
                prior_noise=noise,
                pp_std=pp_std,
                distortion_model=fit_model,
                title=title
            )

        D0 = np.asarray(self.rig.D, dtype=np.float64)

        # With nothing trusted, fit simple model first (unless it would lose fixed coefficients)
        nested = prior_intr is None and 'D' not in fixed and self._extends_simple_model(model) and not any(
            D0[:, i].any() for i, name in enumerate(dist_coeffs_names(model)) if i >= 4 and name in fixed)
        fit_model = 'simple' if nested else model
        if nested:
            D0 = D0[:, :4]

        args = ba_args(fit_model, start, f'{label} (simple model)' if nested else label)
        best = run_bundle_adjustment(D=D0, **args)
        if not {'k1', 'D'} & fixed:
            best = self._retry_from_barrel_k1(scenario, D0, args, best, label)

        def noise_level(res: Dict) -> float:
            per_view = np.asarray(res['rms_per_view'], dtype=np.float64) / np.sqrt(2.0)    # per axis
            noise = float(np.median(per_view[np.isfinite(per_view)])) if np.isfinite(per_view).any() else np.nan
            return noise if np.isfinite(noise) and noise > 0 else 1.0

        if nested:
            best = self._keep_extra_coefficients(model, ba_args, best, label, noise=noise_level(best[1]))

        # Again with the priors scaled to the noise
        else:
            res = best[1]
            best = run_bundle_adjustment(
                D=np.asarray(res['D_opt'], dtype=np.float64),
                **ba_args(model, self._continue_from(res), label, noise=noise_level(res))
            )

        def solve_again(res: Dict, title: str, noise: float, object_poses=None, **extra) -> Tuple[bool, Dict]:

            D = np.asarray(res['D_opt'], dtype=np.float64)
            fit_model = 'simple' if nested and not D[:, 4:].any() else model    # extra coefficients not kept

            start = self._continue_from(res)
            if object_poses is not None:
                start['object_poses'] = object_poses

            args = {**ba_args(fit_model, start, title, noise=noise), **extra}
            ok, new = run_bundle_adjustment(D=D[:, :4] if fit_model != model else D, **args)
            new['D_opt'] = np.pad(new['D_opt'], ((0, 0), (0, D.shape[1] - new['D_opt'].shape[1])))

            return ok, new

        # What the robust loss ignored now that cameras are known
        for _ in range(3):

            object_poses = self._clean_ba_data(best[1])
            if object_poses is None:
                break

            best = solve_again(best[1], f'{label} (cleaned samples)', noise_level(best[1]), object_poses)

        # A printed board is rarely the ideal grid so we refine them
        square = self.calibration_board.square_length
        board_tolerance = self.profile.board.tolerance / 100 * square
        board_flatness = self.profile.board.flatness / 100 * square

        if board_tolerance > 0 or board_flatness > 0:
            res = best[1]
            noise = noise_level(res)

            board_args = dict(
                title=f'{label} (board)',
                noise=noise,
                fixed=fixed - {'points'},
                object_points_std=np.array([board_tolerance, board_tolerance, board_flatness]) / noise
            )
            ok, refined = solve_again(res, **board_args)

            if refined['rms'] < res['rms']:
                # Errors of the nominal board can hide outliers
                object_poses = self._clean_ba_data(refined)
                if object_poses is not None:
                    ok, refined = solve_again(refined, object_poses=object_poses, **board_args)

                # Board size is weakly constrained (larger board further away looks the same),
                # so refined points drift in size with the samples.
                # -> whole scene is scaled and leveled with the board
                nominal = np.asarray(self._object_points, dtype=np.float64)
                points, scale, move = normalize_board(refined['object_points_opt'], nominal, level=board_flatness > 0)

                for key in ('camera_poses_opt', 'object_poses_opt'):
                    T = np.array(refined[key], dtype=np.float64)
                    T[..., :3, 3] *= scale
                    refined[key] = T
                refined['object_poses_opt'] = refined['object_poses_opt'] @ np.linalg.inv(move)
                refined['object_points_opt'] = points

                cov = refined.get('covariance_extrinsics')
                if cov is not None and np.shape(cov)[-1] == 6:
                    S = np.diag([1.0, 1.0, 1.0, scale, scale, scale])    # rvec, tvec
                    refined['covariance_extrinsics'] = S @ np.asarray(cov) @ S

                cov = refined.get('covariance_cameras')
                if cov is not None:
                    refined['covariance_cameras'] = rescale_covariance(cov, self._nb_cameras, scale)

                moved = np.linalg.norm(refined['object_points_opt'] - nominal, axis=-1)
                logger.info(
                    f"[BA] {label}: board refined by {100 * np.sqrt(np.mean(moved ** 2)) / square:.2f}% of a square, "
                    f"RMS {res['rms']:.3f} -> {refined['rms']:.3f} px."
                )
                best = best[0] and ok, refined

        return best

    def _clean_ba_data(self, res: Dict) -> Optional[np.ndarray]:
        """
        Clean up what the BA ignored as outliers:
            - Samples with wrong board pose: usually mirrored in one camera (planar ambiguity)
            - Single corners far off in their view

        Returns the cleaned object poses (None if there was nothing to clean up)
        """

        K, D, T_c2w, T_o2w = (
            np.array(res[k], dtype=np.float64) for k in ('K_opt', 'D_opt', 'camera_poses_opt', 'object_poses_opt')
        )

        T_w2c = invert_transform(T_c2w)
        object_points = np.asarray(res['object_points_opt'], dtype=np.float64)

        model = self.rig.distortion_model
        vis = self._ba_visibility

        rms = self._ba_data_rms(K, D, T_c2w, T_o2w, object_points, per_sample=True)
        bad = np.flatnonzero(~(rms <= max(SolverSettings.outlier_scale, MAX_ERROR_RATIO * np.median(rms))))
        moved = np.zeros(0, dtype=int)

        if len(bad):
            # Starts: current pose and its mirror in each camera, refined over all cameras
            mirrored = T_c2w[:, None] @ mirror_transform(T_w2c[:, None] @ T_o2w[bad])

            poses, errors = refine_poses(
                np.concatenate([T_o2w[None, bad], mirrored]),       # (1 + C, B, 4, 4)
                object_points=object_points,
                points_norm=undistort_to_norm(self._ba_points2d[:, None, bad], K[:, None, None, None], D[:, None, None, None], model),
                weights=vis[:, None, bad],
                focal=K[:, [0, 1], [0, 1]],
                iterations=20,
                T_w2c=T_w2c
            )
            best = np.argmin(errors, axis=0), np.arange(len(bad))

            better = errors[best] < 0.5 * rms[bad]
            moved = bad[better]
            T_o2w[moved] = poses[best][better]

        reproj = project_object_to_views(object_points, T_w2c, T_o2w, K, D, model)
        errors = np.nan_to_num(np.linalg.norm(reproj - self._ba_points2d, axis=-1), nan=np.inf)
        median = weighted_median(errors, vis)[..., None]
        outliers = vis & (errors > np.maximum(SolverSettings.outlier_scale, MAX_ERROR_RATIO * median))

        if not len(moved) and not outliers.any():
            return None

        if len(moved):
            frames = [s.frame_idx for s in list(self._samples_stack)[-len(T_o2w):]]
            logger.info(f"[BA] {len(moved)} wrong board poses corrected.")
            logger.debug(f"[BA] Board poses corrected in frames {[frames[p] for p in moved]}.")

        if outliers.any():
            per_cam = ', '.join(f"'{cam.name}': {int(n)}" for cam, n in zip(self.rig, outliers.sum(axis=(1, 2))) if n)
            logger.info(f"[BA] {int(outliers.sum())} of {int(vis.sum())} corners dropped ({per_cam}).")
            vis[outliers] = False

        return T_o2w

    @staticmethod
    def _continue_from(res: Dict) -> dict:
        """Starting point of a bundle adjustment from the result of another."""
        return dict(K=res['K_opt'], cameras_poses=res['camera_poses_opt'], object_poses=res['object_poses_opt'])

    @staticmethod
    def _extends_simple_model(model: str) -> bool:
        """
        True if the model is the simple one [k1, k2, p1, p2] + extra coefficients.
        """
        coeffs = dist_coeffs_names(model)
        return len(coeffs) > 4 and coeffs[:4] == dist_coeffs_names('simple')

    @staticmethod
    def _retry_from_barrel_k1(scenario: RefineSettings, D0: np.ndarray, ba_args: dict,
                              best: Tuple[bool, Dict], label: str) -> Tuple[bool, Dict]:
        """
        If a camera starts from zero, rerun with all the cameras' k1 at barrel values
        (2x and 4x distortion_change, within the profile's bounds) and keep the lowest cost.
        """

        D_start = np.array(D0, dtype=np.float64)
        if D_start.size == 0 or D_start.any(axis=-1).all():
            return best

        bound = ba_args['bounds'].k_radial
        for k1 in dict.fromkeys(-min(m * scenario.distortion_change, bound) for m in (2, 4)):
            D_start[:, 0] = k1
            ok, res = run_bundle_adjustment(D=D_start, **ba_args)
            if res['cost'] < best[1]['cost']:
                logger.info(f"[BA] {label}: lower cost starting from k1 = {k1}")
                best = ok, res

        return best

    def _keep_extra_coefficients(self, model: str, ba_args, best: Tuple[bool, Dict], label: str,
                                 noise: float) -> Tuple[bool, Dict]:
        """
        From a simple-model fit, fits the rig's model and keeps its extra coefficients only if they pass a BIC test
        (otherwise they stay at 0): fitted from a rough start, they can land in a wrong minimum that reprojects well.
        """
        # Polish simple fit first
        success, simple = best
        polished = run_bundle_adjustment(
            D=np.asarray(simple['D_opt'], dtype=np.float64),
            **ba_args('simple', self._continue_from(simple), f'{label} (simple model)', noise=noise)
        )
        if polished[1]['cost'] <= simple['cost']:
            success, simple = polished

        nb_extra = np.asarray(self.rig.D).shape[-1] - 4
        D_padded = np.pad(np.asarray(simple['D_opt'], dtype=np.float64), ((0, 0), (0, nb_extra)))
        full = run_bundle_adjustment(D=D_padded, **ba_args(model, self._continue_from(simple), f'{label} ({model} model)',
                                                           noise=noise))

        # BIC: relative cost gain must beat log(nb_observations) per extra parameter
        nb_obs = 2 * np.count_nonzero(np.asarray(self._ba_visibility))
        nb_params = full[1]['layout'].size - simple['layout'].size
        gain = (simple['cost'] - full[1]['cost']) / max(simple['cost'], 1e-12) * nb_obs
        threshold = nb_params * np.log(nb_obs)

        if np.isfinite(full[1]['cost']) and gain > threshold:
            logger.info(f"[BA] {label}: {model} model kept (BIC gain {gain:.0f} > {threshold:.0f}).")
            return full

        logger.info(f"[BA] {label}: simple model kept (BIC gain {gain:.0f} <= {threshold:.0f}).")

        simple = dict(simple, D_opt=D_padded)

        return success, simple

    def _apply_results(
        self,
        K_stack,
        D_stack,
        T_c2w_stack,
        metrics: Dict[str, Any],
        cov_intr_stack=None,
        cov_extr_stack=None
    ):
        """
        Updates the CameraRig with optimised parameters.
        """
        with self.rig.locked():

            optim_indices = [i for i in range(self._nb_cameras) if i != self._anchor_cam_idx]

            for i, cam in enumerate(self.rig):
                cam.intrinsics.K = K_stack[i]
                cam.intrinsics.D = D_stack[i]
                cam.extrinsics.T_c2w = T_c2w_stack[i]

                if cov_intr_stack is not None:
                    idx = 0 if cov_intr_stack.shape[0] == 1 else i
                    cov = cov_intr_stack[idx]

                    cam.intrinsics.covariance = cov
                    _ = cam.intrinsics.std_err  # trigger std update

                if cov_extr_stack is not None:
                    if i == self._anchor_cam_idx:
                        cam.extrinsics.covariance = None
                    else:
                        try:
                            solver_idx = optim_indices.index(i)
                            cam.extrinsics.covariance = cov_extr_stack[solver_idx]
                            _ = cam.extrinsics.std_err  # trigger std update

                        except ValueError:
                            # This camera wasn't in the optimisation
                            cam.extrinsics.covariance = None

            # Per-camera metrics
            rms_pv = metrics.get('rms_per_view', [])
            mre_pv = metrics.get('mre_per_view', [])

            per_cam_stats = []
            for i in range(len(self.rig)):
                # Fallback to global metrics if per-view didn't return
                per_cam_stats.append({
                    'rms': float(rms_pv[i]) if i < len(rms_pv) else float(metrics['rms']),
                    'mre': float(mre_pv[i]) if i < len(mre_pv) else float(metrics['mre'])
                })

            self.rig.update_stats(
                global_metrics=metrics,
                per_camera_metrics=per_cam_stats
            )

            # Explicitly mark the origin/anchor
            if self._anchor_cam_idx is not None:
                anchor_name = self.rig.get_name(self._anchor_cam_idx)
                self.rig.metadata['origin'] = f"camera:{anchor_name}"
                self.rig.metadata['refinement_anchor'] = anchor_name

    def _pack_observations(self, observations: List[Observation]) -> MultiviewSample:
        """
        Packs single view observations into a dense MultiviewSample.
        """
        n_C = len(observations)

        frame_indices = np.zeros(n_C, dtype=np.int32)
        cam_indices = np.zeros(n_C, dtype=np.int32)
        T_o2c = np.zeros((n_C, 4, 4), dtype=np.float32)

        pts_list = []
        blur = np.full((n_C, len(self._object_points)), np.nan, dtype=np.float32)
        for i, obs in enumerate(observations):
            frame_indices[i] = obs.frame_idx
            cam_indices[i] = obs.cam_index
            T_o2c[i, :, :] = obs.T_o2c
            pts_list.append(np.asarray(obs.detection.image_points))
            if obs.detection.blur is not None:
                blur[i] = np.mean(obs.detection.blur, axis=-1)

        image_points = np.stack(pts_list, axis=0)  # (n_C, N, 2)

        return MultiviewSample(
            frame_idx=int(frame_indices[0]),
            cam_indices=cam_indices,
            T_o2c=T_o2c,
            image_points=image_points,
            blur=blur
        )

    def _disambiguate_poses(self, sample: MultiviewSample, T_c2w: np.ndarray, is_known: np.ndarray) -> MultiviewSample:
        """
        Disambiguate between board turns and flips, only one should get all cameras to agree:
            - mirrored (planar PnP ambiguity)
            - turned in the board's plane, and their points reordered (board that looks the same once turned)

        The same sample if there's nothing to correct.
        """

        known = np.flatnonzero(is_known)
        T_o2c = np.asarray(sample.T_o2c, dtype=np.float64)

        # Each pose and its mirror for each turn: (2 * R, C, 4, 4)
        both = np.stack([T_o2c[known], mirror_transform(T_o2c[known])])
        candidates = (both @ self._turns[:, None, None]).reshape(-1, len(known), 4, 4)

        q = quaternion_from_matrix(T_c2w[known] @ candidates)

        # Angles to each pose and mirror (2 * R, C, 2 * C)
        angles = quaternion_distance(q[:, :, None], q[:2].reshape(-1, 4)).reshape(len(q), len(known), -1)

        if (angles[0, :, :len(known)] <= self._max_rotation_disagreement_rad).all():
            return sample

        # Candidate closest to one pose of each camera
        ref = np.argmin(angles.min(axis=0).sum(axis=0))
        best = np.argmin(angles[:, :, ref], axis=0)
        if not best.any():
            return sample

        T_o2c[known] = candidates[best, np.arange(len(known))]
        image_points, blur = sample.image_points, sample.blur

        turned = known[best >= 2]
        if len(turned):
            orders = self._turn_orders[best[best >= 2] // 2]
            image_points = image_points.copy()
            image_points[turned] = image_points[turned[:, None], orders]
            if blur is not None:
                blur = blur.copy()
                blur[turned] = blur[turned[:, None], orders]

        rows = known[best % 2 == 1]
        if len(rows):
            T_o2c[rows] = self._refine_poses(T_o2c[rows], image_points[rows], sample.cam_indices[rows])

        logger.debug(f"[POSE_CORRECTED] Frame {sample.frame_idx}: {len(rows)} mirrored, {len(turned)} turned.")

        return replace(sample, T_o2c=T_o2c.astype(np.float32), image_points=image_points, blur=blur)

    def _refine_poses(self, T_o2c: np.ndarray, image_points: np.ndarray, cams: np.ndarray) -> np.ndarray:
        """
        Board poses (V, 4, 4) adjusted to their points (V, N, 2), each in its own camera (V,).
        """
        K, D = self.rig.K[cams], self.rig.D[cams]

        return refine_poses(
            T_o2c,
            object_points=self._object_points,
            points_norm=undistort_to_norm(image_points, K[:, None], D[:, None], self.rig.distortion_model),
            focal=K[:, [0, 1], [0, 1]]
        )[0]

    def _consensus_poses(self, T_o2w_votes: np.ndarray) -> Optional[np.ndarray]:

        r, t = decompose_transform_matrix(T_o2w_votes)
        q = quaternion_from_vector(r)

        qt = np.concatenate([q, t], axis=1)

        q_avg, t_avg, success = average_qtposes(
            qt_stack=qt,
            thresh_radians=self._max_rotation_disagreement_rad,
            thresh_distance=self._max_position_disagreement,
            iters=3
        )
        if not success:
            logger.debug(f"[CONSENSUS_FAIL] No consistent object pose in {qt.shape[0]} views.")
            return None

        return compose_transform_matrix(vector_from_quaternion(q_avg), t_avg)

    def _validate_frame_quality(self, sample: MultiviewSample, T_o2w: np.ndarray, T_c2w_new: np.ndarray) -> bool:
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

        reproj = project_to_views(
            points_world=world_pts,
            T_w2c=T_w2c_new,
            K=K_subset,
            D=D_subset,
            distortion_model=model
        )

        metrics_dict = reprojection_metrics(
            sample.image_points,
            reproj,
            visibility_mask=sample.visibility_mask.astype(bool)
        )
        frame_rms = metrics_dict['rms_euclidean']

        if frame_rms > self._max_sample_rms:
            logger.debug(f"[QUALITY_REJECT] Frame {sample.frame_idx} rejected. High Euclidean RMS: {frame_rms:.2f}px")
            return False

        sample.rms = float(frame_rms)

        logger.debug(f"[ACCEPTED] Frame {sample.frame_idx} Euclidean RMS: {frame_rms:.2f} px.")
        return True

    def _identify_best_anchor(self) -> int:
        """
        Finds the camera best suited to be the BA anchor, based on connectivity and quality.
        """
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
            scores[cam_idx] = visibility_count / (1.0 + avg_pnp_rms)

        best_idx = int(np.argmax(scores))
        logger.info(f"Selected camera {self.rig.get_name(best_idx)} as BA anchor (Score: {scores[best_idx]:.2f})")
        return best_idx

    def _snapshot_state(self) -> Dict[str, Any]:
        """
        Everything refine() might change, to restore if it fails.
        """

        with self.rig.locked():

            cameras = [{
                'K': np.array(cam.intrinsics.K), 'D': np.array(cam.intrinsics.D),
                'cov_intr': None if cam.intrinsics.covariance is None else np.array(cam.intrinsics.covariance),
                'stats_intr': copy.deepcopy(cam.intrinsics.stats),
                'T_c2w': np.array(cam.extrinsics.T_c2w),
                'cov_extr': None if cam.extrinsics.covariance is None else np.array(cam.extrinsics.covariance),
                'stats_extr': copy.deepcopy(cam.extrinsics.stats),
                'stats_model': copy.deepcopy(cam._stats),
            } for cam in self.rig]

            return {
                'cameras': cameras,
                'metadata': copy.deepcopy(self.rig.metadata),
                'stats': copy.deepcopy(self.rig.stats),
                'anchor': self._anchor_cam_idx,
                'samples': list(self._samples_stack),
                'object_points': self._object_points,
                'current_object_pose': self._current_object_pose,
                'object_poses_stack': list(self._object_poses_stack),
                'refined_object_poses': self._refined_object_poses,
                'pending_positions': dict(self._pending_positions),
            }

    def _versions(self) -> List[Tuple[int, int]]:
        with self.rig.locked():
            return [(cam.intrinsics.version, cam.extrinsics.version) for cam in self.rig]

    def _restore_state(self, state: Dict[str, Any], versions: Optional[List[Tuple[int, int]]] = None):
        """
        if versions given, intrinsics and extrinsics modified since (by something else) are left as they are.
        """

        with self.rig.locked():

            current = self._versions()
            if versions is None:
                versions = current

            moved = False   # whether something else moved cameras

            for cam, saved, (intr, extr), (intr_now, extr_now) in zip(self.rig, state['cameras'], versions, current):
                if intr_now == intr:
                    cam.intrinsics.K = saved['K']
                    cam.intrinsics.D = saved['D']
                    cam.intrinsics.covariance = saved['cov_intr']
                    cam.intrinsics.stats = copy.deepcopy(saved['stats_intr'])

                if extr_now == extr:
                    cam.extrinsics.T_c2w = saved['T_c2w']
                    cam.extrinsics.covariance = saved['cov_extr']
                    cam.extrinsics.stats = copy.deepcopy(saved['stats_extr'])
                else:
                    moved = True

                cam._stats = copy.deepcopy(saved['stats_model'])

            if not moved:
                self.rig.metadata.clear()
                self.rig.metadata.update(copy.deepcopy(state['metadata']))
                self.rig.stats.clear()
                self.rig.stats.update(copy.deepcopy(state['stats']))

        self._anchor_cam_idx = state['anchor']
        self._samples_stack = deque(state['samples'])
        self._object_points = state['object_points']
        self._current_object_pose = state['current_object_pose']
        self._object_poses_stack = deque(state['object_poses_stack'], maxlen=self._object_poses_stack.maxlen)
        self._refined_object_poses = state['refined_object_poses']
        self._pending_positions = dict(state['pending_positions'])

        if moved:
            self._forget_poses()    # (in the previous world frame)

    @staticmethod
    def _strict_rms(observed, reprojected, visible) -> float:
        """
        Reprojection RMS (px), with infs for points that don't project.
        """

        observed, reprojected = np.asarray(observed, dtype=np.float64), np.asarray(reprojected, dtype=np.float64)
        visible = np.asarray(visible, dtype=bool) & np.isfinite(observed).all(axis=-1)
        if not visible.any():
            return np.inf

        sq = np.sum((reprojected - observed)[visible] ** 2, axis=-1)

        return float(np.sqrt(np.mean(sq))) if np.all(np.isfinite(sq)) else np.inf

    def _ba_data_rms(self, K=None, D=None, T_c2w=None, T_o2w=None, object_points=None, per_sample: bool = False):
        """
        Reprojection RMS (px) of the prepared BA data.
        """

        reproj = project_object_to_views(
            object_points=self._object_points if object_points is None else object_points,
            T_w2c=invert_transform(self.rig.T_c2w if T_c2w is None else T_c2w),
            T_o2w=self._ba_object_poses if T_o2w is None else T_o2w,
            K=self.rig.K if K is None else K,
            D=self.rig.D if D is None else D,
            distortion_model=self.rig.distortion_model
        )
        if not per_sample:
            return self._strict_rms(self._ba_points2d, reproj, self._ba_visibility)

        obs, rep, vis = (np.asarray(a) for a in (self._ba_points2d, reproj, self._ba_visibility))  # (C, P, N, ...)
        return np.array([self._strict_rms(obs[:, p], rep[:, p], vis[:, p]) for p in range(obs.shape[1])])

    def _sample_object_pose(self, sample: MultiviewSample, T_c2w_all: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Object pose (in world coordinates) of one sample, for the given camera poses, and its reprojection
        RMS (px) over the cameras of the sample.

        Only averages votes that agree with the one that reprojects best (to avoid planar pose ambiguity).
        """
        cams = np.asarray(sample.cam_indices)
        T_c2w = np.asarray(T_c2w_all, dtype=np.float64)[cams]
        votes = T_c2w @ np.asarray(sample.T_o2c, dtype=np.float64)

        K, D = self.rig.K[cams], self.rig.D[cams]
        T_w2c = invert_transform(np.asarray(T_c2w, dtype=np.float32))
        observed = np.asarray(sample.image_points, dtype=np.float64)
        visible = np.isfinite(observed).all(axis=-1)

        def rms(T_o2w) -> float:
            world_points = transform_points(self._object_points, np.asarray(T_o2w, dtype=np.float32))
            reproj = np.asarray(project_to_views(
                points_world=world_points,
                T_w2c=T_w2c,
                K=K,
                D=D,
                distortion_model=self.rig.distortion_model
            ))
            return self._strict_rms(observed, reproj, visible)

        errors = np.array([rms(v) for v in votes])
        best = int(np.argmin(errors))
        best_pose, best_rms = votes[best], float(errors[best])

        if len(votes) > 1:
            d_rot = np.asarray(quaternion_distance(
                quaternion_from_matrix(np.asarray(votes[:, :3, :3])),
                quaternion_from_matrix(np.asarray(best_pose[:3, :3]))
            ))

            d_trans = np.linalg.norm(votes[:, :3, 3] - best_pose[:3, 3], axis=-1)
            agree = (d_rot < self._max_rotation_disagreement_rad) & (d_trans < self._max_position_disagreement)

            if agree.sum() >= 2:
                q = quaternion_average(quaternion_from_matrix(np.asarray(votes[agree][:, :3, :3])))
                mean_pose = np.asarray(
                    compose_transform_matrix(
                        rvec=vector_from_quaternion(q),
                        tvec=np.asarray(votes[agree][:, :3, 3].mean(axis=0))
                    ), dtype=np.float64)

                mean_rms = rms(mean_pose)
                if mean_rms < best_rms:
                    best_pose, best_rms = mean_pose, mean_rms

        return np.asarray(best_pose, dtype=np.float32), best_rms

    def _consensus_camera_poses(self, samples: List[MultiviewSample]) -> Optional[np.ndarray]:
        """
        Camera poses (C, 4, 4, camera-to-world, anchor at origin) from the consensus of all the samples.

        For each camera pair, average the relative poses that agree across samples.
        Both mirror poses of the board are tried in each view, and the ones that reproject best are kept.
        The cameras are then chained to the anchor through the best pairs.

        Cameras that cannot be reached keep their current pose.
        """

        C = self._nb_cameras
        first = np.cumsum([0] + [len(s.cam_indices) for s in samples])      # first view of each sample
        views: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}

        # same random order for all the pairs, so that they use the same views
        for s in np.random.default_rng(0).permutation(len(samples)):

            for a, cam_a in enumerate(samples[s].cam_indices):
                for b, cam_b in enumerate(samples[s].cam_indices):
                    pair = views.setdefault((int(cam_a), int(cam_b)), []) if cam_a < cam_b else None

                    if pair is not None and len(pair) < MAX_PAIR_SAMPLES:
                        pair.append((first[s] + a, first[s] + b))

        if not views:
            return None

        cams = np.concatenate([s.cam_indices for s in samples])
        image_points = np.concatenate([s.image_points for s in samples])
        poses = np.concatenate([s.T_o2c for s in samples]).astype(np.float64)[:, None].repeat(2, axis=1)

        used = np.unique(np.concatenate(list(views.values())))
        poses[used, 1] = self._refine_poses(mirror_transform(poses[used, 0]), image_points[used], cams[used])

        edges = {}

        for (cam_a, cam_b), seen in views.items():
            in_a, in_b = np.array(seen).T
            T_a, T_b = poses[in_a], poses[in_b]     # (S, 2, 4, 4)

            # Pose of camera b in the frame of camera a
            M = (T_a[:, :, None] @ invert_transform(T_b)[:, None]).reshape(-1, 4, 4)

            quats, t = quaternion_from_matrix(np.asarray(M[:, :3, :3])), M[:, :3, 3]

            d_rot = np.asarray(quaternion_distance(quats[:, None], quats[None]))
            d_trans = np.linalg.norm(t[:, None, :] - t[None, :, :], axis=-1)

            # an angular error of the board pose moves the other camera proportionnaly to its distance
            trans_thresh = (self._max_position_disagreement
                            + self._max_rotation_disagreement_rad * float(np.median(np.linalg.norm(t, axis=-1))))

            agree = (d_rot < self._max_rotation_disagreement_rad) & (d_trans < trans_thresh)

            groups = []     # (T, support)
            free = np.ones(len(M), dtype=bool)

            while free.any():
                support = (agree & free).sum(axis=1) * free
                members = agree[int(np.argmax(support))] & free

                if groups and members.sum() < 0.5 * groups[0][1]:
                    break

                q = quaternion_average(quats[members])
                T = np.asarray(compose_transform_matrix(vector_from_quaternion(q), np.asarray(t[members].mean(axis=0))),
                               dtype=np.float64)

                groups.append((T, int(members.sum())))
                free &= ~members

            if len(groups) > 1:
                observed = image_points[np.stack([in_a, in_b])]
                errors = np.array([self._pair_rms((cam_a, cam_b), T, T_a, T_b, observed) for T, _ in groups])
                best, second = np.argsort(errors)[:2]

                # Less support if choice is unclear
                T, support = groups[best]
                edges[cam_a, cam_b] = (T, support * (1.0 - errors[best] / max(errors[second], 1e-9)))

            else:
                edges[cam_a, cam_b] = groups[0]

        # Chain cameras to anchor
        poses = np.asarray(self.rig.T_c2w, dtype=np.float64).copy()
        anchor = self._anchor_cam_idx
        poses[anchor] = np.eye(4)

        reached = {anchor}

        while len(reached) < C:
            best = None

            for (i, j), (T, support) in edges.items():
                if (i in reached) != (j in reached) and (best is None or support > best[2]):
                    best = (i, j, support, T)

            if best is None:
                break

            i, j, _, T_j2i = best

            if i in reached:
                poses[j] = poses[i] @ T_j2i
                reached.add(j)
            else:
                poses[i] = poses[j] @ np.asarray(invert_transform(T_j2i))
                reached.add(i)

        return poses

    def _pair_rms(self, cams, T_b2a, T_a, T_b, observed) -> float:
        """
        Median reprojection RMS (px) of a relative pose between 2 cameras.
        T_a, T_b: both possible board poses in each camera (S, 2, 4, 4). The best one is used for each sample.
        """

        votes = np.concatenate([T_a, T_b2a @ T_b], axis=1)      # in the first camera (S, 4, 4, 4)
        cams = list(cams)

        reproj = np.asarray(project_object_to_views(
            object_points=self._object_points,
            T_w2c=np.stack([np.eye(4), invert_transform(T_b2a)]),
            T_o2w=votes.reshape(-1, 4, 4),
            K=self.rig.K[cams],
            D=self.rig.D[cams],
            distortion_model=self.rig.distortion_model
        ), dtype=np.float64).reshape(2, *votes.shape[:2], -1, 2)

        sq = np.sum((reproj - observed[:, :, None]) ** 2, axis=-1)      # (2, S, 4, N)
        seen = np.isfinite(observed).all(axis=-1)[:, :, None]
        sq = np.where(seen, np.where(np.isfinite(sq), sq, np.inf), 0.0)

        return float(np.median(np.sqrt(sq.sum(axis=(0, 3)) / seen.sum(axis=(0, 3))).min(axis=1)))

    def _init_poses_from_samples(self) -> bool:
        """
        Replaces camera poses by their consensus over all samples (if lower mean RMS).
        """

        samples = list(self._samples_stack)
        consensus = self._consensus_camera_poses(samples)
        if consensus is None:
            return False

        def corrected(T_c2w) -> Tuple[List[MultiviewSample], float]:
            """The samples, the board poses that correspond to these cameras, and the mean RMS"""
            everyone = np.ones(self._nb_cameras, dtype=bool)
            out = [self._disambiguate_poses(s, T_c2w[s.cam_indices], everyone[s.cam_indices]) for s in samples]
            rms = [self._sample_object_pose(s, T_c2w)[1] for s in out]

            return out, float(np.mean(np.minimum(rms, np.max(self.rig[0].image_size))))

        _, rms_current = corrected(np.asarray(self.rig.T_c2w, dtype=np.float64))

        samples, rms_consensus = corrected(consensus)

        if not rms_consensus < rms_current:
            logger.debug(f"Camera poses kept ({rms_current:.2f} px, consensus {rms_consensus:.2f} px).")
            return False

        logger.info(f"Cameras placed from the consensus of all samples (RMS {rms_current:.2f} -> {rms_consensus:.2f} px).")

        self._samples_stack = deque(samples)

        with self.rig.locked():
            for cam_idx in range(self._nb_cameras):
                if cam_idx != self._anchor_cam_idx:
                    self.rig[cam_idx].extrinsics.T_c2w = np.asarray(consensus[cam_idx], dtype=np.float32)

        return True

    def _prepare_ba_data(self, P):
        """
        Unpacks sample deque into dense arrays for backend.
        """

        C = self._nb_cameras
        N = self._object_points.shape[0]
        samples = list(self._samples_stack)[-P:]

        if len(self._turns) > 1:    # some were stored before all cameras were positioned
            samples = [
                self._disambiguate_poses(s, self.rig.T_c2w[s.cam_indices], self.positioned_mask[s.cam_indices])
                    for s in samples
            ]

        pts = np.zeros((C, P, N, 2), dtype=np.float32)
        vis = np.zeros((C, P, N), dtype=bool)
        blur = np.full((C, P, N), np.nan, dtype=np.float32)
        poses = []

        for p, sample in enumerate(samples):
            # Fill padded arrays
            for i, c_idx in enumerate(sample.cam_indices):
                raw_points = sample.image_points[i]
                mask = sample.visibility_mask[i]

                # Sanitize NaNs to 0.0
                clean_points = np.where(np.isnan(raw_points), 0.0, raw_points)

                pts[c_idx, p, :, :] = clean_points
                vis[c_idx, p, :] = mask
                if sample.blur is not None:
                    blur[c_idx, p, :] = sample.blur[i]

            poses.append(self._sample_object_pose(sample, self.rig.T_c2w)[0])

        self._ba_points2d = np.asarray(pts)
        self._ba_visibility = np.asarray(vis)
        self._ba_blur = blur
        self._ba_object_poses = np.stack(poses)

    def reproject(self, cam_id: int) -> Optional[np.ndarray]:
        """
        Reprojects the calibration board points onto a specific camera view
        based on the current consensus object pose.

        Args:
            cam_id: The index or name of the camera to project into.
        """

        if self._current_object_pose is None:
            return None

        points_in_world = transform_points(self._object_points, self._current_object_pose)

        # Project world -> image
        proj_points = self.rig[cam_id].project(points_in_world)

        return proj_points

    def _follow_focals(self, cameras: Optional[List[int]] = None):
        """Adapt the samples and camera poses to focal lengths that changed (default: all cameras)."""

        with self.rig.locked():
            for c in range(self._nb_cameras) if cameras is None else cameras:
                cam = self.rig[c]
                if not cam.intrinsics.is_set:
                    continue

                ratio = cam.f / self._f_seen.setdefault(c, cam.f)
                if abs(ratio - 1) < 1e-4:
                    continue

                logger.info(f"[MultiviewTool] '{cam.name}': focal length x {ratio:.3f}, samples rescaled.")
                self.rescale_focal(c, ratio)

                if abs(ratio - 1) < MAX_FOCAL_JUMP or self.keep_poses:
                    continue

                if c == self._anchor_cam_idx:
                    self._forget_poses()
                    moved = [other for other in self.rig if other is not cam]
                else:
                    moved = [cam]

                for other in moved:
                    other.extrinsics = Extrinsics()

    def _forget_poses(self):
        self._current_object_pose = None
        self._object_poses_stack.clear()
        self._pending_positions.clear()

    def resync(self, anchor_cam: Optional[Union[int, str]] = None):
        """After the rig or the board's points changed (e.g. loaded): keeps the samples and the new poses."""
        self.keep_poses = True
        self._is_refined = False
        self._anchor_cam_idx = self.rig.get_index(anchor_cam) if anchor_cam is not None else None
        self._object_points = np.asarray(self.calibration_board.object_points, dtype=np.float32)
        self._forget_poses()
        self._follow_focals()

    def rescale_focal(self, cam: Union[str, int], ratio: float):
        """
        Focal length of a camera changed by 'ratio' (new / old) while samples were collected,
        rescale to keep the stored board poses consistent.
        """

        c = self.rig.get_index(cam)

        ratio = float(ratio)
        if not np.isfinite(ratio) or ratio <= 0:
            raise ValueError(f"Invalid focal ratio: {ratio}")

        for p, s in enumerate(self._samples_stack):
            mask = np.asarray(s.cam_indices) == c

            if mask.any():
                T_o2c = np.array(s.T_o2c)
                T_o2c[mask, 2, 3] *= ratio
                self._samples_stack[p] = replace(s, T_o2c=T_o2c)

        for frame, obs in self._detection_buffer[c].items():
            T_o2c = np.array(obs.T_o2c)
            T_o2c[2, 3] *= ratio
            self._detection_buffer[c][frame] = replace(obs, T_o2c=T_o2c)

        self._pending_positions.pop(c, None)
        if c in self._f_seen:
            self._f_seen[c] *= ratio

    def clear_samples(self):
        for m in self.coverage_monitors:
            m.reset()
        self._samples_stack.clear()
        self._object_poses_stack.clear()
        self._link_counts[:] = 0
        self._placing_samples = MIN_PLACING_SAMPLES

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
    def anchor_index(self) -> Optional[int]:
        """Index of the camera the online estimation is anchored on (None until the first multi-camera frame)."""
        return self._anchor_cam_idx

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
    def current_object_pose(self) -> Optional[np.ndarray]:
        """Most recent object pose in world coordinates."""
        return self._current_object_pose

    @property
    def object_poses(self) -> Optional[np.ndarray]:
        """
        Returns object poses history.
        If refined, returns the full BA optimised history.
        If not, returns the recent online stack.
        """
        if self._is_refined and self._refined_object_poses is not None:
            return self._refined_object_poses

        if len(self._object_poses_stack) > 0:
            return np.stack(list(self._object_poses_stack))

        return None

    @property
    def camera_poses(self) -> np.ndarray:
        """Returns the current world-to-camera transforms of the rig."""
        return self.rig.T_w2c

    @property
    def refined(self) -> bool:
        return self._is_refined

    @property
    def observed_points(self) -> Optional[np.ndarray]:
        if self._is_refined:
            return self._final_points2d
        else:
            return self._ba_points2d

    @property
    def triangulated_points(self) -> Optional[np.ndarray]:
        """
        Returns the triangulated 3D points from the final refinement.
        Shape: (P, N, 3) where P is number of frames and N is points per frame.
        Only available after successful refinement.
        """
        return self._final_points3d

    @property
    def residuals(self) -> Optional[np.ndarray]:
        """
        Returns the reprojection residuals (observed - reprojected) from final refinement.
        Shape: (C, P, N, 2) where C is cameras, P is frames, N is points.
        Invalid observations are NaN.
        Only available after successful refinement.
        """
        return self._final_residuals

    @property
    def parallax_scores(self) -> Optional[np.ndarray]:
        """
        Returns per-point parallax scores from the final refinement.
        Shape: (P, N) where P is frames and N is points.
        Values range from 0.0 (poor parallax) to 1.0 (excellent parallax).
        Only available after successful refinement.
        """
        return self._final_parallax