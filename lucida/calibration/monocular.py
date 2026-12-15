import logging
from collections import deque
from typing import Union, Optional, Sequence, List
import numpy as np
from numpy.typing import ArrayLike

from lucida.core.camera_model import CameraModel
from lucida.core.intrinsics import Intrinsics
from lucida.calibration.boards import ChessBoard, CharucoBoard
from lucida.calibration.profiles import Profile, SQUARE_TOLERANCE
from lucida.calibration.detectors import Detection
from lucida.calibration.pnp import solve_pnp
from lucida.calibration.coverage import CoverageMonitor
from lucida.calibration.intrinsics import (
    calibrate_camera, fixed_intrinsics, plausible_intrinsics, search_focal, refine_camera, focal_px, MAX_FOLD
)
from lucida.core.commons import dist_coeffs_names
from lucida.geometry.projective import undistort_to_norm


DEFAULT_FOV_DEG = 60.0              # if nothing can be estimated
MAX_HFOV_UNREFERENCED_DEG = 150.0   # for non-fisheye models
MAX_RMS_NOT_SQUARE = 0.8            # For 'auto' pixel ratio: not square pixels must reduce the RMS to this fraction
MAX_RMS_BOARD = 0.9                 # A refined board must reduce the RMS to this fraction (otherwise f and pp tend to drift)
K3_MIN_SIGMAS = 5.0                 # k3 fitted only if it ends that many std devs from zero (standard model)

logger = logging.getLogger(__name__)


class MonocularCalibrationTool:

    def __init__(self,
            camera: CameraModel,
            calibration_board: Union['ChessBoard', 'CharucoBoard'],
            min_samples: Optional[int] = None,
            max_samples: Optional[int] = None,
            profile: Optional[Profile] = None
        ):
        """
        Args:
            camera: The CameraModel instance to be optimised (it is modified in-place)
            calibration_board: The target board definition
            min_samples: Minimum number of frames required to run intrinsics optimisation
            max_samples: Maximum number of samples kept (then the most redundant ones are dropped)
            profile: Calibration profile (defaults for the above). Defaults to 'generic'
        """

        self.profile = profile if profile is not None else Profile.load('generic')

        self.camera = camera
        self.calibration_board = calibration_board

        self.detector = self.calibration_board.get_detector()

        self.coverage_monitor = CoverageMonitor(grid_cells=20, image_size=self.camera.image_size)

        self._min_new_area = -1.0

        self._min_pts = 6
        self._min_samples = min_samples if min_samples is not None else self.profile.monocular.min_samples
        self._max_samples = max_samples if max_samples is not None else self.profile.monocular.max_samples

        # Snapshot for resetting
        self._initial_intrinsics = self.camera.intrinsics.copy()

        # Board points used (possibly refined)
        self._board_points: Optional[np.ndarray] = None

        # Current frame state
        self._current_detection: Optional[Detection] = None
        self._pose_valid: bool = False

        self.last_result_accepted: bool = False
        self.last_result_outdated: bool = False     # Discarded: intrinsics were modified during the solve
        self.last_focal_search: Optional[dict] = None
        self._seed: Optional[Intrinsics] = None     # From the focal search
        self._seed_range = (0.0, np.inf)            # Focals the search can't tell apart

        # Deques to store all samples
        self._samples: deque = deque()      # Detections
        self._cells_stack: deque = deque()

    def __repr__(self) -> str:
        status = 'Init' if np.isinf(self.intrinsics_rmse_per_view).any() else f'RMS={self.camera.intrinsics.rms:.3f}'
        return (f"<{self.__class__.__name__} "
                f"(cam='{self.camera.name}', samples={self.sample_count}/{self.max_samples}, {status})>")

    def register_detection(
            self,
            detection: Union[Detection, np.ndarray],
            min_area: Optional[float] = None    # % of weighted image area
    ) -> bool:
        """
       Attempts to add a new detection to the calibration stack.

       Returns:
           bool: True if the detection was *accepted* into the calibration stack (improved coverage).
       """

        if isinstance(detection, np.ndarray):
            detection = Detection(detection)

        self._min_new_area = min_area if min_area is not None else self.profile.monocular.min_area

        if detection.nb_detected < self._min_pts:
            self._pose_valid = False
            return False

        detected_points = detection.detected_points
        self._current_detection = detection

        predicted_gain = self.coverage_monitor.predict_gain(detected_points)

        should_add = (self._min_new_area < 0) or (predicted_gain >= self._min_new_area)

        if should_add:

            self._samples.append(detection)
            self._cells_stack.append(self.coverage_monitor.cells(detected_points))

            self.coverage_monitor.update(detected_points, remove=False)

            if len(self._samples) > self._max_samples:
                # Drop most redundant view: the one whose least covered cell is covered by most other views
                # If several equally redundant: one with fewest points, then the oldest
                counts = self.coverage_monitor.grid.flat

                victim = max(
                    range(len(self._cells_stack)),
                    key=lambda i: (int(counts[self._cells_stack[i]].min()), -len(self._cells_stack[i]))
                )
                self.coverage_monitor.update(self._samples[victim].detected_points, remove=True)

                del self._samples[victim]
                del self._cells_stack[victim]

            return True

        return False

    def _outdated(self, version: int) -> bool:
        """
        Whether something else (another thread) modified the intrinsics since 'version'
        """
        self.last_result_outdated = self.camera.intrinsics.version != version

        if self.last_result_outdated:
            logger.warning(f"[{self.camera.name}] Intrinsics were modified during the solve: result discarded.")

        return self.last_result_outdated

    def compute_intrinsics(self, fixed: Optional[Sequence[str]] = None, keep_samples: bool = False) -> bool:
        """
        Runs the calibration optimisation using accumulated samples.

        Args:
            fixed: Parameters to skip optimisation for
            keep_samples: Keep accumulated samples afterwards

        Returns True if optimisation ran (even if teh result was rejected),
        last_result_accepted tells whether the camera was updated.
        """

        self.last_result_accepted = False
        self.last_result_outdated = False

        if fixed is None:
            fixed = self.profile.fixed.monocular
        fixed = fixed_intrinsics(fixed, self.camera.distortion_model)

        if len(self._samples) < self._min_samples:
            return False

        # Starting points: current intrinsics (if any), focal search (if nothing known).
        # A guess (lens specs, never calibrated) is not necessarily in the right basin, so focal search
        # is tried too and the fit with the lowest RMS is kept (same views so the two RMS compare)

        points3d = np.asarray(self.board_points)

        # Guess from specs (focal / pixel pitch) is at infinity, f in px at magn M is (1 + M) times longer
        spec_f = self._spec_focal() if 'f' not in fixed else None

        with self.camera.locked(), self.camera.intrinsics.locked():
            guess = self.camera.intrinsics.copy()
            has_guess = guess.is_set
            rough_guess = has_guess and guess.covariance is None and guess.rms is None

            if spec_f is not None and rough_guess and abs(spec_f / float(guess.f) - 1.0) > 1e-3:
                logger.info(
                    f"[{self.camera.name}] Lens specs at the board's magnification: f = {spec_f:.0f} px "
                    f"(was {float(guess.f):.0f} px)."
                )
                self.camera.intrinsics.f *= spec_f / float(guess.f)
                guess = self.camera.intrinsics.copy()

            version = self.camera.intrinsics.version

        if 'f' in fixed and not has_guess:
            logger.warning(f"[{self.camera.name}] No starting intrinsics: focal length can't stay fixed, will be estimated.")

        # In 'auto' pixel ratio OpenCV still estimates fx/fy, to check that the pixels are square
        ratio = None
        if 'f' not in fixed and self.profile.fix_pixel_ratio(guess):
            ratio = float(guess.pixel_ratio)

        auto = self.profile.pixel_ratio == 'auto'
        fixed_fit = fixed
        if ratio is not None and not auto and guess.distortion_model != 'fisheye':
            fixed_fit = fixed | {'pixel_ratio'}     # OpenCV can't for fisheye

        # (search is pinhole: on a fisheye OpenCV can't start from it)
        seed = None
        if guess.distortion_model != 'fisheye' and (
                (rough_guess and 'f' not in fixed) or not (has_guess or self._initial_intrinsics.is_set)):

            if self._seed is None:

                r = search_focal(
                    board_points=points3d,
                    views=self._samples,
                    image_size_wh=guess.image_size,
                    pixel_ratio=guess.pixel_ratio
                )

                if r is not None and r['informative']:
                    self._seed = Intrinsics(K=r['K'], image_size=guess.image_size, distortion_model=guess.distortion_model)
                    self._seed_range = r['f_range']
                    logger.info(
                        f"[{self.camera.name}] No starting intrinsics: starting from focal search, f = {r['f']:.0f} px."
                    )

            seed = self._seed

        starts = []
        if has_guess or seed is None:
            starts.append((guess, fixed_fit if has_guess else fixed - {'f'}))

        if seed is not None:
            start = seed

            if has_guess:
                # the guess at f of the search without distortion (except fixed coefficients)
                start = guess.copy()
                start.f = seed.f
                start.D = [d if n in fixed else 0.0 for d, n in zip(guess.D, dist_coeffs_names(guess.distortion_model))]

            starts.append((start, fixed_fit - {'f'}))

        calib_results, no_k3 = None, False
        for start, fixed_start in starts:
            res = calibrate_camera(start, points3d, self._samples, fixed=fixed_start)

            # k3 only kept if the views can determine it. Within a few std devs of zero it fits mostly noise
            # so solve again without it.
            # (Note: OpenCV's std devs assume independent pixel noise, hence the high bar)
            drop_k3 = False
            if res.success and self.camera.distortion_model == 'standard' and 'k3' not in fixed:
                k3, k3_std = res.intrinsics.D[4], res.intrinsics.std_err[8]
                drop_k3 = bool(0 < abs(k3) < K3_MIN_SIGMAS * k3_std)

            if drop_k3:
                logger.info(
                    f"[{self.camera.name}] k3 = {k3:.2f} +- {k3_std:.2f} is not determined by "
                    f"the views: solved again without it."
                )
                res = calibrate_camera(start, points3d, self._samples, fixed=fixed_start | {'k3'})

            if calib_results is None or res.rms_euclidean < calib_results.rms_euclidean:
                calib_results, no_k3 = res, drop_k3

        # What OpenCV can't do: refine the printed board points and impose pixel shape
        if calib_results.success:

            board = self.profile.board
            points_std = np.array([board.tolerance, board.tolerance, board.flatness])
            if self._board_points is not None:
                points_std = np.zeros(3)    # already refined

            def refine(ratio, points_std=points_std):
                intrinsics = calib_results.intrinsics.copy()
                kept = fixed | {'k3'} if no_k3 else fixed

                if ratio is not None:
                    intrinsics.pixel_ratio = ratio
                    kept = kept | {'pixel_ratio'}

                return refine_camera(
                    intrinsics=intrinsics,
                    board_points=points3d,
                    views=self._samples,
                    poses=calib_results.poses,
                    rms=calib_results.rms_euclidean,
                    fixed=kept,
                    points_std=points_std / 100 * self.calibration_board.square_length
                )

            refined = refine(ratio)

            if ratio is not None and auto and abs(calib_results.intrinsics.pixel_ratio / ratio - 1) > SQUARE_TOLERANCE:
                # (a board out of scale along one axis looks the same so it must be much better)
                free = refine(None)

                if free.success and free.rms_euclidean < MAX_RMS_NOT_SQUARE * refined.rms_euclidean:
                    refined, ratio = free, None
                    logger.warning(
                        f"[{self.camera.name}] The pixels do not look square: fx / fy = "
                        f"{refined.intrinsics.pixel_ratio:.4f}. If they are, check that the images are not resized, "
                        f"and the size of the board. Set pixel_ratio in the profile to avoid this check."
                    )


            # Only keep board points refined if it's clear (otherwise f and pp compensate for a unseen board distortion)
            if refined.success and points_std.any():
                rigid = refine(ratio, points_std=np.zeros(3))

                if rigid.success and not refined.rms_euclidean < MAX_RMS_BOARD * rigid.rms_euclidean:
                    logger.info(
                        f"[{self.camera.name}] Discarding board refinement (no clear RMS improvement: "
                        f"{rigid.rms_euclidean:.3f} -> {refined.rms_euclidean:.3f} px)."
                    )
                    refined = rigid

                else:
                    moved = 100 * np.linalg.norm(refined.board_points - points3d, axis=-1) / self.calibration_board.square_length
                    logger.info(
                        f"[{self.camera.name}] Board points refined by {np.sqrt(np.mean(moved ** 2)):.2f}% of a square RMS "
                        f"(max {moved.max():.2f}%), RMS {calib_results.rms_euclidean:.3f} -> {refined.rms_euclidean:.3f} px."
                    )

            if refined.success:
                calib_results = refined
            else:
                logger.warning(f"[{self.camera.name}] Refinement failed ({refined.error_message}): keeping OpenCV's solution.")

        if not calib_results.success:
            logger.warning(f"[{self.camera.name}] Intrinsics calibration failed: {calib_results.error_message}")
            return False

        new = calib_results.intrinsics
        update = True
        first = not self.camera.intrinsics.is_set or np.isinf(self.intrinsics_rmse_per_view).any()

        checks = self.profile.sanity_checks

        reference = self._initial_intrinsics if self._initial_intrinsics.is_set else seed

        # The search can't tell apart focals in a range that's too wide, so not a ref
        lo, hi = self._seed_range
        if reference is seed and seed is not None and not hi <= lo * checks.max_focal_ratio ** 2:
            logger.info(
                f"[{self.camera.name}] Focal search too vague to check against ({lo:.0f} to {hi:.0f} px): "
                f"field of view check only."
            )
            reference = None

        if spec_f is not None:
            reference = self._initial_intrinsics.copy()
            reference.f *= spec_f / float(reference.f)

        if update and reference is None and self.camera.distortion_model != 'fisheye':
            # Nothing to compare with -> use at least a FOV that the polynomial models can represent
            hfov = new.fov[0]

            if not hfov <= MAX_HFOV_UNREFERENCED_DEG:
                logger.warning(
                    f"[{self.camera.name}] Rejected new intrinsics: horizontal FOV {hfov:.0f}° "
                    f"(f = {new.f:.0f} px) is beyond what the "
                    f"'{self.camera.distortion_model}' model represents."
                )
                update = False

        if update and reference is not None:

            is_plausible = plausible_intrinsics(
                K=new.K,
                K_ref=reference.K,
                image_size_wh=self.camera.image_size,
                max_focal_ratio=checks.max_focal_ratio,
                max_pp_drift=checks.max_pp_drift
            )

            if not is_plausible:
                ref_name = ('lens specs at this magnification' if spec_f is not None
                            else 'reference' if self._initial_intrinsics.is_set else 'focal search')

                logger.warning(
                    f"[{self.camera.name}] Rejected new intrinsics: implausible vs. {ref_name} "
                    f"(f = {new.f:.0f} vs {reference.f:.0f} px, "
                    f"max_focal_ratio = {checks.max_focal_ratio}, max_pp_drift = {checks.max_pp_drift}%)."
                )
                update = False

        # Views cant determine the focal length (board too small, not tilted enough?): large std dev
        if update and 'f' not in fixed and checks.max_focal_std > 0:
            focal_std = 100 * float(np.max(new.std_err[:2] / (new.fx, new.fy)))

            if not focal_std <= checks.max_focal_std:
                logger.warning(
                    f"[{self.camera.name}] Rejected new intrinsics: undetermined focal length "
                    f"(std dev {focal_std:.0f}% > max_focal_std = {checks.max_focal_std}%)."
                )
                update = False

        if update:
            with self.camera.locked(), self.camera.intrinsics.locked():

                if self._outdated(version):
                    return True

                logger.info(f"[{self.camera.name}] {'Computed initial' if first else 'Updated'} intrinsics.")
                self.last_result_accepted = True

                self.camera.intrinsics.K = new.K
                self.camera.intrinsics.D = new.D
                self.camera.intrinsics.rms = float(calib_results.rms_euclidean)    # over all points
                self.camera.intrinsics.stats['rms_per_view'] = calib_results.rms_per_view.tolist()

                # Diagonal (with fx fy together)
                inflation = self.profile.monocular.std_inflation
                if inflation > 0:
                    cov = np.diag(np.diag(new.covariance))
                    cov[:2, :2] = new.covariance[:2, :2]
                    scale = np.where(np.diag(cov) != Intrinsics.placeholder_variance, inflation, 1.0)

                    self.camera.intrinsics.covariance = cov * np.outer(scale, scale)
                    _ = self.camera.intrinsics.std_err  # trigger std update

        # Only in final solve: warning if the model folds over observations (these points cant be undistorted)
        #   Note: folding in corners without observations is generally fine
        if update and not keep_samples:
            pts = np.concatenate([np.asarray(s.detected_points, dtype=np.float64) for s in self._samples])

            if len(pts):
                norm = np.asarray(
                    undistort_to_norm(
                        points_dist=pts,
                        K=new.K,
                        D=new.D,
                        distortion_model=self.camera.distortion_model
                    )
                )

                folded = float(np.mean(~np.isfinite(norm).all(axis=-1)))

                if folded > MAX_FOLD:
                    logger.warning(
                        f"[{self.camera.name}] The distortion model folds over some observations "
                        f"({100 * folded:.1f}% of detected points can't be undistorted). "
                        f"This model is probably not adapted for the lens."
                    )

        if not keep_samples:
            self.clear_samples()

        return True

    def estimate_pose(self) -> bool:
        """Estimates camera pose for the current frame."""

        if self._current_detection is None or not self.camera.intrinsics.is_set:
            self._pose_valid = False
            return False

        points2d_clean = self._current_detection.detected_points
        ids_clean = self._current_detection.detected_ids

        if isinstance(self.calibration_board, CharucoBoard):
            if self.calibration_board.to_opencv().checkCharucoCornersCollinear(ids_clean):
                self._pose_valid = False
                return False

        object_points_subset, _ = self._current_detection.get_correspondences(self.board_points)

        # Points are (1, N, 2) for solve_pnp's internal CV call
        success, T_b2c, metrics_dict = solve_pnp(
            points3d=object_points_subset,
            points2d=points2d_clean,
            K=self.camera.K,
            D=self.camera.D,
            refine_method='VVS',
            distortion_model=self.camera.distortion_model
        )

        if success:
            with self.camera.locked(), self.camera.extrinsics.locked():
                self.camera.extrinsics.T = T_b2c
                # specific quality for *this* frame's pose
                self.camera.extrinsics.rms = metrics_dict.get('rms_euclidean')
            self._pose_valid = True
            return True

        else:
            self._pose_valid = False
            return False

    def clear_intrinsics(self):
        """Resets intrinsics to the initial state."""
        self.camera.intrinsics = self._initial_intrinsics.copy()

    def reproject(self, *args, **kwargs) -> Optional[np.ndarray]:
        """
        Reprojects the calibration board points onto the current frame.
        """
        if not self.camera.intrinsics.is_set or not self._pose_valid:
            return None

        # CameraModel.project takes world points, but in monocular pose estimation world frame = board frame
        proj_points = self.camera.project(np.asarray(self.board_points))   # so these are just the object points

        return proj_points

    def _spec_focal(self) -> Optional[float]:
        """
        Focal length in px predicted from lens specs and magnification of the board in the buffered views.
        """
        start = self._initial_intrinsics

        if not start.is_set or start.rms is not None or start.covariance is not None:
            return None

        lens, pitch = start.metadata.get('lens_focal'), start.metadata.get('pixel_pitch')
        if lens is None or pitch is None or not self._samples:
            return None

        return focal_px([np.asarray(self.board_points)] * len(self._samples), [s.image_points for s in self._samples],
                        float(lens), float(pitch))

    def check_focal_guess(self) -> Optional[str]:
        """
        For a camera that keeps a starting guess (e.g. from lens specs: no covariance, no rms),
        compare the focal length with the focal search on the buffered views.

        Returns 'kept', 'replaced', or None (no usable search).
        """

        with self.camera.locked(), self.camera.intrinsics.locked():
            start = self.camera.intrinsics.copy()
            version = self.camera.intrinsics.version

        self.profile.fix_pixel_ratio(start)

        r = self.last_focal_search = search_focal(
            self.board_points, self._samples, start.image_size, start.pixel_ratio)

        if r is None or not r['informative']:
            return None

        f_guess = start.f
        lo, hi = r['f_range'][0], (r['f_range'][1] if r['bounded_above'] else np.inf)

        verdict = 'kept'
        if not lo <= f_guess <= hi:
            logger.warning(
                f"[{self.camera.name}] The starting focal length ({f_guess:.0f} px) does not fit the board "
                f"views (they fit {lo:.0f} to " + (f"{hi:.0f} px" if np.isfinite(hi) else "any longer focal")
                + f", best {r['f']:.0f} px): check the lens specs (focal length, pixel pitch, extension). "
                f"Starting from {r['f']:.0f} px instead."
            )

            verdict = 'replaced'

        with self.camera.locked(), self.camera.intrinsics.locked():
            if self._outdated(version):
                return None

            if verdict == 'replaced':
                self.camera.intrinsics.f *= r['f'] / f_guess

            self.camera.intrinsics.stats['focal_range_min'] = float(r['f_range'][0])

            if r['bounded_above']:
                self.camera.intrinsics.stats['focal_range_max'] = float(r['f_range'][1])

        return verdict

    def fallback_intrinsics(self, allow_default: bool = True) -> Optional[str]:
        """
        A rough untrusted estimate from the buffered views, for when compute_intrinsics() gives nothing usable:

            - Focal length that best reprojects the board, principal point at image centre, no distortion.
                With near-orthographic views (long lenses) the views only bound the focal from below,
                so the minimum of a flat curve is used.

            - Otherwise, if no view can be used or the search has no usable minimum (and allow_default = True),
                returns a 60° horizontal FOV, no distortion.

        This estimate has no covariance, so the extrinsics pass re-estimates the intrinsics instead
        of using them as a prior. Samples are kept. The search result is kept in last_focal_search.

        Returns which was used ('focal_search', 'default_fov') or None (camera unchanged).
        """

        with self.camera.locked(), self.camera.intrinsics.locked():
            start = self.camera.intrinsics.copy()
            version = self.camera.intrinsics.version

        self.profile.fix_pixel_ratio(start)

        w, h = self.camera.image_size

        r = self.last_focal_search = search_focal(
            board_points=self.board_points,
            views=self._samples,
            image_size_wh=(w, h),
            pixel_ratio=start.pixel_ratio
        )

        if r is not None and r['informative']:
            name, K, f = 'focal_search', r['K'], r['f']

            hfov = np.degrees(2 * np.arctan(w / 2.0 / f))
            lo_fov = np.degrees(2 * np.arctan(w / 2.0 / r['f_range'][0]))

            logger.info(
                f"[{self.camera.name}] Focal search: f = {f:.0f} px ({hfov:.1f}°), "
                + (f"between {r['f_range'][0]:.0f} and {r['f_range'][1]:.0f} px" if r['bounded_above']
                   else f"at least {r['f_range'][0]:.0f} px (field of view {lo_fov:.1f}° or less): "
                        f"near-orthographic views: focal length only bounded from below")
                + f" ({r['rms']:.2f} px)."
            )

        elif allow_default:
            f = (w / 2.0) / np.tan(np.radians(DEFAULT_FOV_DEG / 2.0))
            name = 'default_fov'
            K = np.array([[f, 0.0, (w - 1) / 2.0], [0.0, f / start.pixel_ratio, (h - 1) / 2.0], [0.0, 0.0, 1.0]])

        else:
            return None

        with self.camera.locked(), self.camera.intrinsics.locked():
            if self._outdated(version):
                return None

            self.camera.intrinsics.K = K
            self.camera.intrinsics.D = None
            self.camera.intrinsics.covariance = None
            self.camera.intrinsics.stats.clear()    # No rms or std devs (they would describe a rejected solve)

            if name == 'focal_search':
                # All focals that work with the views:
                #   - The multiview plausibility guard will measure against this range (rather than the single value)
                #   - Removed once the extrinsics pass has refined the intrinsics
                self.camera.intrinsics.stats['focal_range_min'] = float(r['f_range'][0])
                if r['bounded_above']:
                    self.camera.intrinsics.stats['focal_range_max'] = float(r['f_range'][1])

        logger.warning(
            f"[{self.camera.name}] Using fallback intrinsics ({name}): f = {f:.0f} px, "
            f"no distortion. Not trusted. Extrinsics pass will re-estimate them."
        )

        return name

    def clear_samples(self):
        self.coverage_monitor.reset()
        self._samples.clear()
        self._cells_stack.clear()

    @property
    def board_points(self) -> np.ndarray:
        return self.calibration_board.object_points if self._board_points is None else self._board_points

    @board_points.setter
    def board_points(self, points: Optional[ArrayLike]):
        self._board_points = None if points is None else np.asarray(points, dtype=np.float32)

        self._seed = None
        self._seed_range = (0.0, np.inf)

    @property
    def samples(self) -> List[Detection]:
        """Views collected so far."""
        return list(self._samples)

    @property
    def sample_count(self) -> int:
        """Number of frames accepted for calibration."""
        return len(self._samples)

    @property
    def initial_intrinsics(self):
        """
        Intrinsics as when this tool was instantiated
        (reference for the plausibility guard)
        """
        return self._initial_intrinsics

    @property
    def min_samples(self):
        return self._min_samples

    @property
    def max_samples(self):
        return self._max_samples

    @property
    def current_coverage(self) -> float:
        """Percentage of the view covered by calibration samples (0 - 100)."""
        return self.coverage_monitor.coverage_percentage

    @property
    def coverage_grid(self) -> np.ndarray:
        """
        The raw accumulation grid for visualisation.
        Returns: (height, width) integer array
        """
        return self.coverage_monitor.grid

    ## TODO: Decide whether these are needed

    @property
    def pose_valid(self) -> bool:
        return self._pose_valid

    @property
    def pose_rmse(self) -> float:
        """RMSE for the pose estimation in the current frame."""
        if not self._pose_valid:
            return np.nan
        return self.camera.extrinsics.rms or np.nan

    @property
    def intrinsics_rmse_per_view(self) -> np.ndarray:
        """RMSE per view from the last intrinsics optimisation."""
        val = self.camera.intrinsics.stats.get('rms_per_view')
        if val is None:
            return np.atleast_1d([np.inf])
        return np.atleast_1d(val)