import logging
import warnings
import cv2
import numpy as np
from typing import TYPE_CHECKING, Tuple, Optional, Union, Sequence
from dataclasses import dataclass, field
from numpy.typing import ArrayLike
from lucida.geometry import (
    project_full, project_object_to_views, compose_transform_matrix, transform_points, fit_plane, rotation_matrix
)
from lucida.geometry.projective import refine_poses, undistort_to_norm
from lucida.calibration.covariance import intrinsics_covariance_from_opencv
from lucida.core.commons import dist_coeffs_names
from lucida.core.intrinsics import Intrinsics
from lucida.calibration.detectors import Detection
from lucida.calibration.pnp import solve_poses, pnp_pose, drop_outliers
from lucida.calibration.profiles import SQUARE_TOLERANCE

if TYPE_CHECKING:
    from lucida.calibration.boards import ChessBoard
    from lucida.calibration.profiles import Profile

logger = logging.getLogger(__name__)

MAX_RMS_BOARD = 0.9     # A refined board must reduce the RMS to this fraction (otherwise f and pp tend to drift)
MAX_RMS_NOT_SQUARE = 0.8    # Pixels that are not square must reduce the RMS to this fraction (a stretched board looks the same)


@dataclass
class CalibrateCameraResult:
    """A container for the results of an intrinsic camera calibration."""

    success: bool

    intrinsics: Optional[Intrinsics] = None     # including covariance (except from OpenCV's fisheye)
    poses: Optional[np.ndarray] = None          # Transform matrices (N, 4, 4)
    board_points: Optional[np.ndarray] = None   # (N, 3), refined or as given

    rms_euclidean: float = np.inf
    rms_per_view: Optional[np.ndarray] = field(default=None, repr=False)

    error_message: str = ''


def focal_px(
        object_points: Sequence[ArrayLike],
        image_points: Sequence[ArrayLike],
        focal_mm: float,
        pixel_pitch: float
    ) -> Optional[float]:
    """
    Convert a lens focal from mm to px: focal_mm * (1 + M) / pixel_pitch, with M = magnification of the board.

    Args:
        object_points: Board points of each view (N, 2 or 3), flat board in mm
        image_points: Their pixels (N, 2), NaN where unseen
        focal_mm: Focal length written on the lens
        pixel_pitch: Pixel pitch in micrometres

    Returns None if no view can be used.
    """

    scales = []
    for obj, img in zip(object_points, image_points):
        img = np.asarray(img, dtype=np.float64)
        seen = np.isfinite(img).all(axis=-1)
        if seen.sum() < 6:
            continue

        # Tilting the board shortens only 1 direction: the other should have the true scale (px / mm)
        A = np.column_stack([np.asarray(obj, dtype=np.float64)[seen, :2], np.ones(seen.sum())])
        affine = np.linalg.lstsq(A, img[seen], rcond=None)[0]
        scales.append(np.linalg.svd(affine[:2], compute_uv=False)[0])

    if not scales:
        return None

    pitch = pixel_pitch / 1000.0
    return float(focal_mm * (1.0 + np.median(scales) * pitch) / pitch)


def _guess_pixel_ratio(views: Sequence[Tuple[np.ndarray, np.ndarray]], centre: Tuple[float, float]) -> Optional[float]:
    """
    fx / fy from flat board views (object points, pixels): closed form (Zhang), no distortion, known principal point.

    Returns None if the views don't determine it.
    """

    rows, rhs = [], []
    for obj, img in views:
        H = cv2.findHomography(obj[:, :2], (img - centre) / centre[0])[0]
        if H is None:
            continue

        # The board's axes are orthogonal and have the same length: two equations in (1 / fx^2, 1 / fy^2)
        u, v = H[:, 0], H[:, 1]
        scale = np.linalg.norm(H[:2, :2]) ** 2
        for eq in (u * v, u * u - v * v):
            rows.append(eq[:2] / scale)
            rhs.append(-eq[2] / scale)

    if len(rows) < 4:
        return None

    a, b = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    return float(np.sqrt(b / a)) if a > 0 and b > 0 else None


def search_focal(
        board_points: ArrayLike,
        views: Sequence[Detection],
        image_size_wh: Sequence[int],
        pixel_ratio: float = 1.0,
        check_ratio: bool = False,
        max_views: int = 50,
        central: float = 0.5,
        tolerance: float = 0.1,
        slack: float = 0.05
    ) -> Optional[dict]:
    """
    Estimate the focal length from board views by scanning several FOVs.

    Solve views poses for each candidate focal and measure the reprojection RMS.
    Only central points are used and no distortion (to limit the bias from the unknown distortion).
    Near-orthographic views only bound the focal from below.

    Args:
        pixel_ratio: fx / fy
        check_ratio: Also try the fx / fy that the views suggest, used instead if it fits much better
        central: Points used, as a fraction of the half diagonal from the image centre
        tolerance, slack: Focals within (1 + tolerance) * best RMS + slack (px) make f_range

    Returns None or a dict:
        f, rms:         best focal (mean of fx and fy, px) and its RMS
        K:              Camera matrix with this focal (and fx / fy)
        f_range:        (min, max) focals within tolerance of the best
        bounded_above:  False if f_range reaches the longest focal tried
        informative:    False if the minimum sits at an end of the grid (-> don't trust 'f')
        curve:          (n, 2) array of (f, rms)
    """

    w, h = int(image_size_wh[0]), int(image_size_wh[1])
    cx, cy = (w - 1) / 2.0, pixel_ratio * (h - 1) / 2.0     # (y in units of fx)
    radius = central * np.hypot(w / 2.0, pixel_ratio * h / 2.0)

    central_views = []
    full_views = []

    for view in views:

        obj = np.asarray(board_points, dtype=np.float64)
        img = np.asarray(view.image_points, dtype=np.float64) * (1.0, pixel_ratio)

        valid = np.isfinite(img).all(axis=1) & np.isfinite(obj).all(axis=1)

        obj, img = obj[valid], img[valid]
        if len(img) < 6:
            continue

        full_views.append((obj, img))

        near = np.hypot(img[:, 0] - cx, img[:, 1] - cy) <= radius
        if near.sum() >= 6:
            central_views.append((obj[near], img[near]))

    # Drop off-centre views (distortion would bias the focal)
    used = central_views or full_views
    if not used:
        return None

    if len(used) > max_views:
        used = [used[i] for i in np.linspace(0, len(used) - 1, max_views).astype(int)]

    def rms_at(f: float) -> float:
        """
        Reprojection RMS of the views (each its own pose) with this focal, no distortion.
        No outlier rejection: at a wrong focal everything fits badly, rejecting would flatten the curve
        """
        K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])
        sq_sum, n_pts = 0.0, 0

        for obj, img in used:

            if len(obj) < 4:
                continue

            solution = pnp_pose(obj, img, K, None, refine='LM')
            if solution is None:
                continue
            rvec, tvec, _ = solution

            cam = obj @ cv2.Rodrigues(rvec)[0].T + tvec.ravel()

            front = cam[:, 2] > 1e-4
            if not front.any():
                continue

            sq = np.square(f * cam[front, :2] / cam[front, 2:] + (cx, cy) - img[front]).sum()
            sq_sum += sq * len(img) / front.sum()      # the RMS over the projected points, weighted by all points
            n_pts += len(img)

        return float(np.sqrt(sq_sum / n_pts)) if n_pts else np.inf

    fovs = np.geomspace(0.5, 170.0, 60)     # horizontal, degrees
    focals = np.sort((w / 2.0) / np.tan(np.radians(fovs) / 2.0))

    rms = np.array([rms_at(f) for f in focals])
    if not np.isfinite(rms).any():
        return None

    # Refine between the grid point's neighbours on log f
    i = int(np.argmin(rms))
    lo, hi = np.log(focals[max(i - 1, 0)]), np.log(focals[min(i + 1, len(focals) - 1)])
    g = (np.sqrt(5.0) - 1.0) / 2.0   # golden section
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    rms_a, rms_b = rms_at(np.exp(a)), rms_at(np.exp(b))

    for _ in range(12):
        if rms_a < rms_b:
            hi, b, rms_b = b, a, rms_a
            a = hi - g * (hi - lo)
            rms_a = rms_at(np.exp(a))
        else:
            lo, a, rms_a = a, b, rms_b
            b = lo + g * (hi - lo)
            rms_b = rms_at(np.exp(b))

    log_f, rms_best = min((a, rms_a), (b, rms_b), key=lambda t: t[1])
    f_best = float(np.exp(log_f))
    if rms[i] < rms_best:
        f_best, rms_best = float(focals[i]), float(rms[i])

    within = focals[rms <= (1.0 + tolerance) * rms_best + slack]
    if within.size == 0:    # minimum sharper than the grid's spacing
        within = np.array([f_best])

    mean = (1.0 + 1.0 / pixel_ratio) / 2.0

    result = {
        'f': mean * f_best,
        'K': np.array([[f_best, 0.0, cx], [0.0, f_best / pixel_ratio, cy / pixel_ratio], [0.0, 0.0, 1.0]]),
        'rms': rms_best,
        'f_range': (mean * float(within.min()), mean * float(within.max())),
        'bounded_above': bool(within.max() < focals[-1]),
        'informative': 0 < i < len(focals) - 1,
        'curve': np.column_stack([mean * focals, rms]),
    }

    if check_ratio:
        off = _guess_pixel_ratio(used, (cx, cy))    # relative to pixel_ratio

        if off is not None and abs(off - 1.0) > SQUARE_TOLERANCE:
            other = search_focal(
                board_points=board_points,
                views=views,
                image_size_wh=image_size_wh,
                pixel_ratio=pixel_ratio * off,
                max_views=max_views,
                central=central,
                tolerance=tolerance,
                slack=slack
            )
            if other is not None and other['informative'] and other['rms'] < MAX_RMS_NOT_SQUARE * rms_best:
                return other

    return result


# Fraction of points allowed beyond the distortion model's fold (these points can't be undistorted)
MAX_FOLD = 0.01

def implausible_reason(
        K: ArrayLike,
        D: ArrayLike,
        image_size_wh: Sequence[int],
        distortion_model: str,
        observed: Optional[ArrayLike] = None,
        max_effect: float = 1.5
    ) -> str:
    """
    Why a distortion is implausible:
      - a term moves the image corner by more than max_effect of its distance to the pp
      - it folds (can't be undistorted) at more than MAX_FOLD of the observed points (px)

    Fisheye: |k1| > 1.5 or |k2| > 2 (its angle polynomial does not scale with r)
    """

    D = np.asarray(D, dtype=np.float64).ravel()
    names = dist_coeffs_names(distortion_model)[:len(D)]

    if distortion_model == 'fisheye':
        if len(D) >= 2 and (abs(D[0]) > 1.5 or abs(D[1]) > 2.0):
            return f'radial distortion (k1, k2) = {D[:2].round(4)}'
        return ''

    K = np.asarray(K, dtype=np.float64)
    w, h = image_size_wh

    corners = np.array([[0.0, 0.0], [w - 1.0, 0.0], [0.0, h - 1.0], [w - 1.0, h - 1.0]])
    r = float(np.max(np.linalg.norm((corners - K[:2, 2]) / K[[0, 1], [0, 1]], axis=-1)))

    # Radial-like terms: relative effect |c| r^n at the corner, thin prism adds |s| r^(n-1)
    power = {'k1': 2, 'k2': 4, 'k3': 6, 'k4': 2, 'k5': 4, 'k6': 6, 's1': 1, 's2': 3, 's3': 1, 's4': 3}

    effects = {}
    for name, c in zip(names, D):

        if name in power:
            effects[name] = abs(c) * r ** power[name]

        elif name in ('p1', 'p2'):
            effects[name] = 3.0 * abs(c) * r      # 2 p x y + p (r^2 + 2 x^2), rel to r

    worst = max(effects, key=effects.get, default=None)

    if worst is not None and effects[worst] > max_effect:
        return (f"{worst} = {D[names.index(worst)]:.4g} moves the image corner by {100 * effects[worst]:.0f}% of its "
                f"distance to the principal point")

    if observed is not None and len(observed):
        norm = np.asarray(undistort_to_norm(np.asarray(observed, dtype=np.float64), K, D, distortion_model))

        folded = float(np.mean(~np.isfinite(norm).all(axis=-1)))
        if folded > MAX_FOLD:
            return f"folds over at {100 * folded:.0f}% of the board's points"

    return ''


def plausible_intrinsics(
        K: np.ndarray,
        K_ref: np.ndarray,
        image_size_wh: np.ndarray,
        max_focal_ratio: float = 2.0,
        max_pp_drift: float = 50.0,
    ) -> Union[bool, np.ndarray]:
    """
    Check an estimated camera matrix/matrices against a reference

    Args:
        - K: Newly estimated camera matrix/matrices, (3, 3) or (C, 3, 3)
        - K_ref: Reference camera matrix/matrices, same shape as K
        - image_size_wh: (width, height), or (C, 2) for a stack of cameras
        - max_focal_ratio: Max allowed ratio between new and reference focal length (in both direction)
        - max_pp_drift: Max allowed principal point drift, in % of the (largest) image side

    Returns:
        True/False, or (C,) bool array for a stack of cameras.
    """

    K = np.asarray(K)
    K_ref = np.asarray(K_ref)
    image_size_wh = np.asarray(image_size_wh)

    single_cam = (K.ndim == 2)

    if single_cam:
        K = K[None]
        K_ref = K_ref[None]
        image_size_wh = image_size_wh[None]

    f_new = (K[:, 0, 0] + K[:, 1, 1]) / 2.0
    f_ref = (K_ref[:, 0, 0] + K_ref[:, 1, 1]) / 2.0

    ratio = f_new / f_ref
    focal_ok = (ratio <= max_focal_ratio) & (ratio >= 1.0 / max_focal_ratio)

    pp_drift = 100 * np.abs(K[:, :2, 2] - K_ref[:, :2, 2]).max(axis=-1) / image_size_wh.max(axis=-1)
    pp_ok = pp_drift <= max_pp_drift

    ok = focal_ok & pp_ok
    return bool(ok[0]) if single_cam else ok


def fixed_intrinsics(fixed: Sequence[str], distortion_model: str) -> set:
    """
    Names of the parameters fixed by calibrate_camera.
    """
    coeffs = dist_coeffs_names(distortion_model)

    names = set(fixed)
    if 'K' in names:
        names |= {'f', 'cx', 'cy'}
    if 'D' in names:
        names |= set(coeffs)
    for group in (('f',), ('cx', 'cy'), ('p1', 'p2'), ('s1', 's2', 's3', 's4'), ('tx', 'ty')):    # as OpenCV does
        if distortion_model != 'fisheye' and names & set(group):
            names |= set(group)

    return names & {'pixel_ratio', 'f', 'cx', 'cy', *coeffs}


def _fit_views(
        intrinsics: Sequence[Intrinsics],
        board_points: np.ndarray,
        views: Sequence[Sequence[Detection]],
        poses: Sequence[np.ndarray],
        rms: float,
        fixed: set,
        points_std: np.ndarray
    ) -> Tuple[dict, np.ndarray, np.ndarray]:
    """
    Bundle adjustment of board views, cameras not linked.

    Args:
        views, poses: Each camera's views and their board poses
        rms: Typical RMS (px), which gives the noise
        fixed: Parameters to skip estimation for
        points_std: Standard dev of the board's points per axis (all 0: exact)

    Returns:
        BA results, observed (C, P, N, 2) and their visibility (C, P, N): view p is only seen by its camera
    """
    from lucida.calibration.bundle_adjustment import run_bundle_adjustment, SolverSettings
    from lucida.calibration.profiles import DistortionBounds

    C = len(intrinsics)
    N = len(board_points)
    owner = np.repeat(np.arange(C), [len(v) for v in views])
    P = len(owner)

    observed = np.zeros((C, P, N, 2), dtype=np.float32)
    visible = np.zeros((C, P, N), dtype=bool)

    for p, (c, view) in enumerate(zip(owner, (v for cam in views for v in cam))):
        visible[c, p] = view.detected_mask
        observed[c, p, visible[c, p]] = view.detected_points

    noise = max(rms / np.sqrt(2.0), 1e-3)     # px per axis

    _, ba = run_bundle_adjustment(
        K=np.stack([c.K for c in intrinsics]),
        D=np.stack([c.D for c in intrinsics]),
        cameras_poses=np.tile(np.eye(4), (C, 1, 1)),
        object_poses=np.concatenate([np.reshape(p, (-1, 4, 4)) for p in poses]),
        object_points=board_points,
        object_points_std=points_std / noise if points_std.any() else None,
        prior_noise=noise,
        images_sizes_wh=np.array([c.image_size for c in intrinsics], dtype=np.int32),
        points2d_observed=observed,
        visibility_mask=visible,
        distortion_model=intrinsics[0].distortion_model,
        fixed=fixed | {'extrinsics'} | (set() if points_std.any() else {'points'}),
        settings=SolverSettings(edge_weight=1.0, outlier_scale=5.0 * noise, jacobian_mode='sparse'),
        bounds=DistortionBounds(k_radial=10.0, k_higher=10.0, p_tangential=1.0, s_prism=1.0, tilt=1.0),
        silent=True
    )
    return ba, observed, visible


def normalize_board(points: ArrayLike, nominal: ArrayLike, level: bool = True) -> Tuple[np.ndarray, float, np.ndarray]:
    """
    Bring refined board points back to the nominal board's size, and if level, the mean plane to z = 0.

    Returns:
        (points, scale applied, transform applied (4, 4))
    """

    nominal = np.asarray(nominal, dtype=np.float64)

    size = lambda q: np.sqrt(np.mean(np.sum((q - q.mean(axis=0)) ** 2, axis=-1)))
    scale = size(nominal) / size(np.asarray(points, dtype=np.float64))

    points = np.asarray(points, dtype=np.float64) * scale

    move = np.eye(4)

    if level:
        centroid, normal = fit_plane(points)
        normal = normal * np.sign(normal[2])
        axis = np.cross(normal, (0.0, 0.0, 1.0))
        sin = np.linalg.norm(axis)

        R = np.asarray(rotation_matrix(axis / sin * np.arctan2(sin, normal[2]))) if sin > 1e-12 else np.eye(3)
        move[:3, :3], move[:3, 3] = R, centroid * (1.0, 1.0, 0.0) - R @ centroid
        points = transform_points(points, move)

    return np.asarray(points, dtype=np.float64), float(scale), move


def refine_camera(
        intrinsics: Intrinsics,
        board_points: ArrayLike,
        views: Sequence[Detection],
        poses: ArrayLike,
        rms: float,
        fixed: Sequence[str] = (),
        points_std: ArrayLike = 0.0
    ) -> CalibrateCameraResult:
    """
    Bundle adjustment of a single camera.
    Refines board points and fixes fx / fy with any distortion model.

    Args:
        intrinsics: Starting intrinsics
        poses: Starting board poses (one per view)
        rms: RMS of the starting point (px), which gives the noise
        fixed: Parameters to skip estimation for
        points_std: Standard dev of the board's points (scalar or one per axis, 0 = exact)
    """
    fixed = fixed_intrinsics(fixed, intrinsics.distortion_model)

    try:
        ba, observed, visible = _fit_views(
            intrinsics=[intrinsics],
            board_points=np.asarray(board_points),
            views=[views],
            poses=[poses],
            rms=rms,
            fixed=fixed,
            points_std=np.broadcast_to(np.asarray(points_std, dtype=np.float64), 3)
        )
    except np.linalg.LinAlgError as e:
        return CalibrateCameraResult(success=False, error_message=f"The bundle adjustment did not converge ({e}).")

    names = ['f', 'f', 'cx', 'cy', *dist_coeffs_names(intrinsics.distortion_model)]

    cov = ba.get('covariance_intrinsics')
    if cov is None and fixed >= set(names):
        cov = np.eye(len(names))[None] * Intrinsics.placeholder_variance    # Nothing to estimate

    K, D, poses, points = (
        np.asarray(ba[k], dtype=np.float64)
            for k in ('K_opt', 'D_opt', 'object_poses_opt', 'object_points_opt')
    )

    if cov is None or not all(np.isfinite(a).all() for a in (K, D, poses, cov)):
        return CalibrateCameraResult(success=False, error_message="The bundle adjustment did not converge.")

    reprojected = project_object_to_views(
        object_points=points,
        T_w2c=np.eye(4)[None],
        T_o2w=poses,
        K=K,
        D=D,
        distortion_model=intrinsics.distortion_model
    )

    sq = np.sum((observed - np.asarray(reprojected))[0] ** 2, axis=-1) * visible[0]

    if not np.isfinite(sq).all():   # (board behind the camera)
        return CalibrateCameraResult(success=False, error_message="The bundle adjustment did not converge.")

    return CalibrateCameraResult(
        success=True,
        intrinsics=Intrinsics(K[0], D[0], intrinsics.image_size, intrinsics.distortion_model, cov[0]),
        poses=poses,
        board_points=points,
        rms_euclidean=float(np.sqrt(sq.sum() / visible.sum())),
        rms_per_view=np.sqrt(sq.sum(axis=1) / visible[0].sum(axis=1))
    )


FOCAL_STD_MARGIN = 5.0  # Safety factor on the std dev of f (it does not include systematic errors, like a bent board)
MAX_FOCAL_GAIN = 1.02   # Warn about the lens specs if other focals divide the reprojection error by this or more


def holds_focal(
        intrinsics: Intrinsics,
        board_points: np.ndarray,
        views: Sequence[Detection],
        profile: 'Profile',
        points_std: ArrayLike = 0.0
    ) -> bool:
    """
    Decide whether to keep the focal length given by lens specs instead of estimating it from the views.

    If the uncertainty is larger than the tolerance of the specs ('lens_tolerance' in the profiles),
    the specs are more reliable and the focal length is held.

    Args:
        intrinsics: Intrinsics (with the focal length from the lens specs)
        board_points: Board points (N, 3)
        views: Detections of the board by this camera
        points_std: Std dev of the board points (scalar or one per axis, 0 = exact)

    Returns:
        True to hold the focal length. Always False without lens specs or without a tolerance
    """
    tolerance = profile.multiview.lens_tolerance / 100

    if not tolerance > 0 or None in (intrinsics.metadata.get('lens_focal'), intrinsics.metadata.get('pixel_pitch')):
        return False

    poses, rms = solve_poses(intrinsics, board_points, views)
    solved = np.isfinite(rms)
    if not solved.any():
        return True

    free = refine_camera(
        intrinsics=intrinsics,
        board_points=board_points,
        views=[view for view, ok in zip(views, solved) if ok],
        poses=poses[solved],
        rms=float(np.sqrt(np.mean(rms[solved] ** 2))),
        fixed=fixed_intrinsics(profile.fixed.monocular, intrinsics.distortion_model) | {'pixel_ratio'},
        points_std=points_std
    )
    if not free.success:
        return True

    f_std = free.intrinsics.std_err[0] / free.intrinsics.fx
    return not FOCAL_STD_MARGIN * f_std <= tolerance


def check_focals(
        intrinsics: Sequence[Intrinsics],
        board_points: np.ndarray,
        views: Sequence[Sequence[Detection]],
        poses: Sequence[np.ndarray],
        tolerance: float = 0.0
    ) -> Tuple[float, float]:
    """
    Checks focal lengths against the views to detect wrong lens specs:
    The cameras are tested together. Focal lengths are multiplied, from 0.5 to 2.
    For each factor, board poses are refined and the reprojection error measured

    Args:
        intrinsics: Intrinsics of each camera, with the focal lengths to check
        board_points: Board points (N, 3)
        views: Detections of the board, for each camera
        poses: Board poses in these views (V, 4, 4), for each camera
        tolerance: Expected error on the given focal lengths (0.02 = 2%)

    Returns:
        scale: The factor with the lowest error (1.0 = the given focal lengths)
        gain: How much lower the error is at this factor
    """

    scales = np.geomspace(0.5, 2.0, 41)
    near = np.abs(np.log(scales)) <= np.log1p(tolerance) + 1e-9

    curves = []
    for intr, cam_views, T in zip(intrinsics, views, poses):
        if not len(cam_views):
            continue

        uv = np.stack([v.image_points for v in cam_views]).astype(np.float64)
        norm = np.asarray(undistort_to_norm(uv, intr.K, intr.D, intr.distortion_model))

        # With f * s, a board s times further away has the same size in the image so we start from there
        T = np.tile(T, (len(scales), 1, 1, 1))
        T[..., 2, 3] *= scales[:, None]

        curves.append(refine_poses(
            T_o2c=T,
            object_points=board_points,
            points_norm=norm / scales[:, None, None, None],
            focal=np.diag(intr.K)[:2] * scales[:, None, None]
        )[1])

    curves = np.concatenate(curves, axis=1)     # (scales, views)
    curves = curves[:, np.isfinite(curves).all(axis=0)]
    if not curves.size:
        return 1.0, 1.0

    # Errors < 0.02 px count as 0.02 px
    error = np.exp(np.mean(np.log(np.maximum(curves, 0.02)), axis=1))
    best = int(np.argmin(error))

    return float(scales[best]), float(error[near].min() / error[best])


def refine_board(
        intrinsics: Sequence[Intrinsics],
        board: 'ChessBoard',
        views: Sequence[Sequence[Detection]],
        profile: 'Profile'
    ) -> Optional[np.ndarray]:
    """
    Board points from several solved cameras' views (cameras not linked).

    Args:
        intrinsics: Each camera's intrinsics
        views: Each camera's views

    Returns:
        (N, 3) points, or None if the profile doesn't ask for it, they can't be solved, or are not clearly better
    """

    tolerance = profile.board.tolerance
    flatness = profile.board.flatness
    points_std = np.array([tolerance, tolerance, flatness]) / 100 * board.square_length

    if not profile.board.across_cameras or len(intrinsics) < 2 or not points_std.any():
        return None

    model = intrinsics[0].distortion_model
    if any(i.distortion_model != model for i in intrinsics):
        return None

    board_points = np.asarray(board.object_points, dtype=np.float64)

    # Starting poses (omitting wrong corners, and views PnP can't solve)
    kept = []
    poses = []
    for intr, cam_views in zip(intrinsics, views):
        cam_views, _ = drop_outliers(intr, board_points, cam_views)
        cam_poses, cam_rms = solve_poses(intr, board_points, cam_views)
        solved = np.isfinite(cam_rms)

        kept.append([view for view, ok in zip(cam_views, solved) if ok])
        poses.append(cam_poses[solved])

    if sum(len(k) > 0 for k in kept) < 2:
        return None

    fixed = fixed_intrinsics(profile.fixed.monocular, model) | {'pixel_ratio'}
    held = [
        c for c, (intr, cam_views) in enumerate(zip(intrinsics, kept))
            if holds_focal(intr, board_points, cam_views, profile, points_std)
    ]
    if held:
        fixed |= {'f'}

    rms = float(np.median([i.rms for i in intrinsics]))     # gives the noise
    try:
        rigid = _fit_views(intrinsics, board_points, kept, poses, rms, fixed, np.zeros(3))[0]
        free = _fit_views(intrinsics, board_points, kept, poses, rms, fixed, points_std)[0]
    except np.linalg.LinAlgError:
        logger.warning("[refine_board] Did not converge: board unchanged.")
        return None

    points = np.asarray(free['object_points_opt'], dtype=np.float64)
    if not (np.isfinite(points).all() and np.isfinite([rigid['rms'], free['rms']]).all()):
        return None

    # Need to keep nominal board size (bigger board further away looks the same)
    points = normalize_board(points, board_points, level=points_std[2] > 0)[0]

    rms, rms_given = float(free['rms']), float(rigid['rms'])
    better = rms < MAX_RMS_BOARD * rms_given

    logger.info(f"[refine_board] {rms_given:.3f} -> {rms:.3f} px{'' if better else ': board unchanged'}.")

    if len(held) > 1:
        scale, gain = check_focals(
            intrinsics=[intrinsics[c] for c in held],
            board_points=points if better else board_points,
            views=[kept[c] for c in held],
            poses=[poses[c] for c in held],
            tolerance=3 * profile.multiview.lens_tolerance / 100
        )
        if gain > MAX_FOCAL_GAIN:
            logger.warning(f"[refine_board] Lens specs look wrong: f {100 * (scale - 1):+.0f}% fits better.")

    return points if better else None


def calibrate_camera(
        intrinsics: Intrinsics,
        board_points: ArrayLike,
        views: Sequence[Detection],
        fixed: Sequence[str] = ()
    ) -> CalibrateCameraResult:
    """
    A convenience wrapper for OpenCV's camera calibration functions.

    Args:
        intrinsics: Optional starting intrinsics (only image size and distortion model are used).
        board_points: Points of the board (N, 3)
        views: Detections of the board
        fixed: Parameters to skip estimation for (focal length and pixel ratio: only with a guess).
               Note: OpenCV fixes cx and cy together, and tangential coefficients at 0
    """

    d_model = intrinsics.distortion_model
    img_wh = intrinsics.image_size

    K, D = (intrinsics.K, intrinsics.D) if intrinsics.is_set else (None, None)

    fixed = fixed_intrinsics(fixed, d_model)

    # OpenCV can't fix these
    ignored = set()
    if K is None:
        ignored |= fixed & {'pixel_ratio', 'f'}
    if d_model == 'fisheye':
        ignored |= fixed & {'pixel_ratio'}
        if 'cx' not in fixed:
            ignored |= fixed & {'cy'}

    if ignored:
        reason = 'without starting intrinsics' if K is None else 'with the fisheye model'
        warnings.warn(f"OpenCV can't fix {', '.join(sorted(ignored))} {reason}: will be estimated.")
        fixed -= ignored

    # Build calibration flags
    calib_flags = 0
    if K is not None:
        calib_flags |= cv2.CALIB_USE_INTRINSIC_GUESS
    if d_model == 'none':
        calib_flags |= (cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 |
                        cv2.CALIB_FIX_K4 | cv2.CALIB_FIX_K5 | cv2.CALIB_FIX_K6 |
                        cv2.CALIB_FIX_TANGENT_DIST)
    elif d_model == 'simple':
        calib_flags |= (cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_K4 | cv2.CALIB_FIX_K5 | cv2.CALIB_FIX_K6)
    elif d_model in ('rational', 'thinprism', 'tilted'):
        calib_flags |= cv2.CALIB_RATIONAL_MODEL
        if d_model in ('thinprism', 'tilted'):
            calib_flags |= cv2.CALIB_THIN_PRISM_MODEL
        if d_model == 'tilted':
            calib_flags |= cv2.CALIB_TILTED_MODEL

    if d_model != 'fisheye':
        fix_flags = {
            'pixel_ratio': cv2.CALIB_FIX_ASPECT_RATIO, 'f': cv2.CALIB_FIX_FOCAL_LENGTH, 'cx': cv2.CALIB_FIX_PRINCIPAL_POINT,
            'k1': cv2.CALIB_FIX_K1, 'k2': cv2.CALIB_FIX_K2, 'k3': cv2.CALIB_FIX_K3,
            'k4': cv2.CALIB_FIX_K4, 'k5': cv2.CALIB_FIX_K5, 'k6': cv2.CALIB_FIX_K6,
            'p1': cv2.CALIB_FIX_TANGENT_DIST, 's1': cv2.CALIB_FIX_S1_S2_S3_S4, 'tx': cv2.CALIB_FIX_TAUX_TAUY
        }
        for name in fixed & fix_flags.keys():
            calib_flags |= fix_flags[name]

    try:
        # calibrateCamera only takes float32
        board_points = np.asarray(board_points, dtype=np.float32)

        obj_pts_stack = []
        img_pts_stack = []

        for view in views:
            obj, img = view.get_correspondences(board_points)
            obj_pts_stack.append(obj)
            img_pts_stack.append(np.asarray(img, dtype=np.float32).reshape(-1, 1, 2))

        if d_model == 'fisheye':
            # cv2.fisheye has no aspect ratio flag and no std devs
            flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW

            if K is not None:
                flags |= cv2.fisheye.CALIB_USE_INTRINSIC_GUESS

            fix_flags = {
                'f': cv2.fisheye.CALIB_FIX_FOCAL_LENGTH, 'cx': cv2.fisheye.CALIB_FIX_PRINCIPAL_POINT,
                'k1': cv2.fisheye.CALIB_FIX_K1, 'k2': cv2.fisheye.CALIB_FIX_K2,
                'k3': cv2.fisheye.CALIB_FIX_K3, 'k4': cv2.fisheye.CALIB_FIX_K4
            }
            for name in fixed & fix_flags.keys():
                flags |= fix_flags[name]

            _, K_new, D_new, rvecs, tvecs = cv2.fisheye.calibrate(
                objectPoints=[o.reshape(-1, 1, 3).astype(np.float64) for o in obj_pts_stack],
                imagePoints=[i.astype(np.float64) for i in img_pts_stack],
                image_size=tuple(int(v) for v in img_wh),
                K=K.copy() if K is not None else None,
                D=D.reshape(4, 1).copy() if D is not None else None,
                flags=flags,
                criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-10)
            )

            std_intr = None

            errors = []
            for obj, img, r, t in zip(obj_pts_stack, img_pts_stack, rvecs, tvecs):
                T = compose_transform_matrix(np.asarray(r.ravel()), np.asarray(t.ravel()))

                reproj = project_full(
                    points_world=np.asarray(obj, dtype=np.float64),
                    T_w2c=T,
                    K=np.asarray(K_new),
                    D=np.asarray(D_new.ravel()),
                    distortion_model='fisheye'
                    )

                errors.append(np.linalg.norm(np.asarray(reproj) - img.reshape(-1, 2), axis=-1))

            rms_per_view = np.array([np.sqrt(np.mean(e ** 2)) for e in errors])
            rms = np.sqrt(np.mean(np.concatenate(errors) ** 2))

        else:
            # Without a guess OpenCV refuses boards that are not exactly flat so we give it a flat guess
            if K is None and board_points[:, 2].any():
                flat = [np.array(o * (1, 1, 0), dtype=np.float32) for o in obj_pts_stack]

                K = cv2.calibrateCamera(
                    objectPoints=flat,
                    imagePoints=img_pts_stack,
                    imageSize=img_wh,
                    cameraMatrix=None,
                    distCoeffs=None,
                    flags=calib_flags
                )[1]

                D = np.zeros(len(dist_coeffs_names(d_model)))

                calib_flags |= cv2.CALIB_USE_INTRINSIC_GUESS

            (rms, K_new, D_new, rvecs, tvecs,
             std_intr, _, rms_per_view) = cv2.calibrateCameraExtended(
                objectPoints=obj_pts_stack,
                imagePoints=img_pts_stack,
                imageSize=img_wh,
                cameraMatrix=K.copy() if K is not None else None,
                distCoeffs=D.copy() if D is not None else None,
                flags=calib_flags,
                criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-10)
            )

        # OpenCV's output shapes can vary
        D_new = np.asarray(D_new, dtype=np.float64).ravel()
        if d_model != 'fisheye':
            D_new = D_new[:len(dist_coeffs_names(d_model))]

        std_intr = np.asarray(std_intr, dtype=np.float64).ravel() if std_intr is not None else None

        # Check for invalid results
        invalid_vals = not (np.isfinite(K_new).all() and np.isfinite(D_new).all())
        negative_K_vals = (K_new < 0).any()
        invalid_central_point = (K_new[:2, 2] >= np.array(img_wh)).any()  # TODO: This can be legit if roi is a crop

        if invalid_vals or negative_K_vals or invalid_central_point:
            return CalibrateCameraResult(
                success=False, error_message="Calibration resulted in an invalid camera matrix.")

        # Sanity check of the distortion: on failure, solved again with fewer terms
        reason = implausible_reason(
            K=K_new,
            D=D_new,
            image_size_wh=img_wh,
            distortion_model=d_model,
            observed=np.concatenate([i.reshape(-1, 2) for i in img_pts_stack])
        )

        if reason:
            # Terms dropped one group after the other (each group: once all of it is fixed)
            drop = ((('k3', 'k4'), ('k2',), ('k1',)) if d_model == 'fisheye' else
                    (('k4', 'k5', 'k6'), ('s1', 's2', 's3', 's4', 'tx', 'ty'), ('k3',), ('k2',), ('p1', 'p2'), ('k1',)))
            coeffs = set(dist_coeffs_names(d_model))
            for group in drop:
                group = set(group) & coeffs
                if group and not group <= fixed:
                    return calibrate_camera(intrinsics, board_points, views, fixed=fixed | group)

            return CalibrateCameraResult(
                success=False,
                error_message=f"Calibration resulted in invalid distortion: {reason}. Values: {D_new.round(4)}"
            )

        # looks like some OpenCV versions return std vectors of a different size? idk
        covariance = None

        if std_intr is not None:
            nb_intr_coeffs = 4 + len(D_new)  # 4 K coeffs + number of D coeffs
            std_clean = np.zeros(nb_intr_coeffs, dtype=np.float64)
            std_clean[:min(len(std_intr), nb_intr_coeffs)] = std_intr[:min(len(std_intr), nb_intr_coeffs)]

            # Not estimated (OpenCV says 0)
            names = ['f', 'f', 'cx', 'cy'] + dist_coeffs_names(d_model)
            std_clean[[n in fixed for n in names]] = np.sqrt(Intrinsics.placeholder_variance)

            covariance = intrinsics_covariance_from_opencv(std_clean, K_new)

        # Package results
        rvecs_xp = np.asarray([r.squeeze() for r in rvecs])
        tvecs_xp = np.asarray([t.squeeze() for t in tvecs])

        poses_stack = compose_transform_matrix(rvecs_xp, tvecs_xp)

        return CalibrateCameraResult(
            success=True,
            intrinsics=Intrinsics(K_new, D_new, img_wh, d_model, covariance),
            poses=poses_stack,
            board_points=board_points,
            rms_euclidean=float(rms),
            rms_per_view=np.asarray(rms_per_view, dtype=np.float64).ravel()
        )

    except cv2.error as e:
        error_msg = f"OpenCV Error in calibrateCamera: {e}"
        # logger.warning(error_msg)
        return CalibrateCameraResult(success=False, error_message=error_msg)