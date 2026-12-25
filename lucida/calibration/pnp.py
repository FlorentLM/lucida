import cv2
from dataclasses import replace
import numpy as np
from typing import TYPE_CHECKING, Tuple, Optional, Literal, Union, Sequence, List
from numpy.typing import ArrayLike
from lucida.geometry import (project_full, reprojection_metrics, compose_transform_matrix, undistort_points, are_collinear,
                             mirror_transform, quaternion_distance, quaternion_from_matrix)

if TYPE_CHECKING:
    from lucida.core.commons import DistortionModel
    from lucida.core.intrinsics import Intrinsics
    from lucida.calibration.detectors import Detection


# Views whose poses are tried as the common one (for speed)
MAX_REFERENCES = 50


def _in_front(points3d, rvec, tvec) -> bool:
    """
    Whether the median depth of the points is positive.
    (PnP solutions behind the camera are mirrors)
    Fastest version I think
    """
    R = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))[0]
    depths = np.sort(points3d.reshape(-1, 3) @ R[2] + float(np.ravel(tvec)[2]))

    n = len(depths)
    return bool((depths[n // 2] if n % 2 else 0.5 * (depths[n // 2 - 1] + depths[n // 2])) > 0)


def pose_alternatives(T_o2c: np.ndarray, turns: np.ndarray) -> np.ndarray:
    """
    The poses in which a flat board has (nearly) the same image: turned in its plane, and mirrored (planar PnP ambiguity).

    Args:
        T_o2c: Board poses (V, 4, 4)
        turns: Turns of the board that look the same (R, 4, 4)

    Returns:
        Alternatives (2 * R, V, 4, 4): for each turn, the pose then its mirror
    """

    both = np.stack([T_o2c, mirror_transform(T_o2c)])
    return (both @ turns[:, None, None]).reshape(-1, *T_o2c.shape)


def agreeing_alternatives(alternatives: np.ndarray, nb_references: int = 2, tolerance: float = 0.0) -> np.ndarray:
    """
    Which alternative of each view makes all the views agree (on the rotation of the board, or of a camera).

    Args:
        alternatives: What each view says for each of its alternatives (K, V, 4, 4) (first is the current one)
        nb_references: The common rotation is one of the views' first nb_references alternatives
        tolerance: Keep the current ones if they all agree within this angle (radians)

    Returns:
        Index of the alternative for each view (V,)
    """

    q = quaternion_from_matrix(alternatives)
    references = q[:nb_references, ::1 + (q.shape[1] - 1) // MAX_REFERENCES]

    # Angles to each reference (K, V, nb_references * views)
    angles = quaternion_distance(q[:, :, None], references.reshape(-1, 4)).reshape(*q.shape[:2], -1)

    if (angles[0, :, :references.shape[1]] <= tolerance).all():
        return np.zeros(q.shape[1], dtype=int)

    ref = np.argmin(angles.min(axis=0).sum(axis=0))
    return np.argmin(angles[:, :, ref], axis=0)


def pnp_pose(
        points3d: np.ndarray,
        points2d: np.ndarray,
        K: np.ndarray,
        D: Optional[np.ndarray],
        refine: Optional[Literal['LM', 'VVS']] = None,
        always_ambiguity: bool = False
    ) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """
    The board's pose from its points (no outlier rejection, polynomial distortion models only).
    Returns the first pose in front of the camera.

    Args:
        points3d, points2d: (N, 3) and (N, 2), N >= 4
        refine: Refine the pose found with LM or VVS
        always_ambiguity: Return ambiguity for bent boards instead of NaN. Slightly slower.

    Returns:
        (rvec, tvec, ambiguity), or None. Ambiguity = 0 for a 3D object (no flip), nan on a slightly bent board unless always_ambiguity
    """
    height = np.abs(points3d[:, 2]).max()
    size = np.ptp(points3d[:, :2], axis=0).max()

    is_flat = height == 0
    is_bent = 0 < height < 0.05 * size      # e.g. a board's refined points (more = it's a 3D object)

    def ippe_candidates(points):
        """
        The two poses IPPE finds (the board and its flip), in front of the camera, best first
        [(error, rvec, tvec), ...]
        """
        try:
            nb_solutions, rvecs, tvecs, errors = cv2.solvePnPGeneric(points, points2d, K, D, flags=cv2.SOLVEPNP_IPPE)
        except cv2.error:
            return []

        if nb_solutions == 0:
            return []

        candidates = []
        for rvec, tvec, error in zip(rvecs, tvecs, errors):
            if _in_front(points, rvec, tvec):
                candidates.append((float(error[0]), rvec, tvec))

        candidates.sort(key=lambda candidate: candidate[0])
        return candidates

    def refined(rvec, tvec):
        """refine if asked"""
        if refine is None or refine.lower() == 'none':
            return rvec, tvec
        method = {'lm': cv2.solvePnPRefineLM, 'vvs': cv2.solvePnPRefineVVS}[refine.lower()]
        try:
            return method(points3d, points2d, K, D, rvec, tvec)
        except cv2.error:
            return rvec, tvec

    def ambiguity_of(candidates):
        """Error of the best pose / error of the flip: ~1 when ambiguous."""

        if len(candidates) < 2:
            return 0.0

        best_error = candidates[0][0]
        flip_error = candidates[1][0]
        if flip_error == 0:
            return 1.0

        return best_error / flip_error

    if is_flat:
        candidates = ippe_candidates(points3d)
        if candidates:
            _, rvec, tvec = candidates[0]
            rvec, tvec = refined(rvec, tvec)
            return rvec, tvec, ambiguity_of(candidates)

    if is_bent and always_ambiguity:
        flattened = points3d * (1.0, 1.0, 0.0)
        ambiguity = ambiguity_of(ippe_candidates(flattened))
    elif not is_flat and not is_bent:
        ambiguity = 0.0         # a 3D object has no flip
    else:
        ambiguity = np.nan      # not computed

    for method in (cv2.SOLVEPNP_SQPNP, cv2.SOLVEPNP_ITERATIVE):
        try:
            nb_solutions, rvecs, tvecs, _ = cv2.solvePnPGeneric(points3d, points2d, K, D, flags=method)
        except cv2.error:
            continue

        for rvec, tvec in zip(rvecs[:nb_solutions], tvecs[:nb_solutions]):
            if _in_front(points3d, rvec, tvec):
                rvec, tvec = refined(rvec, tvec)
                return rvec, tvec, ambiguity

    return None


def solve_pnp(
        points3d: ArrayLike,
        points2d: ArrayLike,
        K: ArrayLike,
        D: Optional[ArrayLike],
        refine_method: Optional[Literal['VVS', 'LM', 'none']] = None,
        reject_outliers: bool = True,
        distortion_model: Union['DistortionModel', str] = 'standard',
        always_ambiguity: bool = False,
        collinearity_tolerance: float = 0.2
    ) -> Tuple[bool, Optional[np.ndarray], Optional[dict]]:
    """
    The board's pose from its points (pnp_pose), with any distortion model and without the points too far off.

    Args:
        points3d, points2d: (N, 3) and (N, 2), or (1, N, 3) and (1, N, 2)
        refine_method: Refine the pose with LM or VVS
        reject_outliers: Points that reproject further than 5 px and 5x the median are excluded and the pose solved
                         again, up to 3 times (keeps at least half the points)
        always_ambiguity: Return ambiguity for bent boards instead of NaN. Slightly slower.
        collinearity_tolerance: Fails if the 3D points are this close to a line

    Returns:
        (success, 4x4 pose matrix, inliers metrics: reprojection metrics, 'inliers' mask, 'nb_outliers', 'ambiguity')
    """

    points3d = np.asarray(points3d, dtype=np.float64)
    points2d = np.asarray(points2d, dtype=np.float64)

    K = np.asarray(K, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64) if D is not None else np.zeros(4)

    if points3d.shape[-1] != 3 or points3d.ndim not in (2, 3) or points2d.shape[-1] != 2 or points2d.ndim not in (2, 3):
        raise ValueError(
            f"Points must be (N, 3) and (N, 2), or (1, N, 3) and (1, N, 2): got {points3d.shape} and {points2d.shape}."
        )

    if K.shape != (3, 3):
        raise ValueError(f"Camera matrix must be (3, 3), got {K.shape}.")

    points3d = points3d.reshape(-1, 3)
    points2d = points2d.reshape(-1, 2)

    if len(points3d) != len(points2d):
        raise ValueError(f"{len(points3d)} object points but {len(points2d)} image points.")

    if len(points3d) < 4 or are_collinear(points3d, collinearity_tolerance):
        return False, None, None

    # OpenCV's PnP only takes polynomial models: a fisheye's points are undistorted first
    usable = np.ones(len(points3d), dtype=bool)
    obj, img, D_pnp, model = points3d, points2d, D, distortion_model

    if distortion_model == 'fisheye':
        img = np.asarray(undistort_points(points2d, K, D, 'fisheye'), dtype=np.float64)
        usable = np.isfinite(img).all(axis=1)
        if usable.sum() < 4:
            return False, None, None

        obj, img, D_pnp, model = points3d[usable], img[usable], np.zeros(5), 'standard'

    solution = pnp_pose(
        points3d=obj,
        points2d=img,
        K=K,
        D=D_pnp,
        refine=refine_method,
        always_ambiguity=always_ambiguity
    )
    if solution is None:
        return False, None, None
    rvec, tvec, ambiguity = solution

    # Points too far off are excluded, and pose solved again
    inliers = np.ones(len(obj), dtype=bool)
    min_inliers = max(4, int(np.ceil(0.5 * len(obj))))

    for _ in range(3 if reject_outliers else 0):

        # (NaN for points that don't project)
        T = compose_transform_matrix(rvec.squeeze(), tvec.squeeze())
        proj = project_full(points_world=obj, T_w2c=T, K=K, D=D_pnp, distortion_model=model)
        errors = np.linalg.norm(np.asarray(proj) - img, axis=-1)

        reference = errors[inliers & np.isfinite(errors)]
        if reference.size == 0:
            break

        new_inliers = errors <= max(5.0, 5.0 * float(np.median(reference)))
        if new_inliers.sum() < min_inliers or np.array_equal(new_inliers, inliers):
            break

        solution = pnp_pose(
            points3d=obj[new_inliers],
            points2d=img[new_inliers],
            K=K,
            D=D_pnp,
            refine=refine_method,
            always_ambiguity=always_ambiguity
        )
        if solution is None:
            break

        rvec, tvec, ambiguity = solution
        inliers = new_inliers

    inliers_all = np.zeros(len(points3d), dtype=bool)
    inliers_all[usable] = inliers

    T = compose_transform_matrix(rvec.squeeze(), tvec.squeeze())
    reprojected = project_full(
        points_world=points3d[inliers_all],
        T_w2c=T,
        K=K,
        D=D,
        distortion_model=distortion_model
    )

    metrics = reprojection_metrics(
        points_observed=points2d[inliers_all],
        points_reprojected=reprojected
    )
    metrics['inliers'] = inliers_all
    metrics['nb_outliers'] = int(len(points3d) - inliers_all.sum())
    metrics['ambiguity'] = ambiguity

    return True, T, metrics


def solve_poses(
        intrinsics: 'Intrinsics',
        board_points: np.ndarray,
        views: Sequence['Detection'],
        reject_outliers: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
    """
    The board's pose in views of a camera with known intrinsics (i.e. pnp on each view separately).

    Returns:
        (N, 4, 4) pose matrices and (N,) RMS (px), NaN for the views that can't be solved
    """

    poses = np.full((len(views), 4, 4), np.nan)
    rms = np.full(len(views), np.nan)

    for i, view in enumerate(views):
        obj, img = view.get_correspondences(board_points)

        ok, T, metrics = solve_pnp(
            points3d=obj,
            points2d=img,
            K=intrinsics.K,
            D=intrinsics.D,
            refine_method='VVS',
            reject_outliers=reject_outliers,
            distortion_model=intrinsics.distortion_model
        )
        if ok:
            poses[i], rms[i] = T, metrics['rms_euclidean']

    return poses, rms


def homography_rms(intrinsics: 'Intrinsics', board_points: np.ndarray, views: Sequence['Detection']) -> float:
    """
    RMS (px) of a homography per view once undistorted (i.e. how well a board can fit no matter the focal length).
    """
    board_points = np.asarray(board_points, dtype=np.float64)
    points = np.concatenate([view.image_points for view in views])
    points = np.asarray(undistort_points(points, intrinsics.K, intrinsics.D, intrinsics.distortion_model), dtype=np.float64)

    sq = []

    for img in points.reshape(len(views), -1, 2):
        ok = np.isfinite(img).all(axis=1)
        obj, img = board_points[ok, :2], img[ok]

        H = cv2.findHomography(obj, img)[0] if len(obj) > 4 else None
        if H is not None:
            sq.append(np.sum((cv2.perspectiveTransform(obj[None], H)[0] - img) ** 2, axis=-1))

    return float(np.sqrt(np.mean(np.concatenate(sq)))) if sq else np.nan


def drop_outliers(
        intrinsics: 'Intrinsics',
        board_points: np.ndarray,
        views: Sequence['Detection']
    ) -> Tuple[List['Detection'], int]:
    """
    Views of a camera with known intrinsics, without the wonrg corners

    Returns:
        The views without wrong corners, and number of corners dropped
    """

    kept, dropped = [], 0

    for view in views:
        ok, T, metrics = solve_pnp(
            *view.get_correspondences(board_points),
            K=intrinsics.K,
            D=intrinsics.D,
            refine_method='VVS',
            distortion_model=intrinsics.distortion_model
        )

        if ok and metrics['nb_outliers']:

            reprojected = project_full(
                points_world=np.asarray(board_points, dtype=np.float64),
                T_w2c=T,
                K=np.asarray(intrinsics.K, dtype=np.float64),
                D=np.asarray(intrinsics.D, dtype=np.float64),
                distortion_model=intrinsics.distortion_model
            )
            errors = np.linalg.norm(np.asarray(reprojected) - view.image_points, axis=-1)

            # (not the points of a fisheye, PnP can't use)
            median = np.median(errors[view.detected_ids[metrics['inliers']]])
            far = errors > max(5.0, 5.0 * median)

            if far.any():
                points = np.array(view.image_points)
                points[far] = np.nan
                view = replace(view, image_points=points)
                dropped += int(far.sum())

        kept.append(view)

    return kept, dropped
