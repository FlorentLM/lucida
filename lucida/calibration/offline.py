import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from lucida import CameraRig, CameraModel, Extrinsics, Intrinsics
from lucida.calibration.boards import ChessBoard, CharucoBoard
from lucida.calibration.handeye import HandEyeCalibrationTool
from lucida.calibration.monocular import MonocularCalibrationTool
from lucida.calibration.intrinsics import refine_board
from lucida.calibration.multiview import MultiviewCalibrationTool
from lucida.calibration.profiles import Profile
from lucida.calibration.sync import find_offsets, shift_tracks
from lucida.utils import (
    MultiVideoCapture, find_images, is_images, match_strings, probe_video, source_name, split_images
)
from lucida.utils.general import VIDEO_EXTS

logger = logging.getLogger(__name__)

Board = Union[ChessBoard, CharucoBoard]


ENOUGH_SAMPLES = 50         # good enough if videos shorter than the profile's [multiview] min_samples


def resolve_path(work_dir: Union[str, Path], ref: Union[str, Path]) -> Path:
    """Resolves a reference path (e.g. from rig.metadata['board']) against 'work_dir' if it's relative."""
    p = Path(ref)
    return p if p.is_absolute() else Path(work_dir) / p


def ref_for(path: Union[str, Path], work_dir: Union[str, Path]) -> str:
    """
    Inverse of resolve_path: a reference string for 'path', relative to work_dir if possible.
    """
    path = Path(path).resolve()
    work_dir = Path(work_dir).resolve()
    try:
        return str(path.relative_to(work_dir))
    except ValueError:
        return str(path)


def find_videos(videos: Union[str, Path, Sequence[Union[str, Path]]]) -> List[Path]:
    """
    Resolves input into a list of video paths, or images. A directory
    is searched (preferring its 'calibration' subfolder if present) for videos first.
    """
    if not isinstance(videos, (str, Path)) and isinstance(videos, Sequence):
        return [Path(p) for p in videos if Path(p).suffix.lower() in VIDEO_EXTS or is_images(p)]

    p = Path(videos)
    if p.is_file():
        return [p]

    if p.is_dir():
        calib_dir = p / 'calibration'

        for search_dir in (calib_dir, p):
            if search_dir.is_dir():
                paths = sorted(f for f in search_dir.glob('*') if f != calib_dir and f.name[0] != '.')

                found = [f for f in paths if f.suffix.lower() in VIDEO_EXTS]
                if found:
                    return found

                folders = [f for f in paths if f.is_dir() and find_images(f)]
                if len(find_images(search_dir)) > sum(len(find_images(f)) for f in folders):
                    folders = split_images(search_dir)

                if folders:
                    return folders
        return []

    raise FileNotFoundError(f"Could not resolve video path: {videos}")


def match_videos(
        cameras: Union['CameraRig', Sequence['CameraModel'], Sequence[str]],
        videos: Union[str, Path, Sequence[Union[str, Path]]]
    ) -> Dict[str, Path]:
    """
    Fuzzy matches camera names to video file paths.
    """

    if isinstance(cameras, CameraRig):
        names = list(cameras.names)
    elif isinstance(cameras, Sequence) and len(cameras) > 0 and isinstance(cameras[0], CameraModel):
        names = [c.name for c in cameras]
    else:
        names = [str(c) for c in cameras]

    video_paths = find_videos(videos)
    video_map = {source_name(p): p for p in video_paths}

    if not names or not video_map:
        return {}

    stems = match_strings(names, list(video_map.keys()))
    mapping = {cam: video_map[stem] for cam, stem in stems.items()}

    for cam, path in mapping.items():
        logger.info(f"Camera '{cam}' matched to '{path.name}'")

    return mapping


def strip_common(strings: Sequence[str], strip_numbers: bool = False) -> List[str]:
    """
    Removes the longest common prefix/suffix from a list of strings. If strip_numbers,
    also strips a leading 'N_' or trailing '_N' (only if that keeps the names unique).
    """

    if not strings:
        return []
    if len(strings) == 1:
        return [strings[0]]

    prefix = os.path.commonprefix(strings)
    suffix = os.path.commonprefix([s[::-1] for s in strings])[::-1]
    names = [s[len(prefix):len(s) - len(suffix)] or s for s in strings]

    if strip_numbers:
        candidates = [re.sub(r'(^\d+_|_\d+$)', '', n) for n in names]
        if len(set(candidates)) == len(strings):
            return candidates

    return names


def resolve_work_dir(path: Union[str, Path]) -> Tuple[Path, Path]:
    """
    Resolves 'path' (a videos folder, or a rig TOML file) to (work_dir, rig_file).
    A folder's 'calibration' subfolder is preferred over the folder itself, if it exists.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f'Could not resolve path: {p}')

    if p.is_file():
        return p.parent, p

    calib_dir = p / 'calibration'
    work_dir = calib_dir if calib_dir.is_dir() else p
    return work_dir, work_dir / 'camera_rig.toml'  # TODO: try all tomls instead of hardcoding the name


def build_rig(names: Sequence[str], intrinsics: Union['Intrinsics', Dict[str, 'Intrinsics']]) -> 'CameraRig':
    """
    Builds a fresh uncalibrated CameraRig file from passed camera per names.

    Args:
        - names: Camera names
        - intrinsics: A single Intrinsics applied to every camera, or a {name: Intrinsics} dict
                    for a rig whose cameras don't all share the same lens/sensor.
    """

    cameras = []

    for name in names:
        n = str(name)

        cam_intrinsics = (intrinsics[n] if isinstance(intrinsics, dict) else intrinsics).copy()
        cam = CameraModel(cam_intrinsics, Extrinsics(), name=n)

        cameras.append(cam)

    rig = CameraRig(cameras=cameras)
    rig.metadata['created'] = datetime.now().isoformat()
    return rig


def init_session(
        path: Union[str, Path],
        default_intrinsics: Optional['Intrinsics'] = None,
        videos: Optional[Union[str, Path, Sequence[Union[str, Path]]]] = None,
        names: Optional[Sequence[str]] = None
    ) -> Tuple['CameraRig', Path, Tuple[Path, ...], Optional[str], Optional[str]]:
    """
    Builds (or loads) a CameraRig for a folder of calibration videos, and matches each camera to its video.
    Returns: (rig, work_dir, videos_ordered, board_ref, profile_ref)
    """
    # TODO: Should the save the camera_rig file directly?

    work_dir, rig_file = resolve_work_dir(path)

    all_tomls = sorted(work_dir.glob("*.toml"))
    cam_tomls = [f for f in all_tomls if f.name != rig_file.name]  # TODO: load + identify instead

    video_paths = find_videos(videos or work_dir)
    video_stems = [source_name(v) for v in video_paths]
    video_meta = [probe_video(v) for v in video_paths]

    rig = None
    if rig_file.is_file():
        try:
            rig = CameraRig.load(rig_file)
            logger.info(f"[init_session] Loaded rig from {rig_file.name}")
        except Exception as e:
            logger.warning(f"[init_session] Failed to load {rig_file.name}: {e}")

    if rig is None and cam_tomls:
        try:
            rig = CameraRig(cameras=[CameraModel.load(f) for f in cam_tomls])
            logger.info(f"[init_session] Built rig from {len(cam_tomls)} camera TOML files")
        except Exception as e:
            logger.warning(f"[init_session] Failed to build from camera TOMLs: {e}")

    if rig is None:
        cam_names = names or strip_common(video_stems, strip_numbers=True)
        if not cam_names:
            raise ValueError(f"Nothing found at {work_dir} to build a rig from.")

        if default_intrinsics is not None:
            intrinsics = default_intrinsics
        else:
            intrinsics = {
                name: Intrinsics(image_size=(video_meta[i]['width'], video_meta[i]['height']),
                                  distortion_model='standard')
                for i, name in enumerate(cam_names)
            }
        rig = build_rig(cam_names, intrinsics)
        logger.info(f"[init_session] Generated rig with {len(cam_names)} cameras from video files")

    mapping = match_videos(rig, video_paths)
    videos_ordered = tuple(mapping[cam.name] for cam in rig)

    board_ref = rig.metadata.get('board')
    profile_ref = rig.metadata.get('profile')

    return rig, work_dir, videos_ordered, board_ref, profile_ref


def calibrate_intrinsics(
        rig: 'CameraRig',
        board: Board,
        videos: Sequence[Union[str, Path]],
        min_samples: Optional[int] = None,
        min_coverage: Optional[float] = None,
        step: int = 1,
        stabilize: int = 500,
        profile: Optional[Profile] = None,
        refine: Union[bool, str] = True,
        on_progress: Optional[Callable[[int, List[dict]], None]] = None,
) -> bool:
    """
    Runs per-camera intrinsics calibration over pre-recorded videos (or images)
    The rig is refined in place.

    Views are collected until every camera has min_samples views covering min_coverage of its image and none has
    gained coverage for 'stabilize' frames (or the videos end). Each camera is then solved once (on all its views).

    Args:
        min_samples, min_coverage: Override the profile's corresponding [monocular] settings
        refine: The detector's refine_points: True (= use default), 'edges' (default) or 'subpix', False (no refinement)
        on_progress(frame_idx, cams): if given, is called periodically with one
                                        dict per camera: {name, state ('collecting'/'covered'), coverage}.
    """
    # TODO: Maybe would be good to make sure videos order is correct

    tools = [MonocularCalibrationTool(cam, board, min_samples=min_samples, profile=profile) for cam in rig]
    detector = board.get_detector()
    if min_coverage is None:
        min_coverage = tools[0].profile.monocular.min_coverage

    covered = np.zeros(len(rig), dtype=bool)        # enough views and coverage for the solve
    best_coverage = np.zeros(len(rig))
    stale = np.zeros(len(rig), dtype=np.uint32)     # frames since the coverage last grew (by a point)

    with MultiVideoCapture(videos) as reader:
        frame_idx = 0
        try:
            while True:
                if frame_idx % step != 0:
                    if not reader.grab():
                        break
                    frame_idx += 1
                    continue
                ok, frames = reader.read()
                if not ok:
                    break

                for i, tool in enumerate(tools):
                    if frames[i] is None:
                        continue

                    detection = detector.detect(
                        frame=frames[i],
                        K=rig[i].K,
                        D=rig[i].D,
                        refine_markers=True,
                        refine_points=refine,
                        distortion_model=rig[i].distortion_model
                    )

                    if detection.valid:
                        tool.register_detection(detection)

                    stale[i] += step
                    if tool.current_coverage >= best_coverage[i] + 1.0:
                        best_coverage[i], stale[i] = tool.current_coverage, 0
                    covered[i] = tool.current_coverage >= min_coverage and tool.sample_count >= tool.min_samples

                if on_progress is not None and frame_idx > 0 and (frame_idx // step) % 10 == 0:
                    cams = [{
                        'name': rig[i].name,
                        'state': 'covered' if covered[i] else 'collecting',
                        'coverage': tools[i].current_coverage,
                    } for i in range(len(rig))]
                    on_progress(frame_idx, cams)

                # Every camera covered, and none still gaining coverage
                if covered.all() and (stale >= stabilize).all():
                    break
                frame_idx += 1
        except KeyboardInterrupt:
            logger.info("[calibrate_intrinsics] Interrupted, using samples so far.")

    ok = np.zeros(len(rig), dtype=bool)
    accepted = np.zeros(len(rig), dtype=bool)
    enough = np.array([tool.sample_count >= tool.min_samples for tool in tools])

    for i, tool in enumerate(tools):

        if enough[i]:
            # (the result can still be rejected by the plausibility guards)
            ok[i] = tool.compute_intrinsics(keep_samples=True) and rig[i].intrinsics.is_set
            accepted[i] = tool.last_result_accepted

        else:
            logger.warning(f"[calibrate_intrinsics] {rig[i].name}: only {tool.sample_count} usable views "
                           f"(needs {tool.min_samples}).")

    # Refine the board with the cameras solved so far then solve them all again
    solved = np.flatnonzero(accepted)
    points = refine_board(
        intrinsics=[rig[i].intrinsics for i in solved],
        board=board,
        views=[tools[i].samples for i in solved],
        profile=tools[0].profile
    )

    if points is not None:
        for i, tool in enumerate(tools):
            if enough[i]:
                tool.board_points = points
                again = tool.compute_intrinsics(keep_samples=True) and rig[i].intrinsics.is_set
                ok[i] = ok[i] or again
                accepted[i] = accepted[i] or tool.last_result_accepted

    for i, tool in enumerate(tools):
        if not accepted[i]:
            tool.recover_intrinsics()
        tool.clear_samples()

        if not ok[i] or not accepted[i]:
            if rig[i].intrinsics.is_set:
                logger.warning(f"[calibrate_intrinsics] No intrinsics for '{rig[i].name}': keeping its starting ones.")
            else:
                logger.error(f"[calibrate_intrinsics] No intrinsics for camera '{rig[i].name}'.")

            ok[i] = False

    return bool(np.all(ok))


def calibrate_extrinsics(
        rig: 'CameraRig',
        board: Board,
        videos: Sequence[Union[str, Path]],
        anchor: Optional[Union[str, int]] = None,
        min_samples: Optional[int] = None,
        min_coverage: Optional[float] = None,
        step: int = 1,
        profile: Optional[Profile] = None,
        trust_intrinsics: Optional[bool] = None,
        refine: Union[bool, str] = True,
        on_progress: Optional[Callable[[int, dict], None]] = None,
        max_offset: float = 0,
        times: Optional[Sequence[np.ndarray]] = None,
        refine_intrinsics: bool = True
) -> Tuple[bool, np.ndarray]:
    """
    Runs multiview extrinsics Bundle Adjustment over pre-recorded videos (or images).
    Rig is refined in place (and optionally the board's points).

    Collection stops once there are min_samples samples, all cameras are linked by min_shared_samples samples,
    and all cameras have reached min_coverage.

    Args:
        min_samples, min_coverage: Override the profile's corresponding [multiview] settings
        refine: The detector's refine_points: True (= use default), 'edges' (default) or 'subpix', False (no refinement)
        trust_intrinsics: Use the current intrinsics as a prior instead of re-estimating them from scratch.
                          By default, they are trusted if all cameras have an intrinsics covariance.
        on_progress(frame_idx, stats), if given, is called periodically with
        {samples, min_samples, coverage (one value per camera), shared (weakest link), min_shared}.
        max_offset: For non-synchronised cameras: videos can be off up to this (or by this amount in
                    unit of 'times'), and are synchronised from the board's motion. This is slower.
                    0 if they are synchronised already.
        times: Optional frames timestamps (one array per camera), for cameras with different or irregular
               framerates. The motion then corrects what remains (if max_offset is not 0).
        refine_intrinsics: Also refine the intrinsics. Otherwise they are kept unchanged.

    Returns: (success, observed_points)
    """
    # TODO: Maybe would be good to make sure videos order is correct

    tool = MultiviewCalibrationTool(rig, board, anchor_cam=anchor, min_samples=min_samples, profile=profile)
    detector = board.get_detector()

    if min_coverage is None:
        min_coverage = tool.profile.multiview.min_coverage

    min_shared = int(tool.profile.multiview.min_shared_samples) if len(rig) > 1 else 0

    synchronise = bool(max_offset) or times is not None
    tracks = []     # board points of every frame (C, N, 2) if they have to be synchronised

    with MultiVideoCapture(videos) as reader:
        frame_idx = 0
        try:
            while True:
                if frame_idx % step != 0 and not synchronise:
                    if not reader.grab():
                        break
                    frame_idx += 1
                    continue
                ok, frames = reader.read()
                if not ok:
                    break

                if synchronise:
                    tracks.append(np.full((len(rig), board.points_count, 2), np.nan))

                for cam_idx, frame in enumerate(frames):
                    if frame is None:
                        continue

                    cam = rig[cam_idx]

                    detection = detector.detect(
                        frame=frame,
                        K=cam.K,
                        D=cam.D,
                        refine_markers=True,
                        refine_points=refine,
                        distortion_model=cam.distortion_model
                    )

                    if detection.valid and synchronise:
                        tracks[-1][cam_idx] = detection.image_points
                    elif detection.valid:
                        tool.register_detection(cam_idx, frame_idx, detection)

                tool.flush(frame_idx)  # all cameras have been read for this frame

                if on_progress is not None and frame_idx > 0 and (frame_idx // step) % 10 == 0:
                    on_progress(frame_idx, {
                        'samples': tool.sample_count,
                        'min_samples': tool.min_samples,
                        'coverage': list(tool.current_coverage),
                        'shared': tool.link_strength[0],
                        'min_shared': min_shared,
                    })

                if (tool.sample_count >= tool.min_samples
                        and (len(rig) < 2 or tool.link_strength[0] >= max(min_shared, 1))
                        and all(c >= min_coverage for c in tool.current_coverage)):
                    break
                frame_idx += 1

        except KeyboardInterrupt:
            logger.info('[calibrate_extrinsics] Interrupted, using samples so far.')

    if tracks:
        tracks = np.stack(tracks, axis=1)

        offsets = find_offsets(rig, tracks, max_offset, times) if max_offset else np.zeros(len(rig))
        if offsets is None:
            return False, np.asarray(tool.observed_points)

        for frame_idx, points in enumerate(shift_tracks(tracks, offsets, times).swapaxes(0, 1)):

            if frame_idx % step == 0:
                for cam_idx, uv in enumerate(points):
                    tool.register_detection(cam_idx, frame_idx, uv)
                tool.flush(frame_idx)

    tool.flush()

    if tool.sample_count < 10:
        logger.error('[calibrate_extrinsics] Not enough samples for Bundle Adjustment.')
        return False, np.asarray(tool.observed_points)

    if min_samples is None and ENOUGH_SAMPLES <= tool.sample_count < tool.min_samples:
        logger.warning(f"[calibrate_extrinsics] Only {tool.sample_count} samples ({tool.min_samples} wanted).")
        tool._min_samples = ENOUGH_SAMPLES

    success = tool.refine(trust_intrinsics=trust_intrinsics, refine_intrinsics=refine_intrinsics)
    return success, np.asarray(tool.observed_points)


def calibrate_hand_eye(
        rig: 'CameraRig',
        board: Board,
        videos: Sequence[Union[str, Path]],
        robot_poses: np.ndarray,
        robot_std: Optional[Tuple[float, float]] = None,
        refine_intrinsics: bool = True,
        step: int = 1,
        profile: Optional[Profile] = None,
        refine: Union[bool, str] = True,
        on_progress: Optional[Callable[[int, dict], None]] = None,
        in_hand: bool = False
) -> Tuple[bool, np.ndarray]:
    """
    Calibrates cameras from synchronised videos (or images) of a board moved by a robot arm, or from cameras on the arm
    and a fixed board.
    Rig is refined in place and ends up in the robot's base frame (with in_hand: in the end effector's frame).

    Args:
        robot_poses: Pose of the end effector (in the robot's base frame) at each frame (P, 4, 4), in the units of the board.
                     Frames with NaN are skipped
        robot_std: Accuracy of robot_poses (degrees, board units). Default: 0.1 deg, 0.1% of the distance to the cameras
        refine_intrinsics: Also refine the intrinsics. Otherwise they are kept unchanged.
        refine: The detector's refine_points: True (= use default), 'edges' (default) or 'subpix', False (no refinement)
        on_progress(frame_idx, stats): if given, is called periodically with {views (one value per camera)}
        in_hand: The robot carries the cameras, and the board is fixed

    Returns: (success, observed_points)
    """

    detector = board.get_detector()

    used = np.isfinite(robot_poses).all(axis=(1, 2)) & (np.arange(len(robot_poses)) % step == 0)
    points2d = np.full((len(rig), len(robot_poses), board.points_count, 2), np.nan)

    with MultiVideoCapture(videos) as reader:

        try:
            for frame_idx in range(len(robot_poses)):
                if not used[frame_idx]:
                    if not reader.grab():
                        break
                    continue
                ok, frames = reader.read()
                if not ok:
                    break

                for cam_idx, cam in enumerate(rig):
                    if frames[cam_idx] is None:
                        continue

                    detection = detector.detect(
                        frame=frames[cam_idx],
                        K=cam.K,
                        D=cam.D,
                        refine_markers=True,
                        refine_points=refine,
                        distortion_model=cam.distortion_model
                    )
                    if detection.valid:
                        points2d[cam_idx, frame_idx] = detection.image_points

                if on_progress is not None and used[:frame_idx + 1].sum() % 10 == 0:
                    on_progress(frame_idx, {'views': np.isfinite(points2d).any(axis=(2, 3)).sum(axis=1).tolist()})

        except KeyboardInterrupt:
            logger.info('[calibrate_hand_eye] Interrupted, using samples so far.')

    seen = np.isfinite(points2d).any(axis=(0, 2, 3))
    points2d = points2d[:, seen]

    tool = HandEyeCalibrationTool(rig, board, profile=profile)

    success = tool.calibrate(
        points2d, robot_poses[seen],
        robot_std=robot_std,
        refine_intrinsics=refine_intrinsics,
        in_hand=in_hand
    )

    return success, tool.points2d if success else points2d
