import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from lucida import CameraRig, CameraModel, Extrinsics, Intrinsics
from lucida.calibration.boards import ChessBoard, CharucoBoard
from lucida.calibration.detectors import ChessboardDetector, CharucoDetector
from lucida.calibration.monocular import MonocularCalibrationTool
from lucida.calibration.multiview import MultiviewCalibrationTool
from lucida.calibration.profiles import Profile
from lucida.utils import MultiVideoCapture, match_strings, probe_video

logger = logging.getLogger(__name__)

Board = Union[ChessBoard, CharucoBoard]

_VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.mkv', '.wmv'}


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
    Resolves input into a list of video paths. A directory is searched
    (preferring its 'calibration' subfolder if present).
    """
    if not isinstance(videos, (str, Path)) and isinstance(videos, Sequence):
        return [Path(p) for p in videos if Path(p).suffix.lower() in _VIDEO_EXTS]

    p = Path(videos)
    if p.is_file():
        return [p]

    if p.is_dir():
        calib_dir = p / 'calibration'
        search_dir = calib_dir if calib_dir.is_dir() else p

        found = sorted(f for f in search_dir.glob('*') if f.suffix.lower() in _VIDEO_EXTS)
        if not found and search_dir == calib_dir:
            found = sorted(f for f in p.glob('*') if f.suffix.lower() in _VIDEO_EXTS)
        return found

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
    video_map = {p.stem: p for p in video_paths}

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
    video_stems = [v.stem for v in video_paths]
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


def _detector(board: Board):
    if isinstance(board, CharucoBoard):
        return CharucoDetector(board)
    if isinstance(board, ChessBoard):
        return ChessboardDetector(board)
    raise TypeError(f'Unknown board type: {type(board)}')


def calibrate_intrinsics(
        rig: 'CameraRig',
        board: Board,
        videos: Sequence[Union[str, Path]],
        min_samples: Optional[int] = None,
        min_coverage: float = 75.0,
        step: int = 1,
        stabilize: int = 500,
        profile: Optional[Profile] = None,
        on_progress: Optional[Callable[[int, List[dict]], None]] = None,
) -> bool:
    """
    Runs per-camera intrinsics calibration over pre-recorded videos
    The rig is refined in place.

    min_samples: Overrides the profile's [monocular] min_samples

    on_progress(frame_idx, cams), if given, is called periodically with one
    dict per camera: {name, state ('collecting'/'refining'), coverage, error}.
    """
    # TODO: Maybe would be good to make sure videos order is correct

    tools = [MonocularCalibrationTool(cam, board, min_samples=min_samples, profile=profile) for cam in rig]
    detector = _detector(board)

    refining = np.zeros(len(rig), dtype=bool)
    best_err = np.full(len(rig), np.inf)
    stale = np.zeros(len(rig), dtype=np.uint32)

    with MultiVideoCapture(videos) as reader:
        frame_idx = 0
        try:
            while True:
                ok, frames = reader.read()
                if not ok:
                    break
                if frame_idx % step != 0:
                    frame_idx += 1
                    continue

                stable = True
                any_refining = False

                for i, tool in enumerate(tools):

                    K, D = (rig[i].K, rig[i].D) if rig[i].distortion_model != 'fisheye' else (None, None)
                    detection = detector.detect(frame=frames[i], K=K, D=D, refine_markers=True, refine_points=True)
                    if detection.valid:
                        if tool.register_detection(detection):
                            if not refining[i]:
                                stable = False
                                if tool.current_coverage >= min_coverage and tool.sample_count >= tool.min_samples:
                                    refining[i] = True
                            else:
                                any_refining = True
                                stale[i] += step
                                if (frame_idx // step) % 25 == 0:
                                    tool.compute_intrinsics(keep_samples=True)
                                    err = np.nanmean(tool.intrinsics_rmse_per_view)
                                    if err < best_err[i]:
                                        best_err[i], stale[i] = err, 0
                                    elif stale[i] < stabilize:
                                        stable = False
                    elif refining[i]:
                        stale[i] += step

                if on_progress is not None and frame_idx > 0 and (frame_idx // step) % 10 == 0:
                    cams = [{
                        'name': rig[i].name,
                        'state': 'refining' if refining[i] else 'collecting',
                        'coverage': tools[i].current_coverage,
                        'error': None if np.isinf(best_err[i]) else float(best_err[i]),
                    } for i in range(len(rig))]
                    on_progress(frame_idx, cams)

                if stable and any_refining:
                    break
                frame_idx += 1
        except KeyboardInterrupt:
            logger.info("[calibrate_intrinsics] Interrupted, computing from samples collected so far.")

    ok = np.zeros(len(rig), dtype=bool)
    for i, tool in enumerate(tools):
        if tool.sample_count >= tool.min_samples:
            # (the result can still be rejected by the plausibility guards)
            ok[i] = tool.compute_intrinsics(keep_samples=True) and rig[i].intrinsics.is_set
        else:
            logger.warning(f"[calibrate_intrinsics] {rig[i].name}: only {tool.sample_count} usable views "
                           f"(needs {tool.min_samples}).")

        intr = rig[i].intrinsics
        # accepted by the final solve, or by one of the solves made while collecting (the final one can then be
        # rejected for not improving on it)
        from_video = tool.last_result_accepted or (intr.rms is not None and intr.rms != tool.initial_intrinsics.rms)

        # Nothing usable from the video and nothing to start from: a rough estimate (untrusted). A camera that
        # already has intrinsics, even a bare guess from lens specs, keeps them: the extrinsics pass recovers from a
        # rough guess, and an estimate from views that did not determine the model can be further off than it
        if not from_video and not intr.is_set and tool.profile.monocular.fallback:
            used = tool.fallback_intrinsics(allow_default=True)
            if used is not None:
                logger.warning(f"[calibrate_intrinsics] {rig[i].name}: no intrinsics from the video, using a "
                               f"fallback estimate ({used}).")
        # A bare starting guess (lens specs: no covariance, no rms) is checked against the board views
        elif not from_video and intr.is_set and intr.covariance is None and intr.rms is None:
            tool.check_focal_guess()
        tool.clear_samples()

        if not ok[i] or not from_video:
            if rig[i].intrinsics.is_set:
                logger.warning(f"[calibrate_intrinsics] No intrinsics from the video for camera '{rig[i].name}': "
                               f"the extrinsics pass will start from its current (untrusted) intrinsics.")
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
        min_coverage: float = 60.0,
        step: int = 1,
        profile: Optional[Profile] = None,
        trust_intrinsics: Optional[bool] = None,
        on_progress: Optional[Callable[[int, dict], None]] = None,
) -> Tuple[bool, np.ndarray]:
    """
    Runs multiview extrinsics Bundle Adjustment over pre-recorded videos.
    Rig is refined in place.

    Collection stops once there are min_samples samples, all cameras are linked by min_shared_samples samples,
    and all cameras have reached min_coverage.

    min_samples: Overrides the profile's [multiview] min_samples

    trust_intrinsics: Use the current intrinsics as a prior instead of re-estimating them from scratch.
                      By default, they are trusted if all cameras have an intrinsics covariance.

    on_progress(frame_idx, stats), if given, is called periodically with
    {samples, min_samples, coverage (one value per camera), shared (weakest link), min_shared}.

    Returns: (success, observed_points)
    """
    # TODO: Maybe would be good to make sure videos order is correct

    if trust_intrinsics is None:
        trust_intrinsics = all(cam.intrinsics.covariance is not None for cam in rig)

    tool = MultiviewCalibrationTool(rig, board, anchor_cam=anchor, min_samples=min_samples, profile=profile)
    detector = _detector(board)
    min_shared = int(tool.profile.multiview.min_shared_samples) if len(rig) > 1 else 0

    with MultiVideoCapture(videos) as reader:
        frame_idx = 0
        try:
            while True:
                ok, frames = reader.read()
                if not ok:
                    break
                if frame_idx % step != 0:
                    frame_idx += 1
                    continue

                for cam_idx, frame in enumerate(frames):
                    cam = rig[cam_idx]
                    K, D = (cam.K, cam.D) if cam.distortion_model != 'fisheye' else (None, None)
                    detection = detector.detect(frame=frame, K=K, D=D, refine_markers=True, refine_points=True)
                    if detection.valid:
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
            logger.info('[calibrate_extrinsics] Interrupted, running BA on samples collected so far.')

    tool.flush()

    if tool.sample_count < 10:
        logger.error('[calibrate_extrinsics] Not enough samples for Bundle Adjustment.')
        return False, np.asarray(tool.observed_points)

    success = tool.refine(trust_intrinsics=trust_intrinsics)
    return success, np.asarray(tool.observed_points)
