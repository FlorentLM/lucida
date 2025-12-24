import logging
import re

import numpy as np
import os
from pathlib import Path
from typing import List, Optional, Tuple, Union, Sequence, Dict

from lucida import CameraRig, CameraModel, Extrinsics, Intrinsics
from lucida.calibration import (MonocularCalibrationTool, MultiviewCalibrationTool,
                                CharucoBoard, ChessBoard, CharucoDetector, ChessboardDetector)
from lucida.utils import MultiVideoCapture, match_strings, probe_video


logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# TODO: Move the prints to the logger

def resolve_video_paths(videos: Union[str, Path, Sequence[Union[str, Path]]]) -> List[Path]:
    """
    Resolves input into a list of video Path objects.
    If a directory is passed, it searches the directory and its 'calibration' subfolder.
    """
    extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv'}

    # Case: Sequence of items
    if not isinstance(videos, (str, Path)) and isinstance(videos, Sequence):
        return [Path(p) for p in videos if Path(p).suffix.lower() in extensions]

    # Case: Single path
    p = Path(videos)
    if p.is_file():
        return [p]

    if p.is_dir():
        # Check child 'calibration' folder first, fallback to current dir
        calib_dir = p / "calibration"
        search_dir = calib_dir if calib_dir.is_dir() else p

        found = sorted([f for f in search_dir.glob("*") if f.suffix.lower() in extensions])
        if not found and search_dir == calib_dir:  # If empty in calib/, check parent too
            found = sorted([f for f in p.glob("*") if f.suffix.lower() in extensions])

        return found

    raise FileNotFoundError(f"Could not resolve video path: {videos}")


def match_videos(
        cameras: Union['CameraRig', Sequence['CameraModel'], Sequence[str]],
        videos: Union[str, Path, Sequence[Union[str, Path]]]
) -> Dict[str, Path]:
    """
    Fuzzy matches camera names to video file paths.
    Returns: Dict[camera_name: video_path]
    """

    # Standardise Camera Names
    if isinstance(cameras, CameraRig):
        cam_names = list(cameras.names)
    elif isinstance(cameras, Sequence) and len(cameras) > 0:
        if isinstance(cameras[0], CameraModel):
            cam_names = [c.name for c in cameras]
        else:
            cam_names = [str(c) for c in cameras]
    else:
        cam_names = []

    # Standardize video paths
    video_paths = resolve_video_paths(videos)
    video_map = {p.stem: p for p in video_paths}
    video_stems = list(video_map.keys())

    if not cam_names or not video_stems:
        return {}

    # Match
    stem_mapping = match_strings(cam_names, video_stems)
    final_mapping = {cam: video_map[stem] for cam, stem in stem_mapping.items()}

    for cam, v_path in final_mapping.items():
        logger.info(f"Camera '{cam}' matched to '{v_path.name}'")

    return final_mapping


def strip_common_parts(strings: Sequence[str], strip_numbers: bool = False) -> List[str]:
    """
    Removes the longest common prefix and suffix from a list of strings.
    If strip_numbers is True, it also attempts to remove leading 'number_'
    or trailing '_number' patterns (provided the results remain unique).
    """
    if not strings:
        return []
    if len(strings) == 1:
        return [strings[0]]

    # Identify and remove common prefix/suffix
    prefix = os.path.commonprefix(strings)
    reversed_strings = [s[::-1] for s in strings]
    suffix = os.path.commonprefix(reversed_strings)[::-1]

    base_names = []
    for s in strings:
        # Extract the unique middle part
        name = s[len(prefix):len(s) - len(suffix)]
        base_names.append(name if name else s)

    # Optionally strip leading/trailing number separators
    if strip_numbers:
        pattern = r'(^\d+_|_\d+$)'  # matches '123_' at the start or '_123' at the end
        candidates = [re.sub(pattern, '', n) for n in base_names]

        # Only do it if stripping doesn't create duplicate names
        if len(set(candidates)) == len(strings):
            return candidates

    return base_names


def init_calib_session(
        path: Union[str, Path],
        default_intrinsics: Optional['Intrinsics'] = None,
        videos: Optional[Union[str, Path, Sequence[Union[str, Path]]]] = None,
        names: Optional[Sequence[str]] = None
) -> Tuple['CameraRig', Path, Tuple[Path, ...]]:
    """
    Orchestrates the loading of a calibration session.
    Returns: (CameraRig object, work directory, ordered videos paths)
    """

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Could not resolve path: {p}")

    if p.is_file():
        parent_dir = p.parent
        rig_file = p
    else:
        calib_dir = p / "calibration"
        parent_dir = calib_dir if calib_dir.is_dir() else p
        rig_file = parent_dir / "camera_rig.toml"  # TODO: It should try loading all the toml files instead of hardcoding the name

    # Resolve all candidate files in the folder
    all_tomls = sorted(parent_dir.glob("*.toml"))
    cam_tomls = [f for f in all_tomls if
                 f.name != rig_file.name]  # TODO: Here too, it should load them and understand which is which

    # Resolve videos
    video_paths = resolve_video_paths(videos or parent_dir)
    video_stems = [v.stem for v in video_paths]
    video_metadata = [probe_video(v) for v in video_paths]

    rig = None
    # Try loading Rig file
    if rig_file.is_file():
        try:
            rig = CameraRig.load(rig_file)
            logger.info(f"[Init] Loaded existing rig from {rig_file.name}")
        except Exception as e:
            logger.warning(f"[Init] Failed to load {rig_file.name}: {e}")

    # Load from individual camera files
    if rig is None and cam_tomls:
        try:
            cameras = [CameraModel.load(f) for f in cam_tomls]
            rig = CameraRig(cameras=cameras)
            logger.info(f"[Init] Built rig from {len(cam_tomls)} individual TOML files")
        except Exception as e:
            logger.warning(f"[Init] Failed to build from individual TOMLs: {e}")

    # Generate from videos
    if rig is None:
        if names:
            bootstrap_names = names
        else:
            bootstrap_names = strip_common_parts(video_stems, strip_numbers=True)

        if not bootstrap_names:
            raise ValueError(f"Nothing found at {parent_dir} to build a rig from.")

        cameras = []
        for i, name in enumerate(bootstrap_names):
            if default_intrinsics is not None:
                intrinsics = default_intrinsics.copy()
            else:
                image_size = video_metadata[i]['width'], video_metadata[i]['height']
                intrinsics = Intrinsics(image_size=image_size, distortion_model='standard')

            cam = CameraModel(intrinsics, Extrinsics(), name=str(name))
            cameras.append(cam)

        rig = CameraRig(cameras=cameras)
        logger.info(f"[Init] Generated rig with {len(cameras)} cameras using video files")

    # Match Rig to videos
    mapping = match_videos(rig, video_paths)
    videos_ordered = tuple(mapping[cam.name] for cam in rig)

    return rig, parent_dir, videos_ordered


def run_intrinsics_pipeline(
        path: Union[Path, str],
        board: Union['CharucoBoard', 'ChessBoard'],
        initial_intrinsics: 'Intrinsics',
        cam_names: Optional[Sequence[str]] = None,
        **kwargs
) -> Tuple[bool, 'CameraRig', Path]:

    rig, work_dir, videos = init_calib_session(path, names=cam_names, default_intrinsics=initial_intrinsics)

    tools = [MonocularCalibrationTool(cam, board, min_samples=kwargs.get('min_samples', 30)) for cam in rig]

    if type(board) == CharucoBoard:
        detector = CharucoDetector(board)
    elif type(board) == ChessBoard:
        detector = ChessboardDetector(board)
    else:
        raise AttributeError("Unknown board type.")

    step = kwargs.get('step', 1)
    min_coverage = kwargs.get('min_coverage', 75.0)
    stabilize_frames = kwargs.get('stabilize_frames', 500)

    refining = np.zeros(len(rig), dtype=bool)
    best_errors = np.full(len(rig), np.inf, dtype=np.float32)
    frames_no_imp = np.zeros(len(rig), dtype=np.uint32)

    with MultiVideoCapture(videos) as reader:
        frame_idx = 0

        try:
            while True:
                success, frames = reader.read()
                if not success:
                    print("\n[Video end] Reached end of stream.")
                    break

                if frame_idx % step != 0:
                    frame_idx += 1
                    continue

                system_stable = True
                any_refining = False

                for i, tool in enumerate(tools):
                    detection = detector.detect(
                        frame=frames[i],
                        K=rig[i].K,
                        D=rig[i].D,
                        refine_markers=True,
                        refine_points=True
                    )

                    if detection.valid:
                        if tool.register_detection(detection):

                            if not refining[i]:
                                system_stable = False

                                if tool.current_coverage >= min_coverage and tool.sample_count >= tool.min_samples:
                                    refining[i] = True
                                    print(f"\n[Camera {rig[i].name}] Target coverage reached.")
                            else:
                                any_refining = True
                                frames_no_imp[i] += step

                                if (frame_idx // step) % 25 == 0:
                                    tool.compute_intrinsics(keep_samples=True)
                                    curr_err = np.nanmean(tool.intrinsics_rmse_per_view)

                                    if curr_err < best_errors[i]:
                                        best_errors[i], frames_no_imp[i] = curr_err, 0

                                    elif frames_no_imp[i] < stabilize_frames:
                                        system_stable = False
                    elif refining[i]:
                        frames_no_imp[i] += step

                # Status Reporting
                if frame_idx > 0 and (frame_idx // step) % 10 == 0:
                    stats = []
                    for i in range(len(rig)):
                        state = "Refining" if refining[i] else "Collecting"
                        err_s = f"{best_errors[i]:.3f}" if best_errors[i] != np.inf else "-"
                        cov_s = f"{tools[i].current_coverage:.0f}%"
                        stats.append(f"{rig[i].name}: {state} ({cov_s}, {err_s} px)")
                    print(f"\rFrame {frame_idx} | " + " | ".join(stats), end="", flush=True)

                if system_stable and any_refining:
                    print(f"\n[Stable] No improvement for {stabilize_frames} frames.")
                    break
                frame_idx += 1

        except KeyboardInterrupt:
            print("\n[Interrupt] Stopping collection, proceeding to computation.")

    print("\nFinalising Intrinsics...")
    all_ok = np.zeros(len(rig), dtype=bool)

    for i, tool in enumerate(tools):
        if tool.sample_count >= tool.min_samples:
            s = tool.compute_intrinsics(keep_samples=False)
            all_ok[i] = s
    # TODO: Maybe return samples here too?

    success = bool(np.all(all_ok))

    return success, rig, work_dir


def run_extrinsics_pipeline(
        path: Union[Path, str],
        board: Union['CharucoBoard', 'ChessBoard'],
        initial_intrinsics: 'Intrinsics',
        cam_names: Optional[Sequence[str]] = None,
        **kwargs
) -> Tuple[bool, 'CameraRig', Path, Optional[np.ndarray]]:

    rig, work_dir, videos = init_calib_session(path, names=cam_names, default_intrinsics=initial_intrinsics)

    tool = MultiviewCalibrationTool(
        rig, board,
        anchor_cam=kwargs.get('anchor'),
        min_samples=kwargs.get('min_samples', 100)
    )

    if type(board) == CharucoBoard:
        detector = CharucoDetector(board)
    elif type(board) == ChessBoard:
        detector = ChessboardDetector(board)
    else:
        raise AttributeError("Unknown board type.")

    step = kwargs.get('step', 1)
    min_coverage = kwargs.get('min_coverage', 60.0)

    with MultiVideoCapture(videos) as reader:
        frame_idx = 0

        try:
            while True:
                success, frames = reader.read()
                if not success:
                    break
                if frame_idx % step != 0:
                    frame_idx += 1
                    continue

                for cam_idx, frame in enumerate(frames):
                    detection = detector.detect(
                        frame=frame,
                        K=rig[cam_idx].K,
                        D=rig[cam_idx].D,
                        refine_markers=True,
                        refine_points=True
                    )
                    if detection.valid:
                        tool.register_detection(cam_idx, frame_idx, detection)

                # Status Reporting
                if frame_idx > 0 and (frame_idx // step) % 10 == 0:
                    cov = tool.current_coverage
                    cov_str = ", ".join([f"{c:.0f}%".rjust(4) for c in cov])
                    print(f"\r[INFO] Frame {frame_idx} | BA Samples: {tool.sample_count} | Coverage: [{cov_str}]", end="",
                          flush=True)

                if tool.sample_count >= tool.min_samples:
                    if all(c >= min_coverage for c in tool.current_coverage):
                        print("[Ready] Sufficient coverage and BA samples collected.")
                        break

                frame_idx += 1

        except KeyboardInterrupt:
            print("[Interrupt] Stopping collection, proceeding to final optimisation.")

    if tool.sample_count < 10:
        logger.error("Not enough samples collected for Bundle Adjustment.")
        return False, rig, work_dir, np.asarray(tool.observed_points)

    print("[INFO] Running optimisation...")
    success = tool.refine()
    observed_points = np.asarray(tool.observed_points)

    return success, rig, work_dir, observed_points