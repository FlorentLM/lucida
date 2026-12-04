import os
import re
import shutil
import sys
from pathlib import Path
from typing import Optional, Tuple, Union, Dict, Callable, List, Sequence, cast
import cv2
import numpy as np
import rtoml

from lucida import Intrinsics, Extrinsics, CameraModel, CameraRig
from lucida.core.commons import ExtrinsicsConvention, DistortionModel
from lucida.geometry import rotation_matrix


class CallbackOutputStream:
    """
    Captures stdout and updates an alive_bar based on a regex pattern.
    Suppresses all other stdout output (like Scipy verbosity).
    """

    def __init__(
            self,
            bar,
            pattern: Union[str, re.Pattern],
            refresh_rate: int = 1,
            silence_errors: bool = False,
            formatter: Optional[Callable[[re.Match], str]] = None
         ):
        """
        Args:
            bar: The alive_bar instance.
            pattern: Regex string or compiled object to capture data from stdout.
            refresh_rate: Update the bar text only every N matches (default 1).
                          The bar progress (tick) is updated on every match.
            formatter: Optional function that takes the re.Match object and returns
                       the string to display on the bar.
        """
        self.bar = bar
        self.pattern = re.compile(pattern) if isinstance(pattern, str) else pattern
        self.refresh_rate = refresh_rate
        self.formatter = formatter

        self.silence_errors = silence_errors
        self.original_stdout = sys.stdout
        self.original_stderr = sys.stderr
        self.buffer = ""
        self.match_count = 0

    def __enter__(self):
        sys.stdout = self
        if self.silence_errors:
            sys.stderr = open(os.devnull, 'w')
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        sys.stdout = self.original_stdout
        if sys.stderr != self.original_stderr:
            sys.stderr.close()
            sys.stderr = self.original_stderr

    def write(self, data):
        self.buffer += data
        while '\n' in self.buffer:
            line, self.buffer = self.buffer.split('\n', 1)

            match = self.pattern.search(line)
            if match:
                self.match_count += 1

                # Always tick the bar to track progress
                self.bar()

                # Only update the text on the refresh interval
                if self.match_count % self.refresh_rate == 0:
                    if self.formatter:
                        text = self.formatter(match)
                    else:
                        # Default: join all captured groups with a pipe
                        text = " | ".join(match.groups())

                    if text:
                        self.bar.text(text)

    def flush(self):
        self.original_stdout.flush()


def probe_video(video_path: Union[Path, str]) -> Dict[str, any]:
    """
    Extracts metadata from a video file.

    Returns:
        A dictionary containing width, height, frame count, fps, fourcc codec,
        and duration in seconds.
    """

    video_path = Path(video_path)

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path.resolve()}")

    cap = cv2.VideoCapture(video_path.as_posix())
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path.resolve()}")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
        fourcc_str = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)]) if fourcc_int > 0 else ''

        if width <= 0 or height <= 0 or num_frames <= 0:
            raise IOError(f"Video file seems corrupted or empty: {video_path.resolve()}")

        duration_s = num_frames / fps if fps > 0 else 0

        return {
            'width': width,
            'height': height,
            'num_frames': num_frames,
            'fps': fps,
            'fourcc': fourcc_str,
            'duration': duration_s,
        }

    finally:
        cap.release()


class MultiVideoCapture:
    """Mini wrapper for reading multiple video files."""

    def __init__(self, paths: Sequence[Union[Path, str]]):
        self.caps = [cv2.VideoCapture(str(p)) for p in paths]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.release()

    def __repr__(self) -> str:
        opened = sum(1 for c in self.caps if c.isOpened())
        return f"<MultiVideoCapture({opened}/{len(self.caps)} open)>"

    def set(self, frame_number: int):
        for cap in self.caps:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

    def read(self) -> Tuple[bool, List[Optional[np.ndarray]]]:
        frames = []
        all_success = True
        for cap in self.caps:
            ret, frame = cap.read()
            frames.append(frame if ret else None)
            if not ret:
                all_success = False
        return all_success, frames

    def grab(self) -> bool:
        """Advances every video by one frame without converting it (for skipped frames)"""
        return all([cap.grab() for cap in self.caps])

    def release(self):
        for cap in self.caps:
            cap.release()


def levenshtein_distance(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if not s2:
        return len(s1)
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]


def match_strings(targets: Sequence[str], candidates: Sequence[str]) -> Dict[str, str]:
    """
    Greedily matches each target string to the most similar candidate.
    Returns a dictionary mapping targets to candidates.
    """
    mapping = {}
    remaining = list(candidates)
    for target in sorted(targets):
        if not remaining:
            break
        best = min(remaining, key=lambda c: levenshtein_distance(target.lower(), c.lower()))
        mapping[target] = best
        remaining.remove(best)
    return mapping


def format_intrinsics_report(cameras: Union['CameraRig', Sequence['CameraModel']]) -> str:
    width = 60
    title = 'Intrinsics report'
    dashes = '─' * ((width - len(title) - 2) // 2)
    lines = [f"\n{dashes} {title} {dashes}"]
    for cam in cameras:
        intr = cam.intrinsics
        if not intr.is_set:
            lines.append(f"[{cam.name}] UNSET")
            continue

        lines.append(f"[{cam.name}]")
        lines.append(f"  Res: {intr.width}x{intr.height} | f: {intr.f:.2f}px | PP: ({intr.cx:.1f}, {intr.cy:.1f})")
        lines.append(f"  Model: {intr.distortion_model} | D: {intr.D.flatten().tolist()}")
        if intr.rms:
            lines.append(f"  Quality: RMS={intr.rms:.4f}px, MRE={intr.mre or 0.0:.4f}px")
    lines.append('─' * width)
    return "\n".join(lines)


def format_extrinsics_report(cameras: Union['CameraRig', Sequence['CameraModel']]) -> str:
    width = 60
    title = 'Extrinsics report (w2c)'
    dashes = '─' * ((width - len(title) - 2) // 2)
    lines = [f"\n{dashes} {title} {dashes}"]
    for cam in cameras:
        ext = cam.extrinsics
        if not ext.is_set:
            lines.append(f"[{cam.name}] UNSET/IDENTITY")
            continue

        pos = cam.center.flatten()
        rvec = cam.rvec.flatten()
        lines.append(f"[{cam.name}]")
        lines.append(f"  Pos: [{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}]")
        lines.append(f"  Rot: [{rvec[0]:.4f}, {rvec[1]:.4f}, {rvec[2]:.4f}]")
        if ext.rms:
            lines.append(f"  PnP RMS: {ext.rms:.4f} px")
    lines.append('─' * width)
    return "\n".join(lines)


def format_error_report(errors: Dict[str, float], title: str = "RMSE Report") -> str:
    lines = [f"\n─── {title} ───"]
    for name, err in errors.items():
        err_str = f"{err:.4f}" if np.isfinite(err) else "Incomplete"
        lines.append(f"  {name:<15} : {err_str} px")
    lines.append("────────────────" + "─" * len(title))
    return "\n".join(lines)


def format_full_rig_errors(rig: 'CameraRig', per_obs_error: np.ndarray) -> str:
    """
    New helper specifically for the debug script.
    Computes Mean/Max per camera from the residual norms.
    """
    lines = ["\n─── Detailed Reprojection Errors ───"]
    for i, cam in enumerate(rig):
        cam_errs = per_obs_error[i, :]
        valid_errs = cam_errs[np.isfinite(cam_errs)]
        if len(valid_errs) > 0:
            stats = f"Mean={np.mean(valid_errs):.4f} px, Max={np.max(valid_errs):.4f} px"
        else:
            stats = "No valid observations"
        lines.append(f"  {cam.name:<15}: {stats}")
    lines.append("────────────────────────────────────")
    return "\n".join(lines)


def convert_legacy_calibration(
        file_path: Union[str, Path],
        image_size: Optional[Tuple[int, int]] = None,
        convention: ExtrinsicsConvention = 'c2w',
        backup: bool = True,
        precision_cutoff: float = 1e-9
) -> None:
    """
    Converts a legacy calibration TOML file to the Lucida rig format.

    Args:
        file_path: Path to the input .toml file
        image_size: Force a specific resolution (width, height)
                    If None, it is inferred from the principal point
        convention: Interpretation of the input vectors
                    'c2w': tvec is Camera position in world coords, rvec is camera-to-world rotation
                    'w2c': tvec is translation, rvec is world-to-camera rotation
        backup: If True, renames the original file to '{name}.toml.old' before saving the new one
        precision_cutoff: Precision cutoff to remove distortion coefficients that are essentially 0
    """

    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist.")

    data = rtoml.load(path)

    if 'cameras' in data:
        print(f"File {path.name} appears to already be in the new format. Skipping.")
        return

    camera_models = []

    # Variables for origin detection
    closest_origin_dist = float('inf')
    origin_camera_name = None

    try:
        video_files = list(path.parent.glob('*.mp4'))
    except:
        video_files = None

    print(f"Converting {path.name}...")

    for name, params in data.items():
        K = np.array(params['camera_matrix'], dtype=np.float64)
        D = np.array(params['dist_coeffs'], dtype=np.float64).flatten()

        # Remove parameters that are essentially 0
        D = D[np.abs(D) >= precision_cutoff]

        d_len = D.size
        if d_len == 4:
            # Ambiguous: could be fisheye or simple...
            # Defaulting to simple (k1, k2, p1, p2) is safer for standard lenses
            # TODO: fisheye usually has larger coeffs, simple usually has 2 small p1, p2 ,so this could disambiguate?
            dist_model = 'simple'
        elif d_len == 5:
            dist_model = 'standard'
        elif d_len == 8:
            dist_model = 'rational'
        elif d_len == 12:
            dist_model = 'thinprism'
        elif d_len == 14:
            dist_model = 'tilted'
        else:
            dist_model = 'standard'
            print(f"Warning: Camera '{name}' has {d_len} distortion coeffs. Defaulting to 'standard'.")

        if video_files is not None:
            corresp_vid = next(vid for vid in video_files if name in vid.stem)  # TODO: This matching could be safer

            vid_metadata = probe_video(corresp_vid)
            image_size_inferred = (vid_metadata['width'], vid_metadata['height'])
            print(f"Image resolution for camera '{name}' inferred from {corresp_vid.name}: {image_size_inferred[0]}x{image_size_inferred[1]}")
        else:
            image_size_inferred = None

        intrinsics = Intrinsics(
            K=K,
            D=D,
            image_size=image_size or image_size_inferred,
            distortion_model=cast(DistortionModel, dist_model)
        )

        r_input = np.array(params['rvec'], dtype=np.float64).flatten()
        t_input = np.array(params['tvec'], dtype=np.float64).flatten()

        dist_from_identity = np.linalg.norm(r_input) + np.linalg.norm(t_input)
        if dist_from_identity < closest_origin_dist:
            closest_origin_dist = dist_from_identity
            origin_camera_name = name

        R_c2w = rotation_matrix(r_input)
        T_c2w = np.eye(4)
        T_c2w[:3, :3] = R_c2w
        T_c2w[:3, 3] = t_input

        extrinsics = Extrinsics(
            T=T_c2w,
            convention=convention
        )

        cam = CameraModel(
            name=name,
            intrinsics=intrinsics,
            extrinsics=extrinsics
        )
        camera_models.append(cam)

    rig = CameraRig(cameras=camera_models)

    if origin_camera_name and closest_origin_dist < 1e-3:
        rig.metadata['origin_camera'] = origin_camera_name
        print(f"Detected origin camera: '{origin_camera_name}' (distance: {closest_origin_dist:.4f})")

    if backup:
        backup_path = path.with_name(f"{path.name}.old")
        if backup_path.exists():
            # TODO: avoid overwriting an existing backup? append timestamp or counter or idk
            print(f"Warning: Backup file {backup_path} already exists. Overwriting.")

        shutil.move(str(path), str(backup_path))
        print(f"Original file moved to {backup_path}")

    rig.save(path)
    print(f"Successfully converted and saved {len(camera_models)} cameras to {path}")
