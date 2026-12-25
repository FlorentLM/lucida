import csv
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Optional, Tuple, Union, Dict, Callable, List, Sequence
import cv2
import numpy as np

from lucida import CameraModel, CameraRig


logger = logging.getLogger(__name__)

IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.webp', '.pgm'}
VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.mkv', '.wmv'}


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


def read_text_table(path: Union[Path, str], spaces: bool = False) -> Tuple[Optional[List[str]], List[List[str]]]:
    """
    Reads a CSV / TSV / TXT table, without the empty lines and comments.

    Args:
        spaces: Spaces also separate columns (not for tables with dates)

    Returns:
        names: Column names (lowercase, with _ for anything else than letters and digits), None without a header
        rows: Cells of each line, as text (lines can be uneven)
    """

    text = Path(path).read_text(encoding='utf-8-sig', errors='replace')
    lines = [line for line in text.splitlines() if line.strip() and not line.startswith('#')]

    if not lines:
        return None, []

    if spaces:
        rows = [re.split(r'\s*[,;]\s*|\s+', line.strip()) for line in lines]
    else:
        rows = csv.reader(lines, delimiter=next((d for d in '\t;,' if d in lines[0]), '\t'))

    rows = [[cell.strip(' "') for cell in row] for row in rows]

    # A header has no numbers (but a line of NaNs is not a header)
    if np.isnan(to_numbers(rows[0])).all() and not {cell.lower() for cell in rows[0]} <= {'nan', ''}:
        return [re.sub(r'\W+', '_', name.lower()) for name in rows[0]], rows[1:]

    return None, rows


def to_numbers(values: Sequence) -> np.ndarray:
    """Numbers, dates or times of day (in s) to floats. or NaN."""

    def convert(value):
        try:
            return float(value)
        except ValueError:
            value = re.sub(r'(Z|[+-]\d\d:?\d\d)$', '', value)       # timezone
            if re.match(r'\d+:\d', value):
                value = f'1970-01-01T{value.zfill(8)}'
            try:
                return (np.datetime64(value, 'ns') - np.datetime64(0, 's')) / np.timedelta64(1, 's')
            except ValueError:
                return np.nan

    return np.array([convert(value) for value in values], dtype=np.float64)


def _natural_key(name: str) -> list:
    return [(0, int(s), '') if s.isdecimal() else (1, 0, s) for s in re.findall(r'\d+|\D+', name)]


def is_images(path: Union[Path, str]) -> bool:
    """Images of a camera (and not a video): a folder, or a pattern like folder/camA_* (* is the image's number)."""
    return Path(path).is_dir() or '*' in Path(path).name


def source_name(path: Union[Path, str]) -> str:
    """Name of a camera's video or images."""
    path = Path(path)

    if path.is_dir():
        return path.name
    if '*' in path.name:
        return '_'.join(filter(None, (part.strip('_-. ') for part in path.name.split('*')))) or path.parent.name
    return path.stem


def find_images(path: Union[Path, str]) -> List[Path]:
    """Images of a folder or of a camera-name-pattern, naturally sorted."""

    path = Path(path)
    folder, pattern = (path, r'.*') if path.is_dir() else (path.parent, re.escape(path.name).replace(r'\*', r'\d+'))

    return sorted((f for f in folder.iterdir()
                   if f.suffix.lower() in IMAGE_EXTS and f.name[0] != '.' and re.fullmatch(pattern, f.stem)),
                  key=lambda f: _natural_key(f.stem))


def split_images(folder: Union[Path, str]) -> List[Path]:
    """One pattern per camera for the images of several cameras in the same folder (camA_001.png, camB_001.png)."""

    names = [re.fullmatch(r'(.*?)(\d+)(\D*)', f.stem) for f in find_images(folder)]
    patterns = sorted({f'{n[1]}*{n[3]}' for n in names if n})

    if len(patterns) > max(1, len({int(n[2]) for n in names if n})):
        raise ValueError(f"More cameras than images each in {folder}: the last number in the names must be the image's")

    return [Path(folder) / p for p in patterns]


def match_images(paths: Sequence[Union[Path, str]]) -> List[List[Optional[Path]]]:
    """
    Matches the images of several cameras by name or number

    Returns:
        Images of each camera, None for missing images
    """

    def all_linked():
        return all(any(t.keys() & other.keys() for other in tables if other is not t) for t in tables)

    tables = [{f.stem: f for f in find_images(path)} for path in paths]

    if len(tables) > 1 and not all_linked():
        numbers = [[re.findall(r'\d+', name)[-1:] for name in t] for t in tables]

        if any([] in ns or len({int(n) for n, in ns}) < len(ns) for ns in numbers):
            raise ValueError("Images can't be matched between cameras: they need the same names, or a number each")

        tables = [{str(int(n)): f for (n,), f in zip(ns, t.values())} for ns, t in zip(numbers, tables)]

        if not all_linked():
            logger.warning("[match_images] Some cameras have no image in common with the others.")

    names = sorted(set().union(*tables), key=_natural_key)

    return [[t.get(name) for name in names] for t in tables]


def probe_video(video_path: Union[Path, str]) -> Dict[str, Any]:
    """
    Extracts metadata from a video file (or images: no fps, codec or duration).

    Returns:
        A dictionary containing width, height, frame count, fps, fourcc codec,
        and duration in seconds.
    """

    video_path = Path(video_path)

    if not video_path.exists() and not is_images(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path.resolve()}")

    if is_images(video_path):
        images = find_images(video_path)
        first = cv2.imread(str(images[0])) if images else None

        if first is None:
            raise IOError(f"No readable images in {video_path.resolve()}")

        return {
            'width': first.shape[1],
            'height': first.shape[0],
            'num_frames': len(images),
            'fps': 0.0,
            'fourcc': '',
            'duration': 0
        }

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


class ImageSequence:
    """Reads images like a cv2.VideoCapture."""

    def __init__(self, images: Sequence[Optional[Path]]):
        self.images = images
        self.position = -1
        self.shape = None

    def isOpened(self) -> bool:
        return self.position < len(self.images)

    def set(self, _, frame_number: int):
        self.position = frame_number - 1

    def grab(self) -> bool:
        self.position += 1
        return self.position < len(self.images)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self.grab():
            return False, None

        path = self.images[self.position]
        if path is None:
            return True, None

        img = cv2.imread(str(path))
        if img is None:
            logger.warning(f"Unreadable image: {path}")
            return True, None

        self.shape = self.shape or img.shape
        if img.shape != self.shape:
            raise ValueError(f"{path}: not the same size as the other images of this camera")

        return True, img

    def release(self):
        pass


class MultiVideoCapture:
    """
    Mini wrapper for reading multiple video files, or images.
    """

    def __init__(self, paths: Sequence[Union[Path, str]]):
        images = [is_images(p) for p in paths]

        if any(images):
            if not all(images):
                raise ValueError("Videos and images can't be mixed")
            self.caps = [ImageSequence(images) for images in match_images(paths)]
        else:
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


## Console formatting

def format_report(title: str, cameras: Dict[str, List[str]], notes: Sequence[str] = (), width: int = 60) -> str:
    """
    One block of lines per camera. Empty lines and cameras without any are skipped, and the report is empty if
    nothing is left.
    """

    blocks = []
    for name, results in cameras.items():
        results = [f'  {r}' for r in results if r]
        if results:
            blocks.append('\n'.join([f'{name}:', *results]))

    return '\n'.join([f' {title} '.center(width, '─'), '\n\n'.join(blocks), *notes, '']) if blocks else ''


def _format_vector(values: np.ndarray, decimals: int) -> str:
    return f'[{", ".join(f"{v:.{decimals}f}" for v in np.ravel(values))}]'


def format_intrinsics_report(cameras: Union['CameraRig', Sequence['CameraModel']]) -> str:

    return format_report('Intrinsics report', {
        cam.name: [
            f'Resolution: {cam.intrinsics.width}x{cam.intrinsics.height}',
            f'Focal length: {cam.intrinsics.f:.2f} px',
            f'Principal point: {_format_vector(cam.intrinsics.c, 1)}',
            f'Distortion ({cam.intrinsics.distortion_model}): {_format_vector(cam.intrinsics.D, 5)}',
            cam.intrinsics.rms and f'RMS: {cam.intrinsics.rms:.4f} px',
            cam.intrinsics.mre and f'MRE: {cam.intrinsics.mre:.4f} px'
        ] if cam.intrinsics.is_set else ['Not set'] for cam in cameras
    })


def format_extrinsics_report(cameras: Union['CameraRig', Sequence['CameraModel']]) -> str:

    return format_report('Extrinsics report', {
        cam.name: [
            f'Position (c2w): {_format_vector(cam.center, 3)}',
            f'Rotation (c2w): {_format_vector(cam.rvec_c2w, 4)}',
            cam.extrinsics.rms and f'PnP RMS: {cam.extrinsics.rms:.4f} px'
        ] if cam.extrinsics.is_set else ['Not set'] for cam in cameras
    })


def format_lens_report(cameras: Union['CameraRig', Sequence['CameraModel']]) -> str:
    """
    Lens specs vs. calibrated values, aperture and focus.

    Thin lens: the calibrated focal length is the distance from lens to sensor, F * (1 + M), with F the
    nominal (specs) focal length and M the magnification (known after the extrinsics pass, with a board in mm).
    """

    focuses = {cam.name: cam.intrinsics.stats['focus'] for cam in cameras if 'focus' in cam.intrinsics.stats}
    apertures = [f['aperture'] for f in focuses.values() if 'aperture' in f]
    if focuses:
        typical = np.median([f['board'][1] for f in focuses.values()])
        decimals = max(1, 3 - int(np.floor(np.log10(typical))))

    report = {}
    for cam in cameras:
        intr = cam.intrinsics
        lens, pitch = intr.metadata.get('lens_focal'), intr.metadata.get('pixel_pitch')
        f_px = 0.5 * (intr.fx + intr.fy)
        f_mm = f_px * pitch / 1000.0 if pitch else None
        focus = focuses.get(cam.name)
        lines = report[cam.name] = []

        if pitch and intr.is_set:
            spec = f'{lens:g} mm (spec)' if lens else 'no spec'
            to_sensor = f'Lens-sensor distance (D): {f_mm:.2f} mm ({f_px:.0f} px of {pitch:g} µm)'

            # (older rig files only have the distance in the focus)
            distance = intr.stats.get('board_distance') or (focus['board'][1] if focus else None)

            if intr.covariance is None and intr.rms is None:
                lines += [f'Focal length (f): {spec}', 'Not calibrated']
            elif not distance:
                lines += [f'Focal length (f): {spec}', to_sensor]
            else:
                M = f_mm / distance
                f_lens = f_mm / (1.0 + M)
                off = 100 * (f_lens / lens - 1) if lens else 0.0

                lines += [
                    f'Focal length (f): {spec}, {f_lens:.2f} mm (calibrated)' + (f', {off:+.1f}%' if lens else ''),
                    f'{to_sensor}, extension {f_mm - f_lens:.2f} mm',
                    f'Magnification: {M:.3g}x ({f_px / distance:.3g} px/mm), with the board at {distance:.4g} mm'
                ]
                if abs(off) > 10:
                    lines.append('-> far from the spec: check the focal length, the pixel pitch, and that the target is in mm')

        if focus:
            near, middle, far = focus['board']
            in_mm = pitch and f_mm < middle      # otherwise the board is probably not in mm
            unit = ' mm' if in_mm else ''

            if 'beyond' in focus:
                lines.append(f'Focus: {focus["beyond"]} than the board')
            else:
                # f-number: the lens' focal length (mm) from the calibrated one and the focus distance (thin lens)
                aperture = f'{focus["aperture"]:.{decimals}f} (diameter)'
                if in_mm:
                    aperture = f'f/{1.0 / (1.0 / f_mm + 1.0 / focus["distance"]) / focus["aperture"]:.1f}'
                lines.append(f'Aperture: {aperture}')

                ratio = focus['aperture'] / np.median(apertures)
                if max(ratio, 1 / ratio) > 1.25:
                    lines.append(f"-> aperture {'wider' if ratio > 1 else 'narrower'} than the other cameras'")

                start, end = focus['sharp']
                lines += [
                    f'Focus: {focus["distance"]:.{decimals}f}{unit} (blur {focus["sharpest"]:.1f} px)',
                    f'Sharp: {start:.{decimals}f} to {end:.{decimals}f}{unit}'
                ]

            lines.append(f'Board seen: {near:.{decimals}f} to {far:.{decimals}f}{unit}')
            if 'sharp' in focus and not focus['sharp'][0] <= middle <= focus['sharp'][1]:
                lines.append(f"-> the middle of the board's positions ({middle:.{decimals}f}{unit}) is out of focus")

        elif focuses:
            lines.append('Focus: unknown (not enough depth or points)')

    noise = [f['noise'] for f in focuses.values() if 'noise' in f]
    notes = [f'\nErrors 1.4x larger at a {np.median(noise):.1f} px blur'] if noise else []

    return format_report('Lens report', report, notes)


def format_rig_errors(rig: 'CameraRig', per_obs_error: np.ndarray) -> str:

    report = {}
    for cam, errors in zip(rig, per_obs_error):
        errors = errors[np.isfinite(errors)]
        report[cam.name] = [
            f'Mean: {errors.mean():.4f} px',
            f'Max: {errors.max():.4f} px'
        ] if errors.size else ['No valid observations']

    return format_report('Reprojection errors', report)
