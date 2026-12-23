import csv
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from lucida.utils import probe_video


EXTENSIONS = ('.csv', '.tsv', '.txt', '.npy')


def load_timestamps(
        videos: Sequence[Union[str, Path]],
        folder: Optional[Union[str, Path]] = None
) -> Tuple[List[np.ndarray], bool]:
    """
    Find and read the timestamps of videos:
        - one file per video, named after it (cam.csv, cam_frames.csv, cam_timestamps.txt, cam.npy... for cam.mp4)
        - one table for all the cameras (with a camera column)

    Tables can have other columns, or no header, can be in any unit, or dates.

    Args:
        videos: One per camera
        folder: Where the timestamps are. By default, next to the videos (or in a 'timestamps' subfolder)

    Returns:
        times: Timestamps of each camera, in frames of the first one
        common_clock: False if the cameras have separate clocks. Their times are then only aligned roughly (from
                      mokap's frame counts, or as if the videos started together) and need a search (max_offset)
    """

    videos = [Path(v) for v in videos]
    folders = [Path(folder)] if folder else [videos[0].parent, videos[0].parent / 'timestamps']
    files = sorted(f for d in folders if d.is_dir() for f in d.iterdir() if f.suffix.lower() in EXTENSIONS)

    tables = _per_video(videos, files) or _shared_table(videos, files)
    if not tables:
        raise ValueError(f"No timestamps found in {folders[0]}")

    for video, table in zip(videos, tables):
        nb_frames = probe_video(video)['num_frames']
        if len(table['time']) != nb_frames:
            raise ValueError(f"{len(table['time'])} timestamps for the {nb_frames} frames of {video.name}")

    def counts(name):
        columns = [table.get(name) for table in tables]
        return None if any(c is None or not np.isfinite(c).all() for c in columns) else columns

    times = [table['time'] for table in tables]

    triggers = counts('trigger_index')
    frames = counts('sync_index')

    overlap = max(t[0] for t in times) < min(t[-1] for t in times)
    common_clock = triggers is not None or (frames is None and overlap)

    if triggers is not None:
        times = triggers

    elif frames is not None:        # each camera's clock, set from the computer's
        period = np.median([np.ptp(t) / max(np.ptp(f), 1) for t, f in zip(times, frames)])
        times = [t - np.median(t - f * period) for t, f in zip(times, frames)]

    elif not overlap:
        times = [t - t[0] for t in times]

    for video, t in zip(videos, times):
        if len(t) < 2 or (np.diff(t) <= 0).any():
            raise ValueError(f"The timestamps of {video.name} are not increasing")

    start = times[0][0]
    period = np.median(np.diff(times[0]))

    return [(t - start) / period for t in times], common_clock


def _per_video(videos: Sequence[Path], files: Sequence[Path]) -> Optional[List[Dict[str, np.ndarray]]]:
    """Table named after each video. or None,."""

    tables = []

    for video in videos:

        named = [f for f in files if re.match(re.escape(video.stem) + r'([^a-zA-Z0-9]|$)', f.stem)
                 and not any(f.stem.startswith(v.stem) and len(v.stem) > len(video.stem) for v in videos)]
        found = {f.name: table for f in named if 'time' in (table := _read_table(f))}

        if len(found) > 1:
            raise ValueError(f"Several timestamps files for {video.name}: {', '.join(found)}")

        tables.extend(found.values())

    if tables and len(tables) < len(videos):
        raise ValueError(f"Timestamps found for {len(tables)} of the {len(videos)} videos")

    return tables


def _shared_table(videos: Sequence[Path], files: Sequence[Path]) -> Optional[List[Dict[str, np.ndarray]]]:
    """Rows of each video from a table that has a camera column. or None."""

    found = {f.name: table for f in files if {'time', 'camera'} <= (table := _read_table(f)).keys()}

    if len(found) > 1:
        raise ValueError(f"Several timestamps files: {', '.join(found)}")

    if not found:
        return None

    def words(name):
        return {str(int(w)) if w.isdigit() else w for w in re.findall(r'[a-z]+|\d+', name.lower())}

    table = next(iter(found.values()))
    cameras = np.unique(table['camera'])
    tables = []

    common = set.intersection(*(words(v.stem) for v in videos)) if len(videos) > 1 else set()

    for video in videos:
        matches = [c for c in cameras if words(c) - common == words(video.stem) - common]
        if len(matches) != 1:
            raise ValueError(f"No single camera for {video.name} in {next(iter(found))} (it has {', '.join(cameras)})")

        rows = table['camera'] == matches[0]

        tables.append({column: values[rows] for column, values in table.items()})

    return tables


def _read_table(path: Path) -> Dict[str, np.ndarray]:

    if path.suffix.lower() == '.npy':
        array = np.load(path)
        if array.ndim > 2 or not np.issubdtype(array.dtype, np.number):
            return {}

        array = np.atleast_2d(array)
        names, columns = None, list(array if array.shape[0] < array.shape[1] else array.T)

    else:
        text = path.read_text(encoding='utf-8-sig', errors='replace')
        lines = [line for line in text.splitlines() if line.strip() and not line.startswith('#')]

        if not lines:
            return {}

        delimiter = next((d for d in '\t;,' if d in lines[0]), '\t')
        rows = [[value.strip() for value in row] for row in csv.reader(lines, delimiter=delimiter)]

        names = None
        if np.isnan(_to_numbers(rows[0])).all():
            names = [re.sub(r'\W+', '_', name.lower()) for name in rows.pop(0)]

        rows = [row for row in rows if len(row) == len(rows[0])]
        columns = [np.array(column) for column in zip(*rows)]

    if names is None:
        # No header: only the column that increases (besides frame numbers)
        columns = [_to_numbers(column) for column in columns]
        times = [c for c in columns if len(c) > 1 and (np.diff(c) > 0).all()]

        if len(times) > 1:
            times = [c for c in times if not (np.diff(c) == 1).all()]

        return {'time': times[0]} if len(times) == 1 else {}

    table = dict(zip(names, columns))
    time = next((n for n in ('timestamp', 'timestamps', 'time', 'frame_time') if n in table),
                next((n for n in names if 'time' in n), None))
    camera = next((n for n in names if re.match(r'cam(era)?(_|$)', n)), None)

    out = {n: _to_numbers(table[n]) for n in ('trigger_index', 'sync_index') if n in table}

    if time is not None:
        out['time'] = _to_numbers(table[time])
    if camera is not None:
        out['camera'] = table[camera]

    return out


def _to_numbers(values: Sequence) -> np.ndarray:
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
