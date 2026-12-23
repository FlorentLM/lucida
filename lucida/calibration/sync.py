import logging
from itertools import combinations
from typing import Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from lucida.core.camera_rig import CameraRig
from lucida.geometry import epipolar_distance, fit_fundamental, undistort_to_norm


logger = logging.getLogger(__name__)


# Between 2 cameras at a given lag
MIN_POINTS = 60
MAX_POINTS = 1500           # for speed (subsampled above that)
MIN_OVERLAP = 0.3           # Points seen by both cameras, relative to the best covered lag

# To accept the best lag
MIN_CONTRAST = 1.5          # Error of the other lags / error of the best one
MAX_DRIFT_RATIO = 1.3       # Same offset in both halves of the footage (error / lowest error in that half)
MAX_DISAGREEMENT = 0.5      # Frames between a pair's offset and the final ones


def shift_tracks(points2d: np.ndarray, offsets: np.ndarray, times: Optional[Sequence[np.ndarray]] = None) -> np.ndarray:
    """
    Align points tracks to the first camera's timings (cubic interpolation between frames).

    Args:
        points2d: Tracks over consecutive frames (C, F, N, 2). NaN when missing
        offsets: How late each camera is (C,) (in frames, or absolute in the unit of 'times')
        times: Optional, timestamps for each camera, C arrays (F,) that can have different lengths.
               For cameras with different or irregular frame rates, or with dropped frames

    Returns:
        Synchronised tracks (C, F, N, 2). NaN when missing (or when one of the 4 frames around is missing).
    """

    points2d = np.asarray(points2d, dtype=np.float64)
    F = points2d.shape[1]

    times = [np.arange(F)] * len(points2d) if times is None else [np.asarray(t, dtype=np.float64)[:F] for t in times]

    shifted = np.full_like(points2d, np.nan)

    for out, uv, t, offset in zip(shifted, points2d, times, offsets):

        frames = np.interp(times[0] - offset, t, np.arange(len(t)), left=-10, right=-10)
        i = np.floor(frames + 1e-6).astype(int)
        u = (frames - i)[:, None, None]

        # 4 frames around
        uv = np.pad(uv[:len(t)], ((1, 2), (0, 0), (0, 0)), constant_values=np.nan)
        before, a, b, after = (uv[np.maximum(i + 1 + k, 0)] for k in (-1, 0, 1, 2))
        steps = np.pad(np.diff(t), (1, 2))
        dropped = np.max([steps[np.maximum(i + 1 + k, 0)] for k in (-1, 0, 1)], axis=0) > 1.5 * np.median(np.diff(t))

        cubic = (-u * (u - 1) * (u - 2) / 6 * before + (u + 1) * (u - 1) * (u - 2) / 2 * a
                 - (u + 1) * u * (u - 2) / 2 * b + (u + 1) * u * (u - 1) / 6 * after)
        cubic[dropped] = np.nan

        out[:len(i)] = np.where(np.abs(u) < 1e-6, a, cubic)     # On a frame: no need for neighbours

    return shifted


def find_offsets(
        rig: CameraRig,
        points2d: np.ndarray,
        max_offset: Optional[float] = None,
        times: Optional[Sequence[np.ndarray]] = None
) -> Optional[np.ndarray]:
    """
    Time offsets between cameras, from points tracked.
    Without timestamps, the cameras must run at the same frame rate.

    Args:
        rig: Only intrinsics are used
        points2d: Tracks over consecutive frames (C, F, N, 2). NaN when missing
        max_offset: Largest offset searched between two cameras (in frames, or absolute in the unit of 'times')
        times: Optional, timestamps for each camera, C arrays (F,) that can have different lengths, on
               roughly the same clock. The offsets are then what is left to add.

    Returns:
        How late each camera is (C,) (in frames, or in the unit of 'times'). 0.0 for the first camera.
        None if the motion can't tell, or if no constant offset fits
    """

    points2d = np.asarray(points2d, dtype=np.float64)
    C = len(rig)

    if points2d.ndim != 4 or points2d.shape[0] != C or points2d.shape[-1] != 2:
        raise ValueError(f"points2d must have shape ({C}, F, N, 2), got {points2d.shape}.")
    if times is not None and (len(times) != C or any(len(t) < 2 or (np.diff(t) <= 0).any() for t in times)):
        raise ValueError(f"times must be {C} arrays of increasing timestamps.")
    if C == 1:
        return np.zeros(1)

    period = 1.0

    if times is None:
        times = [np.arange(points2d.shape[1])] * C
    else:
        period = float(np.median(np.diff(times[0])))
        times = [(np.asarray(t, dtype=np.float64) - times[0][0]) / period for t in times]

    max_offset = 30 if max_offset is None else int(np.ceil(max_offset / period))

    seen = np.isfinite(points2d).all(axis=-1)

    norm = np.stack([
        np.asarray(undistort_to_norm(uv, cam.K, cam.D, cam.distortion_model), dtype=np.float64)
            for uv, cam in zip(points2d, rig)
    ])
    norm[~seen] = np.nan

    pairs = {}      # (a, b) -> offset, contrast
    for a, b in combinations(range(C), 2):
        offset, contrast = _pair_offset(norm[[a, b]], (times[a], times[b]), max_offset)
        if contrast >= MIN_CONTRAST:
            pairs[a, b] = offset, contrast

    # Chain the clearest pairs then adjust to all
    offsets = {0: 0.0}

    while len(offsets) < C:
        links = [pair for pair in pairs if (pair[0] in offsets) != (pair[1] in offsets)]

        if not links:
            missing = ', '.join(cam.name for i, cam in enumerate(rig) if i not in offsets)
            logger.error(f"[Sync] No clear constant offset for: {missing}.")
            return None

        a, b = max(links, key=lambda pair: pairs[pair][1])
        if a in offsets:
            offsets[b] = offsets[a] + pairs[a, b][0]
        else:
            offsets[a] = offsets[b] - pairs[a, b][0]

    a, b = np.array(list(pairs)).T
    measured, contrast = np.array(list(pairs.values())).T
    weights = np.minimum(contrast, 20.0)

    def residuals(x):
        x = np.r_[0.0, x]
        return weights * (x[b] - x[a] - measured)

    start = [offsets[c] for c in range(1, C)]
    offsets = np.r_[0.0, least_squares(residuals, start, loss='cauchy', f_scale=0.2).x]

    agree = np.abs(offsets[b] - offsets[a] - measured) < MAX_DISAGREEMENT
    if connected_components(coo_matrix((agree, (a, b)), shape=(C, C)), directed=False)[0] > 1:
        logger.error("[Sync] Offsets between the cameras don't agree with each other.")
        return None

    logger.info(f"[Sync] Offsets (frames): {', '.join(f'{o:.2f}' for o in offsets)}.")

    return offsets * period


def _pair_offset(norm: np.ndarray, times: Sequence[np.ndarray], max_offset: int) -> Tuple[float, float]:
    """
    Offset of camera 2 relative to camera 1 (frames) from their tracks (2, F, N, 2),
    Also returns how much worse the other lags are (0.0 if none is found)
    """

    def errors(lags, used=slice(None)):

        out = np.full(len(lags), np.inf)
        counts = np.zeros(len(lags))

        for k, lag in enumerate(lags):
            A, B = shift_tracks(norm, (0.0, lag), times)[:, used]
            both = np.isfinite(A[..., 0]) & np.isfinite(B[..., 0])
            counts[k] = both.sum()

            if counts[k] >= MIN_POINTS:
                keep = np.linspace(0, counts[k] - 1, int(min(counts[k], MAX_POINTS))).astype(int)
                A = A[both][keep]
                B = B[both][keep]
                out[k] = np.median(epipolar_distance(A, B, fit_fundamental(A, B, robust=True)))

        out[counts < MIN_OVERLAP * counts.max()] = np.inf
        return out

    # Never exactly on a frame (without interpolation, more points and more noise than at other lags)
    lags = np.arange(-2 * max_offset, 2 * max_offset + 1) / 2 + 0.001
    error = errors(lags)

    best = int(np.argmin(error))
    others = error[np.abs(lags - lags[best]) > 2]

    if best in (0, len(lags) - 1) or not np.isfinite(error[best]) or not np.isfinite(others).any():
        return 0.0, 0.0     # end of range. true offset is probably beyond

    contrast = float(others.min() / error[best])

    fine = lags[best] + 0.1 * np.arange(-6, 7)
    lag = fine[np.argmin(errors(fine))]

    # Parabola through the squared errors
    steps = 0.1 * np.arange(-3, 4)
    error = errors(lag + steps)

    if np.isfinite(error).all():
        curve, slope, _ = np.polyfit(steps, error ** 2, 2)
        if curve > 0:
            lag += np.clip(-slope / (2 * curve), -0.1, 0.1)

    # The same offset must fit both halves of the footage
    seen = np.isfinite(shift_tracks(norm, (0.0, lag), times)[..., 0]).all(axis=0).sum(axis=1).cumsum()
    middle = int(np.searchsorted(seen, seen[-1] / 2))

    for half in (slice(None, middle), slice(middle, None)):
        error = errors(np.r_[lag, lags], half)

        if not np.isfinite(error[0]) or error[0] > MAX_DRIFT_RATIO * error[1:].min():
            return float(lag), 0.0

    return float(lag), contrast
