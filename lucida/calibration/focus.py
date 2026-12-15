import numpy as np
from typing import Optional
from numpy.typing import ArrayLike


FOCUS_MIN_POINTS = 200      # Points needed by fit_focus
FOCUS_MIN_CHANGE = 1.2      # Smallest change of blur over their depths

BLUR_NOISE_MIN_POINTS = 1000    # Points needed by fit_blur_noise
BLUR_NOISE_MIN_CHANGE = 1.5     # Smallest ratio between largest and smallest blurs


def fit_focus(depth: ArrayLike, blur: ArrayLike, focal: float) -> Optional[dict]:
    """
    Focus of a thin lens from the blur at various depths:
        blur ** 2 = sharpest ** 2 + (aperture * focal / 4 * (1 / depth - 1 / distance)) ** 2

    Args:
        depth: Distances of the points along the optical axis
        blur: Their blur (Gaussian sigma, px), NaN where unknown
        focal: Focal length in px

    Returns a dict (lengths in units of depth) or None:
        board:      [5th percentile, median, 95th percentile] of the depths
        sharpest:   Blur at the focus distance (px)
        distance:   Focus distance
        sharp:      [nearest, farthest] depths at which blur < sqrt(2) x sharpest
        aperture:   Diameter of the aperture

        (If sharpest depth was not reached, only 'board', and 'beyond': 'nearer' or 'farther')
    """

    depth = np.ravel(np.asarray(depth, np.float64))
    blur = np.ravel(np.asarray(blur, np.float64))

    ok = np.isfinite(depth) & np.isfinite(blur) & (depth > 0) & (blur > 0.1)    # (0.05 = failed fits)
    if ok.sum() < FOCUS_MIN_POINTS:
        return None

    depth, inv, y = depth[ok], 1.0 / depth[ok], blur[ok] ** 2
    centre, spread = np.median(inv), inv.std()
    if not spread > 1e-9 * centre:
        return None

    # Parabola in 1 / depth, errors relative to blur ** 2
    x = (inv - centre) / spread
    w = 1.0 / y
    for _ in range(30):
        coeffs = np.polyfit(x, y, 2, w=w)
        model = np.maximum(np.polyval(coeffs, x), 0.1)
        res = (y - model) / model
        w = 1.0 / (model * np.sqrt(1.0 + (res / (1.5 * np.median(np.abs(res)) + 1e-9)) ** 2))

    # Depths must change the blur
    lo, hi = np.percentile(x, (2, 98))
    blurs = np.sqrt(np.maximum(np.polyval(coeffs, np.linspace(lo, hi, 50)), 0.01))
    if blurs.max() < FOCUS_MIN_CHANGE * blurs.min():
        return None

    board = np.percentile(depth, (5, 50, 95)).tolist()
    best = -coeffs[1] / (2 * coeffs[0]) if coeffs[0] > 0 else np.inf

    if not lo <= best <= hi:
        return {'board': board, 'beyond': 'nearer' if blurs[-1] < blurs[0] else 'farther'}

    least = max(np.polyval(coeffs, best), 0.01)
    inv_focus = centre + spread * best
    slope = np.sqrt(coeffs[0]) / spread     # blur per 1 / depth
    reach = np.sqrt(least) / slope

    return {
        'board': board,
        'sharpest': float(np.sqrt(least)),
        'distance': float(1.0 / inv_focus),
        'sharp': [float(1.0 / (inv_focus + reach)), float(1.0 / max(inv_focus - reach, 1e-12))],
        'aperture': float(4.0 * slope / focal)
    }


def fit_blur_noise(blur: ArrayLike, error: ArrayLike) -> Optional[float]:
    """
    How fast the errors of points grow with blur:
        error ~ sqrt(1 + (blur / noise) ** 4)

    Args:
        blur: Expected blur of the points (px), NaN where unknown
        error: Points reprojection errors (px), NaN where unseen
    """

    blur = np.ravel(np.asarray(blur, np.float64))
    error = np.ravel(np.asarray(error, np.float64))

    ok = np.isfinite(blur) & np.isfinite(error)
    if ok.sum() < BLUR_NOISE_MIN_POINTS:
        return None

    blur, error = blur[ok], error[ok]
    lo, hi = np.percentile(blur, (2, 98))
    if hi < BLUR_NOISE_MIN_CHANGE * lo:
        return None

    tried = np.geomspace(0.5 * lo, 2.0 * hi, 60)
    costs = []
    for noise in tried:
        growth = np.sqrt(1.0 + (blur / noise) ** 4)

        # Student-t errors (4 degrees of freedom, 2 axes), scale at no blur fitted
        sq = (error / growth) ** 2
        s2 = np.median(sq) + 1e-12

        for _ in range(15):
            s2 = np.mean(6.0 / (4.0 + sq / s2) * sq) / 2.0 + 1e-12

        costs.append(np.mean(np.log(s2) + 2.0 * np.log(growth) + 3.0 * np.log1p(sq / (4.0 * s2))))

    return float(tried[int(np.argmin(costs))])
