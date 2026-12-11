from functools import partial
from typing import Callable, Tuple
import numpy as np
from numpy.typing import ArrayLike
from lucida.jaxconf import jit, lax, jnp as xp


# TODO: integrate this better with the rest of geometry/ module



def normal(y):
    """Normal cdf and pdf (Abramowitz & Stegun 7.1.26)"""
    g = xp.exp(-0.5 * y ** 2)
    t = 1 / (1 + 0.2316419 * xp.abs(y))
    tail = 0.5 * g * t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return xp.where(y >= 0, 1 - tail, tail), g * 0.3989422804


@partial(jit, static_argnames=['across'])
def edge_corners(
        image: ArrayLike,       # (H, W) Grayscale
        corners: ArrayLike,     # (N, 2) First guess, px
        u: ArrayLike,           # (N, 2) unit directions of the two edges (through each corner)
        v: ArrayLike,
        su: ArrayLike,          # (N,) square lengths along u and v, px
        sv: ArrayLike,
        clear: float = 1.0,     # White before next black across an edge, in squares
        iters: int = 5,
        across: int = 12        # Samples across each edge
    ):
    """
    X-junctions where the two edges cross. Each edge = a quadratic, its profile black / white (width fitted) /
    black, blurred. Levenberg-Marquardt then Newton for the crossing

    Returns:
        (N, 2) corners, (N,) whether each was refined, (N, 2) blur of the two edges (Gaussian sigma, px)
    """

    f32 = xp.float32

    img = xp.asarray(image, dtype=f32)
    h, w = img.shape[:2]

    corners = xp.asarray(corners, dtype=f32)
    N = corners.shape[0]

    # 2N edges
    P = xp.concatenate([corners, corners])
    U = xp.concatenate([
        xp.asarray(u, dtype=f32),
        xp.asarray(v, dtype=f32)
    ])

    side = xp.concatenate([xp.asarray(su, dtype=f32), xp.asarray(sv, dtype=f32)])
    n = xp.stack([-U[:, 1], U[:, 0]], axis=-1)

    sin = xp.abs(U[:N, 0] * U[N:, 1] - U[:N, 1] * U[N:, 0])

    width = xp.concatenate([side[N:], side[:N]]) * xp.concatenate([sin, sin])    # Squares across each edge

    # Sample across along the other edge, unit normal distance
    other = xp.concatenate([U[N:], U[:N]])
    other = other / (other * n).sum(-1, keepdims=True)

    def pixels(xy):
        ij = xp.round(xy)
        inside = xp.isfinite(ij).all(-1) & (ij >= 0).all(-1) & (ij[..., 0] < w) & (ij[..., 1] < h)
        ij = xp.where(inside[..., None], ij, 0).astype(int)
        return ij, xp.where(inside, img[ij[..., 1], ij[..., 0]], xp.nan)

    f = xp.concatenate([-xp.linspace(0.75, 0.25, 12), xp.linspace(0.25, 0.75, 12)])
    plus = f > 0
    along = P[:, None, :] + (f * side[:, None])[..., None] * U[:, None, :]       # (L, 24, 2)

    # Which side is black (per half)
    probe = xp.minimum(1.5, 0.5 * clear * width)[:, None, None] * n[:, None, :]
    contrast = pixels(along - probe)[1] - pixels(along + probe)[1]      # > 0: black on +n

    seen = xp.isfinite(contrast)

    halves = []
    for side_ in (~plus, plus):
        m = seen & side_
        halves.append(xp.where(m.any(-1), xp.where(m, contrast, 0.0).sum(-1) / xp.maximum(m.sum(-1), 1), xp.nan))

    halves = xp.stack(halves, -1)
    black_plus = xp.where(plus, halves[:, 1:] > 0, halves[:, :1] > 0)[..., None]     # (L, 24, 1)

    white = xp.minimum(clear + 0.1, 0.35) * width[:, None, None]
    black = (0.35 * width)[:, None, None]

    e = xp.linspace(-1.0, 1.0, across)
    ext = xp.where(e < 0, xp.where(black_plus, white, black), xp.where(black_plus, black, white))
    ij, I = pixels(along[:, :, None, :] + (e * ext)[..., None] * other[:, None, None, :])   # (L, 24, across)

    L = 2 * N

    rel = ij - P[:, None, None, :]

    tt = (rel * U[:, None, None, :]).sum(-1).reshape(L, -1) / side[:, None]
    dd = (rel * n[:, None, None, :]).sum(-1).reshape(L, -1)

    sgn = xp.broadcast_to(xp.where(black_plus, -1.0, 1.0), I.shape).reshape(L, -1)    # +1: white on +n

    valid = (xp.isfinite(I) & xp.isfinite(halves).all(-1)[:, None, None]).reshape(L, -1)

    I = xp.where(valid, I.reshape(L, -1), 0.0)
    half = xp.broadcast_to(xp.where(plus, 1.0, -1.0)[None, :, None], ij.shape[:3]).reshape(L, -1)
    tt, dd, sgn, half = (xp.where(valid, a, 0.0).astype(f32) for a in (tt, dd, sgn, half))
    wv = valid.astype(f32)

    def level(on):
        m = wv * on
        return (I * m).sum(-1) / xp.maximum(m.sum(-1), 1.0)

    x0 = sgn * dd
    z = xp.zeros(L, dtype=f32)
    theta = xp.stack([z, z, z, z + 1.0, level(x0 < -0.5 * black[:, 0]), level((x0 > 0.5) & (x0 < clear * width[:, None])),
                      clear * width, z, z], -1)

    # I = lo + (hi - lo) (S(x) - S(x - m)), S = blurred step averaged over the pixel (half-width b)
    b = (0.5 * xp.abs(n).max(-1))[:, None]

    def S(x, sig):
        yp, ym = (x + b) / sig, (x - b) / sig
        (Pp, pp), (Pm, pm) = normal(yp), normal(ym)
        return sig * ((yp * Pp + pp) - (ym * Pm + pm)) / (2 * b), (Pp - Pm) / (2 * b), (pp - pm) / (2 * b)

    def model(theta):
        c0, c1, c2, sig, lo, hi, m0, m1, m2 = (theta[:, i:i + 1] for i in range(9))
        x = sgn * (dd - (c0 + c1 * tt + c2 * tt ** 2))
        m = m0 + m1 * tt + m2 * half

        s1, d1, e1 = S(x, sig)
        s2, d2, e2 = S(x - m, sig)

        k = hi - lo
        J = xp.stack([-k * (d1 - d2) * sgn * tt ** i for i in range(3)]
                     + [k * (e1 - e2), 1 - (s1 - s2), s1 - s2, k * d2, k * d2 * tt, k * d2 * half], -1)
        return lo + k * (s1 - s2) - I, J * wv[..., None]

    def gauss_newton(_, theta):
        r, J = model(theta)
        Jt = xp.swapaxes(J, -1, -2)
        A, g = Jt @ J, (Jt @ (r * wv)[..., None])[..., 0]
        eye = xp.eye(9, dtype=f32)
        A = A + 1e-3 * A * eye + 1e-6 * eye
        good = xp.isfinite(A).all((-1, -2)) & xp.isfinite(g).all(-1)
        step = xp.linalg.solve(xp.where(good[:, None, None], A, eye), xp.where(good[:, None], g, 0.0)[..., None])
        theta = theta - step[..., 0]
        theta = theta.at[:, 3].set(xp.clip(theta[:, 3], 0.05, 0.2 * width))
        m0 = xp.clip(theta[:, 6], 0.5 * clear * width, 1.5 * clear * width)
        return theta.at[:, 6:9].set(xp.stack([m0, xp.clip(theta[:, 7], -0.5 * m0, 0.5 * m0),
                                              xp.clip(theta[:, 8], -0.5 * m0, 0.5 * m0)], -1))

    theta = lax.fori_loop(0, iters, gauss_newton, theta)

    r = model(theta)[0] * wv

    noise = xp.sqrt((r ** 2).sum(-1) / xp.maximum(wv.sum(-1) - 9, 1.0))
    each = wv.reshape(L, 24, -1).sum(-1)
    enough = 2 * across

    fitted = ((each * ~plus).sum(-1) >= enough) & ((each * plus).sum(-1) >= enough) & xp.isfinite(theta).all(-1)
    fitted = fitted & (theta[:, 5] - theta[:, 4] > 4 * noise)

    # Crossing of the 2 curves
    su, sv = side[:N], side[N:]
    cu = theta[:N, :3] / xp.stack([xp.ones_like(su), su, su ** 2], -1)
    cv = theta[N:, :3] / xp.stack([xp.ones_like(sv), sv, sv ** 2], -1)
    u, v, nu, nv = U[:N], U[N:], n[:N], n[N:]

    def crossing(_, ts):
        t, s = ts[:, 0], ts[:, 1]

        q1 = cu[:, 0] + cu[:, 1] * t + cu[:, 2] * t ** 2
        q2 = cv[:, 0] + cv[:, 1] * s + cv[:, 2] * s ** 2

        F = t[:, None] * u + q1[:, None] * nu - s[:, None] * v - q2[:, None] * nv
        J = xp.stack([u + (cu[:, 1] + 2 * cu[:, 2] * t)[:, None] * nu,
                      -v - (cv[:, 1] + 2 * cv[:, 2] * s)[:, None] * nv], axis=-1)

        J = xp.where((xp.abs(xp.linalg.det(J)) > 1e-6)[:, None, None], J, xp.eye(2, dtype=f32))
        return ts - xp.linalg.solve(J, F[..., None])[..., 0]

    t = lax.fori_loop(0, 5, crossing, xp.zeros((N, 2), dtype=f32))[:, 0]
    X = corners + t[:, None] * u + (cu[:, 0] + cu[:, 1] * t + cu[:, 2] * t ** 2)[:, None] * nu

    ok = fitted[:N] & fitted[N:] & xp.isfinite(X).all(-1)

    # Black and white should swap sides (if not, 1st guess was off and the wrong edges were fitted)
    swaps = halves[:, 0] * halves[:, 1] < 0
    ok = ok & swaps[:N] & swaps[N:]
    ok = ok & (xp.linalg.norm(X - corners, axis=-1) <= 0.1 * xp.minimum(su, sv))
    return X, ok, xp.stack([theta[:N, 3], theta[N:, 3]], -1)


def grid(points: np.ndarray, rows: int, cols: int, axes: ArrayLike = None):
    """
    Edges through each corner of a grid (row by row) towards its neighbours, or along `axes`
    ((N, 2, 2), a square along rows and columns, px).

    Returns u, v, su, sv (NaN where unknown)
    """
    P = np.asarray(points, np.float64).reshape(rows, cols, 2)
    padded = np.pad(P, ((1, 1), (1, 1), (0, 0)), constant_values=np.nan)
    out = []

    for j, (a, b) in enumerate(((padded[1:-1, :-2], padded[1:-1, 2:]), (padded[:-2, 1:-1], padded[2:, 1:-1]))):
        a, b = np.where(np.isnan(a), 2 * P - b, a), np.where(np.isnan(b), 2 * P - a, b)
        d = (b - a).reshape(-1, 2)

        if axes is not None:
            d = np.where(np.isfinite(d), d, 2 * np.asarray(axes)[:, j])
        side = np.linalg.norm(d, axis=-1) / 2

        with np.errstate(divide='ignore', invalid='ignore'):
            out += [d / (2 * side[:, None]), side]

    u, su, v, sv = out

    return u, v, su, sv


def refine(
        image: ArrayLike,       # (H, W) grayscale
        points: ArrayLike,      # (N, 2) Corners (NaN where unseen)
        edges: Callable,        # points -> u, v, su, sv (as grid)
        clear: float = 1.0
    ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run edge_corners twice (bands recentred) on all points (fixed shapes).

    Returns:
        (N, 2) corners, (N, 2) blur of the two edges (NaN where not refined)
    """
    points = np.asarray(points, np.float32)

    for last in (False, True):

        P = points.astype(np.float64)
        u, v, su, sv = edges(P)

        sel = np.isfinite(np.c_[u, v, su, sv]).all(-1) & (su > 0) & (sv > 0)
        u, v = np.where(sel[:, None], u, (1, 0)), np.where(sel[:, None], v, (0, 1))
        su, sv = np.where(sel, su, 1.0), np.where(sel, sv, 1.0)

        # ~1 pixel per sample, in a few sizes (compiled + reused)
        band = (min(clear + 0.1, 0.35) + 0.35) * np.median(np.r_[su[sel], sv[sel]]) if sel.any() else 0
        across = 12 if band < 16 else 20 if band < 28 else 32

        X, ok, blur = edge_corners(image, np.where(sel[:, None], P, np.nan), u, v, su, sv,
                             clear=clear, iters=5 if last else 3, across=across)
        ok = np.asarray(ok) & sel

        points = np.where(ok[:, None], np.asarray(X), np.nan if last else points).astype(np.float32)

    return points, np.where(ok[:, None], np.asarray(blur), np.nan).astype(np.float32)
