"""
Sparse Jacobian column colouring and bounded Levenberg-Marquardt solver.
"""
from typing import Callable, Optional, Tuple

import numpy as np
from scipy.optimize import OptimizeResult
from scipy.linalg import cho_factor, cho_solve, LinAlgError
from scipy.sparse import (
    bsr_matrix, csr_matrix, diags as sparse_diags, identity as sparse_identity
)
from scipy.sparse.linalg import splu

from lucida.jaxconf import jax, jnp, jit, enable_x64



# Use Cholesky on dense normal equations up to this, sparse LU above this
DENSE_NORMAL_EQUATIONS_MAX_PARAMS = 1000


def color_jacobian_columns(S: csr_matrix) -> np.ndarray:
    """
    Pure NumPy. Greedy colouring of the Jacobian's columns:
        Two params have same colour if no residual depends on both.
        Then each colour only costs a single forward pass.

    Args:
        S: Jacobian sparsity pattern (nb_residuals, nb_params)

    Returns:
        colors: colour index of each parameter (nb_params,)
    """
    S = csr_matrix(S, dtype=np.int32)
    nb_params = S.shape[1]

    conflicts = (S.T @ S).tocsr()   # Columns i and j conflict if they share at least 1 row
    indptr, indices = conflicts.indptr, conflicts.indices
    degrees = np.diff(indptr)

    colors = np.full(nb_params, -1, dtype=np.int64)

    # Most constrained columns first
    for j in np.argsort(-degrees, kind='stable'):
        used = colors[indices[indptr[j]:indptr[j + 1]]]
        used = np.unique(used[used >= 0])
        gaps = np.nonzero(used != np.arange(len(used)))[0]
        colors[j] = gaps[0] if len(gaps) else len(used)

    return colors


class JacobianPattern:
    """
    Structure of a sparse Jacobian (pattern S, column colours) and its normal equations,
    built from the compressed Jacobian (one row per colour) without assembling J.

    The 3 rows (u, v, depth) of camera c, frame p, point n depend on a few groups of parameters:
        Intrinsics of c, Extrinsics of c, Pose of p, and point n (or (p, n))

    The products of the camera and frame groups are summed over the points of each (camera, frame),
    then the products of the points per observation: each block of J^T W J is a sum of one of the two.

    Runs on JAX in float64 (float32 sums make the steps worse on badly conditioned problems).
    The prior rows after the grid go through SciPy.
    """

    def __init__(self, layout, S: csr_matrix, colors: np.ndarray):

        C = layout.nb_cams
        P = layout.nb_frames
        N = layout.nb_points

        n, nb_obs = layout.size, C * P * N

        self.S, self.colors, self.n, self.nb_grid, self.grid = S, colors, n, 3 * nb_obs, (C, P, N)

        self.entry_rows = np.repeat(np.arange(S.shape[0]), np.diff(S.indptr))
        self.entry_colors = colors[S.indices]

        obs = np.arange(nb_obs).reshape(C, P, N)
        self.rows = np.stack([2 * obs, 2 * obs + 1, 2 * nb_obs + obs], axis=-1)     # (C, P, N, 3)

        # Groups: (key axes, columns (*key, width), -1 for none)
        groups = []

        if layout.intrinsics_dim and ('K' in layout or 'D' in layout):
            groups.append(('c', np.array([layout.intrinsics_indices(c) for c in range(C)])))

        if 'extrinsics' in layout:
            idx = np.full((C, 6), -1)
            for k, c in enumerate(layout.optim_cams):
                idx[c] = layout.extrinsics_indices(k)

            groups.append(('c', idx))

        if 'object_poses' in layout:
            start, p = layout.blocks['object_poses'].start, 3 * np.arange(P)[:, None] + np.arange(3)
            groups.append(('p', start + np.concatenate([p, 3 * P + p], axis=1)))

        # Groups with n (points) are last
        if 'object_points' in layout:
            start = layout.blocks['object_points'].start

            if 'poses' in layout.fixed:
                groups.append(('pn', start + 3 * np.arange(P * N).reshape(P, N, 1) + np.arange(3)))
            else:
                groups.append(('n', start + 3 * np.arange(N)[:, None] + np.arange(3)))

        def on_grid(axes, a):
            return a.reshape(tuple(a.shape[axes.index(x)] if x in axes else 1 for x in 'cpn') + a.shape[len(axes):])

        widths = [idx.shape[-1] for _, idx in groups]
        offsets = np.concatenate([[0], np.cumsum(widths)]).astype(int)
        cols = [slice(offsets[g], offsets[g + 1]) for g in range(len(groups))]
        self.kc = int(sum(w for (axes, _), w in zip(groups, widths) if 'n' not in axes))    # camera, frame groups

        # Where values for all groups are in the (flat) compressed Jacobian, on the (C, P, N, 3, k) grid
        col = np.concatenate([
            np.broadcast_to(on_grid(axes, idx), (C, P, N, idx.shape[-1])) for axes, idx in groups
        ], axis=-1)[:, :, :, None, :]

        self.gather = colors[np.maximum(col, 0)] * S.shape[0] + self.rows[..., None]
        self.groups = [(axes, idx, cols[g]) for g, (axes, idx) in enumerate(groups)]

        # Blocks (i <= j) and their entries' positions in H (and the transposed ones)
        targets, self.blocks, keeps = [], [], []
        for i, (ax_i, idx_i) in enumerate(groups):

            for j in range(i, len(groups)):
                ax_j, idx_j = groups[j]
                axes = ax_i if i == j else ''.join(x for x in 'cpn' if x in ax_i or x in ax_j)
                shape = tuple({'c': C, 'p': P, 'n': N}[x] for x in axes)

                def expand(ax, idx):
                    a = on_grid(ax, idx)
                    a = a.reshape(tuple(a.shape[k] for k, x in enumerate('cpn') if x in axes) + idx.shape[len(ax):])
                    return np.broadcast_to(a, shape + idx.shape[len(ax):])

                r, c = np.broadcast_arrays(expand(ax_i, idx_i)[..., :, None], expand(ax_j, idx_j)[..., None, :])
                keep = np.flatnonzero((r >= 0) & (c >= 0))

                r, c = r.ravel()[keep], c.ravel()[keep]
                pairs = [(r, c)] if i == j else [(r, c), (c, r)]
                targets += pairs

                fine = 'n' in ax_j      # Products per observation (j = points group)
                summed = tuple(k for k, x in enumerate('cpn' if fine else 'cp') if x not in axes)
                self.blocks.append((fine, summed, cols[i], cols[j], len(pairs)))
                keeps.append(keep)

        # Prior rows
        rest = csr_matrix(S[self.nb_grid:])
        rest_rows, rest_cols = (rest.T @ rest).nonzero()
        targets.append((rest_rows, rest_cols))

        r = np.concatenate([t[0] for t in targets])
        c = np.concatenate([t[1] for t in targets])

        keys = np.unique(r.astype(np.int64) * n + c)

        self.H_rows, self.H_cols = keys // n, keys % n
        self.H_indptr = np.searchsorted(self.H_rows, np.arange(n + 1))
        self.H_indices = self.H_cols.astype(np.int32)

        self.keys = keys

        self.positions = np.concatenate([
            np.searchsorted(keys, t[0].astype(np.int64) * n + t[1]) for t in targets[:-1]
        ] + [np.zeros(0, dtype=np.int64)])

        self.rest_shape, self.rest_indices, self.rest_indptr = rest.shape, rest.indices, rest.indptr

        self.rest_entry_rows = self.nb_grid + np.repeat(np.arange(rest.shape[0]), np.diff(rest.indptr))
        self.rest_entry_colors = colors[rest.indices]

        with enable_x64(True):
            self._indices = (jnp.asarray(self.gather), jnp.asarray(self.rows), tuple(jnp.asarray(k) for k in keeps))

        self._grid_fn = None

    def tocsr(self, Jc: np.ndarray) -> csr_matrix:
        S = self.S
        mat = csr_matrix(
            (Jc[self.entry_colors, self.entry_rows].astype(np.float64), S.indices, S.indptr),
            shape=S.shape
        )
        return mat

    def _grid(self, Jc, weights, f, gather, rows, keeps):
        """
        g per group and the values of the blocks of H, from the rows of the (C, P, N, 3) grid
        Runs on JAX in float64
        """

        C, P, N = self.grid
        kc = self.kc

        # Rows weighted by sqrt(w): J^T W J = Vs^T Vs, J^T W f = Vs^T (sqrt(w) f)
        sw = jnp.sqrt(weights[:self.nb_grid])
        V = Jc.astype(jnp.float64).ravel()[gather] * sw[rows][..., None]    # (C, P, N, 3, k)
        fs = (sw * f[:self.nb_grid])[rows]                                  # (C, P, N, 3)

        # Camera and frame groups: summed over each (camera, frame) points
        A = V[..., :kc].reshape(C * P, 3 * N, kc)
        M_cp = jnp.matmul(A.transpose(0, 2, 1), A).reshape(C, P, kc, kc)
        G_cp = jnp.matmul(fs.reshape(C * P, 1, 3 * N), A).reshape(C, P, kc)

        # Points: per observation
        M_obs = G_obs = None
        if V.shape[-1] > kc:
            Vf = V[..., kc:]
            M_obs = jnp.matmul(Vf.swapaxes(-1, -2), V)     # (C, P, N, kf, k)
            G_obs = jnp.matmul(fs[..., None, :], Vf)[..., 0, :]

        gs = []
        for axes, idx, cols in self.groups:
            if 'n' in axes:
                gs.append(G_obs.sum(axis=tuple(k for k, x in enumerate('cpn') if x not in axes)))
            else:
                gs.append(G_cp[..., cols].sum(axis=tuple(k for k, x in enumerate('cp') if x not in axes)))

        sums, values = {}, []
        for (fine, summed, ci, cj, nb), keep in zip(self.blocks, keeps):
            if (fine, summed) not in sums:
                M = M_obs if fine else M_cp
                sums[(fine, summed)] = M.sum(axis=summed) if summed else M

            R = sums[(fine, summed)]

            if fine:
                b = R[..., :, ci].swapaxes(-1, -2) if ci.start < kc else R[..., :, ci]
            else:
                b = R[..., ci, cj]

            values += [b.ravel()[keep]] * nb

        return gs, jnp.concatenate(values)

    def normal_equations(self, Jc: np.ndarray, weights: np.ndarray, f: np.ndarray, scale: np.ndarray):
        """
        g = Js^T W f, H = Js^T W Js with Js = J diag(scale)
        """

        with enable_x64(True):
            if self._grid_fn is None:
                self._grid_fn = jit(self._grid)

            gs, values = self._grid_fn(Jc, weights, f, *self._indices)
            gs, values = [np.asarray(x) for x in gs], [np.asarray(values)]

        g = np.zeros(self.n)
        for (axes, idx, cols), gk in zip(self.groups, gs):
            ok = idx >= 0
            np.add.at(g, idx[ok], gk[ok])

        # Prior rows
        rows = slice(self.nb_grid, None)
        J_rest = csr_matrix(
            (Jc[self.rest_entry_colors, self.rest_entry_rows].astype(np.float64), self.rest_indices, self.rest_indptr),
            shape=self.rest_shape
        )

        g += J_rest.T @ (weights[rows] * f[rows])
        H_rest = (J_rest.T @ sparse_diags(weights[rows]) @ J_rest).tocoo()

        positions = np.concatenate([
            self.positions,
            np.searchsorted(self.keys, H_rest.row.astype(np.int64) * self.n + H_rest.col)
        ])

        values.append(H_rest.data)

        data = np.bincount(positions, weights=np.concatenate(values), minlength=len(self.keys))
        data *= scale[self.H_rows] * scale[self.H_cols]

        H = csr_matrix((data, self.H_indices, self.H_indptr), shape=(self.n, self.n))

        return g * scale, H


class CompressedJacobian:
    """Jacobian as its compressed form (nb_colours, nb_rows) and pattern."""

    def __init__(self, pattern: JacobianPattern, Jc: np.ndarray):
        self.pattern, self.Jc = pattern, Jc

    def tocsr(self) -> csr_matrix:
        return self.pattern.tocsr(self.Jc)

    def normal_equations(self, weights, f, scale):
        return self.pattern.normal_equations(self.Jc, weights, f, scale)


class SchurSolver:
    """
    Solves (H + mu I) p = rhs by eliminating the per-frame / per-point blocks.

    Only a small dense camera system is factorised. Exact like a direct solve.
    Parameters not in 'free' get p = 0.
    """

    def __init__(self, H, free: np.ndarray, nc: int, b: int, order: np.ndarray):
        n = H.shape[0]
        self.perm = np.concatenate([np.arange(nc), nc + order])
        self.nc, self.b, self.m = nc, b, (n - nc) // b

        # Fixed parameters -> 0
        self.free = free[self.perm]
        f = sparse_diags(self.free.astype(np.float64))
        Hp = (f @ csr_matrix(H)[self.perm][:, self.perm] @ f).tocsr()

        D = Hp[nc:, nc:].tocoo()
        self.ok = not np.any(D.row // b != D.col // b)
        if not self.ok:
            return      # Local parameters coupled to each other

        self.D_blocks = np.zeros((self.m, b, b))
        np.add.at(self.D_blocks, (D.row // b, D.row % b, D.col % b), D.data)
        fixed_local = ~self.free[nc:]
        self.D_blocks.reshape(self.m, b * b)[:, ::b + 1] += fixed_local.reshape(self.m, b)     # fixed -> identity

        self.B = Hp[:nc, nc:].tocsr()
        self.A = Hp[:nc, :nc].toarray()
        self.A[np.diag_indices(nc)] += ~self.free[:nc]

    def solve(self, rhs: np.ndarray, mu: float) -> np.ndarray:
        nc, b, m = self.nc, self.b, self.m
        rhs = np.where(self.free, rhs[self.perm], 0.0)

        D = self.D_blocks + mu * np.eye(b)
        np.linalg.cholesky(D)    # not positive definite -> raises LinalgError
        D_inv = np.linalg.inv(D)

        def apply_D_inv(v):
            return np.einsum('kij,kj->ki', D_inv, v.reshape(m, b)).ravel()

        y = apply_D_inv(rhs[nc:])
        if nc:
            S = self.A + mu * np.eye(nc) - (self.B @ bsr_matrix((D_inv, np.arange(m), np.arange(m + 1)),
                                                                  shape=(m * b, m * b)) @ self.B.T).toarray()
            p_cam = cho_solve(cho_factor(S, lower=True, overwrite_a=True, check_finite=False),
                              rhs[:nc] - self.B @ y, check_finite=False)
            p_local = y - apply_D_inv(self.B.T @ p_cam)
        else:
            p_cam, p_local = np.zeros(0), y

        p = np.empty_like(rhs)
        p[self.perm] = np.concatenate([p_cam, p_local])
        return p


def sparse_least_squares(
        fun, jac, x0,
        lb, ub,
        x_scale,
        f_scale: float = 2.5,
        tolerance: float = 1e-6,
        max_nfev: int = 500,
        local_blocks: Optional[Tuple[int, int, np.ndarray]] = None,
        nb_robust: Optional[int] = None,
        basis: Optional[Callable] = None
    ) -> OptimizeResult:
    """
    Bounded Levenberg-Marquardt on the normal equations for sparse Jacobians.
    Same cost (Cauchy loss) and same kind of result as least_squares(loss='cauchy').

    SciPy's exact solver needs an SVD of J per iteration (that's way too slow), and
    its iterative one (LSMR) stops far from the optimum on the badly conditioned
    Jacobians we get with strong priors.

    Solving (J^T W J + mu I) p = -J^T W f directly has neither of these problems.
    Bounds are handled by projection.

    Args:
        fun: x -> residuals (m,)
        jac: x -> Jacobian (m, n), Scipy sparse matrix or CompressedJacobian
        x0: Start vector
        lb, ub: Bounds
        x_scale: Typical scale of each variable (n,)
        f_scale: Soft margin between inlier and outlier residuals
        tolerance: ftol, xtol and gtol like in least_squares, but with x in units of x_scale relative to x0
        max_nfev: Maximum number of function evaluations
        local_blocks: (offset, block size, order) from _local_block_layout: these parameters are eliminated
            (Schur complement) instead of solving the whole system
        nb_robust: The Cauchy loss applies to the first nb_robust residuals, the others are plain squares
            (None: to all of them)
        basis: x -> (n, n) sparse matrix or None. The steps are solved for q, with step = basis @ q: same steps
            without damping, but directions that a column of the basis follows are no longer held back by it
    """

    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)

    scale = np.asarray(x_scale, dtype=np.float64) * np.ones_like(lb)
    x = x_init = np.clip(np.asarray(x0, dtype=np.float64), lb, ub)
    c2 = float(f_scale) ** 2

    def robust_cost(residuals):
        sq = residuals * residuals
        return 0.5 * (c2 * float(np.sum(np.log1p(sq[:nb_robust] / c2))) + float(np.sum(sq[len(sq) if nb_robust is None else nb_robust:])))

    def solve_damped(H, rhs, mu):
        """
        Solves (H + mu I) p = rhs
        """
        if H.shape[0] == 0:
            return np.zeros(0)
        try:
            if H.shape[0] <= DENSE_NORMAL_EQUATIONS_MAX_PARAMS:
                A = H.toarray()
                A[np.diag_indices_from(A)] += mu
                p = cho_solve(cho_factor(A, lower=True, overwrite_a=True, check_finite=False), rhs, check_finite=False)
            else:
                A = (H + mu * sparse_identity(H.shape[0], format='csc')).tocsc()
                p = splu(A, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0).solve(rhs)

        except (LinAlgError, RuntimeError, ValueError):
            return None

        if not np.all(np.isfinite(p)):
            # Matrix is not numerically positive definite
            return None

        return p

    f = np.asarray(fun(x), dtype=np.float64)
    nfev, njev = 1, 0
    cost = robust_cost(f)
    if not np.isfinite(cost):
        raise ValueError("Residuals are not finite at the initial point.")

    status, mu, nu = None, None, 2.0
    J = H = g = free = B = None
    need_linearisation = True
    stopped = None

    while status is None:

        if need_linearisation:
            J = jac(x)
            njev += 1

            weights = np.ones_like(f)
            weights[:nb_robust] = 1.0 / (1.0 + f[:nb_robust] ** 2 / c2)

            if isinstance(J, CompressedJacobian):
                g, H = J.normal_equations(weights, f, scale)

            else:
                Js = csr_matrix(J, dtype=np.float64) @ sparse_diags(scale)     # Jacobian wrt x / x_scale
                g = np.asarray(Js.T @ (weights * f)).ravel()
                H = (Js.T @ sparse_diags(weights) @ Js).tocsr()

            # System of the step (H_step, g_step)
            B = basis(x) if basis is not None else None
            H_step, g_step = H, g
            if B is not None:
                B = sparse_diags(1.0 / scale) @ B @ sparse_diags(scale)
                H_step, g_step = (B.T @ H @ B).tocsr(), B.T @ g

            free = ~(((x <= lb) & (g > 0)) | ((x >= ub) & (g < 0)))
            if mu is None:
                mu = 1e-3 * max(float(H_step.diagonal().max()), 1e-12)

            schur = None
            if local_blocks is not None and len(x) > DENSE_NORMAL_EQUATIONS_MAX_PARAMS:
                schur = SchurSolver(H_step, free, *local_blocks)
                if not schur.ok:
                    schur, local_blocks = None, None    # Same sparsity at every iteration

            need_linearisation = False

            if not free.any() or np.max(np.abs(g[free] / scale[free])) < tolerance:
                status = 1
                break

        if nfev >= max_nfev:
            status = stopped or 0
            break

        idx = np.nonzero(free)[0]
        if schur is not None:
            try:
                p_free = schur.solve(-g_step, mu)[idx]
                if not np.all(np.isfinite(p_free)):
                    p_free = None
            except (LinAlgError, ValueError):
                p_free = None
        else:
            p_free = solve_damped(H_step[idx][:, idx], -g_step[idx], mu)

        if p_free is None:
            mu, nu = mu * nu, nu * 2.0
            if not np.isfinite(mu) or mu > 1e30:
                status = 3
            continue

        if B is not None:
            p_free = B[idx][:, idx] @ p_free

        x_new = x.copy()
        x_new[idx] = np.clip(x[idx] + scale[idx] * p_free, lb[idx], ub[idx])
        step = x_new - x
        p = step / scale

        # In units of x_scale relative to initial point (units and world origin independent)
        step_norm, x_norm = float(np.linalg.norm(p)), float(np.linalg.norm((x - x_init) / scale))
        predicted = -float(g @ p + 0.5 * p @ (H @ p))

        nfev += 1

        f_new = np.asarray(fun(x_new), dtype=np.float64)
        cost_new = robust_cost(f_new)
        actual = cost - cost_new

        ratio = actual / predicted if predicted > 0 and np.isfinite(cost_new) else -1.0
        if ratio > 1e-4:
            x, f, cost = x_new, f_new, cost_new
            mu, nu = mu * max(1.0 / 3.0, 1.0 - (2.0 * ratio - 1.0) ** 3), 2.0

            need_linearisation = True

            ftol_reached = actual < tolerance * cost and ratio > 0.25
            xtol_reached = step_norm < tolerance * (tolerance + x_norm)
            if ftol_reached or xtol_reached:
                status = 4 if (ftol_reached and xtol_reached) else (2 if ftol_reached else 3)
            if actual >= tolerance * cost:
                stopped = None
        else:
            mu, nu = mu * nu, nu * 2.0
            if step_norm < tolerance * (tolerance + x_norm) or not np.isfinite(mu):
                status = 3

        if status is not None and stopped is None:
            # Damped steps gain nothing along a flat valley, that's not convergence
            status, stopped = None, status
            mu, nu = 1e-11 * max(float(H_step.diagonal().max()), 1e-12), 2.0

    messages = {
        0: 'The maximum number of function evaluations is exceeded.',
        1: '`gtol` termination condition is satisfied.',
        2: '`ftol` termination condition is satisfied.',
        3: '`xtol` termination condition is satisfied.',
        4: 'Both `ftol` and `xtol` termination conditions are satisfied.'
    }

    g_raw = g / scale
    return OptimizeResult(
        x=x, cost=cost, fun=f, jac=J.tocsr(), grad=g_raw,
        optimality=float(np.max(np.abs(g_raw[free]))) if free.any() else 0.0,
        active_mask=np.where(free, 0, np.where(x <= lb, -1, 1)),
        nfev=nfev, njev=njev, status=status, message=messages[status], success=status > 0
    )
