"""
Sparse Jacobian (sparsity pattern, column colouring) and bounded Levenberg-Marquardt solver.
"""
from typing import Optional, Tuple

import numpy as np
from scipy.optimize import OptimizeResult
from scipy.linalg import cho_factor, cho_solve, LinAlgError
from scipy.sparse import (
    bsr_matrix, csr_matrix, diags as sparse_diags, identity as sparse_identity, vstack as sparse_vstack
)
from scipy.sparse.linalg import splu

from .priors import PriorInfo


# Use Cholesky on dense normal equations up to this, sparse LU above this
DENSE_NORMAL_EQUATIONS_MAX_PARAMS = 1000


def jacobian_sparsity(spec, prior_info: Optional[PriorInfo]) -> csr_matrix:
    """
    Pure NumPy. Creates the Jacobian sparsity matrix.
    This runs once at setup.

    When covariance priors are used, the prior blocks are fully dense (not diagonal)
    since the SRIM couples all parameters within each block.
    """
    cfg = spec['config']
    C, P, N = cfg['nb_cams'], cfg['nb_frames'], cfg['nb_points']
    optim_cam_indices = np.array(cfg['optim_cam_indices'], dtype=np.int64)

    nb_residuals = 2 * P * C * N
    nb_depth_residuals = P * C * N
    nb_params = spec['total_size']

    is_shared = cfg['shared_intrinsics'] and C > 1
    nb_intr_sets = 1 if is_shared else C

    # One observation per (camera, frame, point), same order as residuals
    nb_obs = C * P * N
    obs = np.arange(nb_obs)
    c_idx, p_idx, n_idx = np.unravel_index(obs, (C, P, N))

    obs_rows, obs_cols = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.int64)]

    def depends(rows, first_cols, width):
        obs_rows.append(np.repeat(rows, width))
        obs_cols.append((np.asarray(first_cols)[:, None] + np.arange(width)[None, :]).ravel())

    # Dependency on camera intrinsics
    intr_set_idx = np.zeros(nb_obs, dtype=np.int64) if is_shared else c_idx

    for block in ('K', 'D'):
        if block in spec['blocks']:
            info = spec['blocks'][block]
            size_per_set = info['size'] // nb_intr_sets
            depends(obs, info['offset'] + intr_set_idx * size_per_set, size_per_set)

    # Dependency on camera extrinsics
    if 'extrinsics' in spec['blocks']:
        info = spec['blocks']['extrinsics']
        nb_optim_cams = len(optim_cam_indices)
        optim_pos = np.full(C, -1, dtype=np.int64)
        optim_pos[optim_cam_indices] = np.arange(nb_optim_cams)

        movable = optim_pos[c_idx] >= 0
        pos = optim_pos[c_idx[movable]]
        depends(obs[movable], info['offset'] + pos * 3, 3)
        depends(obs[movable], info['offset'] + nb_optim_cams * 3 + pos * 3, 3)

    # Dependency on structure poses
    if 'object_poses' in spec['blocks']:
        info = spec['blocks']['object_poses']
        depends(obs, info['offset'] + p_idx * 3, 3)
        depends(obs, info['offset'] + P * 3 + p_idx * 3, 3)

    # Dependency on 3D points
    if 'object_points' in spec['blocks']:
        info = spec['blocks']['object_points']

        if not cfg['fix_object_poses']:
            # Rigid object (calibration board) with poses optimised: all frames refer to same N points
            point_idx_in_optim_vector = n_idx
        else:
            # Scaffolding and non-rigid objects (animal): unique set of N points per frame
            point_idx_in_optim_vector = p_idx * N + n_idx

        depends(obs, info['offset'] + point_idx_in_optim_vector * 3, 3)

    obs_rows = np.concatenate(obs_rows)
    obs_cols = np.concatenate(obs_cols)
    S_obs = csr_matrix((np.ones(len(obs_rows), dtype=bool), (obs_rows, obs_cols)), shape=(nb_obs, nb_params))

    # 2 reproj rows (u, v) + 1 depth barrier row per observation
    S =sparse_vstack([S_obs[np.repeat(obs, 2)], S_obs], format='lil')

    curr_row = nb_residuals + nb_depth_residuals

    # Sparsity for covariance-based priors
    if prior_info is not None:
        if prior_info.extrinsics_srim is not None and 'extrinsics' in spec['blocks']:
            nb_optim_cams = len(optim_cam_indices)
            info = spec['blocks']['extrinsics']

            S.resize(curr_row + 6 * nb_optim_cams, nb_params)

            for cam_pos in range(nb_optim_cams):
                # Residual rows for this camera
                res_start = curr_row + cam_pos * 6

                # Parameter columns for this camera's rvec and tvec
                r_col = info['offset'] + cam_pos * 3
                t_col = info['offset'] + nb_optim_cams * 3 + cam_pos * 3

                # Dense block: all 6 residuals depend on all 6 params
                S[res_start:res_start + 6, r_col:r_col + 3] = True
                S[res_start:res_start + 6, t_col:t_col + 3] = True

            curr_row += 6 * nb_optim_cams

        # Intrinsics priors: each set's residuals depend on all its params
        if prior_info.intrinsics_srim is not None:
            # Determine total intrinsics dimension per set
            nb_K = 0
            nb_D = 0

            if 'K' in spec['blocks']:
                nb_K = 3 if cfg['fix_aspect_ratio'] else 4

            if 'D' in spec['blocks']:
                nb_D = cfg['n_d_size']

            intr_dim = nb_K + nb_D

            S.resize(curr_row + nb_intr_sets * intr_dim, nb_params)

            for set_idx in range(nb_intr_sets):
                res_start = curr_row + set_idx * intr_dim

                # All residuals for this set depend on all params for this set
                if 'K' in spec['blocks']:
                    info_K = spec['blocks']['K']
                    size_per_set_K = info_K['size'] // nb_intr_sets
                    col_K = info_K['offset'] + set_idx * size_per_set_K
                    S[res_start:res_start + intr_dim, col_K:col_K + size_per_set_K] = True

                if 'D' in spec['blocks']:
                    info_D = spec['blocks']['D']
                    size_per_set_D = info_D['size'] // nb_intr_sets
                    col_D = info_D['offset'] + set_idx * size_per_set_D
                    S[res_start:res_start + intr_dim, col_D:col_D + size_per_set_D] = True

    return S.tocsr()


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

    conflicts = (S.T @ S).tocsr()   # columns i and j conflict if they share at least 1 row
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
        local_blocks: Optional[Tuple[int, int, np.ndarray]] = None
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
        jac: x -> Jacobian (m, n), Scipy sparse matrix
        x0: Start vector
        lb, ub: Bounds
        x_scale: Typical scale of each variable (n,)
        f_scale: Soft margin between inlier and outlier residuals
        tolerance: ftol, xtol and gtol like in least_squares, but with x in units of x_scale relative to x0
        max_nfev: Maximum number of function evaluations
        local_blocks: (offset, block size, order) from _local_block_layout: these parameters are eliminated
            (Schur complement) instead of solving the whole system
    """

    lb = np.asarray(lb, dtype=np.float64)
    ub = np.asarray(ub, dtype=np.float64)

    scale = np.asarray(x_scale, dtype=np.float64) * np.ones_like(lb)
    x = x_init = np.clip(np.asarray(x0, dtype=np.float64), lb, ub)
    c2 = float(f_scale) ** 2

    def robust_cost(residuals):
        return 0.5 * c2 * float(np.sum(np.log1p(residuals * residuals / c2)))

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
    J = H = g = free = None
    need_linearisation = True

    while status is None:

        if need_linearisation:
            J = csr_matrix(jac(x), dtype=np.float64)
            njev += 1

            weights = 1.0 / (1.0 + f * f / c2)
            Js = J @ sparse_diags(scale)         # Jacobian wrt x / x_scale
            g = np.asarray(Js.T @ (weights * f)).ravel()
            H = (Js.T @ sparse_diags(weights) @ Js).tocsr()

            free = ~(((x <= lb) & (g > 0)) | ((x >= ub) & (g < 0)))
            if mu is None:
                mu = 1e-3 * max(float(H.diagonal().max()), 1e-12)

            schur = None
            if local_blocks is not None and len(x) > DENSE_NORMAL_EQUATIONS_MAX_PARAMS:
                schur = SchurSolver(H, free, *local_blocks)
                if not schur.ok:
                    schur, local_blocks = None, None    # Same sparsity at every iteration

            need_linearisation = False

            if not free.any() or np.max(np.abs(g[free] / scale[free])) < tolerance:
                status = 1
                break

        if nfev >= max_nfev:
            status = 0
            break

        idx = np.nonzero(free)[0]
        if schur is not None:
            try:
                p_free = schur.solve(-g, mu)[idx]
                if not np.all(np.isfinite(p_free)):
                    p_free = None
            except (LinAlgError, ValueError):
                p_free = None
        else:
            p_free = solve_damped(H[idx][:, idx], -g[idx], mu)

        if p_free is None:
            mu, nu = mu * nu, nu * 2.0
            if not np.isfinite(mu) or mu > 1e30:
                status = 3
            continue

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
        else:
            mu, nu = mu * nu, nu * 2.0
            if step_norm < tolerance * (tolerance + x_norm) or not np.isfinite(mu):
                status = 3

    messages = {
        0: 'The maximum number of function evaluations is exceeded.',
        1: '`gtol` termination condition is satisfied.',
        2: '`ftol` termination condition is satisfied.',
        3: '`xtol` termination condition is satisfied.',
        4: 'Both `ftol` and `xtol` termination conditions are satisfied.'
    }

    g_raw = g / scale
    return OptimizeResult(
        x=x, cost=cost, fun=f, jac=J, grad=g_raw,
        optimality=float(np.max(np.abs(g_raw[free]))) if free.any() else 0.0,
        active_mask=np.where(free, 0, np.where(x <= lb, -1, 1)),
        nfev=nfev, njev=njev, status=status, message=messages[status], success=status > 0
    )
