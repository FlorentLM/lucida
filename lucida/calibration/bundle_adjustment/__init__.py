"""
Bundle adjustment: JAX cost function, sparse Levenberg-Marquardt solver and posterior covariance.
"""
from .run import (
    run_bundle_adjustment, DEFAULT_TOLERANCE, QUICKMODE_TOLERANCE, SPARSE_JACOBIAN_THRESHOLD, DENSE_SOLVE_COST_LIMIT,
    MAX_UNINVERTIBLE_OBSERVED
)
from .kernel import cost_function, jax_residual_weights
from .priors import PriorInfo, prepare_prior_info
from .layout import ParameterLayout, scene_scale
from .solver import color_jacobian_columns, SchurSolver, sparse_least_squares, DENSE_NORMAL_EQUATIONS_MAX_PARAMS
from .posterior import covariance_from_jacobian, MAX_COVARIANCE_PARAMS
