import jax
import jax.numpy as jnp
from jax import jit
from jax.typing import ArrayLike
from lucida.geometry.backend import cache_kernels

cache_kernels(jax)
