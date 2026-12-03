from lucida.geometry.backend import USE_JAX, cache_kernels

# The bundle adjustment always runs on JAX, whatever Lucida's math backend
try:
    import jax
    import jax.numpy as jnp
    from jax import jit
    from jax.typing import ArrayLike
except ImportError:
    raise ImportError('Bundle Adjustment requires JAX to be installed.')

cache_kernels(jax)

if not USE_JAX:
    print('[INFO] Lucida math backend is set to NumPy. JAX will be enabled for Bundle Adjustment only.')
