import os
import jax
import jax.numpy as jnp
from jax import jit, lax

_path = os.environ.get('LUCIDA_JAX_CACHE', os.path.join(os.path.expanduser('~'), '.cache', 'lucida', 'jax'))
if _path:
    jax.config.update('jax_compilation_cache_dir', _path)
    jax.config.update('jax_persistent_cache_min_compile_time_secs', 0.0)
