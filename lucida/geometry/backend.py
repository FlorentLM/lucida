import os


def cache_kernels(jax):
    """
    Compiled JAX kernels kept on disk between runs
    """
    path = os.environ.get('LUCIDA_JAX_CACHE', os.path.join(os.path.expanduser('~'), '.cache', 'lucida', 'jax'))
    if path:
        jax.config.update('jax_compilation_cache_dir', path)
        jax.config.update('jax_persistent_cache_min_compile_time_secs', 0.0)
