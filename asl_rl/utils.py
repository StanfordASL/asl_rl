from typing import Any

import jax
import jax.numpy as jnp


def tree_to_float32(tree: Any) -> Any:
    """Cast the float leaves of a pytree to float32"""

    def cast(x):
        x = jnp.asarray(x)
        return x.astype(jnp.float32) if jnp.issubdtype(x.dtype, jnp.floating) else x

    return jax.tree.map(cast, tree)
