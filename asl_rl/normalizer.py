from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from asl_rl.env import DEVICE_AXIS

NORMALIZATION_EPS = 1e-8


@struct.dataclass
class Normalizer:
    """Running mean / variance of observations (one per obs pytree leaf)

    When disabled, normalize() is the identity and update() is a no-op
    """

    mean: Any  # pytree
    var: Any  # pytree
    count: jax.Array
    enabled: bool = struct.field(pytree_node=False, default=True)
    # Mask handles when only some observation terms are normalized
    # (mask has the same structure as the observation, but boolean.
    # True implies normalize, or use mask = None to normalize all)
    mask: Any = struct.field(pytree_node=False, default=None)

    @classmethod
    def create(cls, obs_sample, enabled: bool = True, mask=None) -> "Normalizer":
        if mask is not None:
            # Store the mask as hashable tuples
            mask = jax.tree.map(_to_tuple, mask, is_leaf=_is_mask_leaf)
        return cls(
            mean=jax.tree.map(lambda x: jnp.zeros(x.shape[-1]), obs_sample),
            var=jax.tree.map(lambda x: jnp.ones(x.shape[-1]), obs_sample),
            count=jnp.array(1e-4),  # small nonzero prior on init
            enabled=enabled,
            mask=mask,
        )

    def update(self, obs) -> "Normalizer":
        """Update the running stats with a batch of obs of shape (..., obs_dim)"""
        if not self.enabled:
            return self
        # Flatten all leading (e.g. time / env) dims into one batch dim
        obs = jax.tree.map(lambda x: x.reshape(-1, x.shape[-1]), obs)
        local_count = jax.tree.leaves(obs)[0].shape[0]
        batch_count = jax.lax.psum(local_count, DEVICE_AXIS)
        tot_count = self.count + batch_count

        batch_mean = jax.tree.map(
            lambda x: jax.lax.psum(jnp.sum(x, axis=0), DEVICE_AXIS) / batch_count, obs
        )

        batch_var = jax.tree.map(
            lambda x, m: (
                jax.lax.psum(jnp.sum(jnp.square(x - m), axis=0), DEVICE_AXIS)
                / batch_count
            ),
            obs,
            batch_mean,
        )

        delta = jax.tree.map(jnp.subtract, batch_mean, self.mean)
        new_mean = jax.tree.map(
            lambda m, d: m + d * batch_count / tot_count, self.mean, delta
        )

        def _new_var(var, b_var, d):
            m_a = var * self.count
            m_b = b_var * batch_count
            M2 = m_a + m_b + jnp.square(d) * self.count * batch_count / tot_count
            return jnp.maximum(M2 / tot_count, NORMALIZATION_EPS)  # floor on variance

        new_var = jax.tree.map(_new_var, self.var, batch_var, delta)
        # Handle if only certain observation dims are normalized via self.mask
        # (masked out terms are left at identity statistics)
        if self.mask is not None:
            new_mean = _tree_where(self.mask, new_mean, 0.0)
            new_var = _tree_where(self.mask, new_var, 1.0)
        return self.replace(mean=new_mean, var=new_var, count=tot_count)

    def normalize(self, obs, eps: float = NORMALIZATION_EPS):
        if not self.enabled:
            return obs
        return jax.tree.map(
            lambda m, v, x: (x - m) / jnp.sqrt(v + eps), self.mean, self.var, obs
        )


# Helpers #


def _is_mask_leaf(mask) -> bool:
    return mask is None or type(mask) in (tuple, list)


def _to_tuple(mask) -> tuple[bool, ...] | None:
    return None if mask is None else tuple(np.asarray(mask, bool).tolist())


def _tree_where(mask, x, fill: float):
    def _where(_mask, _x):
        return _x if _mask is None else jnp.where(np.asarray(_mask), _x, fill)

    return jax.tree.map(_where, mask, x, is_leaf=_is_mask_leaf)
