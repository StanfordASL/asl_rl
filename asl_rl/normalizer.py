from typing import Any

import jax
import jax.numpy as jnp
from flax import struct

from asl_rl.env import DEVICE_AXIS

NORMALIZATION_EPS = 1e-8


@struct.dataclass
class Normalizer:
    """Running mean / variance of observations (one per obs pytree leaf)"""

    mean: Any  # pytree
    var: Any  # pytree
    count: jnp.ndarray

    @classmethod
    def create(cls, obs_sample) -> "Normalizer":
        return cls(
            mean=jax.tree_util.tree_map(lambda x: jnp.zeros(x.shape[-1]), obs_sample),
            var=jax.tree_util.tree_map(lambda x: jnp.ones(x.shape[-1]), obs_sample),
            count=jnp.array(1e-4),  # small nonzero prior on init
        )

    def update(self, obs) -> "Normalizer":
        local_count = jax.tree_util.tree_leaves(obs)[0].shape[0]
        batch_count = jax.lax.psum(local_count, DEVICE_AXIS)
        tot_count = self.count + batch_count

        batch_mean = jax.tree_util.tree_map(
            lambda x: jax.lax.psum(jnp.sum(x, axis=0), DEVICE_AXIS) / batch_count, obs
        )

        batch_var = jax.tree_util.tree_map(
            lambda x, m: (
                jax.lax.psum(jnp.sum(jnp.square(x - m), axis=0), DEVICE_AXIS)
                / batch_count
            ),
            obs,
            batch_mean,
        )

        delta = jax.tree_util.tree_map(jnp.subtract, batch_mean, self.mean)
        new_mean = jax.tree_util.tree_map(
            lambda m, d: m + d * batch_count / tot_count, self.mean, delta
        )

        def _new_var(var, b_var, d):
            m_a = var * self.count
            m_b = b_var * batch_count
            M2 = m_a + m_b + jnp.square(d) * self.count * batch_count / tot_count
            return jnp.maximum(M2 / tot_count, NORMALIZATION_EPS)  # floor on variance

        new_var = jax.tree_util.tree_map(_new_var, self.var, batch_var, delta)
        return self.replace(mean=new_mean, var=new_var, count=tot_count)

    def normalize(self, obs, eps: float = NORMALIZATION_EPS):
        return jax.tree_util.tree_map(
            lambda m, v, x: (x - m) / jnp.sqrt(v + eps), self.mean, self.var, obs
        )
