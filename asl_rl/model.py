import dataclasses
from collections.abc import Sequence
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
from flax.linen.initializers import constant, orthogonal

_ACTIVATIONS = {"relu": nn.relu, "tanh": jnp.tanh, "elu": nn.elu}


class MLP(nn.Module):
    out_dim: int
    hidden_dims: Sequence[int]
    activation: str
    output_init_scale: float  # usually 0.01 for actor and 1.0 for critic
    dtype: str = "float32"  # of the matmuls, e.g. "bfloat16" (params, output: float32)

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        if self.activation not in _ACTIVATIONS:
            raise ValueError(f"Unknown activation function: {self.activation}")
        act_fn = _ACTIVATIONS[self.activation]
        for dim in self.hidden_dims:
            x = nn.Dense(
                dim,
                kernel_init=orthogonal(jnp.sqrt(2)),
                bias_init=constant(0.0),
                dtype=self.dtype,
            )(x)
            x = act_fn(x)
        x = nn.Dense(
            self.out_dim,
            kernel_init=orthogonal(self.output_init_scale),
            bias_init=constant(0.0),
            dtype=self.dtype,
        )(x)
        return x.astype(jnp.float32)

    def to_dict(self) -> dict[str, Any]:
        # Save attributes via flax's handling of modules as dataclasses,
        # skipping flax internal fields
        return {
            f.name: getattr(self, f.name)
            for f in dataclasses.fields(self)
            if f.name not in ("parent", "name")
        }

    @classmethod
    def from_dict(cls, spec: dict[str, Any]) -> "MLP":
        return cls(**spec)


class ActorCritic(nn.Module):
    actor: nn.Module  # actor obs -> action mean, shape (..., action_dim)
    critic: nn.Module  # critic obs -> value, shape (..., 1)
    action_dim: int
    init_std: float

    @nn.compact
    def __call__(
        self, actor_obs: jax.Array, critic_obs: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        action_mean = self.actor(actor_obs)
        # Learnable state-independent log_std parameter
        log_std = self.param(
            "log_std",
            lambda rng, shape: jnp.full(
                shape, jnp.log(self.init_std), dtype=jnp.float32
            ),
            (self.action_dim,),
        )
        action_std = jnp.broadcast_to(jnp.exp(log_std), action_mean.shape)
        return action_mean, action_std, self.value(critic_obs)

    def value(self, critic_obs: jax.Array) -> jax.Array:
        # Critic only, e.g. via apply_fn(variables, critic_obs, method="value")
        return jnp.squeeze(self.critic(critic_obs), axis=-1)
