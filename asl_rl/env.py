from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from asl_rl.utils import tree_to_float32

State = Any  # Pytree, defined on a per-env basis

# Named axes
DEVICE_AXIS = "devices"
ENV_AXIS = "envs"


class Observation(NamedTuple):
    actor: Any
    critic: Any

    @classmethod
    def symmetric(cls, obs: Any) -> "Observation":
        return cls(actor=obs, critic=obs)


class Environment:
    def context(self):
        # (Advanced feature) Static data that is not closed over
        # Usually None for most envs, unless using a large dataset
        # NOTE: This might not be needed after jax>=0.12.1 (handled
        # automatically, see docs on JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS)
        return None

    def reset(self, key: jax.Array, ctx=None) -> tuple[Observation, State]:
        raise NotImplementedError

    def reset_from(
        self, key: jax.Array, state: State, ctx=None
    ) -> tuple[Observation, State]:
        # (Advanced feature) Reset given the final state of the previous episode
        # This is necessary for cross-episode stats (for instance, adaptive RSI
        # which continually tracks the states at which failures occur)
        del state  # Default implementation just reverts to standard reset()
        return self.reset(key, ctx)

    def step(
        self, key: jax.Array, state: State, action: jax.Array, ctx=None
    ) -> tuple[Observation, State, float, bool, bool, dict[str, Any]]:
        raise NotImplementedError

    @property
    def action_dim(self) -> int:
        # Size of the action vector. Note: actions are not clipped or scaled by
        # the runner; any action processing is part of the env's step()
        raise NotImplementedError


def _has_where(x: Any) -> bool:
    # Pytree nodes that know how to merge themselves, e.g. mjx.Data.where
    return hasattr(x, "where")


class AutoResetWrapper(Environment):
    # Starts a new episode (via reset_from) whenever one ends. Note that the final
    # obs of each episode is replaced by the first obs of the next one
    def __init__(self, env: Environment):
        self._env = env

    def reset(self, key: jax.Array, ctx=None) -> tuple[Observation, State]:
        return self._env.reset(key, ctx)

    def step(
        self, key: jax.Array, state: State, action: jax.Array, ctx=None
    ) -> tuple[Observation, State, float, bool, bool, dict[str, Any]]:
        reset_key, step_key = jax.random.split(key)
        obs, next_state, reward, terminated, truncated, info = self._env.step(
            step_key, state, action, ctx
        )

        # Reset whenever the episode ends, for either reason
        done = jnp.logical_or(terminated, truncated)

        # Note: use reset_from to carry cross-episode stats, if needed
        reset_obs, reset_state = self._env.reset_from(reset_key, next_state, ctx)

        def where_done(reset_v, step_v):
            if _has_where(step_v):
                return step_v.where(done, reset_v)
            return jnp.where(done, reset_v, step_v)

        # Select reset state/obs if done is True
        final_obs = jax.tree.map(where_done, reset_obs, obs, is_leaf=_has_where)
        final_state = jax.tree.map(
            where_done, reset_state, next_state, is_leaf=_has_where
        )

        return final_obs, final_state, reward, terminated, truncated, info

    def context(self):
        return self._env.context()

    @property
    def action_dim(self) -> int:
        return self._env.action_dim


def vectorize_env_fns(env: Environment) -> tuple[Callable, Callable]:
    # Vmap reset and step along the env axis. ctx is shared (not vmapped)
    reset_vmap = jax.vmap(env.reset, in_axes=(0, None), axis_name=ENV_AXIS)
    step_vmap = jax.vmap(env.step, in_axes=(0, 0, 0, None), axis_name=ENV_AXIS)

    # Cast obs and rewards to float32 for the learner
    def reset_fn(keys: jax.Array, ctx=None) -> tuple[Observation, State]:
        obs, state = reset_vmap(keys, ctx)
        return tree_to_float32(obs), state

    def step_fn(
        keys: jax.Array, state: State, action: jax.Array, ctx=None
    ) -> tuple[Observation, State, jax.Array, jax.Array, jax.Array, dict[str, Any]]:
        obs, state, reward, terminated, truncated, info = step_vmap(
            keys, state, action, ctx
        )
        obs, reward = tree_to_float32((obs, reward))
        return obs, state, reward, terminated, truncated, info

    return reset_fn, step_fn
