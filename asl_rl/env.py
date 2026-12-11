from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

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


def step_with_autoreset(
    env: Environment, key: jax.Array, state: State, action: jax.Array, ctx=None
) -> tuple[Observation, State, float, bool, bool, dict[str, Any], Observation]:
    # Starts a new episode (via reset_from) whenever one ends. The returned obs is
    # then the first obs of the next episode, so the pre-reset obs is also returned
    # (last), for bootstrapping the value of truncated episodes
    reset_key, step_key = jax.random.split(key)
    step_obs, step_state, reward, terminated, truncated, info = env.step(
        step_key, state, action, ctx
    )

    # Reset whenever the episode ends, for either reason
    done = jnp.logical_or(terminated, truncated)

    # Note: use reset_from to carry cross-episode stats, if needed
    reset_obs, reset_state = env.reset_from(reset_key, step_state, ctx)

    def where_done(reset_v, step_v):
        if _has_where(step_v):
            return step_v.where(done, reset_v)
        return jnp.where(done, reset_v, step_v)

    # Select reset state/obs if done is True
    next_obs = jax.tree.map(where_done, reset_obs, step_obs, is_leaf=_has_where)
    next_state = jax.tree.map(where_done, reset_state, step_state, is_leaf=_has_where)

    return next_obs, next_state, reward, terminated, truncated, info, step_obs
