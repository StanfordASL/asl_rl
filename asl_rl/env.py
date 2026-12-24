"""Environments"""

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
    """Base Environment class"""

    # Required methods

    def reset(self, key: jax.Array, ctx=None) -> tuple[Observation, State]:
        """Reset the environment

        Args:
            key (jax.Array): JAX random key
            ctx (Any, optional): Optional additional static data/context that is not
                closed over in the compiled code. Defaults to None.

        Returns:
            reset_obs (Observation): The observation at the reset state
            reset_state (State): The reset state
        """
        raise NotImplementedError

    def step(
        self, key: jax.Array, state: State, action: jax.Array, ctx=None
    ) -> tuple[Observation, State, jax.Array, jax.Array, jax.Array, dict[str, Any]]:
        """Step the environment

        Args:
            key (jax.Array): JAX random key
            state (State): Environment state. This can be any pytree, depending on
                how your env holds state info
            action (jax.Array): Action to take, of size action_dim
            ctx (Any, optional): Optional additional static data/context that is not
                closed over in the compiled code. Defaults to None.

        Returns:
            obs (Observation): The observation at the next state
            next_state (State): The next state
            reward (jax.Array): The reward at the next state (scalar)
            terminated (jax.Array): Whether this step resulted in a termination (bool)
            truncated (jax.Array): Whether this step resulted in a truncation (bool)
            info (dict[str, Any]): Additional info (for logging metrics, etc.)
        """
        raise NotImplementedError

    @property
    def action_dim(self) -> int:
        """Action dimension"""
        raise NotImplementedError

    # Advanced / optional methods

    # NOTE: This might not be needed after jax>=0.12.1 (handled
    # automatically, see docs on JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS)
    def context(self) -> Any | None:
        """Static data passed to the step/reset methods that is not closed over
        [advanced feature]

        This is usually None for most envs, unless using a large dataset

        Returns:
            Any | None: Env context. Defaults to None.
        """
        return None

    def reset_from(
        self, key: jax.Array, state: State, ctx=None
    ) -> tuple[Observation, State]:
        """Reset given the final state of the previous episode
        [advanced feature]

        This is necessary for cross-episode stats (for instance, adaptive RSI
        which continually tracks the states at which failures occur)

        Args:
            key (jax.Array): JAX random key
            state (State): Environment state. This can be any pytree, depending on
                how your env holds state info
            ctx (Any, optional): Optional additional static data/context that is not
                closed over in the compiled code. Defaults to None.

        Returns:
            reset_obs (Observation): The observation at the reset state
            reset_state (State): The reset state
        """
        del state  # Default implementation just reverts to standard reset()
        return self.reset(key, ctx)

    def mirror_observation(self, obs: Observation) -> Observation:
        """Reflect an observation across the env's symmetry plane
        [advanced feature]

        Note that this only applies if symmetry is enabled in the PPO config.
        See also: mirror_action

        Args:
            obs (Observation): The observation to mirror

        Returns:
            Observation: Mirrored observation
        """
        raise NotImplementedError

    def mirror_action(self, action: jax.Array) -> jax.Array:
        """Reflect an action across the env's symmetry plane
        [advanced feature]

        Note that this only applies if symmetry is enabled in the PPO config.
        See also: mirror_observation

        Args:
            action (jax.Array): The action to mirror

        Returns:
            jax.Array: Mirrored action
        """
        raise NotImplementedError

    @property
    def obs_normalization_mask(self) -> Observation | None:
        """Which obs dims to normalize when obs_normalization is enabled

        Returns:
            Observation | None: A boolean mask with the same structure as the
                observation: True = normalized, False = unnormalized. If None,
                this implies that we are not masking any dims (normalize all).
        """
        return None


# Helpers #


def _has_where(x: Any) -> bool:
    # Pytree nodes that know how to merge themselves, e.g. mjx.Data.where
    return hasattr(x, "where")


def step_with_autoreset(
    env: Environment, key: jax.Array, state: State, action: jax.Array, ctx=None
) -> tuple[
    Observation, State, jax.Array, jax.Array, jax.Array, dict[str, Any], Observation
]:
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


def check_mirror(env: Environment, key: jax.Array) -> None:
    # Checks that the mirror_observation and mirror_action preserves shape
    # and that they are involutions (mirroring twice = identity)
    reset_key, obs_key, action_key = jax.random.split(key, 3)
    obs_shapes, _ = jax.eval_shape(env.reset, reset_key, env.context())
    leaves, treedef = jax.tree.flatten(obs_shapes)
    keys = jax.random.split(obs_key, len(leaves))
    obs = jax.tree.unflatten(
        treedef, [jax.random.normal(k, x.shape, x.dtype) for k, x in zip(keys, leaves)]
    )
    action = jax.random.normal(action_key, (env.action_dim,))

    for name, fn, x in [
        ("mirror_observation", env.mirror_observation, obs),
        ("mirror_action", env.mirror_action, action),
    ]:
        try:
            mirrored = fn(x)
        except NotImplementedError as e:
            raise NotImplementedError(
                f"Symmetry requires the env to implement {name}"
            ) from e
        if jax.tree.map(jnp.shape, mirrored) != jax.tree.map(jnp.shape, x):
            raise ValueError(f"{name} changed the shape/structure of its input")
        twice = jax.tree.leaves(fn(mirrored))
        if not all(
            jnp.allclose(a, b, atol=1e-5) for a, b in zip(twice, jax.tree.leaves(x))
        ):
            raise ValueError(f"{name} is not an involution (mirroring twice != input)")
