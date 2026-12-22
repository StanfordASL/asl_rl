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
        raise NotImplementedError

    def step(
        self, key: jax.Array, state: State, action: jax.Array, ctx=None
    ) -> tuple[Observation, State, float, bool, bool, dict[str, Any]]:
        raise NotImplementedError

    @property
    def action_dim(self) -> int:
        raise NotImplementedError

    # Advanced / optional methods

    def context(self):
        # (Advanced feature) Static data that is not closed over
        # Usually None for most envs, unless using a large dataset
        # NOTE: This might not be needed after jax>=0.12.1 (handled
        # automatically, see docs on JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS)
        return None

    def reset_from(
        self, key: jax.Array, state: State, ctx=None
    ) -> tuple[Observation, State]:
        # (Advanced feature) Reset given the final state of the previous episode
        # This is necessary for cross-episode stats (for instance, adaptive RSI
        # which continually tracks the states at which failures occur)
        del state  # Default implementation just reverts to standard reset()
        return self.reset(key, ctx)

    def mirror_observation(self, obs: Observation) -> Observation:
        # (Optional, for symmmetry) Reflect an observation across the
        # env's symmetry plane. See also: mirror_action
        raise NotImplementedError

    def mirror_action(self, action: jax.Array) -> jax.Array:
        # (Optional, for symmmetry) Reflect an action across the
        # env's symmetry plane. See also: mirror_observation
        raise NotImplementedError

    def amp_observation(self, state: State, next_state: State) -> jax.Array:
        # (Optional, for AMP) Discriminator features for one transition, matching
        # those of the demos. next_state is always from the same episode as state
        raise NotImplementedError

    @property
    def obs_normalization_mask(self) -> Observation | None:
        # (Optional) Which obs dims to normalize when obs normalization is enabled:
        # a boolean mask with the same structure as the obs (True = normalize,
        # False = leave as is). None = normalize all dims
        return None


# Helpers #


def _has_where(x: Any) -> bool:
    # Pytree nodes that know how to merge themselves, e.g. mjx.Data.where
    return hasattr(x, "where")


def step_with_autoreset(
    env: Environment,
    key: jax.Array,
    state: State,
    action: jax.Array,
    ctx=None,
    use_amp: bool = False,
) -> tuple[
    Observation,
    State,
    float,
    bool,
    bool,
    dict[str, Any],
    Observation,
    jax.Array | None,
]:
    # Starts a new episode (via reset_from) whenever one ends. The returned obs is
    # then the first obs of the next episode, so the pre-reset obs is also returned,
    # for bootstrapping the value of truncated episodes
    reset_key, step_key = jax.random.split(key)
    step_obs, step_state, reward, terminated, truncated, info = env.step(
        step_key, state, action, ctx
    )

    # AMP features come from the true next state, before any reset
    amp_obs = env.amp_observation(state, step_state) if use_amp else None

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

    return next_obs, next_state, reward, terminated, truncated, info, step_obs, amp_obs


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
