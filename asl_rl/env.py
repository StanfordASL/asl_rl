from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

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

    def reset(self, key: jax.Array) -> tuple[Observation, State]:
        raise NotImplementedError

    def step(
        self, key: jax.Array, state: State, action: jax.Array
    ) -> tuple[Observation, State, float, bool, bool, dict[str, Any]]:
        raise NotImplementedError

    @property
    def action_dim(self) -> int:
        raise NotImplementedError

    # Advanced / optional methods

    def reset_from(self, key: jax.Array, state: State) -> tuple[Observation, State]:
        # (Advanced feature) Reset given the final state of the previous episode
        # This is necessary for cross-episode stats (for instance, adaptive RSI
        # which continually tracks the states at which failures occur)
        del state  # Default implementation just reverts to standard reset()
        return self.reset(key)

    def mirror_observation(self, obs: Observation) -> Observation:
        # (Optional, for symmmetry) Reflect an observation across the
        # env's symmetry plane. See also: mirror_action
        raise NotImplementedError

    def mirror_action(self, action: jax.Array) -> jax.Array:
        # (Optional, for symmmetry) Reflect an action across the
        # env's symmetry plane. See also: mirror_observation
        raise NotImplementedError

    @property
    def obs_normalization_mask(self) -> Observation | None:
        # (Optional) Which obs dims to normalize when obs normalization is enabled:
        # a boolean mask with the same structure as the obs (True = normalize,
        # False = leave as is). None = normalize all dims
        return None

    # Pytree registration stuff

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        jax.tree_util.register_pytree_with_keys_class(cls)

    def tree_flatten_with_keys(self):
        attrs = dict(vars(self))
        # Detect the data attributes on a user-built env. Envs rebuilt by JAX keep
        # the original split, since their leaves may be tracers or placeholders
        names = attrs.pop(_DATA_NAMES, None)
        if names is None:
            names = tuple(sorted(k for k, v in attrs.items() if _has_array(v)))
        static = tuple((k, v) for k, v in attrs.items() if k not in names)
        children = [(jax.tree_util.GetAttrKey(k), attrs[k]) for k in names]
        return children, (names, static)

    @classmethod
    def tree_unflatten(cls, aux, children):
        names, static = aux
        env = object.__new__(cls)
        env.__dict__.update(static)
        env.__dict__.update(zip(names, children))
        env.__dict__[_DATA_NAMES] = names
        return env


# Helpers #


_DATA_NAMES = "_pytree_data_names"


def _has_array(x: Any) -> bool:
    return any(isinstance(v, (jax.Array, np.ndarray)) for v in jax.tree.leaves(x))


def _has_where(x: Any) -> bool:
    # Pytree nodes that know how to merge themselves, e.g. mjx.Data.where
    return hasattr(x, "where")


def step_with_autoreset(
    env: Environment, key: jax.Array, state: State, action: jax.Array
) -> tuple[Observation, State, float, bool, bool, dict[str, Any]]:
    # Starts a new episode (via reset_from) whenever one ends. Note that the final
    # obs of each episode is replaced by the first obs of the next one
    reset_key, step_key = jax.random.split(key)
    obs, next_state, reward, terminated, truncated, info = env.step(
        step_key, state, action
    )

    # Reset whenever the episode ends, for either reason
    done = jnp.logical_or(terminated, truncated)

    # Note: use reset_from to carry cross-episode stats, if needed
    reset_obs, reset_state = env.reset_from(reset_key, next_state)

    def where_done(reset_v, step_v):
        if _has_where(step_v):
            return step_v.where(done, reset_v)
        return jnp.where(done, reset_v, step_v)

    # Select reset state/obs if done is True
    final_obs = jax.tree.map(where_done, reset_obs, obs, is_leaf=_has_where)
    final_state = jax.tree.map(where_done, reset_state, next_state, is_leaf=_has_where)

    return final_obs, final_state, reward, terminated, truncated, info


def check_mirror(env: Environment, key: jax.Array) -> None:
    # Checks that the mirror_observation and mirror_action preserves shape
    # and that they are involutions (mirroring twice = identity)
    reset_key, obs_key, action_key = jax.random.split(key, 3)
    obs_shapes, _ = jax.eval_shape(env.reset, reset_key)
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
