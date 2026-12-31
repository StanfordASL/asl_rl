"""Environments"""

from typing import Any, NamedTuple

import jax

from asl_rl.symmetry import Mirror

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

    def reset(self, key: jax.Array, shared=None) -> tuple[Observation, State]:
        """Reset the environment

        Args:
            key (jax.Array): JAX random key
            shared (Any, optional): State shared by all envs (see init_shared).
                Defaults to None.

        Returns:
            reset_obs (Observation): The observation at the reset state
            reset_state (State): The reset state
        """
        raise NotImplementedError

    def step(
        self, key: jax.Array, state: State, action: jax.Array, shared=None
    ) -> tuple[Observation, State, jax.Array, jax.Array, jax.Array, dict[str, Any]]:
        """Step the environment

        Args:
            key (jax.Array): JAX random key
            state (State): Environment state. This can be any pytree, depending on
                how your env holds state info
            action (jax.Array): Action to take, of size action_dim
            shared (Any, optional): State shared by all envs (see init_shared).
                Defaults to None.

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

    def init_shared(self) -> Any:
        """The initial state shared by all envs [advanced feature]

        Each env reads it (unbatched) in reset, reset_from and step, and
        update_shared updates it once per step, from all envs' steps: for instance,
        adaptive RSI's failure statistics, pooled across envs

        Returns:
            Any: A pytree, or None (the default) for envs without shared state
        """
        return None

    def update_shared(
        self,
        shared: Any,
        batch_state: State,
        batch_terminated: jax.Array,
        batch_truncated: jax.Array,
    ) -> Any:
        """Update the shared state after a step of all envs [advanced feature]

        Unlike the other methods, this takes a batch: one entry per env on this device
        (the leading axis). It is called once per step, before the envs that are done
        reset (so that they reset from the updated shared state). With several
        devices, each device must compute the same result (e.g. by a psum over
        DEVICE_AXIS)

        Args:
            shared (Any): The shared state (unbatched)
            batch_state (State): Each env's state after the step, before any reset
            batch_terminated (jax.Array): Each env's termination
            batch_truncated (jax.Array): Each env's truncation

        Returns:
            Any: The next shared state
        """
        del batch_state, batch_terminated, batch_truncated  # Default: nothing to update
        return shared

    def reset_from(
        self, key: jax.Array, state: State, shared=None
    ) -> tuple[Observation, State]:
        """Reset given the final state of the previous episode
        [advanced feature]

        This is necessary for per-env state that carries over between episodes
        (for instance, domain randomization that is fixed for each env)

        Args:
            key (jax.Array): JAX random key
            state (State): Environment state. This can be any pytree, depending on
                how your env holds state info
            shared (Any, optional): State shared by all envs (see init_shared).
                Defaults to None.

        Returns:
            reset_obs (Observation): The observation at the reset state
            reset_state (State): The reset state
        """
        del state  # Default implementation just reverts to standard reset()
        return self.reset(key, shared)

    def mirrors(self) -> tuple[Observation, Mirror]:
        """The env's left-right symmetry: how its observations and actions mirror
        [advanced feature]

        Note that this only applies if symmetry is enabled in the PPO config (a
        symmetry loss or exactly symmetric networks). See also: asl_rl/symmetry.py

        Returns:
            obs_mirror (Observation): A Mirror of each observation array
            action_mirror (Mirror): The Mirror of the action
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


def check_mirrors(env: Environment) -> None:
    # Checks that the env's Mirrors match its observation and action sizes (each
    # Mirror checks itself that it is an involution)
    try:
        obs_mirror, action_mirror = env.mirrors()
    except NotImplementedError as e:
        raise NotImplementedError(
            "Symmetry requires the env to implement mirrors"
        ) from e
    obs_shapes, _ = jax.eval_shape(env.reset, jax.random.PRNGKey(0), env.init_shared())
    sizes = jax.tree.map(lambda x: x.shape[-1], obs_shapes)
    if jax.tree.map(len, obs_mirror) != sizes:
        raise ValueError(
            f"Observation mirror sizes {jax.tree.map(len, obs_mirror)} != {sizes}"
        )
    if len(action_mirror) != env.action_dim:
        raise ValueError("The action mirror size does not match action_dim")
