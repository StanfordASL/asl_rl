"""Interface for rewards learned during training (for instance, AMP)"""

from typing import Any

import jax

from asl_rl.env import Observation
from asl_rl.ppo import Transition


class LearnedReward:
    """A learned reward, added to the env's reward

    To create a custom LearnedReward, create a subclass, define the
    init and update methods, and pass it to the runner. See AMP for
    an example

    Note: this is an optional feature and most envs will not use this
    (rewards can be directly computed in the env's step method)
    """

    def init(self, key: jax.Array, obs_template: Observation) -> Any:
        """Initialize the training state for the learned reward

        Args:
            key (jax.Array): JAX random key
            obs_template (Observation): Example observation for sizing

        Returns:
            Any: A pytree defining the state of the learned reward
        """
        raise NotImplementedError

    def update(
        self, state: Any, rollout: Transition, key: jax.Array
    ) -> tuple[Any, jax.Array, dict[str, jax.Array]]:
        """Compute and update the learned reward and its state

        Note that any subclasses of LearnedReward should also perform
        any collectives over DEVICE_AXIS in this method so that the
        updated state matches across devices

        Args:
            state (Any): A pytree defining the state of the learned reward
            rollout (Transition): PPO rollout
            key (jax.Array): JAX random key

        Returns:
            new_state (Any): Updated learned reward state
            reward (jax.Array): The learned reward
            metrics (dict[str, jax.Array]): Scalar metrics for logging
        """
        raise NotImplementedError
