"""Interface for rewards learned during training (for instance, AMP)"""

from typing import Any

import jax

from asl_rl.env import Observation
from asl_rl.ppo import Transition


class LearnedReward:
    """A learned reward, added to the env's reward

    Note: this is an optional feature and most envs will not use this
    (rewards can be directly computed in the env's step method)
    """

    def init(self, key: jax.Array, obs_template: Observation) -> Any:
        # Initial training state: a pytree of arrays, which is saved in checkpoints.
        # Keep fixed data (e.g. a dataset) as an attribute of this class instead.
        # obs_template is a single env's obs
        raise NotImplementedError

    def update(
        self, state: Any, rollout: Transition, key: jax.Array
    ) -> tuple[Any, jax.Array, dict[str, jax.Array]]:
        # Returns the new state, the reward to add for each transition, of shape
        # (num_steps, num_envs), and metrics to log. Called once per iteration, before
        # the PPO update, on each device's share of the envs (with a different key).
        # The new state must match across devices: use collectives over DEVICE_AXIS
        raise NotImplementedError
