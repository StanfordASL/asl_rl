"""Interface for rewards that are learned during training (AMP, for instance)"""

from typing import Any

import jax
import numpy as np
from flax import serialization

from asl_rl.env import Observation
from asl_rl.ppo import Transition


class RewardModule:
    """A learned reward, added to the env's reward for the PPO update

    Rewards with nothing to train don't need this: compute them in the env instead
    """

    # Required methods

    def init(self, key: jax.Array, obs_template: Observation) -> Any:
        # Initial training state: a pytree of arrays, including any large datasets
        # (so that they are not closed over). obs_template is a single env's obs
        raise NotImplementedError

    def update(
        self, state: Any, rollout: Transition, key: jax.Array
    ) -> tuple[Any, jax.Array, dict[str, jax.Array]]:
        # Returns the new state, the reward to add for each transition, of shape
        # (num_steps, num_envs), and metrics to log. Called once per iteration, before
        # the PPO update, on each device's share of the envs (with a different key).
        # The new state must be the same on all devices: use collectives over DEVICE_AXIS
        raise NotImplementedError

    # Optional methods

    def to_checkpoint(self, state: Any) -> Any:
        # What to save (must be picklable). Override to leave out large buffers
        return serialization.to_state_dict(jax.tree.map(np.asarray, state))

    def from_checkpoint(self, state: Any, saved: Any) -> Any:
        # Restore from the output of to_checkpoint. state is the current (initial) one
        return serialization.from_state_dict(state, saved)
