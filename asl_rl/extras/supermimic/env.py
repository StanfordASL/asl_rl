"""What an env needs to provide for SuperMimic: its task, on the world model's states"""

from typing import Any, NamedTuple

import jax

from asl_rl.env import Environment, Observation, State
from asl_rl.extras.equivariance import Mirror


class ModelState(NamedTuple):
    """The state of an imagined env: what the replay buffer keeps of an env state,
    and what an imagined step updates"""

    qpos: jax.Array
    """MuJoCo's generalized positions, which the world model predicts"""
    qvel: jax.Array
    """MuJoCo's generalized velocities, which the world model predicts"""
    sim_params: jax.Array
    """Simulation parameters that the dynamics depend on, fixed per episode (e.g.
    domain randomization). An input to the world model"""
    task: Any
    """Anything else the env needs for observations and rewards (e.g. the reference
    frame, last action)"""


class ModelBasedEnvironment(Environment):
    """An env that can also observe and reward the world model's predictions

    These are all for a single env, and must be differentiable (in qpos and qvel)
    """

    history_length: int = 1
    """How many consecutive model states model_start takes (for observation
    histories)"""

    def model_state(self, state: State) -> ModelState:
        # What to keep of an env state in the replay buffer
        raise NotImplementedError

    def model_start(
        self, key: jax.Array, window: ModelState
    ) -> tuple[Observation, ModelState]:
        # Start imagining from the last of `history_length` consecutive model states of
        # an episode (a leading axis; before the episode starts, its first state is
        # repeated). Returns its (noisy) observation, as env.step would, and the state
        # to imagine from (which can carry more than the stored states, e.g. the
        # observation history)
        raise NotImplementedError

    def model_step(
        self,
        key: jax.Array,
        state: ModelState,
        action: jax.Array,
        qpos: jax.Array,
        qvel: jax.Array,
    ) -> tuple[Observation, ModelState, jax.Array, jax.Array]:
        # One imagined step, given the action and the world model's predicted qpos and
        # qvel: the next observation, state, reward and termination probability (a
        # smooth version of env.step's termination)
        raise NotImplementedError

    def mirrors(self) -> tuple[Observation, Mirror, Mirror]:
        # Only for symmetric training: the left-right mirror maps of the observations
        # (an Observation of Mirrors), actions, and sim_params
        raise NotImplementedError
