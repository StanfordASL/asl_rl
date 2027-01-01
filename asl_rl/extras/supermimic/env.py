"""What an env needs to provide for SuperMimic: its task, on the world model's states"""

from typing import Any, NamedTuple

import jax

from asl_rl.env import Environment, Observation, State
from asl_rl.symmetry import Mirror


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

    These are all for a single env. model_start and model_step must be
    differentiable (in qpos and qvel)
    """

    def model_state(self, state: State) -> ModelState:
        """What to keep of an env state in the replay buffer"""
        raise NotImplementedError

    def model_start(self, key: jax.Array, state: ModelState) -> Observation:
        """The (noisy) observation of a stored state to start imagining from, as
        env.step would return it"""
        raise NotImplementedError

    def model_step(
        self,
        key: jax.Array,
        state: ModelState,
        action: jax.Array,
        qpos: jax.Array,
        qvel: jax.Array,
    ) -> tuple[Observation, ModelState, jax.Array, jax.Array]:
        """One imagined step, given the action and the world model's predicted qpos
        and qvel: the next observation, state, reward and termination probability (a
        smooth version of env.step's termination)"""
        raise NotImplementedError

    def sim_params_mirror(self) -> Mirror:
        """Only for symmetric training (with Environment.mirrors): the left-right
        Mirror of the sim_params"""
        raise NotImplementedError
