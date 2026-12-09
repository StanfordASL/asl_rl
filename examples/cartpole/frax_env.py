from pathlib import Path

import jax
from env import CartpoleEnv
from frax import Robot


# NOTE: This env is effectively the same as the pure-JAX cartpole
# env, but the only difference is in the forward dynamics call.
# Our other library, frax, can compute this as well! It's faster
# than MJX but slower than the analytical JAX, but it works for
# other examples where an analytical form is not easy to write
# (for instance, a multi-link cartpole).
# See the inherited methods in CartpoleEnv for more details
class FraxCartpoleEnv(CartpoleEnv):
    def __init__(self, swing_up: bool = False):
        super().__init__(swing_up)
        self.robot = Robot(str(Path(__file__).parent / "cartpole.urdf"))

    def _forward_dynamics(
        self, q: jax.Array, v: jax.Array, tau: jax.Array
    ) -> jax.Array:
        return self.robot.forward_dynamics(q, v, tau, None)
