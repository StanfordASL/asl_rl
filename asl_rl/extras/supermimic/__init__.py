"""SuperMimic: policy learning through a learned world model

Instead of PPO's likelihood-ratio gradients, the policy follows the analytic gradient
of its return, backpropagated through a differentiable world model that is fit to
simulator data along the way. Each iteration:

1. Collect: step every env with the current (deterministic) policy, plus a little
   action noise, and store the transitions in a replay buffer (replay_buffer.py)
2. World model: fit it to windows of the replay buffer, by open-loop prediction
   (world_model.py)
3. Policy: imagine `horizon` steps from replay buffer states with the world model, and
   follow the gradient of the imagined return (bootstrapped by the critic at the end)
4. Critic: fit it to TD(lambda) returns on the imagined steps

The updates are in algorithm.py, and the training loop in runner.py. The env supplies
the differentiable parts of the task (observations, rewards and terminations on
predicted states): see ModelBasedEnvironment (env.py). The trained actor is
checkpointed like a PPO actor, so load_policy (and ONNX export) work unchanged.

See SuperMimic (https://arxiv.org/abs/2610.28480) and its fast follow-ups XMimic
(https://github.com/nico-bohlinger/xmimic) and MimicNow
(https://github.com/wangyenjen/MimicNow)
"""

from asl_rl.extras.supermimic.config import SuperMimicConfig
from asl_rl.extras.supermimic.env import ModelBasedEnvironment, ModelState
from asl_rl.extras.supermimic.runner import SuperMimicRunner
from asl_rl.extras.supermimic.world_model import WorldModel

__all__ = [
    "ModelBasedEnvironment",
    "ModelState",
    "SuperMimicConfig",
    "SuperMimicRunner",
    "WorldModel",
]
