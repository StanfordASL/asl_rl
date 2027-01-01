from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class SuperMimicConfig:
    # Data collection
    num_envs: int = 4096
    """Number of parallel (simulated) environments"""
    steps_per_iteration: int = 2
    """Env steps collected per iteration (the inverse of the update-to-data ratio)"""
    action_noise: float = 0.1
    """Std of the Gaussian noise added to the policy's actions in the simulator"""
    # NOTE: SuperMimic's paper describes this as optional (it widens the actions the
    # world model is fit on), and its code adds none
    buffer_size: int = 1000
    """Replay buffer length, in env steps"""
    warmup_steps: int = 64
    """Env steps collected before the first update"""

    # World model
    wm_learning_rate: float = 1e-3
    # NOTE: SuperMimic uses 2e-4, with a 2048-wide world model. Ours is 1024 wide (see
    # WorldModel), which learns too slowly at lower rates
    wm_num_updates: int = 5
    """World model gradient steps per iteration"""
    wm_batch_size: int = 2048
    """Windows per world model gradient step, across all devices"""
    wm_window: int = 8
    """Steps of open-loop prediction in each window"""

    # Policy
    learning_rate: float = 1e-3  # NOTE: SuperMimic uses 2e-4
    lr_decay_iterations: int = 0
    """Decay the policy's learning rate linearly over this many iterations (0: constant)"""
    lr_final_ratio: float = 0.1
    """The policy's final learning rate, as a fraction of learning_rate"""
    horizon: int = 32
    """Imagined steps per policy update"""
    batch_size: int = 2048
    """Imagined rollouts per policy update, across all devices"""
    # NOTE: SuperMimic uses 4096
    max_grad_norm: float = 1.0
    """Gradient clipping (by global norm) of the policy, critic and world model"""
    # NOTE: SuperMimic clips each element of the policy's gradient to 0.1 instead
    symmetric: bool = True
    """Keep the actor, critic and world model exactly left-right equivariant, by tying
    their weights (see asl_rl/symmetry.py). Needs env.mirrors() and
    env.sim_params_mirror()"""
    # NOTE: SuperMimic has no symmetry (XMimic ties the weights, as here)
    gamma: float = 0.99
    lam: float = 0.95
    """TD(lambda), for the critic's targets"""
    ema_decay: float = 0.995
    """The checkpointed actor is an exponential moving average of the trained one"""
    # NOTE: SuperMimic checkpoints the trained actor itself

    # Critic
    critic_learning_rate: float = 4e-4  # NOTE: SuperMimic uses 2e-4, as for the actor
    critic_epochs: int = 5
    critic_minibatches: int = 4

    # Misc
    obs_normalization: bool = True
    save_interval: int = 500
    log_interval: int = 10
    seed: int = 42
    num_devices: int = 1

    def __post_init__(self):
        assert self.num_envs % self.num_devices == 0
        assert self.wm_batch_size % self.num_devices == 0
        assert self.batch_size % self.num_devices == 0
        assert self.warmup_steps > self.wm_window
        assert self.buffer_size > self.warmup_steps

    @property
    def num_envs_per_device(self) -> int:
        return self.num_envs // self.num_devices

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
