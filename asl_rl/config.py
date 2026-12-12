from dataclasses import asdict, dataclass, fields
from typing import Any, Literal

import numpy as np

from asl_rl.env import Observation


@dataclass(frozen=True)
class PPOConfig:
    # Rollout collection
    num_envs: int = 1024
    """Number of parallel environments"""
    num_steps_per_env: int = 24
    """Rollout length per environment"""

    # Optimization
    update_epochs: int = 4
    """Number of passes over each rollout"""
    num_minibatches: int = 4
    """Number of minibatches per epoch"""
    learning_rate: float = 3e-4
    """(Initial) learning rate. Mutated if schedule='adaptive'"""
    max_grad_norm: float = 0.5
    """Max L2 norm of the global gradient update; larger updates are scaled down (preserving direction)"""

    # Learning rate
    schedule: Literal["fixed", "adaptive"] = "fixed"
    """Learning rate schedule type (fixed or adaptive)"""
    desired_kl: float = 0.01
    """Target KL for an adaptive learning rate schedule"""
    lr_min: float = 1e-5
    """Minimum learning rate for an adaptive learning rate schedule"""
    lr_max: float = 1e-2
    """Maximum learning rate for an adaptive learning rate schedule"""

    # PPO objective
    gamma: float = 0.99
    """MDP discount factor"""
    lam: float = 0.95
    """GAE lambda: bias-variance tradeoff param (0=low variance/high bias, 1=high variance/low bias)"""
    clip_param: float = 0.2
    """PPO surrogate clipping parameter"""
    entropy_coef: float = 0.0
    """Weight of the entropy term in the PPO loss. Higher values encourage exploration; 0=disabled"""
    value_loss_coef: float = 1.0
    """Weight of the value/critic term in the PPO loss. Balances critic learning relative to the policy"""
    use_clipped_value_loss: bool = True
    """Whether to clip the value function / critic update (mirroring the policy / actor)"""
    symmetry_loss_coef: float = 0.0
    """Symmetry loss coefficient for the actor. Requires mirror_observation/mirror_action in the env. 0=disabled"""

    # Normalization
    obs_normalization: bool = False
    """Whether to normalize the observations"""
    obs_normalization_mask: Observation | None = None
    """Which obs dims to normalize, as a boolean mask (True = normalize, False = don't). None = no masking"""

    # Misc
    save_interval: int = 100
    """Number of iterations between checkpoints. 0 = save only at end of training"""
    log_interval: int = 1
    """Number of iterations between metrics logging"""
    seed: int = 42
    """Random seed"""
    num_devices: int = 1
    """Number of GPUs/TPUs to use"""

    def __post_init__(self):
        mask = self.obs_normalization_mask
        if mask is not None:
            # Store the mask as hashable tuples
            mask = Observation(
                actor=_to_tuple(mask.actor), critic=_to_tuple(mask.critic)
            )
            object.__setattr__(self, "obs_normalization_mask", mask)
        assert self.schedule in ("fixed", "adaptive"), self.schedule
        assert self.num_envs >= 1
        assert self.num_steps_per_env >= 1
        assert self.update_epochs >= 1
        assert self.num_minibatches >= 1
        assert self.num_devices >= 1
        assert self.log_interval >= 1
        assert self.save_interval >= 0
        assert self.lr_min <= self.lr_max
        assert self.symmetry_loss_coef >= 0.0
        assert self.num_envs % self.num_devices == 0
        batch_size_per_device = self.num_steps_per_env * self.num_envs_per_device
        assert batch_size_per_device % self.num_minibatches == 0

    @property
    def num_envs_per_device(self) -> int:
        return self.num_envs // self.num_devices

    @property
    def use_symmetry(self) -> bool:
        return self.symmetry_loss_coef > 0.0

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "PPOConfig":
        valid = {f.name for f in fields(cls)}
        unknown = set(cfg) - valid
        if unknown:
            raise ValueError(
                f"Unknown PPOConfig keys: {sorted(unknown)}. "
                f"Valid keys: {sorted(valid)}"
            )
        return cls(**cfg)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Helpers #


def _to_tuple(mask) -> tuple[bool, ...] | None:
    return None if mask is None else tuple(np.asarray(mask, bool).tolist())
