"""Adversarial motion priors (AMP): a learned style reward from motion data

A discriminator learns to tell the policy's transitions apart from those in a
motion dataset (the demos), and the policy is rewarded for fooling it. See
Peng et al. 2021, https://arxiv.org/abs/2104.02180

PPO itself is unaware of this: between collecting a rollout and the PPO update,
the runner adds the style reward to the task reward.
"""

from dataclasses import asdict, dataclass
from typing import Any, NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState

from asl_rl.env import DEVICE_AXIS
from asl_rl.normalizer import Normalizer

# Bound on the normalized discriminator inputs (in standard deviations of the demos)
INPUT_CLIP = 10.0


@dataclass(frozen=True)
class AMPConfig:
    reward_scale: float = 1.0
    """Weight on the style reward (which is in [0, 1] per step) when added to the task reward"""
    learning_rate: float = 1e-4
    """Discriminator learning rate"""
    num_updates: int = 8
    """Discriminator gradient steps per iteration"""
    batch_size: int = 4096
    """Policy transitions (and also demo transitions) per gradient step, across all devices"""
    grad_penalty_coef: float = 10.0
    """Penalty on the squared norm of the discriminator's input gradient, at the demos"""
    max_grad_norm: float = 1.0
    """Max L2 norm of the discriminator's gradient update"""

    def __post_init__(self):
        assert self.reward_scale >= 0.0
        assert self.num_updates >= 1
        assert self.batch_size >= 1
        assert self.grad_penalty_coef >= 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AMP:
    """Everything the runner needs to train with a motion prior

    The env must also implement amp_observation, with the same features as the demos
    """

    cfg: AMPConfig
    discriminator: nn.Module  # amp obs -> score, shape (..., 1)
    demos: jax.Array  # (num_transitions, amp_obs_dim)


class AMPState(NamedTuple):
    train_state: TrainState
    normalizer: Normalizer  # Fixed: uses the statistics of the demos


def init_amp(amp: AMP, key: jax.Array) -> AMPState:
    demos = jnp.asarray(amp.demos, jnp.float32)
    params = amp.discriminator.init(key, demos[0])["params"]
    tx = optax.chain(
        optax.clip_by_global_norm(amp.cfg.max_grad_norm),
        optax.adam(amp.cfg.learning_rate),
    )
    normalizer = Normalizer.create(demos[0]).replace(
        mean=jnp.mean(demos, axis=0), var=jnp.var(demos, axis=0)
    )
    return AMPState(
        train_state=TrainState.create(
            apply_fn=amp.discriminator.apply, params=params, tx=tx
        ),
        normalizer=normalizer,
    )


def style_reward(state: AMPState, amp_obs: jax.Array) -> jax.Array:
    """Reward in [0, 1] for each transition: 1 if it looks like a demo"""
    score = _score(state.train_state.params, state, _normalize(state, amp_obs))
    return jnp.maximum(0.0, 1.0 - 0.25 * jnp.square(score - 1.0))


def discriminator_loss(
    params: Any,
    state: AMPState,
    policy_obs: jax.Array,  # (batch, amp_obs_dim)
    demo_obs: jax.Array,  # (batch, amp_obs_dim)
    grad_penalty_coef: float,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    policy_obs, demo_obs = _normalize(state, policy_obs), _normalize(state, demo_obs)
    policy_score = _score(params, state, policy_obs)

    # Least-squares GAN loss: demos should score 1, and the policy -1
    score_and_grad = jax.vmap(
        jax.value_and_grad(lambda x: _score(params, state, x)),
    )
    demo_score, demo_grad = score_and_grad(demo_obs)
    lsgan_loss = jnp.mean(jnp.square(demo_score - 1.0)) + jnp.mean(
        jnp.square(policy_score + 1.0)
    )
    # Keep the discriminator smooth around the demos, for a useful reward signal
    grad_penalty = jnp.mean(jnp.sum(jnp.square(demo_grad), axis=-1))
    loss = lsgan_loss + 0.5 * grad_penalty_coef * grad_penalty
    return loss, {
        "amp/loss": loss,
        "amp/grad_penalty": grad_penalty,
        "amp/demo_score": jnp.mean(demo_score),
        "amp/policy_score": jnp.mean(policy_score),
    }


def update_discriminator(
    state: AMPState,
    policy_obs: jax.Array,  # (..., amp_obs_dim)
    demos: jax.Array,  # (num_transitions, amp_obs_dim)
    key: jax.Array,
    cfg: AMPConfig,
) -> tuple[AMPState, dict[str, jax.Array]]:
    policy_obs = policy_obs.reshape(-1, policy_obs.shape[-1])
    batch_size = max(1, cfg.batch_size // jax.lax.axis_size(DEVICE_AXIS))

    def sample(key, x):
        return x[jax.random.randint(key, (batch_size,), 0, x.shape[0])]

    def _update(train_state, key):
        policy_key, demo_key = jax.random.split(key)
        grads, metrics = jax.grad(discriminator_loss, has_aux=True)(
            train_state.params,
            state,
            sample(policy_key, policy_obs),
            sample(demo_key, demos),
            cfg.grad_penalty_coef,
        )
        grads = jax.lax.pmean(grads, DEVICE_AXIS)
        return train_state.apply_gradients(grads=grads), metrics

    keys = jax.random.split(key, cfg.num_updates)
    train_state, metrics = jax.lax.scan(_update, state.train_state, keys)
    metrics = {k: jnp.mean(v) for k, v in metrics.items()}
    return state._replace(train_state=train_state), metrics


# Helpers #


def _normalize(state: AMPState, amp_obs: jax.Array) -> jax.Array:
    # Guard against NaNs too: a single one would permanently break the discriminator
    x = jnp.nan_to_num(state.normalizer.normalize(amp_obs))
    return jnp.clip(x, -INPUT_CLIP, INPUT_CLIP)


def _score(params: Any, state: AMPState, norm_obs: jax.Array) -> jax.Array:
    return jnp.squeeze(state.train_state.apply_fn({"params": params}, norm_obs), -1)
