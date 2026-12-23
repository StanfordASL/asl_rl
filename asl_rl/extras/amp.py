"""Adversarial motion priors (AMP): a learned style reward from motion data

A discriminator learns to tell the policy's transitions apart from those in a
motion dataset (the demos), and the policy is rewarded for fooling it. See
Peng et al. 2021, https://arxiv.org/abs/2104.02180

This is a RewardModule: between collecting a rollout and the PPO update, the runner
adds the style reward to the task reward.
"""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, NamedTuple

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState

from asl_rl.env import DEVICE_AXIS, Observation
from asl_rl.normalizer import Normalizer
from asl_rl.ppo import Transition
from asl_rl.reward_module import RewardModule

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
    logit_reg_coef: float = 0.05
    """Penalty on the squared output layer weights, so that scores don't saturate"""
    weight_decay: float = 1e-4
    """Penalty on all squared discriminator weights (kernels)"""
    max_grad_norm: float = 1.0
    """Max L2 norm of the discriminator's gradient update"""
    replay_size: int = 1_000_000
    """Past policy transitions kept for training the discriminator, so that it doesn't
    overfit to the current policy. Half of each policy batch comes from here"""
    replay_insert_size: int = 8192
    """Policy transitions added to the replay buffer per iteration, across all devices"""

    def __post_init__(self):
        assert self.reward_scale >= 0.0
        assert self.num_updates >= 1
        assert self.batch_size >= 1
        assert self.grad_penalty_coef >= 0.0
        assert self.logit_reg_coef >= 0.0
        assert self.weight_decay >= 0.0
        assert 1 <= self.replay_insert_size <= self.replay_size

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AMP(RewardModule):
    """Adversarial motion prior: pass this to the runner as its reward_module"""

    cfg: AMPConfig
    """Style reward and discriminator training parameters"""
    discriminator: nn.Module
    """Network mapping AMP observations to a score, of shape (..., 1)"""
    demos: jax.Array
    """AMP observations of the motion data, of shape (num_transitions, amp_obs_dim)"""
    observation_fn: Callable[[Observation, Observation], jax.Array]
    """Maps one env's (obs, next_obs) to its AMP observation, with the same features as
    the demos. Usually from the critic obs, which has no noise"""

    def init(self, key: jax.Array, obs_template: Observation) -> "AMPState":
        self._check_shapes(obs_template)
        return AMPState.create(self, key)

    def update(
        self, state: "AMPState", rollout: Transition, key: jax.Array
    ) -> tuple["AMPState", jax.Array, dict[str, jax.Array]]:
        # Note: next_obs is pre-reset, so these never span two episodes
        amp_obs = jax.vmap(jax.vmap(self.observation_fn))(rollout.obs, rollout.next_obs)
        style_rewards = style_reward(state, amp_obs)
        new_state, metrics = update_discriminator(state, amp_obs, key, self.cfg)
        metrics["amp/style_reward"] = jnp.mean(style_rewards)
        return new_state, self.cfg.reward_scale * style_rewards, metrics

    def to_checkpoint(self, state: "AMPState") -> dict[str, Any]:
        # The replay buffer is large, and refills quickly after a resume
        state = state._replace(demos=None, replay=None)
        return {"cfg": self.cfg.to_dict(), "state": super().to_checkpoint(state)}

    def from_checkpoint(self, state: "AMPState", saved: dict[str, Any]) -> "AMPState":
        restored = super().from_checkpoint(
            state._replace(demos=None, replay=None), saved["state"]
        )
        return restored._replace(demos=state.demos, replay=state.replay)

    def _check_shapes(self, obs_template: Observation) -> None:
        amp_obs = jax.eval_shape(self.observation_fn, obs_template, obs_template)
        if self.demos.ndim != 2 or amp_obs.shape != self.demos.shape[1:]:
            raise ValueError(
                f"The AMP observations have shape {amp_obs.shape}, but the demos have "
                f"shape {self.demos.shape} (expected (num_transitions, dim))"
            )
        key = jax.random.PRNGKey(0)
        score = jax.eval_shape(
            lambda x: self.discriminator.init_with_output(key, x)[0], self.demos[0]
        )
        assert score.shape == (1,)


class ReplayBuffer(NamedTuple):
    """Circular buffer of past policy AMP observations (not saved in checkpoints)"""

    data: jax.Array  # (replay_size, amp_obs_dim)
    index: jax.Array  # where the next insertion starts
    count: jax.Array  # number of valid entries


class AMPState(NamedTuple):
    train_state: TrainState
    normalizer: Normalizer  # fixed, from the statistics of the demos
    demos: jax.Array  # (num_transitions, amp_obs_dim) (not saved in checkpoints)
    replay: ReplayBuffer

    @classmethod
    def create(cls, amp: AMP, key: jax.Array) -> "AMPState":
        demos = jnp.asarray(amp.demos, jnp.float32)
        train_state = TrainState.create(
            apply_fn=amp.discriminator.apply,
            params=amp.discriminator.init(key, demos[0])["params"],
            tx=optax.chain(
                optax.clip_by_global_norm(amp.cfg.max_grad_norm),
                optax.adam(amp.cfg.learning_rate),
            ),
        )
        normalizer = Normalizer.create(demos[0]).replace(
            mean=jnp.mean(demos, axis=0), var=jnp.var(demos, axis=0)
        )
        replay = ReplayBuffer(
            data=jnp.zeros((amp.cfg.replay_size, demos.shape[-1])),
            index=jnp.zeros((), jnp.int32),
            count=jnp.zeros((), jnp.int32),
        )
        return cls(
            train_state=train_state, normalizer=normalizer, demos=demos, replay=replay
        )


def style_reward(amp_state: AMPState, amp_obs: jax.Array) -> jax.Array:
    """Reward in [0, 1] for each transition: 1 if it looks like a demo"""
    train_state = amp_state.train_state
    norm_amp_obs = _normalize(amp_state.normalizer, amp_obs)
    score = _score(train_state.params, train_state.apply_fn, norm_amp_obs)
    return jnp.maximum(0.0, 1.0 - 0.25 * jnp.square(score - 1.0))


def discriminator_loss_fn(
    params: Any,
    apply_fn: Callable,
    norm_policy_obs: jax.Array,  # (batch_size, amp_obs_dim)
    norm_demo_obs: jax.Array,  # (batch_size, amp_obs_dim)
    cfg: AMPConfig,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    policy_score = _score(params, apply_fn, norm_policy_obs)
    demo_score, demo_grad = jax.vmap(
        jax.value_and_grad(lambda x: _score(params, apply_fn, x))
    )(norm_demo_obs)

    # Least-squares GAN loss: demos should score 1, and the policy -1
    demo_loss = jnp.square(demo_score - 1.0).mean()
    policy_loss = jnp.square(policy_score + 1.0).mean()

    # Keep the discriminator smooth around the demos, for a useful reward signal
    grad_penalty = jnp.sum(jnp.square(demo_grad), axis=-1).mean()

    # Keep the weights small, so that scores stay graded rather than saturating
    # at +-1, where the style reward has no gradient
    kernels = [x for path, x in _flatten(params) if path[-1] == "kernel"]
    output_kernel = kernels[-1]
    logit_reg = jnp.sum(jnp.square(output_kernel))
    weight_reg = sum(jnp.sum(jnp.square(k)) for k in kernels)

    # Total discriminator loss
    total_loss = (
        demo_loss
        + policy_loss
        + 0.5 * cfg.grad_penalty_coef * grad_penalty
        + cfg.logit_reg_coef * logit_reg
        + cfg.weight_decay * weight_reg
    )
    metrics = {
        "amp/loss": total_loss,
        "amp/grad_penalty": grad_penalty,
        "amp/logit_reg": logit_reg,
        "amp/demo_score": demo_score.mean(),
        "amp/policy_score": policy_score.mean(),
    }
    return total_loss, metrics


def update_discriminator(
    amp_state: AMPState,
    policy_obs: jax.Array,  # (num_steps, num_envs, amp_obs_dim)
    key: jax.Array,
    cfg: AMPConfig,
) -> tuple[AMPState, dict[str, jax.Array]]:
    num_devices = jax.lax.axis_size(DEVICE_AXIS)
    assert cfg.batch_size % (2 * num_devices) == 0
    assert cfg.replay_insert_size % num_devices == 0
    batch_size = cfg.batch_size // num_devices
    demos = amp_state.demos

    # Flatten (num_steps, num_envs, *) into a single batch axis
    policy_obs = policy_obs.reshape(-1, policy_obs.shape[-1])

    # Add some of this rollout to the replay buffer, the same ones on every device
    key, insert_key = jax.random.split(key)
    num_insert = cfg.replay_insert_size // num_devices
    idx = jax.random.randint(insert_key, (num_insert,), 0, policy_obs.shape[0])
    new = jax.lax.all_gather(policy_obs[idx], DEVICE_AXIS, tiled=True)
    replay = _insert(amp_state.replay, new)

    def _sample(key, amp_obs, n, count):
        return amp_obs[jax.random.randint(key, (n,), 0, count)]

    def _update_minibatch(train_state, key):
        current_key, replay_key, demo_key = jax.random.split(key, 3)
        # Half from the current rollout, half from past ones
        n = batch_size // 2
        policy_batch = jnp.concatenate(
            [
                _sample(current_key, policy_obs, n, policy_obs.shape[0]),
                _sample(replay_key, replay.data, batch_size - n, replay.count),
            ]
        )
        demo_batch = _sample(demo_key, demos, batch_size, demos.shape[0])
        grad_fn = jax.value_and_grad(discriminator_loss_fn, has_aux=True)
        (_, metrics), grads = grad_fn(
            train_state.params,
            train_state.apply_fn,
            _normalize(amp_state.normalizer, policy_batch),
            _normalize(amp_state.normalizer, demo_batch),
            cfg,
        )

        # Average gradients across devices
        grads = jax.lax.pmean(grads, DEVICE_AXIS)
        return train_state.apply_gradients(grads=grads), metrics

    new_train_state, minibatch_metrics = jax.lax.scan(
        _update_minibatch, amp_state.train_state, jax.random.split(key, cfg.num_updates)
    )
    metrics = {k: jnp.mean(v) for k, v in minibatch_metrics.items()}
    return amp_state._replace(train_state=new_train_state, replay=replay), metrics


# Helpers #


def _insert(replay: ReplayBuffer, new: jax.Array) -> ReplayBuffer:
    size, n = replay.data.shape[0], new.shape[0]
    positions = (replay.index + jnp.arange(n)) % size
    return ReplayBuffer(
        data=replay.data.at[positions].set(new),
        index=(replay.index + n) % size,
        count=jnp.minimum(replay.count + n, size),
    )


def _normalize(normalizer: Normalizer, amp_obs: jax.Array) -> jax.Array:
    # Guard against NaNs too: a single one would permanently break the discriminator
    norm_amp_obs = jnp.nan_to_num(normalizer.normalize(amp_obs))
    return jnp.clip(norm_amp_obs, -INPUT_CLIP, INPUT_CLIP)


def _flatten(params: Any) -> list[tuple[tuple[str, ...], jax.Array]]:
    """(path, leaf) pairs in layer order (Dense_0, Dense_1, ...)"""
    flat = flax.traverse_util.flatten_dict(flax.core.unfreeze(params))
    layer_index = lambda path: (
        int(path[0].split("_")[-1]) if path[0][-1].isdigit() else 0
    )
    return sorted(flat.items(), key=lambda item: (layer_index(item[0]), item[0]))


def _score(params: Any, apply_fn: Callable, norm_amp_obs: jax.Array) -> jax.Array:
    return jnp.squeeze(apply_fn({"params": params}, norm_amp_obs), axis=-1)
