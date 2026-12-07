import math
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState

from asl_rl.config import PPOConfig
from asl_rl.env import DEVICE_AXIS, Observation
from asl_rl.normalizer import Normalizer


class PolicyOutput(NamedTuple):
    """Actor-critic output for a batch of observations. Leading dim (num_envs,)"""

    # Sampled action + its log prob
    action: jax.Array  # (num_envs, action_dim)
    log_prob: jax.Array  # (num_envs,)
    # Actor output (policy distribution)
    mean: jax.Array  # (num_envs, action_dim)
    std: jax.Array  # (num_envs, action_dim)
    # Critic output
    value: jax.Array  # (num_envs,)


class Transition(NamedTuple):
    """PPO experience for one env step. Leading dim (num_envs,)

    The rollout scan stacks these into leading dims (num_steps, num_envs).
    """

    # Policy input and output
    obs: Observation  # raw (unnormalized) obs the action was chosen from
    policy_output: PolicyOutput
    # Env step result
    reward: jax.Array  # (num_envs,)
    terminated: jax.Array  # (num_envs,)
    truncated: jax.Array  # (num_envs,)
    info: dict[str, jax.Array]  # for logging only (not used by PPO)


class Batch(NamedTuple):
    """Rollout data used by the PPO update. Leading dims (num_steps, num_envs)"""

    # From the rollout
    norm_obs: Observation  # obs after normalizer.normalize (identity if disabled)
    policy_output: PolicyOutput  # pre-update policy
    # From GAE
    advantage: jax.Array  # raw (normalized inside _sgd_update)
    target: jax.Array  # value target (returns)


def calculate_gae(
    rewards: jax.Array,  # (num_steps, num_envs)
    values: jax.Array,  # (num_steps, num_envs)
    terminated: jax.Array,  # (num_steps, num_envs)
    truncated: jax.Array,  # (num_steps, num_envs)
    last_val: jax.Array,  # (num_envs,) value of the observation after the rollout
    gamma: float,
    lam: float,
) -> tuple[jax.Array, jax.Array]:
    # Add next value back in advance of GAE zeroing it at the end of an episode.
    # Note: observations after truncations are lost, so V(s_t) is
    # used as a proxy for V(s_{t+1}) (as in rsl_rl)
    truncations = jnp.logical_and(truncated, jnp.logical_not(terminated)).astype(
        rewards.dtype
    )
    rewards = rewards + gamma * values * truncations
    dones = jnp.logical_or(terminated, truncated)

    def _get_advantages(gae_and_next_value, step_data):
        gae, next_value = gae_and_next_value
        reward, value, done = step_data
        delta = reward + gamma * next_value * (1.0 - done) - value
        gae = delta + gamma * lam * (1.0 - done) * gae
        return (gae, value), gae

    step_data = (rewards, values, dones)
    _, advantages = jax.lax.scan(
        _get_advantages,
        (jnp.zeros_like(last_val), last_val),
        step_data,
        reverse=True,
    )
    returns = advantages + values
    return advantages, returns


# Diagonal Gaussian policy

_LOG_2PI = math.log(2.0 * math.pi)


def gaussian_sample(key: jax.Array, mean: jax.Array, std: jax.Array) -> jax.Array:
    return mean + std * jax.random.normal(key, mean.shape, mean.dtype)


def gaussian_log_prob(mean: jax.Array, std: jax.Array, x: jax.Array) -> jax.Array:
    z = (x - mean) / std
    return -jnp.sum(0.5 * jnp.square(z) + jnp.log(std) + 0.5 * _LOG_2PI, axis=-1)


def gaussian_entropy(std: jax.Array) -> jax.Array:
    return jnp.sum(jnp.log(std) + 0.5 * (1.0 + _LOG_2PI), axis=-1)


def gaussian_kl(
    old_mean: jax.Array,
    old_std: jax.Array,
    new_mean: jax.Array,
    new_std: jax.Array,
) -> jax.Array:
    kl = (
        jnp.log(new_std / old_std)
        + (jnp.square(old_std) + jnp.square(old_mean - new_mean))
        / (2.0 * jnp.square(new_std))
        - 0.5
    )
    return jnp.sum(kl, axis=-1)


def act(
    train_state: TrainState,
    normalizer: Normalizer,
    obs: Observation,
    key: jax.Array,
) -> PolicyOutput:
    """Sample actions from the current policy for a batch of raw observations"""
    norm_obs = normalizer.normalize(obs)
    mean, std, value = train_state.apply_fn(
        {"params": train_state.params}, norm_obs.actor, norm_obs.critic
    )
    action = gaussian_sample(key, mean, std)
    log_prob = gaussian_log_prob(mean, std, action)
    return PolicyOutput(
        action=action, log_prob=log_prob, mean=mean, std=std, value=value
    )


def loss_fn(
    params: Any,
    apply_fn: Callable,
    batch: Batch,
    cfg: PPOConfig,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    new_mean, new_std, new_value = apply_fn(
        {"params": params}, batch.norm_obs.actor, batch.norm_obs.critic
    )
    old_output = batch.policy_output  # from the rollout (pre-update) policy
    new_log_prob = gaussian_log_prob(new_mean, new_std, old_output.action)
    entropy = gaussian_entropy(new_std).mean()

    # Policy surrogate loss
    ratio = jnp.exp(new_log_prob - old_output.log_prob)
    surr1 = ratio * batch.advantage
    surr2 = (
        jnp.clip(ratio, 1.0 - cfg.clip_param, 1.0 + cfg.clip_param) * batch.advantage
    )
    policy_loss = -jnp.minimum(surr1, surr2).mean()

    # Value function loss
    if cfg.use_clipped_value_loss:
        value_pred_clipped = old_output.value + jnp.clip(
            new_value - old_output.value, -cfg.clip_param, cfg.clip_param
        )
        value_losses = jnp.square(new_value - batch.target)
        value_losses_clipped = jnp.square(value_pred_clipped - batch.target)
        value_loss = jnp.maximum(value_losses, value_losses_clipped).mean()
    else:
        value_loss = jnp.square(new_value - batch.target).mean()

    # KL from the rollout policy, for the adaptive learning rate and logging
    kl = jnp.mean(gaussian_kl(old_output.mean, old_output.std, new_mean, new_std))

    # Total PPO loss
    total_loss = (
        policy_loss + cfg.value_loss_coef * value_loss - cfg.entropy_coef * entropy
    )
    return total_loss, {
        "loss": total_loss,
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "entropy": entropy,
        "kl": kl,
    }


def normalize_advantages(advantages: jax.Array) -> jax.Array:
    mean = jax.lax.pmean(jnp.mean(advantages), DEVICE_AXIS)
    variance = jax.lax.pmean(jnp.mean(jnp.square(advantages - mean)), DEVICE_AXIS)
    return (advantages - mean) / (jnp.sqrt(variance) + 1e-8)


def make_optimizer(cfg: PPOConfig) -> optax.GradientTransformation:
    """Adam with global gradient norm clipping.

    Only the adaptive-KL schedule needs to change the learning rate during
    training, so only it pays for the inject_hyperparams wrapper (which carries
    the learning rate in the optimizer state, see get_lr / _set_lr).
    """
    if cfg.schedule == "adaptive":
        return optax.inject_hyperparams(
            lambda learning_rate: optax.chain(
                optax.clip_by_global_norm(cfg.max_grad_norm),
                optax.adam(learning_rate, eps=1e-5),
            )
        )(learning_rate=cfg.learning_rate)
    return optax.chain(
        optax.clip_by_global_norm(cfg.max_grad_norm),
        optax.adam(cfg.learning_rate, eps=1e-5),
    )


def get_lr(train_state: TrainState, cfg: PPOConfig) -> jax.Array:
    if cfg.schedule == "adaptive":
        return train_state.opt_state.hyperparams["learning_rate"]
    return jnp.asarray(cfg.learning_rate)


def _set_lr(train_state: TrainState, lr: jax.Array) -> TrainState:
    opt_state = train_state.opt_state
    hyperparams = dict(opt_state.hyperparams)
    hyperparams["learning_rate"] = lr
    return train_state.replace(opt_state=opt_state._replace(hyperparams=hyperparams))


def _adapt_lr(lr: jax.Array, kl: jax.Array, cfg: PPOConfig) -> jax.Array:
    """rsl_rl-style KL-targeting LR update"""
    too_high = kl > cfg.desired_kl * 2.0
    too_low = (kl < cfg.desired_kl / 2.0) & (kl > 0.0)
    lr = jnp.where(too_high, jnp.maximum(cfg.lr_min, lr / 1.5), lr)
    lr = jnp.where(too_low, jnp.minimum(cfg.lr_max, lr * 1.5), lr)
    return lr


def _sgd_update(
    train_state: TrainState,
    batch: Batch,
    key: jax.Array,
    cfg: PPOConfig,
) -> tuple[TrainState, dict[str, jax.Array]]:
    """PPO epoch / minibatch SGD over a collected rollout.

    Returns the updated train state and per-minibatch metrics. Each metric has
    shape (update_epochs, num_minibatches) and is local to this device.
    """
    batch = batch._replace(advantage=normalize_advantages(batch.advantage))

    # Flatten (num_steps, num_envs, *) into a single batch axis
    batch_size = batch.advantage.shape[0] * batch.advantage.shape[1]
    flat_batch = jax.tree.map(lambda x: x.reshape(batch_size, *x.shape[2:]), batch)

    def _update_epoch(train_state, perm_key):
        permutation = jax.random.permutation(perm_key, batch_size)
        minibatches = jax.tree.map(
            lambda x: jnp.take(x, permutation, axis=0).reshape(
                (cfg.num_minibatches, -1) + x.shape[1:]
            ),
            flat_batch,
        )

        def _update_minibatch(train_state, minibatch):
            grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
            (_, metrics), grads = grad_fn(
                train_state.params, train_state.apply_fn, minibatch, cfg
            )

            # Average gradients across devices
            grads = jax.tree.map(lambda x: jax.lax.pmean(x, DEVICE_AXIS), grads)

            # Adaptive LR towards a desired KL
            if cfg.schedule == "adaptive":
                kl = jax.lax.pmean(metrics["kl"], DEVICE_AXIS)
                train_state = _set_lr(
                    train_state, _adapt_lr(get_lr(train_state, cfg), kl, cfg)
                )

            train_state = train_state.apply_gradients(grads=grads)
            return train_state, metrics

        train_state, epoch_metrics = jax.lax.scan(
            _update_minibatch, train_state, minibatches
        )
        return train_state, epoch_metrics  # metrics: (num_minibatches,)

    perm_keys = jax.random.split(key, cfg.update_epochs)
    new_train_state, metrics = jax.lax.scan(_update_epoch, train_state, perm_keys)
    return new_train_state, metrics  # metrics: (update_epochs, num_minibatches)


def update(
    train_state: TrainState,
    normalizer: Normalizer,
    rollout: Transition,
    next_obs: Observation,
    key: jax.Array,
    cfg: PPOConfig,
) -> tuple[TrainState, Normalizer, dict[str, jax.Array]]:
    """One PPO update from a rollout: GAE advantages, then epochs of minibatch SGD

    `next_obs` is the observation after the last rollout step, used to bootstrap
    the value of unfinished episodes. Returns the updated train state and
    normalizer, and scalar metrics for this iteration (local to this device).

    Must run inside a shard_map over DEVICE_AXIS: advantage normalization,
    gradient averaging and the normalizer update all reduce across devices.
    """
    norm_next_obs = normalizer.normalize(next_obs)
    _, _, last_val = train_state.apply_fn(
        {"params": train_state.params}, norm_next_obs.actor, norm_next_obs.critic
    )
    advantages, targets = calculate_gae(
        rewards=rollout.reward,
        values=rollout.policy_output.value,
        terminated=rollout.terminated,
        truncated=rollout.truncated,
        last_val=last_val,
        gamma=cfg.gamma,
        lam=cfg.lam,
    )
    batch = Batch(
        norm_obs=normalizer.normalize(rollout.obs),
        policy_output=rollout.policy_output,
        advantage=advantages,
        target=targets,
    )
    new_train_state, minibatch_metrics = _sgd_update(train_state, batch, key, cfg)

    metrics = {k: jnp.mean(v) for k, v in minibatch_metrics.items()}
    metrics["learning_rate"] = get_lr(new_train_state, cfg)

    # Update the normalizer only after the batch is built: the SGD batch must be
    # normalized with the same stats the rollout policy saw (in act)
    new_normalizer = normalizer.update(rollout.obs)
    return new_train_state, new_normalizer, metrics
