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
    bootstrap_value: jax.Array  # (num_envs,) V(s_{t+1}) before any reset
    info: dict[str, jax.Array]  # for logging only (not used by PPO)


class Batch(NamedTuple):
    """Rollout data used by the PPO update. Leading dims (num_steps, num_envs)"""

    # From the rollout
    norm_obs: Observation  # obs after normalizer.normalize (identity if disabled)
    policy_output: PolicyOutput  # pre-update policy
    # From GAE
    norm_advantage: jax.Array  # normalized advantage
    value_target: jax.Array  # value target (returns)
    # For the symmetry loss: normalize(mirror_observation_fn(obs)). None if disabled
    norm_mirror_obs: Observation | None = None


def calculate_gae(
    rewards: jax.Array,  # (num_steps, num_envs)
    values: jax.Array,  # (num_steps, num_envs)
    terminated: jax.Array,  # (num_steps, num_envs)
    truncated: jax.Array,  # (num_steps, num_envs)
    bootstrap_values: jax.Array,  # (num_steps, num_envs) V(s_{t+1}) before any reset
    last_val: jax.Array,  # (num_envs,) value of the observation after the rollout
    gamma: float,
    lam: float,
) -> tuple[jax.Array, jax.Array]:
    # Bootstrap truncated (not terminated) episodes with V(s_{t+1}) of the pre-reset
    # obs, in advance of GAE zeroing the next value at the end of an episode
    truncations = jnp.logical_and(truncated, jnp.logical_not(terminated)).astype(
        rewards.dtype
    )
    bootstrapped_rewards = rewards + gamma * bootstrap_values * truncations
    dones = jnp.logical_or(terminated, truncated)

    def _gae_step(carry, x):
        gae, next_value = carry
        reward, value, done = x
        delta = reward + gamma * next_value * (1.0 - done) - value
        gae = delta + gamma * lam * (1.0 - done) * gae
        # This scan is run in reverse, so value -> next_value for the next step
        return (gae, value), gae

    init_carry = (jnp.zeros_like(last_val), last_val)  # (gae, next_value)
    xs = (bootstrapped_rewards, values, dones)
    _, advantages = jax.lax.scan(
        _gae_step,
        init_carry,
        xs,
        reverse=True,
    )
    value_targets = advantages + values
    return advantages, value_targets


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
    mirror_action_fn: Callable | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    new_mean, new_std, new_value = apply_fn(
        {"params": params}, batch.norm_obs.actor, batch.norm_obs.critic
    )
    old_output = batch.policy_output  # from the rollout (pre-update) policy
    new_log_prob = gaussian_log_prob(new_mean, new_std, old_output.action)
    entropy = gaussian_entropy(new_std).mean()

    # Policy surrogate loss
    ratio = jnp.exp(new_log_prob - old_output.log_prob)
    surr1 = ratio * batch.norm_advantage
    surr2 = (
        jnp.clip(ratio, 1.0 - cfg.clip_param, 1.0 + cfg.clip_param)
        * batch.norm_advantage
    )
    policy_loss = -jnp.minimum(surr1, surr2).mean()

    # Value function loss
    if cfg.use_clipped_value_loss:
        value_pred_clipped = old_output.value + jnp.clip(
            new_value - old_output.value, -cfg.clip_param, cfg.clip_param
        )
        value_losses = jnp.square(new_value - batch.value_target)
        value_losses_clipped = jnp.square(value_pred_clipped - batch.value_target)
        value_loss = jnp.maximum(value_losses, value_losses_clipped).mean()
    else:
        value_loss = jnp.square(new_value - batch.value_target).mean()

    # KL from the rollout policy, for the adaptive learning rate and logging
    kl = jnp.mean(gaussian_kl(old_output.mean, old_output.std, new_mean, new_std))

    # Total PPO loss
    total_loss = (
        policy_loss + cfg.value_loss_coef * value_loss - cfg.entropy_coef * entropy
    )
    metrics = {
        "loss": total_loss,
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "entropy": entropy,
        "kl": kl,
    }

    if cfg.use_symmetry:
        mirror_mean, _, _ = apply_fn(
            {"params": params},
            batch.norm_mirror_obs.actor,
            batch.norm_mirror_obs.critic,
        )
        # Symmetry loss: the action mean for a mirrored obs should equal the
        # mirrored action mean for the original obs
        symmetry_loss = jnp.mean(
            jnp.square(mirror_mean - jax.vmap(mirror_action_fn)(new_mean))
        )
        total_loss = total_loss + cfg.symmetry_loss_coef * symmetry_loss
        metrics["loss"] = total_loss
        metrics["symmetry_loss"] = symmetry_loss

    return total_loss, metrics


def normalize_advantages(advantages: jax.Array) -> jax.Array:
    mean = jax.lax.pmean(jnp.mean(advantages), DEVICE_AXIS)
    variance = jax.lax.pmean(jnp.mean(jnp.square(advantages - mean)), DEVICE_AXIS)
    return (advantages - mean) / (jnp.sqrt(variance) + 1e-8)


def make_optimizer(cfg: PPOConfig) -> optax.GradientTransformation:
    """Adam with global gradient norm clipping and (optional) adaptive learning rate"""

    def make_tx(learning_rate):
        return optax.chain(
            optax.clip_by_global_norm(cfg.max_grad_norm),
            optax.adam(learning_rate, eps=1e-5),
        )

    if cfg.schedule == "adaptive":
        # Expose the learning rate in opt_state.hyperparams so it can be updated
        return optax.inject_hyperparams(make_tx)(learning_rate=cfg.learning_rate)
    return make_tx(cfg.learning_rate)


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
    mirror_action_fn: Callable | None = None,
) -> tuple[TrainState, dict[str, jax.Array]]:
    # Flatten (num_steps, num_envs, *) into a single batch axis
    batch_size = batch.value_target.shape[0] * batch.value_target.shape[1]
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
                train_state.params,
                train_state.apply_fn,
                minibatch,
                cfg,
                mirror_action_fn,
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
    mirror_observation_fn: Callable | None = None,
    mirror_action_fn: Callable | None = None,
) -> tuple[TrainState, Normalizer, dict[str, jax.Array]]:
    norm_next_obs = normalizer.normalize(next_obs)
    _, _, last_val = train_state.apply_fn(
        {"params": train_state.params}, norm_next_obs.actor, norm_next_obs.critic
    )
    advantages, value_targets = calculate_gae(
        rewards=rollout.reward,
        values=rollout.policy_output.value,
        terminated=rollout.terminated,
        truncated=rollout.truncated,
        bootstrap_values=rollout.bootstrap_value,
        last_val=last_val,
        gamma=cfg.gamma,
        lam=cfg.lam,
    )
    norm_mirror_obs = None
    if cfg.use_symmetry:
        assert mirror_observation_fn is not None
        assert mirror_action_fn is not None
        # Mirror in raw obs space (before normalization), over (num_steps, num_envs)
        mirror_obs = jax.vmap(jax.vmap(mirror_observation_fn))(rollout.obs)
        norm_mirror_obs = normalizer.normalize(mirror_obs)
    batch = Batch(
        norm_obs=normalizer.normalize(rollout.obs),
        policy_output=rollout.policy_output,
        norm_advantage=normalize_advantages(advantages),
        value_target=value_targets,
        norm_mirror_obs=norm_mirror_obs,
    )
    new_train_state, minibatch_metrics = _sgd_update(
        train_state, batch, key, cfg, mirror_action_fn
    )

    metrics = {k: jnp.mean(v) for k, v in minibatch_metrics.items()}
    metrics["learning_rate"] = get_lr(new_train_state, cfg)

    # Update normalizer
    normalizer_obs = rollout.obs
    if cfg.use_symmetry:
        # Include mirror obs into normalizer stats so it stays symmetric
        normalizer_obs = jax.tree.map(
            lambda a, b: jnp.concatenate([a, b]), rollout.obs, mirror_obs
        )
    new_normalizer = normalizer.update(normalizer_obs)

    return new_train_state, new_normalizer, metrics
