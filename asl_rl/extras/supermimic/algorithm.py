"""SuperMimic's updates: the world model, the policy (through imagined rollouts) and
the critic. Each runs on one device's share of the batch, and averages its gradients
across devices"""

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState

from asl_rl.env import DEVICE_AXIS
from asl_rl.extras import equivariance
from asl_rl.extras.supermimic.config import SuperMimicConfig
from asl_rl.extras.supermimic.env import ModelBasedEnvironment, ModelState
from asl_rl.extras.supermimic.replay_buffer import ReplayBuffer
from asl_rl.extras.supermimic.world_model import WorldModel
from asl_rl.mirror import Mirror
from asl_rl.normalizer import Normalizer


class TrainingState(NamedTuple):
    actor: TrainState
    actor_ema: Any  # params
    critic: TrainState
    world_model: TrainState
    normalizer: Normalizer  # of the observations
    wm_normalizer: Normalizer  # of the world model's inputs and outputs


class ImaginedRollout(NamedTuple):
    """Leaves of shape (horizon, batch, ...)"""

    critic_obs: jax.Array  # normalized
    last_critic_obs: jax.Array  # after the last step, (batch, ...)
    reward: jax.Array
    termination: jax.Array  # probability


def muon(
    learning_rate: optax.ScalarOrSchedule, max_grad_norm: float, b2: float = 0.999
) -> optax.GradientTransformation:
    """Muon on the weight matrices, Adam on the biases and LayerNorm parameters"""

    def dims(params):
        return {
            name: jax.tree.map(lambda _: None, layer)
            | (
                {"kernel": optax.contrib.MuonDimensionNumbers()}
                if "kernel" in layer
                else {}
            )
            for name, layer in params.items()
        }

    return optax.chain(
        optax.clip_by_global_norm(max_grad_norm),
        optax.contrib.muon(
            learning_rate,
            adam_b2=b2,
            # Muon's updates scaled to Adam's typical RMS, so the learning rates match
            consistent_rms=0.2,
            muon_weight_dimension_numbers=dims,
        ),
    )


# World model #


def update_world_model(
    training: TrainingState,
    buffer: ReplayBuffer,
    key: jax.Array,
    world_model: WorldModel,
    cfg: SuperMimicConfig,
    mirrors: tuple[Mirror, Mirror] | None = None,
) -> tuple[TrainingState, dict[str, jax.Array]]:
    """cfg.wm_num_updates steps of open-loop prediction over replay buffer windows.
    `mirrors`: the network's, to keep its normalizer symmetric"""
    batch_size = cfg.wm_batch_size // cfg.num_devices

    def update(training: TrainingState, key):
        states, actions, dones = buffer.sample(key, batch_size, cfg.wm_window + 1)
        # A prediction is valid until the episode ends
        valid = jnp.cumprod(1.0 - dones[:, :-1], axis=1)

        # Running statistics from the first transition of each window
        wm_normalizer = world_model.update_normalizer(
            training.wm_normalizer,
            states.qpos[:, 0],
            states.qvel[:, 0],
            states.qpos[:, 1],
            states.qvel[:, 1],
            actions[:, 0],
            states.sim_params[:, 0],
        )
        if mirrors is not None:
            wm_in, wm_out = mirrors
            wm_normalizer = equivariance.symmetrize_normalizer(
                wm_normalizer, {"input": wm_in, "target": wm_out, "increment": wm_out}
            )

        def loss_fn(params):
            return world_model.loss(
                params,
                wm_normalizer,
                states.qpos,
                states.qvel,
                actions[:, :-1],
                states.sim_params[:, :-1],
                valid,
            )

        loss, grads = jax.value_and_grad(loss_fn)(training.world_model.params)
        grads = jax.lax.pmean(grads, DEVICE_AXIS)
        new_wm = training.world_model.apply_gradients(grads=grads)
        return training._replace(world_model=new_wm, wm_normalizer=wm_normalizer), loss

    training, losses = jax.lax.scan(
        update, training, jax.random.split(key, cfg.wm_num_updates)
    )
    return training, {"world_model/loss": jnp.mean(losses)}


# Policy #


def imagine(
    env: ModelBasedEnvironment,
    world_model: WorldModel,
    actor_params: Any,
    training: TrainingState,
    window: ModelState,
    key: jax.Array,
    horizon: int,
) -> ImaginedRollout:
    """Roll out the policy in the world model, from the last states of a batch of
    replay buffer windows (see ModelBasedEnvironment.model_start)"""
    normalize = training.normalizer.normalize
    batch_size = window.sim_params.shape[0]

    def step(carry, key):
        state, norm_obs = carry
        action = training.actor.apply_fn({"params": actor_params}, norm_obs.actor)
        qpos, qvel = world_model.predict(
            training.world_model.params,
            training.wm_normalizer,
            state.qpos,
            state.qvel,
            action,
            state.sim_params,
        )
        next_obs, next_state, reward, termination = jax.vmap(env.model_step)(
            jax.random.split(key, batch_size), state, action, qpos, qvel
        )
        return (next_state, normalize(next_obs)), (norm_obs.critic, reward, termination)

    start_key, key = jax.random.split(key)
    obs, state = jax.vmap(env.model_start)(
        jax.random.split(start_key, batch_size), window
    )
    # Checkpointing the step recomputes its intermediate values in the backward pass,
    # rather than storing them: much faster, as storing them takes many small GPU
    # kernels
    (_, last_obs), (critic_obs, rewards, terminations) = jax.lax.scan(
        jax.checkpoint(step), (state, normalize(obs)), jax.random.split(key, horizon)
    )
    return ImaginedRollout(critic_obs, last_obs.critic, rewards, terminations)


def update_policy(
    training: TrainingState,
    buffer: ReplayBuffer,
    key: jax.Array,
    env: ModelBasedEnvironment,
    world_model: WorldModel,
    cfg: SuperMimicConfig,
) -> tuple[TrainingState, dict[str, jax.Array]]:
    """One step on the imagined return (bootstrapped by the critic), then the critic"""
    batch_size = cfg.batch_size // cfg.num_devices
    start_key, imagine_key, critic_key = jax.random.split(key, 3)
    window = buffer.sample_history(start_key, batch_size, env.history_length)
    discount = cfg.gamma ** jnp.arange(cfg.horizon)[:, None]

    def loss_fn(actor_params):
        rollout = imagine(
            env, world_model, actor_params, training, window, imagine_key, cfg.horizon
        )
        # Soft terminations: each step counts by the probability of reaching it
        alive = jnp.cumprod(1.0 - rollout.termination, axis=0)
        reached = jnp.concatenate([jnp.ones_like(alive[:1]), alive[:-1]])
        last_value = value(training.critic, rollout.last_critic_obs)
        returns = jnp.sum(discount * reached * rollout.reward, axis=0)
        returns += cfg.gamma**cfg.horizon * alive[-1] * last_value
        return -jnp.mean(returns), (rollout, jnp.mean(alive[-1]))

    (loss, (rollout, survival)), grads = jax.value_and_grad(loss_fn, has_aux=True)(
        training.actor.params
    )
    grads = jax.lax.pmean(grads, DEVICE_AXIS)
    actor = training.actor.apply_gradients(grads=grads)
    actor_ema = optax.incremental_update(
        actor.params, training.actor_ema, 1.0 - cfg.ema_decay
    )
    critic, value_loss = update_critic(
        training.critic, jax.lax.stop_gradient(rollout), critic_key, cfg
    )
    metrics = {
        "policy/imagined_return": -loss,
        "policy/imagined_survival": survival,
        "policy/grad_norm": optax.global_norm(grads),
        "critic/value_loss": value_loss,
    }
    training = training._replace(actor=actor, actor_ema=actor_ema, critic=critic)
    return training, metrics


# Critic #


def value(critic: TrainState, critic_obs: jax.Array) -> jax.Array:
    return jnp.squeeze(critic.apply_fn({"params": critic.params}, critic_obs), axis=-1)


def critic_targets(
    critic: TrainState, rollout: ImaginedRollout, gamma: float, lam: float
) -> jax.Array:
    """TD(lambda) returns of the imagined steps, (horizon, batch)"""
    values = value(critic, rollout.critic_obs)
    last_value = value(critic, rollout.last_critic_obs)

    def step(next_return, x):
        reward, termination, next_value = x
        mixed = (1.0 - lam) * next_value + lam * next_return
        ret = reward + gamma * (1.0 - termination) * mixed
        return ret, ret

    next_values = jnp.concatenate([values[1:], last_value[None]])
    _, targets = jax.lax.scan(
        step,
        last_value,
        (rollout.reward, rollout.termination, next_values),
        reverse=True,
    )
    return targets


def update_critic(
    critic: TrainState, rollout: ImaginedRollout, key: jax.Array, cfg: SuperMimicConfig
) -> tuple[TrainState, jax.Array]:
    """Regress the critic onto its TD(lambda) targets, over minibatched epochs"""
    targets = critic_targets(critic, rollout, cfg.gamma, cfg.lam).reshape(-1)
    obs = rollout.critic_obs.reshape(-1, rollout.critic_obs.shape[-1])
    num_samples = targets.shape[0]
    minibatch_size = num_samples // cfg.critic_minibatches

    def epoch(critic, key):
        perm = jax.random.permutation(key, num_samples)
        perm = perm[: minibatch_size * cfg.critic_minibatches]
        return jax.lax.scan(minibatch, critic, perm.reshape(cfg.critic_minibatches, -1))

    def minibatch(critic, idx):
        def loss_fn(params):
            v = value(critic.replace(params=params), obs[idx])
            return jnp.mean(jnp.square(v - targets[idx]))

        loss, grads = jax.value_and_grad(loss_fn)(critic.params)
        grads = jax.lax.pmean(grads, DEVICE_AXIS)
        return critic.apply_gradients(grads=grads), loss

    critic, losses = jax.lax.scan(
        epoch, critic, jax.random.split(key, cfg.critic_epochs)
    )
    return critic, jnp.mean(losses)
