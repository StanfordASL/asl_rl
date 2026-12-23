import os
import pickle
import time
from collections.abc import Callable
from typing import Any, NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization
from flax.training.train_state import TrainState
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from asl_rl import ppo
from asl_rl.amp import AMP, AMPState, style_reward, update_discriminator
from asl_rl.config import PPOConfig
from asl_rl.env import (
    DEVICE_AXIS,
    ENV_AXIS,
    Environment,
    Observation,
    State,
    check_mirror,
    step_with_autoreset,
)
from asl_rl.model import MLP, ActorCritic
from asl_rl.normalizer import Normalizer
from asl_rl.utils import replicate_attrs, tree_to_float32


class EpisodeStats(NamedTuple):
    episode_return: jax.Array
    episode_length: jax.Array

    @classmethod
    def create(cls, num_envs: int) -> "EpisodeStats":
        return cls(
            episode_return=jnp.zeros(num_envs, jnp.float32),
            episode_length=jnp.zeros(num_envs, jnp.int32),
        )


class RunnerState(NamedTuple):
    train_state: TrainState
    normalizer: Normalizer
    env_state: Any
    obs: Observation
    episode_stats: EpisodeStats
    key: jax.Array
    amp_state: AMPState | None = None  # None if disabled


RUNNER_STATE_PARTITION_SPECS = RunnerState(
    train_state=P(),
    normalizer=P(),
    env_state=P(DEVICE_AXIS),
    obs=P(DEVICE_AXIS),
    episode_stats=P(DEVICE_AXIS),
    key=P(),
    amp_state=P(),
)


class OnPolicyRunner:
    def __init__(
        self,
        env: Environment,
        cfg: PPOConfig,
        actor: nn.Module,
        critic: nn.Module,
        log_dir: str | os.PathLike,
        logger: Any = None,  # anything with log(data, step) and save(path)
        amp: AMP | None = None,  # motion prior. None if disabled
    ):
        self.cfg = cfg
        self.log_dir = str(log_dir)
        self.logger = logger
        self.env = env
        self.amp = amp

        # Set up sharding (even applies for a single device)
        available_devices = jax.local_devices()
        if self.cfg.num_devices > len(available_devices):
            raise ValueError(
                f"Requested {self.cfg.num_devices} devices, but JAX only sees "
                f"{len(available_devices)} local device(s)"
            )
        devices = available_devices[: self.cfg.num_devices]
        mesh = Mesh(np.array(devices), (DEVICE_AXIS,))
        self.sharded = NamedSharding(mesh, P(DEVICE_AXIS))
        self.replicated = NamedSharding(mesh, P())

        # Handle replications
        replicate_attrs(env, self.replicated)
        self.env_ctx = jax.device_put(env.context(), self.replicated)
        amp_demos = tree_to_float32(amp.demos) if amp is not None else None
        self.amp_demos = jax.device_put(amp_demos, self.replicated)

        # Seed / keys
        self.key = jax.random.PRNGKey(self.cfg.seed)

        # Jitted + sharded reset and step functions
        self._jit_reset = jax.jit(
            jax.shard_map(
                self._vectorized_reset,
                mesh=mesh,
                in_specs=(P(DEVICE_AXIS), P()),
                out_specs=P(DEVICE_AXIS),
                check_vma=False,  # TODO: Check if needed (MJX-Warp)
            )
        )
        self._jit_update_step = jax.jit(
            jax.shard_map(
                self._update_step,
                mesh=mesh,
                in_specs=(RUNNER_STATE_PARTITION_SPECS, P(), P()),
                out_specs=(RUNNER_STATE_PARTITION_SPECS, P()),
                check_vma=False,  # TODO: Check if needed (MJX-Warp)
            ),
            # Allow XLA to reuse the runner state buffers in place
            donate_argnums=0,
        )

        # Probe the observation structure with a dummy reset
        self.key, probe_key = jax.random.split(self.key)
        probe_keys = jax.device_put(
            jax.random.split(probe_key, self.cfg.num_envs), self.sharded
        )
        batch_obs, _ = jax.eval_shape(self._jit_reset, probe_keys, self.env_ctx)
        obs_template = jax.tree.map(
            lambda x: jnp.zeros(x.shape[1:], x.dtype), batch_obs
        )

        network = ActorCritic(
            actor=actor,
            critic=critic,
            action_dim=env.action_dim,
            init_std=self.cfg.init_std,
        )
        _check_actor_critic_shapes(actor, critic, obs_template, env.action_dim)

        if self.cfg.use_symmetry:
            self.key, mirror_key = jax.random.split(self.key)
            check_mirror(env, mirror_key)

        self.key, init_key = jax.random.split(self.key)
        variables = network.init(init_key, obs_template.actor, obs_template.critic)
        self.train_state = TrainState.create(
            apply_fn=network.apply,
            params=variables["params"],
            tx=ppo.make_optimizer(self.cfg),
        )

        self.normalizer = Normalizer.create(
            obs_template,
            enabled=self.cfg.obs_normalization,
            mask=env.obs_normalization_mask,
        )

        self.amp_state = None
        if amp is not None:
            _check_amp_shapes(env, amp, obs_template)
            self.key, amp_key = jax.random.split(self.key)
            self.amp_state = AMPState.create(amp, amp_key)

        self.current_learning_iteration = 0

        # Static metadata to include in saved checkpoints
        self.checkpoint_metadata = {
            "cfg": self.cfg.to_dict(),
            "actor": actor.to_dict() if type(actor) is MLP else None,
            "critic": critic.to_dict() if type(critic) is MLP else None,
            "amp_cfg": amp.cfg.to_dict() if amp is not None else None,
        }

    def _vectorized_reset(self, keys: jax.Array, ctx=None) -> tuple[Observation, State]:
        vmap_reset = jax.vmap(self.env.reset, in_axes=(0, None), axis_name=ENV_AXIS)
        obs, state = vmap_reset(keys, ctx)
        return tree_to_float32(obs), state

    def _vectorized_step(
        self, keys: jax.Array, state: State, action: jax.Array, ctx=None
    ) -> tuple[
        Observation, State, jax.Array, jax.Array, jax.Array, dict[str, Any], Observation
    ]:
        def step(key, state, action, ctx):
            return step_with_autoreset(self.env, key, state, action, ctx)

        vmap_step = jax.vmap(step, in_axes=(0, 0, 0, None), axis_name=ENV_AXIS)
        obs, state, reward, terminated, truncated, info, pre_reset_obs = vmap_step(
            keys, state, action, ctx
        )
        obs, reward, pre_reset_obs = tree_to_float32((obs, reward, pre_reset_obs))
        return obs, state, reward, terminated, truncated, info, pre_reset_obs

    def _update_step(self, runner_state: RunnerState, ctx, amp_demos=None):
        next_key, local_key = jax.random.split(runner_state.key)
        # Maintain randomness across devices even though the key is replicated
        local_key = jax.random.fold_in(local_key, jax.lax.axis_index(DEVICE_AXIS))
        rollout_key, update_key = jax.random.split(local_key)

        # Collect rollout trajectory
        (next_env_state, next_obs, next_episode_stats), rollout, cumulative_stats = (
            _collect_rollout(
                self._vectorized_step,
                runner_state.train_state,
                runner_state.normalizer,
                runner_state.env_state,
                runner_state.obs,
                runner_state.episode_stats,
                rollout_key,
                num_steps=self.cfg.num_steps_per_env,
                num_envs=self.cfg.num_envs_per_device,
                ctx=ctx,
                amp_observation_fn=(
                    self.env.amp_observation if self.amp is not None else None
                ),
            )
        )

        # Style reward (for PPO only: logged returns are task-only) and AMP update
        ppo_rollout = rollout
        new_amp_state = runner_state.amp_state
        amp_metrics = {}
        if self.amp is not None:
            update_key, amp_key = jax.random.split(update_key)
            style_rewards = style_reward(runner_state.amp_state, rollout.amp_obs)
            ppo_rollout = rollout._replace(
                reward=rollout.reward + self.amp.cfg.reward_scale * style_rewards
            )
            new_amp_state, amp_metrics = update_discriminator(
                runner_state.amp_state,
                rollout.amp_obs,
                amp_demos,
                amp_key,
                self.amp.cfg,
            )
            amp_metrics["amp/style_reward"] = jnp.mean(style_rewards)

        # PPO update (advantages, then minibatch SGD) and normalizer update
        new_train_state, new_normalizer, update_metrics = ppo.update(
            runner_state.train_state,
            runner_state.normalizer,
            ppo_rollout,
            update_key,
            self.cfg,
            mirror_observation_fn=self.env.mirror_observation,
            mirror_action_fn=self.env.mirror_action,
        )
        all_metrics = _compute_metrics(
            rollout, cumulative_stats, update_metrics | amp_metrics
        )

        next_runner_state = RunnerState(
            train_state=new_train_state,
            normalizer=new_normalizer,
            env_state=next_env_state,
            obs=next_obs,
            episode_stats=next_episode_stats,
            key=next_key,
            amp_state=new_amp_state,
        )
        return next_runner_state, all_metrics

    def learn(self, num_learning_iterations: int) -> None:
        self.key, reset_key = jax.random.split(self.key)
        reset_keys = jax.device_put(
            jax.random.split(reset_key, self.cfg.num_envs), self.sharded
        )
        obs, env_state = self._jit_reset(reset_keys, self.env_ctx)
        episode_stats = jax.device_put(
            EpisodeStats.create(self.cfg.num_envs), self.sharded
        )

        print(
            f"Using {self.cfg.num_devices} device(s) "
            f"({self.cfg.num_envs_per_device} envs per device)."
        )
        self.key, training_key = jax.random.split(self.key)

        # Replicate params / optimizer / normalizer / AMP state / key across the mesh.
        train_state, normalizer, amp_state = jax.tree.map(
            jnp.copy, (self.train_state, self.normalizer, self.amp_state)
        )
        runner_state = RunnerState(
            train_state=jax.device_put(train_state, self.replicated),
            normalizer=jax.device_put(normalizer, self.replicated),
            env_state=env_state,
            obs=obs,
            episode_stats=episode_stats,
            key=jax.device_put(training_key, self.replicated),
            amp_state=jax.device_put(amp_state, self.replicated),
        )

        print("Compiling training loop...")
        start_compile = time.time()
        compiled_update = self._jit_update_step.lower(
            runner_state, self.env_ctx, self.amp_demos
        ).compile()
        compile_time = time.time() - start_compile
        print(f"Compilation finished in {compile_time:.2f} seconds.")

        print(
            f"\n{'Iteration':<10} | {'Return':<10} | {'Length':<10} | {'Policy Loss':<12} | {'Value Loss':<10} | {'Entropy':<8} | {'Act Std':<8} | {'FPS':<6}"
        )
        print("-" * 90)

        first_iteration = self.current_learning_iteration + 1
        last_iteration = self.current_learning_iteration + num_learning_iterations

        interval_start = time.time()
        iters_since_log = 0
        for iteration in range(first_iteration, last_iteration + 1):
            runner_state, metrics = compiled_update(
                runner_state, self.env_ctx, self.amp_demos
            )
            iters_since_log += 1

            should_save = self._is_save_iteration(iteration)
            if (
                iters_since_log >= self.cfg.log_interval
                or iteration == last_iteration
                or should_save
            ):
                host_metrics = jax.device_get(metrics)
                # Note: measure timing after the device_get to avoid timing the dispatch
                elapsed = time.time() - interval_start
                fps = (
                    self.cfg.num_steps_per_env * self.cfg.num_envs * iters_since_log
                ) / elapsed
                self._log(iteration, host_metrics, fps)
                iters_since_log = 0
                interval_start = time.time()

            if should_save:
                self._save(runner_state, iteration)
                interval_start = time.time()

        # Final save, unless the last iteration already landed on a save interval
        if not self._is_save_iteration(last_iteration):
            self._save(runner_state, last_iteration)

        # Commit the training state so that later learn() calls resume from it
        self.train_state = runner_state.train_state
        self.normalizer = runner_state.normalizer
        self.amp_state = runner_state.amp_state
        self.current_learning_iteration = last_iteration
        self.key = runner_state.key

    def _is_save_iteration(self, iteration: int) -> bool:
        interval = self.cfg.save_interval
        return interval > 0 and iteration % interval == 0

    def _log(self, iteration: int, host_metrics: dict[str, Any], fps: float):
        metrics = {k: float(v) for k, v in host_metrics.items()}
        metrics["fps"] = fps
        has_episodes = metrics["num_completed_episodes"] > 0
        if not has_episodes:  # returns/lengths are meaningless with no episodes
            metrics.pop("mean_episode_return")
            metrics.pop("mean_episode_length")
        mean_return = metrics.get("mean_episode_return")
        mean_length = metrics.get("mean_episode_length")

        return_str = f"{mean_return:.2f}" if has_episodes else "N/A"
        length_str = f"{mean_length:.1f}" if has_episodes else "N/A"
        print(
            f"{iteration:<10} | {return_str:<10} | {length_str:<10} | {metrics['policy_loss']:<12.5f} | {metrics['value_loss']:<10.5f} | {metrics['entropy']:<8.4f} | {metrics['action_std']:<8.4f} | {fps:<6.0f}"
        )

        if self.logger is not None:
            self.logger.log(metrics, step=iteration)

    def _save(self, runner_state: RunnerState, iteration: int):
        path = os.path.join(self.log_dir, f"model_{iteration}.pkl")
        opt_state = jax.tree.map(np.asarray, runner_state.train_state.opt_state)
        save_dict = {
            "params": jax.tree.map(np.asarray, runner_state.train_state.params),
            "opt_state": serialization.to_state_dict(opt_state),
            "normalizer": serialization.to_state_dict(
                jax.tree.map(np.asarray, runner_state.normalizer)
            ),
            "iter": iteration,
        } | self.checkpoint_metadata
        if self.amp is not None:
            # The replay buffer is large, and refills quickly after a resume
            amp_state = runner_state.amp_state._replace(replay=None)
            save_dict["amp_state"] = serialization.to_state_dict(
                jax.tree.map(np.asarray, amp_state)
            )
        os.makedirs(self.log_dir, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(save_dict, f)
        print(f"Saved checkpoint to {path}")
        if self.logger is not None:  # Upload to wandb if configured
            self.logger.save(path)

    def load(self, path: str):
        with open(path, "rb") as f:
            save_dict = pickle.load(f)

        params = jax.tree.map(jnp.asarray, save_dict["params"])
        opt_state = serialization.from_state_dict(
            self.train_state.opt_state, save_dict["opt_state"]
        )
        opt_state = jax.tree.map(jnp.asarray, opt_state)
        self.train_state = self.train_state.replace(params=params, opt_state=opt_state)

        normalizer = serialization.from_state_dict(
            self.normalizer, save_dict["normalizer"]
        )
        self.normalizer = jax.tree.map(jnp.asarray, normalizer)
        if self.amp is not None:
            if "amp_state" in save_dict:
                amp_state = serialization.from_state_dict(
                    self.amp_state._replace(replay=None), save_dict["amp_state"]
                )
                amp_state = amp_state._replace(replay=self.amp_state.replay)
                self.amp_state = jax.tree.map(jnp.asarray, amp_state)
            else:  # e.g. fine-tuning a policy that was trained without AMP
                print("Checkpoint has no AMP state: using a new discriminator")
        self.current_learning_iteration = save_dict["iter"]
        # Fresh RNG stream per resume point
        self.key = jax.random.fold_in(self.key, self.current_learning_iteration)
        print(
            f"Loaded checkpoint from {path} (iteration {self.current_learning_iteration})"
        )


def _collect_rollout(
    step_fn: Any,  # vectorized, auto-resetting env step
    train_state: TrainState,
    normalizer: Normalizer,
    env_state: Any,
    obs: Observation,
    episode_stats: EpisodeStats,
    key: jax.Array,
    num_steps: int,
    num_envs: int,
    ctx: Any,
    amp_observation_fn: Callable | None = None,
) -> tuple[tuple[Any, Observation, EpisodeStats], ppo.Transition, EpisodeStats]:

    def _env_step(carry, step_key):
        env_state, obs, episode_stats = carry

        # Sample actions from the current policy
        action_key, env_key = jax.random.split(step_key)
        policy_output = ppo.act(train_state, normalizer, obs, action_key)

        # Environment step
        keys_step = jax.random.split(env_key, num_envs)
        next_obs, next_env_state, reward, terminated, truncated, info, pre_reset_obs = (
            step_fn(keys_step, env_state, policy_output.action, ctx)
        )
        # V(s_{t+1}) of the pre-reset obs, for bootstrapping the GAE
        next_value = train_state.apply_fn(
            {"params": train_state.params},
            normalizer.normalize(pre_reset_obs).critic,
            method="value",
        )

        # AMP features, also from the pre-reset obs so they never span two episodes
        amp_obs = None
        if amp_observation_fn is not None:
            amp_obs = jax.vmap(amp_observation_fn)(obs, pre_reset_obs)

        # Running stats for the episode, and zero out envs that reset
        stats = EpisodeStats(
            episode_return=episode_stats.episode_return + reward,
            episode_length=episode_stats.episode_length + 1,
        )
        done = jnp.logical_or(terminated, truncated)
        next_episode_stats = jax.tree.map(
            lambda x: jnp.where(done, jnp.zeros_like(x), x), stats
        )

        transition = ppo.Transition(
            policy_output=policy_output,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            next_value=next_value,
            obs=obs,
            info=info,
            amp_obs=amp_obs,
        )
        return (next_env_state, next_obs, next_episode_stats), (transition, stats)

    step_keys = jax.random.split(key, num_steps)
    carry = (env_state, obs, episode_stats)
    final_carry, (rollout, cumulative_stats) = jax.lax.scan(_env_step, carry, step_keys)
    return final_carry, rollout, cumulative_stats


def _compute_metrics(
    rollout: ppo.Transition,
    cumulative_stats: EpisodeStats,
    update_metrics: dict[str, jax.Array],
) -> dict[str, jax.Array]:
    """Training metrics for one iteration, averaged across devices."""
    done = jnp.logical_or(rollout.terminated, rollout.truncated)
    metrics = {
        "num_completed_episodes": jnp.sum(done),
        "episode_return_sum": jnp.sum(cumulative_stats.episode_return, where=done),
        "episode_length_sum": jnp.sum(cumulative_stats.episode_length, where=done),
        "mean_reward": jnp.mean(rollout.reward),
        "action_std": jnp.mean(rollout.policy_output.std),
        **update_metrics,
    }
    overlap = metrics.keys() & rollout.info.keys()
    if overlap:
        raise ValueError(f"Env info keys {overlap} conflict with built-in metrics")
    metrics |= {k: jnp.mean(v) for k, v in rollout.info.items()}

    # One all-reduce for every metric (with shared float32 dtype)
    metrics = {k: v.astype(jnp.float32) for k, v in metrics.items()}
    metrics = jax.lax.pmean(metrics, DEVICE_AXIS)

    # Avoid division by 0 when there are no completed episodes
    num_episodes = jnp.maximum(metrics["num_completed_episodes"], 1e-6)
    metrics["mean_episode_return"] = metrics.pop("episode_return_sum") / num_episodes
    metrics["mean_episode_length"] = metrics.pop("episode_length_sum") / num_episodes
    # "Undo" the pmean by multiplying back the number of devices
    metrics["num_completed_episodes"] *= jax.lax.axis_size(DEVICE_AXIS)
    return metrics


def _check_actor_critic_shapes(
    actor: nn.Module, critic: nn.Module, obs: Observation, action_dim: int
) -> None:
    key = jax.random.PRNGKey(0)
    mean = jax.eval_shape(lambda o: actor.init_with_output(key, o)[0], obs.actor)
    value = jax.eval_shape(lambda o: critic.init_with_output(key, o)[0], obs.critic)
    assert mean.shape == (action_dim,)
    assert value.shape == (1,)


def _check_amp_shapes(env: Environment, amp: AMP, obs: Observation) -> None:
    amp_obs = jax.eval_shape(env.amp_observation, obs, obs)
    if amp.demos.ndim != 2 or amp_obs.shape != amp.demos.shape[1:]:
        raise ValueError(
            f"The env's AMP observations have shape {amp_obs.shape}, "
            f"but the demos have shape {amp.demos.shape} (expected (num_transitions, dim))"
        )
    key = jax.random.PRNGKey(0)
    score = jax.eval_shape(
        lambda x: amp.discriminator.init_with_output(key, x)[0], amp.demos[0]
    )
    assert score.shape == (1,)
