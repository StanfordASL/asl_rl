import os
import pickle
import time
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
from asl_rl.config import PPOConfig
from asl_rl.env import (
    DEVICE_AXIS,
    AutoResetWrapper,
    Environment,
    Observation,
    vectorize_env_fns,
)
from asl_rl.model import ActorCritic
from asl_rl.normalizer import Normalizer
from asl_rl.utils import replicate_attrs


class EpisodeStats(NamedTuple):
    episode_return: jax.Array
    episode_length: jax.Array

    @classmethod
    def initialize(cls, num_envs: int) -> "EpisodeStats":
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


RUNNER_STATE_PARTITION_SPECS = RunnerState(
    train_state=P(),
    normalizer=P(),
    env_state=P(DEVICE_AXIS),
    obs=P(DEVICE_AXIS),
    episode_stats=P(DEVICE_AXIS),
    key=P(),
)


class OnPolicyRunner:
    def __init__(
        self,
        env: Environment,
        cfg: PPOConfig,
        network: nn.Module,
        log_dir: str | os.PathLike,
        logger: Any = None,  # anything with log(data, step) and save(path)
    ):
        self.cfg = cfg
        self.log_dir = str(log_dir)
        self.logger = logger

        # Vmapped + autoresetting env methods
        self._vec_reset, self._vec_step = vectorize_env_fns(AutoResetWrapper(env))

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

        # Seed / keys
        self.key = jax.random.PRNGKey(self.cfg.seed)

        # Jitted + sharded reset and step functions
        self._jit_reset = jax.jit(
            jax.shard_map(
                self._vec_reset,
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
                in_specs=(RUNNER_STATE_PARTITION_SPECS, P()),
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

        if isinstance(network, ActorCritic):
            assert network.action_dim == env.action_dim

        self.key, init_key = jax.random.split(self.key)
        variables = network.init(init_key, obs_template.actor, obs_template.critic)
        self.train_state = TrainState.create(
            apply_fn=network.apply,
            params=variables["params"],
            tx=ppo.make_optimizer(self.cfg),
        )

        self.normalizer = Normalizer.create(
            obs_template, enabled=self.cfg.obs_normalization
        )
        self.current_learning_iteration = 0

        # Static metadata to include in saved checkpoints
        self.checkpoint_metadata = {
            "cfg": self.cfg.to_dict(),
            # Store obs shapes for inferring input size
            # (especially useful for custom networks)
            "obs_shapes": {
                k: tuple(v.shape) for k, v in obs_template._asdict().items()
            },
            "network": network.to_dict() if type(network) is ActorCritic else None,
        }

    def _update_step(self, runner_state: RunnerState, ctx):
        next_key, local_key = jax.random.split(runner_state.key)
        # Maintain randomness across devices even though the key is replicated
        local_key = jax.random.fold_in(local_key, jax.lax.axis_index(DEVICE_AXIS))
        rollout_key, update_key = jax.random.split(local_key)

        # Collect rollout trajectory
        (next_env_state, next_obs, next_episode_stats), rollout, cumulative_stats = (
            _collect_rollout(
                self._vec_step,
                runner_state.train_state,
                runner_state.normalizer,
                runner_state.env_state,
                runner_state.obs,
                runner_state.episode_stats,
                rollout_key,
                num_steps=self.cfg.num_steps_per_env,
                num_envs=self.cfg.num_envs_per_device,
                ctx=ctx,
            )
        )

        # PPO update (advantages, then minibatch SGD) and normalizer update
        new_train_state, new_normalizer, update_metrics = ppo.update(
            runner_state.train_state,
            runner_state.normalizer,
            rollout,
            next_obs,
            update_key,
            self.cfg,
        )
        all_metrics = _compute_metrics(
            rollout, cumulative_stats, update_metrics, self.cfg.num_devices
        )

        next_runner_state = RunnerState(
            train_state=new_train_state,
            normalizer=new_normalizer,
            env_state=next_env_state,
            obs=next_obs,
            episode_stats=next_episode_stats,
            key=next_key,
        )
        return next_runner_state, all_metrics

    def learn(self, num_learning_iterations: int) -> None:
        self.key, reset_key = jax.random.split(self.key)
        reset_keys = jax.device_put(
            jax.random.split(reset_key, self.cfg.num_envs), self.sharded
        )
        obs, env_state = self._jit_reset(reset_keys, self.env_ctx)
        episode_stats = jax.device_put(
            EpisodeStats.initialize(self.cfg.num_envs), self.sharded
        )

        print(
            f"Using {self.cfg.num_devices} device(s) "
            f"({self.cfg.num_envs_per_device} envs per device)."
        )
        self.key, training_key = jax.random.split(self.key)

        # Replicate params / optimizer / normalizer state / key across the mesh.
        train_state, normalizer = jax.tree.map(
            jnp.copy, (self.train_state, self.normalizer)
        )
        runner_state = RunnerState(
            train_state=jax.device_put(train_state, self.replicated),
            normalizer=jax.device_put(normalizer, self.replicated),
            env_state=env_state,
            obs=obs,
            episode_stats=episode_stats,
            key=jax.device_put(training_key, self.replicated),
        )

        print("Compiling training loop...")
        start_compile = time.time()
        compiled_update = self._jit_update_step.lower(
            runner_state, self.env_ctx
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
            runner_state, metrics = compiled_update(runner_state, self.env_ctx)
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
) -> tuple[tuple[Any, Observation, EpisodeStats], ppo.Transition, EpisodeStats]:

    def _env_step(carry, step_key):
        env_state, obs, episode_stats = carry

        # Sample actions from the current policy
        action_key, env_key = jax.random.split(step_key)
        policy_output = ppo.act(train_state, normalizer, obs, action_key)

        # Environment step
        keys_step = jax.random.split(env_key, num_envs)
        next_obs, next_env_state, reward, terminated, truncated, info = step_fn(
            keys_step, env_state, policy_output.action, ctx
        )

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
            obs=obs,
            info=info,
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
    num_devices: int,
) -> dict[str, jax.Array]:
    """Training metrics for one iteration, reduced across devices."""
    # Extract completed episode statistics
    completed_mask = jnp.logical_or(rollout.terminated, rollout.truncated)
    completed_returns = cumulative_stats.episode_return
    completed_lengths = cumulative_stats.episode_length

    # Core metrics: Note: some are summed over devices, others are averaged
    # scale handles the cross-device averaging, assuming psum is next
    scale = 1.0 / num_devices
    core_metrics = {
        # summed over devices
        "num_completed_episodes": jnp.sum(completed_mask),
        "episode_return_sum": jnp.sum(completed_returns * completed_mask),
        "episode_length_sum": jnp.sum(completed_lengths * completed_mask),
        # averaged over devices
        **{k: v * scale for k, v in update_metrics.items()},
        "rewards_mean": jnp.mean(rollout.reward) * scale,
        "action_std": jnp.mean(rollout.policy_output.std) * scale,
    }
    # Handle custom metrics defined in the env for that task
    custom_metrics = {k: jnp.mean(v) * scale for k, v in rollout.info.items()}
    # Handle metrics reduction across devices
    metrics = core_metrics | custom_metrics
    metric_vec = jnp.stack(list(metrics.values()))
    metric_vec = jax.lax.psum(metric_vec, DEVICE_AXIS)
    metrics = dict(zip(metrics.keys(), metric_vec))
    # Add other metrics that are not reduced over devices
    num_episodes = jnp.maximum(metrics["num_completed_episodes"], 1.0)
    other_metrics = {
        "mean_episode_return": metrics["episode_return_sum"] / num_episodes,
        "mean_episode_length": metrics["episode_length_sum"] / num_episodes,
    }
    # Pop any metrics that don't need to be logged, but still needed reduction
    metrics.pop("episode_return_sum")
    metrics.pop("episode_length_sum")
    # Check for name collisions with custom metrics
    overlap = custom_metrics.keys() & (core_metrics.keys() | other_metrics.keys())
    if overlap:
        raise ValueError(f"Env info keys {overlap} conflict with built-in metrics")
    return metrics | other_metrics
