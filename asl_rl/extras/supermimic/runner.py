import os
import pickle
import time
from typing import Any, NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from flax.training.train_state import TrainState
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from asl_rl import symmetry
from asl_rl.env import DEVICE_AXIS, ENV_AXIS, Observation, State, step_with_autoreset
from asl_rl.extras.supermimic import algorithm
from asl_rl.extras.supermimic.algorithm import TrainingState
from asl_rl.extras.supermimic.config import SuperMimicConfig
from asl_rl.extras.supermimic.env import ModelBasedEnvironment
from asl_rl.extras.supermimic.replay_buffer import ReplayBuffer
from asl_rl.extras.supermimic.world_model import WorldModel
from asl_rl.model import MLP
from asl_rl.normalizer import Normalizer
from asl_rl.runner import EpisodeStats
from asl_rl.utils import replicate_attrs, tree_to_float32


class RunnerState(NamedTuple):
    training: TrainingState
    env_state: Any
    obs: Observation
    episode_stats: EpisodeStats
    buffer: ReplayBuffer
    key: jax.Array


BUFFER_PARTITION_SPECS = ReplayBuffer(
    state=P(None, DEVICE_AXIS),
    action=P(None, DEVICE_AXIS),
    done=P(None, DEVICE_AXIS),
    index=P(),
    count=P(),
)
RUNNER_STATE_PARTITION_SPECS = RunnerState(
    training=P(),
    env_state=P(DEVICE_AXIS),
    obs=P(DEVICE_AXIS),
    episode_stats=P(DEVICE_AXIS),
    buffer=BUFFER_PARTITION_SPECS,
    key=P(),
)


class SuperMimicRunner:
    def __init__(
        self,
        env: ModelBasedEnvironment,
        cfg: SuperMimicConfig,
        actor: nn.Module,
        critic: nn.Module,
        world_model: WorldModel,
        log_dir: str | os.PathLike,
        logger: Any = None,  # anything with log(data, step) and save(path)
    ):
        self.cfg = cfg
        self.env = env
        self.world_model = world_model
        self.log_dir = str(log_dir)
        self.logger = logger

        devices = jax.local_devices()
        if cfg.num_devices > len(devices):
            raise ValueError(
                f"Requested {cfg.num_devices} devices, but JAX only sees "
                f"{len(devices)} local device(s)"
            )
        devices = devices[: cfg.num_devices]
        self.mesh = Mesh(np.array(devices), (DEVICE_AXIS,))
        self.sharded = NamedSharding(self.mesh, P(DEVICE_AXIS))
        self.replicated = NamedSharding(self.mesh, P())
        replicate_attrs(env, self.replicated)
        self.env_ctx = jax.device_put(env.context(), self.replicated)

        def sharded(fn, in_specs, out_specs, donate=()):
            return jax.jit(
                jax.shard_map(
                    fn,
                    mesh=self.mesh,
                    in_specs=in_specs,
                    out_specs=out_specs,
                    check_vma=False,
                ),
                donate_argnums=donate,
            )

        specs = RUNNER_STATE_PARTITION_SPECS
        self._jit_reset = sharded(
            self._reset, (P(DEVICE_AXIS), P()), (P(DEVICE_AXIS), P(DEVICE_AXIS))
        )
        self._jit_collect = sharded(self._collect_warmup, (specs, P()), specs, donate=0)
        self._jit_update = sharded(self._update_step, (specs, P()), (specs, P()), 0)

        # A single env's obs, model state and action, to initialize the networks and
        # the replay buffer
        self.key = jax.random.PRNGKey(cfg.seed)
        self.key, probe_key = jax.random.split(self.key)
        obs, state = jax.eval_shape(env.reset, probe_key, env.context())
        model_state = jax.eval_shape(env.model_state, state)
        obs, model_state = jax.tree.map(
            lambda x: jnp.zeros(x.shape, x.dtype), (obs, model_state)
        )
        action = jnp.zeros(env.action_dim)
        self.templates = (model_state, action)

        # Each network's (input, output) mirror maps, for symmetric training
        self.mirrors = None
        if cfg.symmetric:
            obs_mirror, action_mirror = env.mirrors()
            self.mirrors = {
                "actor": (obs_mirror.actor, action_mirror),
                "critic": (obs_mirror.critic, symmetry.Mirror.identity(1)),
                "world_model": world_model.mirrors(
                    action_mirror, env.sim_params_mirror()
                ),
            }

        actor_key, critic_key, wm_key, self.key = jax.random.split(self.key, 4)
        wm_params, wm_normalizer = world_model.init(
            wm_key, model_state.qpos, model_state.qvel, action, model_state.sim_params
        )
        policy_lr = cfg.learning_rate
        if cfg.lr_decay_iterations > 0:
            policy_lr = optax.linear_schedule(
                cfg.learning_rate,
                cfg.lr_final_ratio * cfg.learning_rate,
                cfg.lr_decay_iterations,
            )
        actor_state = self._train_state(
            "actor",
            actor.apply,
            actor.init(actor_key, obs.actor)["params"],
            # b2 as SuperMimic: a faster Adam EMA, to recover after gradient spikes
            skip_nonfinite(algorithm.muon(policy_lr, cfg.max_grad_norm, b2=0.95)),
        )
        self.training = TrainingState(
            actor=actor_state,
            actor_ema=actor_state.params,
            critic=self._train_state(
                "critic",
                critic.apply,
                critic.init(critic_key, obs.critic)["params"],
                skip_nonfinite(
                    algorithm.muon(cfg.critic_learning_rate, cfg.max_grad_norm)
                ),
            ),
            world_model=self._train_state(
                "world_model",
                world_model.net.apply,
                wm_params,
                algorithm.muon(cfg.wm_learning_rate, cfg.max_grad_norm),
            ),
            normalizer=Normalizer.create(
                obs, enabled=cfg.obs_normalization, mask=env.obs_normalization_mask
            ),
            wm_normalizer=wm_normalizer,
        )
        self.current_learning_iteration = 0
        self.checkpoint_metadata = {
            # obs_normalization is read by load_policy
            "cfg": cfg.to_dict(),
            "actor": actor.to_dict() if type(actor) is MLP else None,
            "critic": critic.to_dict() if type(critic) is MLP else None,
        }

    def _train_state(self, name: str, apply_fn, params, tx) -> TrainState:
        """A network's TrainState. With symmetric training, its weights are tied to be
        exactly symmetric (see asl_rl/symmetry.py)"""
        if self.mirrors is not None:
            params = symmetry.tie(params, self.mirrors[name], init=True)
            tx = optax.chain(symmetry.tie_updates(self.mirrors[name]), tx)
        return TrainState.create(apply_fn=apply_fn, params=params, tx=tx)

    # Vectorized env #

    def _reset(self, keys: jax.Array, ctx=None) -> tuple[Observation, State]:
        obs, state = jax.vmap(self.env.reset, in_axes=(0, None), axis_name=ENV_AXIS)(
            keys, ctx
        )
        return tree_to_float32(obs), state

    def _env_step(self, keys, state, action, ctx):
        def step(key, state, action):
            return step_with_autoreset(self.env, key, state, action, ctx)

        return jax.vmap(step, axis_name=ENV_AXIS)(keys, state, action)

    # Training #

    def _collect(self, runner_state: RunnerState, ctx, key, num_steps: int):
        """Step the envs with the current policy, into the replay buffer"""
        training = runner_state.training
        num_envs = self.cfg.num_envs_per_device

        def step(carry, step_key):
            env_state, obs, episode_stats, buffer = carry
            noise_key, env_key = jax.random.split(step_key)
            norm_obs = training.normalizer.normalize(obs)
            action = training.actor.apply_fn(
                {"params": training.actor.params}, norm_obs.actor
            )
            action += self.cfg.action_noise * jax.random.normal(noise_key, action.shape)

            model_state = jax.vmap(self.env.model_state)(env_state)
            next_obs, next_env_state, reward, terminated, truncated, info, _ = (
                self._env_step(
                    jax.random.split(env_key, num_envs), env_state, action, ctx
                )
            )
            done = jnp.logical_or(terminated, truncated)
            buffer = buffer.add(model_state, action, done)

            stats = EpisodeStats(
                episode_return=episode_stats.episode_return + reward,
                episode_length=episode_stats.episode_length + 1,
            )
            next_episode_stats = jax.tree.map(
                lambda x: jnp.where(done, jnp.zeros_like(x), x), stats
            )
            carry = (
                next_env_state,
                tree_to_float32(next_obs),
                next_episode_stats,
                buffer,
            )
            return carry, (obs, reward, done, stats, info)

        carry = (
            runner_state.env_state,
            runner_state.obs,
            runner_state.episode_stats,
            runner_state.buffer,
        )
        (env_state, obs, episode_stats, buffer), rollout = jax.lax.scan(
            step, carry, jax.random.split(key, num_steps)
        )
        normalizer = training.normalizer.update(rollout[0])
        if self.mirrors is not None:
            normalizer = symmetry.symmetrize_normalizer(
                normalizer,
                Observation(self.mirrors["actor"][0], self.mirrors["critic"][0]),
            )
        new_state = runner_state._replace(
            training=training._replace(normalizer=normalizer),
            env_state=env_state,
            obs=obs,
            episode_stats=episode_stats,
            buffer=buffer,
        )
        return new_state, rollout

    def _collect_warmup(self, runner_state: RunnerState, ctx):
        key, collect_key = jax.random.split(runner_state.key)
        collect_key = jax.random.fold_in(collect_key, jax.lax.axis_index(DEVICE_AXIS))
        runner_state, _ = self._collect(
            runner_state._replace(key=key), ctx, collect_key, self.cfg.warmup_steps
        )
        return runner_state

    def _update_step(self, runner_state: RunnerState, ctx):
        cfg = self.cfg
        next_key, local_key = jax.random.split(runner_state.key)
        local_key = jax.random.fold_in(local_key, jax.lax.axis_index(DEVICE_AXIS))
        collect_key, wm_key, policy_key = jax.random.split(local_key, 3)

        runner_state, rollout = self._collect(
            runner_state, ctx, collect_key, cfg.steps_per_iteration
        )
        buffer = runner_state.buffer
        wm_mirrors = None if self.mirrors is None else self.mirrors["world_model"]
        training, wm_metrics = algorithm.update_world_model(
            runner_state.training, buffer, wm_key, self.world_model, cfg, wm_mirrors
        )
        training, policy_metrics = algorithm.update_policy(
            training, buffer, policy_key, self.env, self.world_model, cfg
        )
        metrics = _metrics(rollout, wm_metrics | policy_metrics)
        return runner_state._replace(training=training, key=next_key), metrics

    # Main loop #

    def learn(self, num_learning_iterations: int) -> None:
        cfg = self.cfg
        self.key, reset_key, train_key = jax.random.split(self.key, 3)
        reset_keys = jax.device_put(
            jax.random.split(reset_key, cfg.num_envs), self.sharded
        )
        obs, env_state = self._jit_reset(reset_keys, self.env_ctx)
        # Allocated directly in its shards, rather than whole on one device first
        buffer_sharding = jax.tree.map(
            lambda spec: NamedSharding(self.mesh, spec), BUFFER_PARTITION_SPECS
        )
        buffer = jax.jit(
            lambda: ReplayBuffer.create(cfg.buffer_size, cfg.num_envs, *self.templates),
            out_shardings=buffer_sharding,
        )()
        runner_state = RunnerState(
            training=jax.device_put(
                jax.tree.map(jnp.copy, self.training), self.replicated
            ),
            env_state=env_state,
            obs=obs,
            episode_stats=jax.device_put(
                EpisodeStats.create(cfg.num_envs), self.sharded
            ),
            buffer=buffer,
            key=jax.device_put(train_key, self.replicated),
        )

        print(f"Using {cfg.num_devices} device(s), filling the replay buffer...")
        runner_state = self._jit_collect(runner_state, self.env_ctx)
        print("Compiling training loop...")
        start_compile = time.time()
        update = self._jit_update.lower(runner_state, self.env_ctx).compile()
        print(f"Compilation finished in {time.time() - start_compile:.2f} seconds.")
        print(
            f"\n{'Iteration':<10} | {'Return':<10} | {'Length':<10} | {'WM Loss':<10} | "
            f"{'Imag Return':<11} | {'Value Loss':<10} | {'FPS':<6}"
        )
        print("-" * 82)

        first = self.current_learning_iteration + 1
        last = self.current_learning_iteration + num_learning_iterations
        interval_start, iters_since_log = time.time(), 0
        for iteration in range(first, last + 1):
            runner_state, metrics = update(runner_state, self.env_ctx)
            iters_since_log += 1
            should_save = cfg.save_interval > 0 and iteration % cfg.save_interval == 0
            if iters_since_log >= cfg.log_interval or iteration == last or should_save:
                host_metrics = jax.device_get(metrics)
                elapsed = time.time() - interval_start
                steps = cfg.steps_per_iteration * cfg.num_envs * iters_since_log
                self._log(iteration, host_metrics, steps / elapsed)
                iters_since_log, interval_start = 0, time.time()
            if should_save or iteration == last:
                self._save(runner_state.training, iteration)
                interval_start = time.time()

        self.training = runner_state.training
        self.current_learning_iteration = last
        self.key = runner_state.key

    def _log(self, iteration: int, host_metrics: dict[str, Any], fps: float):
        metrics = {k: float(v) for k, v in host_metrics.items()}
        metrics["fps"] = fps
        if metrics["num_completed_episodes"] == 0:
            metrics.pop("mean_episode_return")
            metrics.pop("mean_episode_length")
        ret = metrics.get("mean_episode_return", float("nan"))
        length = metrics.get("mean_episode_length", float("nan"))
        print(
            f"{iteration:<10} | {ret:<10.2f} | {length:<10.1f} | "
            f"{metrics['world_model/loss']:<10.4f} | "
            f"{metrics['policy/imagined_return']:<11.4f} | "
            f"{metrics['critic/value_loss']:<10.5f} | {fps:<6.0f}"
        )
        if self.logger is not None:
            self.logger.log(metrics, step=iteration)

    def _save(self, training: TrainingState, iteration: int):
        training = jax.tree.map(np.asarray, training)
        save_dict = {
            # The same layout as the PPO runner's checkpoints, for load_policy
            "params": {"actor": training.actor_ema, "critic": training.critic.params},
            "normalizer": serialization.to_state_dict(training.normalizer),
            "training_state": serialization.to_state_dict(training),
            "iter": iteration,
        } | self.checkpoint_metadata
        os.makedirs(self.log_dir, exist_ok=True)
        path = os.path.join(self.log_dir, f"model_{iteration}.pkl")
        with open(path, "wb") as f:
            pickle.dump(save_dict, f)
        print(f"Saved checkpoint to {path}")
        if self.logger is not None:
            self.logger.save(path)

    def load(self, path: str):
        # Resume training (the replay buffer starts empty again)
        with open(path, "rb") as f:
            save_dict = pickle.load(f)
        training = serialization.from_state_dict(
            self.training, save_dict["training_state"]
        )
        self.training = jax.tree.map(jnp.asarray, training)
        self.current_learning_iteration = save_dict["iter"]
        self.key = jax.random.fold_in(self.key, self.current_learning_iteration)
        print(f"Loaded checkpoint from {path} (iteration {save_dict['iter']})")


def _metrics(rollout, update_metrics: dict[str, jax.Array]) -> dict[str, jax.Array]:
    """Training metrics for one iteration, averaged across devices (as the PPO
    runner's, which takes a PPO rollout)"""
    _, reward, done, stats, info = rollout
    metrics = {
        "num_completed_episodes": jnp.sum(done),
        "episode_return_sum": jnp.sum(stats.episode_return, where=done),
        "episode_length_sum": jnp.sum(stats.episode_length, where=done),
        "mean_reward": jnp.mean(reward),
        **update_metrics,
    }
    metrics |= {k: jnp.mean(v) for k, v in info.items()}
    metrics = {k: v.astype(jnp.float32) for k, v in metrics.items()}
    metrics = jax.lax.pmean(metrics, DEVICE_AXIS)
    num_episodes = jnp.maximum(metrics["num_completed_episodes"], 1e-6)
    metrics["mean_episode_return"] = metrics.pop("episode_return_sum") / num_episodes
    metrics["mean_episode_length"] = metrics.pop("episode_length_sum") / num_episodes
    metrics["num_completed_episodes"] *= jax.lax.axis_size(DEVICE_AXIS)
    return metrics


def skip_nonfinite(tx: optax.GradientTransformation) -> optax.GradientTransformation:
    """Skip any update with a non-finite gradient, from a rare exploding imagined
    rollout (which the actor and critic both train on). After 100 in a row, training
    has diverged, and the updates are applied, so that the NaNs show up"""
    return optax.apply_if_finite(tx, max_consecutive_errors=100)
