"""SuperMimic: policy learning through a learned world model

Instead of PPO's likelihood-ratio gradients, the policy follows the analytic gradient
of its return, backpropagated through a differentiable world model that is fit to
simulator data along the way. Each iteration:

1. Collect: step every env with the current (deterministic) policy, plus a little
   action noise, and store the transitions in a replay buffer
2. World model: fit it to windows of the replay buffer, by open-loop prediction
3. Policy: imagine `horizon` steps from replay buffer states with the world model, and
   follow the gradient of the imagined return (bootstrapped by the critic at the end)
4. Critic: fit it to GAE returns on the imagined steps

The env supplies the differentiable parts of the task (observations, rewards and
terminations on predicted states): see ModelBasedEnvironment. The trained actor is
checkpointed like a PPO actor, so load_policy (and ONNX export) work unchanged.

See SuperMimic (https://arxiv.org/abs/2610.28480) and its fast follow-ups XMimic
(https://github.com/nico-bohlinger/xmimic) and MimicNow
(https://github.com/wangyenjen/MimicNow)
"""

import os
import pickle
import time
from dataclasses import asdict, dataclass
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
from asl_rl.env import (
    DEVICE_AXIS,
    ENV_AXIS,
    Environment,
    Observation,
    State,
    step_with_autoreset,
)
from asl_rl.extras.world_model import FloatingBase, WorldModel
from asl_rl.model import MLP
from asl_rl.normalizer import Normalizer
from asl_rl.runner import EpisodeStats
from asl_rl.symmetry import Mirror
from asl_rl.utils import replicate_attrs, tree_to_float32


class Snapshot(NamedTuple):
    """What the replay buffer keeps of an env state, to imagine from"""

    physics: FloatingBase
    """The state that the world model predicts"""
    context: jax.Array
    """Other inputs to the world model, fixed per episode (e.g. sim parameters)"""
    task: Any
    """Anything else the env needs for observations and rewards (e.g. the reference
    frame, last action)"""


class ModelBasedEnvironment(Environment):
    """An env that can also observe and reward the world model's predictions

    These are all for a single env, and must be differentiable (in the physics)
    """

    history_length: int = 1
    """How many consecutive snapshots model_observation takes (for observation
    histories)"""

    def model_snapshot(self, state: State) -> Snapshot:
        raise NotImplementedError

    def model_observation(
        self, key: jax.Array, snapshots: Snapshot
    ) -> tuple[Observation, Snapshot]:
        # The (noisy) observation of the last of `history_length` consecutive snapshots
        # of an episode (leading axis; before the episode starts, its first snapshot is
        # repeated), as env.step would return it, and the snapshot to imagine from (which
        # can carry more for model_step, e.g. the observation history)
        raise NotImplementedError

    def model_step(
        self,
        key: jax.Array,
        snapshot: Snapshot,
        action: jax.Array,
        physics: FloatingBase,
    ) -> tuple[Observation, Snapshot, jax.Array, jax.Array]:
        # The next observation, snapshot, reward and termination probability (a smooth
        # version of env.step's termination), given the action and the predicted next
        # physics
        raise NotImplementedError

    def mirrors(self) -> tuple[Observation, Mirror, Mirror]:
        # Only for symmetric training: the left-right mirror maps of the observations
        # (an Observation of Mirrors), actions, and snapshot context
        raise NotImplementedError


@dataclass(frozen=True)
class SuperMimicConfig:
    # Data collection
    num_envs: int = 4096
    """Number of parallel (simulated) environments"""
    steps_per_iteration: int = 2
    """Env steps collected per iteration (the inverse of the update-to-data ratio)"""
    action_noise: float = 0.1
    """Std of the Gaussian noise added to the policy's actions in the simulator"""
    buffer_size: int = 1000
    """Replay buffer length, in env steps"""
    warmup_steps: int = 64
    """Env steps collected before the first update"""

    # World model
    wm_learning_rate: float = 4e-4
    wm_num_updates: int = 5
    """World model gradient steps per iteration"""
    wm_batch_size: int = 2048
    """Windows per world model gradient step, across all devices"""
    wm_window: int = 8
    """Steps of open-loop prediction in each window"""

    # Policy
    learning_rate: float = 1e-3
    lr_decay_iterations: int = 0
    """Decay the policy's learning rate linearly over this many iterations (0: constant)"""
    lr_final_ratio: float = 0.1
    """The policy's final learning rate, as a fraction of learning_rate"""
    horizon: int = 32
    """Imagined steps per policy update"""
    batch_size: int = 2048
    """Imagined rollouts per policy update, across all devices"""
    max_grad_norm: float = 1.0
    symmetric: bool = False
    """Keep the actor, critic and world model exactly left-right equivariant (see
    asl_rl/symmetry.py). Needs env.mirrors()"""
    gamma: float = 0.99
    lam: float = 0.95
    """GAE lambda, for the critic's targets"""
    ema_decay: float = 0.995
    """The checkpointed actor is an exponential moving average of the trained one"""

    # Critic
    critic_learning_rate: float = 4e-4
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


class ReplayBuffer(NamedTuple):
    """Ring buffer of transitions, with leading dims (buffer_size, num_envs)"""

    snapshot: Snapshot
    action: jax.Array
    done: jax.Array  # the episode ended with this transition
    index: jax.Array  # next write position
    count: jax.Array  # number of stored steps

    @classmethod
    def create(cls, size: int, snapshot: Snapshot, action: jax.Array):
        # snapshot and action: batched over (num_envs,)
        def empty(x):
            return jnp.zeros((size, *x.shape), x.dtype)

        return cls(
            snapshot=jax.tree.map(empty, snapshot),
            action=empty(action),
            done=jnp.zeros((size, action.shape[0]), bool),
            index=jnp.array(0, jnp.int32),
            count=jnp.array(0, jnp.int32),
        )

    def add(self, snapshot: Snapshot, action: jax.Array, done: jax.Array):
        def write(buf, x):
            return buf.at[self.index].set(x)

        size = self.done.shape[0]
        return ReplayBuffer(
            snapshot=jax.tree.map(write, self.snapshot, snapshot),
            action=write(self.action, action),
            done=write(self.done, done),
            index=(self.index + 1) % size,
            count=jnp.minimum(self.count + 1, size),
        )

    def sample(self, key: jax.Array, batch_size: int, length: int):
        """Random windows of `length` consecutive steps of single envs, as leaves of
        shape (batch_size, length, ...)"""
        size, num_envs = self.done.shape
        time_key, env_key = jax.random.split(key)
        oldest = self.index - self.count
        start = jax.random.randint(
            time_key, (batch_size, 1), 0, self.count - length + 1
        )
        times = (oldest + start + jnp.arange(length)) % size
        envs = jax.random.randint(env_key, (batch_size, 1), 0, num_envs)

        def take(x):
            return x[times, envs]

        return jax.tree.map(take, (self.snapshot, self.action, self.done))

    def sample_history(self, key: jax.Array, batch_size: int, length: int):
        """Random snapshots, each with the `length` - 1 before it (oldest first), as
        leaves of shape (batch_size, length, ...). Before the start of the episode (or
        of the buffer), the episode's first stored snapshot is repeated"""
        size, num_envs = self.done.shape
        time_key, env_key = jax.random.split(key)
        oldest = self.index - self.count
        end = jax.random.randint(time_key, (batch_size, 1), 0, self.count)
        times = oldest + end + jnp.arange(1 - length, 1)
        envs = jax.random.randint(env_key, (batch_size, 1), 0, num_envs)
        # A slot is before the episode if an episode ends at it or any later slot
        ends = self.done[times % size, envs].at[:, -1].set(False)
        before = jnp.flip(jnp.cumsum(jnp.flip(ends, 1), 1), 1) > 0
        first = jnp.sum(before | (times < oldest), axis=1, keepdims=True)
        times = jnp.maximum(times, times[:, :1] + first) % size

        return jax.tree.map(lambda x: x[times, envs], self.snapshot)


class TrainingState(NamedTuple):
    actor: TrainState
    actor_ema: Any  # params
    critic: TrainState
    world_model: TrainState
    normalizer: Normalizer  # of the observations
    wm_normalizer: Normalizer  # of the world model's inputs and outputs


class RunnerState(NamedTuple):
    training: TrainingState
    env_state: Any
    obs: Observation
    episode_stats: EpisodeStats
    buffer: ReplayBuffer
    key: jax.Array


_SHARDED_BUFFER = ReplayBuffer(
    snapshot=P(None, DEVICE_AXIS),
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
    buffer=_SHARDED_BUFFER,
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
        self.actor = actor
        self.critic = critic
        self.world_model = world_model
        self.log_dir = str(log_dir)
        self.logger = logger

        devices = jax.local_devices()[: cfg.num_devices]
        mesh = Mesh(np.array(devices), (DEVICE_AXIS,))
        self.sharded = NamedSharding(mesh, P(DEVICE_AXIS))
        self.replicated = NamedSharding(mesh, P())
        replicate_attrs(env, self.replicated)
        self.env_ctx = jax.device_put(env.context(), self.replicated)

        def sharded(fn, in_specs, out_specs, donate=()):
            return jax.jit(
                jax.shard_map(
                    fn,
                    mesh=mesh,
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

        # Templates for a single env, to initialize the networks
        self.key = jax.random.PRNGKey(cfg.seed)
        self.key, probe_key = jax.random.split(self.key)
        obs, state = jax.eval_shape(env.reset, probe_key, env.context())
        snapshot = jax.eval_shape(env.model_snapshot, state)
        obs, snapshot = jax.tree.map(
            lambda x: jnp.zeros(x.shape, x.dtype), (obs, snapshot)
        )
        action = jnp.zeros(env.action_dim)
        self.templates = (snapshot, action)

        actor_key, critic_key, wm_key, self.key = jax.random.split(self.key, 4)
        actor_params = actor.init(actor_key, obs.actor)["params"]
        wm_params, wm_normalizer = world_model.init(
            wm_key, snapshot.physics, action, snapshot.context
        )
        # (input, output) mirror maps of each network, for symmetric training
        self.mirrors = None
        if cfg.symmetric:
            obs_mirror, action_mirror, context_mirror = env.mirrors()
            self.mirrors = {
                "actor": (obs_mirror.actor, action_mirror),
                "critic": (obs_mirror.critic, Mirror.identity(1)),
                "world_model": world_model.mirrors(action_mirror, context_mirror),
            }
            actor_params = symmetry.project(
                actor_params, *self.mirrors["actor"], init=True
            )
            wm_params = symmetry.project(
                wm_params, *self.mirrors["world_model"], init=True
            )
        critic_params = critic.init(critic_key, obs.critic)["params"]
        if cfg.symmetric:
            critic_params = symmetry.project(
                critic_params, *self.mirrors["critic"], init=True
            )

        policy_lr = cfg.learning_rate
        if cfg.lr_decay_iterations > 0:
            policy_lr = optax.linear_schedule(
                cfg.learning_rate,
                cfg.lr_final_ratio * cfg.learning_rate,
                cfg.lr_decay_iterations,
            )
        policy_tx = _muon(policy_lr, cfg.max_grad_norm, b2=0.95)
        wm_tx = _muon(cfg.wm_learning_rate, cfg.max_grad_norm)
        critic_tx = _muon(cfg.critic_learning_rate, cfg.max_grad_norm)
        self.training = TrainingState(
            # Skip any update with a non-finite gradient (a rare exploding rollout)
            actor=TrainState.create(
                apply_fn=actor.apply,
                params=actor_params,
                tx=optax.apply_if_finite(
                    self._tied("actor", policy_tx), max_consecutive_errors=100
                ),
            ),
            actor_ema=actor_params,
            critic=TrainState.create(
                apply_fn=critic.apply,
                params=critic_params,
                tx=self._tied("critic", critic_tx),
            ),
            world_model=TrainState.create(
                apply_fn=world_model.net.apply,
                params=wm_params,
                tx=self._tied("world_model", wm_tx),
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

    # Vectorized env #

    def _tied(self, name: str, tx):
        """The optimizer, keeping the params tied if training is symmetric"""
        if self.mirrors is None:
            return tx
        return optax.chain(symmetry.project_gradients(*self.mirrors[name]), tx)

    def _reset(self, keys: jax.Array, ctx=None):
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
            action = self.actor.apply({"params": training.actor.params}, norm_obs.actor)
            action += self.cfg.action_noise * jax.random.normal(noise_key, action.shape)

            snapshot = jax.vmap(self.env.model_snapshot)(env_state)
            next_obs, next_env_state, reward, terminated, truncated, info, _ = (
                self._env_step(
                    jax.random.split(env_key, num_envs), env_state, action, ctx
                )
            )
            done = jnp.logical_or(terminated, truncated)
            buffer = buffer.add(snapshot, action, done)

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
        training, wm_metrics = self._update_world_model(
            runner_state.training, runner_state.buffer, wm_key
        )
        training, policy_metrics = self._update_policy(
            training, runner_state.buffer, policy_key
        )
        metrics = _metrics(rollout, wm_metrics | policy_metrics)
        return runner_state._replace(training=training, key=next_key), metrics

    def _update_world_model(self, training: TrainingState, buffer, key):
        cfg, wm = self.cfg, self.world_model
        batch_size = cfg.wm_batch_size // cfg.num_devices

        def update(training: TrainingState, key):
            snapshots, actions, dones = buffer.sample(
                key, batch_size, cfg.wm_window + 1
            )
            states, contexts = snapshots.physics, snapshots.context
            # A prediction is valid until the episode ends
            valid = jnp.cumprod(1.0 - dones[:, :-1], axis=1)

            # Running statistics from the first (valid) transition of each window
            first = jnp.argsort(1.0 - valid[:, 0])[: batch_size // 2]
            wm_normalizer = wm.update_normalizer(
                training.wm_normalizer,
                jax.tree.map(lambda x: x[first, 0], states),
                jax.tree.map(lambda x: x[first, 1], states),
                actions[first, 0],
                contexts[first, 0],
            )
            if self.mirrors is not None:
                wm_in, wm_out = self.mirrors["world_model"]
                wm_normalizer = symmetry.symmetrize_normalizer(
                    wm_normalizer,
                    {"input": wm_in, "target": wm_out, "increment": wm_out},
                )

            def loss_fn(params):
                return wm.loss(
                    params,
                    wm_normalizer,
                    states,
                    actions[:, :-1],
                    contexts[:, :-1],
                    valid,
                )

            loss, grads = jax.value_and_grad(loss_fn)(training.world_model.params)
            grads = jax.lax.pmean(grads, DEVICE_AXIS)
            new_wm = training.world_model.apply_gradients(grads=grads)
            training = training._replace(
                world_model=new_wm, wm_normalizer=wm_normalizer
            )
            return training, loss

        training, losses = jax.lax.scan(
            update, training, jax.random.split(key, cfg.wm_num_updates)
        )
        return training, {"world_model/loss": jnp.mean(losses)}

    def _imagine(self, actor_params, training: TrainingState, start, key):
        """Roll out the policy in the world model from a batch of start snapshots"""
        cfg, env = self.cfg, self.env
        normalize = training.normalizer.normalize
        batch_size = start.context.shape[0]

        def step(carry, key):
            snapshot, norm_obs = carry
            action = self.actor.apply({"params": actor_params}, norm_obs.actor)
            physics = self.world_model.predict(
                training.world_model.params,
                training.wm_normalizer,
                snapshot.physics,
                action,
                snapshot.context,
            )
            next_obs, next_snapshot, reward, termination = jax.vmap(env.model_step)(
                jax.random.split(key, batch_size), snapshot, action, physics
            )
            return (next_snapshot, normalize(next_obs)), (
                norm_obs.critic,
                reward,
                termination,
            )

        first_key, key = jax.random.split(key)
        obs, start = jax.vmap(env.model_observation)(
            jax.random.split(first_key, batch_size), start
        )
        # Checkpointing the step recomputes its intermediate values in the backward
        # pass, rather than storing them: much faster, as storing them takes many
        # small GPU kernels
        (_, last_obs), (critic_obs, rewards, terminations) = jax.lax.scan(
            jax.checkpoint(step),
            (start, normalize(obs)),
            jax.random.split(key, cfg.horizon),
        )
        return critic_obs, last_obs.critic, rewards, terminations

    def _update_policy(self, training: TrainingState, buffer, key):
        cfg = self.cfg
        batch_size = cfg.batch_size // cfg.num_devices
        start_key, imagine_key, critic_key = jax.random.split(key, 3)
        start = buffer.sample_history(start_key, batch_size, self.env.history_length)
        discount = cfg.gamma ** jnp.arange(cfg.horizon)[:, None]

        def loss_fn(actor_params):
            critic_obs, last_critic_obs, rewards, terminations = self._imagine(
                actor_params, training, start, imagine_key
            )
            # Soft terminations: each step counts by the probability of reaching it
            alive = jnp.cumprod(1.0 - terminations, axis=0)
            reached = jnp.concatenate([jnp.ones_like(alive[:1]), alive[:-1]])
            last_value = _value(training.critic, last_critic_obs)
            returns = jnp.sum(discount * reached * rewards, axis=0)
            returns += cfg.gamma**cfg.horizon * alive[-1] * last_value
            rollout = (critic_obs, last_critic_obs, rewards, terminations)
            return -jnp.mean(returns), (rollout, jnp.mean(alive[-1]))

        (loss, (rollout, survival)), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            training.actor.params
        )
        grads = jax.lax.pmean(grads, DEVICE_AXIS)
        actor = training.actor.apply_gradients(grads=grads)
        actor_ema = optax.incremental_update(
            actor.params, training.actor_ema, 1.0 - cfg.ema_decay
        )
        critic, value_loss = self._update_critic(
            training.critic, jax.lax.stop_gradient(rollout), critic_key
        )
        metrics = {
            "policy/imagined_return": -loss,
            "policy/imagined_survival": survival,
            "policy/grad_norm": optax.global_norm(grads),
            "critic/value_loss": value_loss,
        }
        training = training._replace(actor=actor, actor_ema=actor_ema, critic=critic)
        return training, metrics

    def _update_critic(self, critic: TrainState, rollout, key):
        cfg = self.cfg
        critic_obs, last_critic_obs, rewards, terminations = rollout
        values = _value(critic, critic_obs)
        last_value = _value(critic, last_critic_obs)

        def gae_step(next_return, x):
            reward, termination, next_value = x
            mixed = (1.0 - cfg.lam) * next_value + cfg.lam * next_return
            ret = reward + cfg.gamma * (1.0 - termination) * mixed
            return ret, ret

        next_values = jnp.concatenate([values[1:], last_value[None]])
        _, targets = jax.lax.scan(
            gae_step, last_value, (rewards, terminations, next_values), reverse=True
        )

        obs = jax.tree.map(lambda x: x.reshape(-1, x.shape[-1]), critic_obs)
        targets = targets.reshape(-1)
        num_samples = targets.shape[0]
        minibatch_size = num_samples // cfg.critic_minibatches

        def epoch(critic, key):
            perm = jax.random.permutation(key, num_samples)
            perm = perm[: minibatch_size * cfg.critic_minibatches]
            return jax.lax.scan(
                minibatch, critic, perm.reshape(cfg.critic_minibatches, -1)
            )

        def minibatch(critic, idx):
            def loss_fn(params):
                value = _value(critic.replace(params=params), obs[idx])
                return jnp.mean(jnp.square(value - targets[idx]))

            loss, grads = jax.value_and_grad(loss_fn)(critic.params)
            grads = jax.lax.pmean(grads, DEVICE_AXIS)
            return critic.apply_gradients(grads=grads), loss

        critic, losses = jax.lax.scan(
            epoch, critic, jax.random.split(key, cfg.critic_epochs)
        )
        return critic, jnp.mean(losses)

    # Main loop #

    def learn(self, num_learning_iterations: int) -> None:
        cfg = self.cfg
        self.key, reset_key, train_key = jax.random.split(self.key, 3)
        reset_keys = jax.device_put(
            jax.random.split(reset_key, cfg.num_envs), self.sharded
        )
        obs, env_state = self._jit_reset(reset_keys, self.env_ctx)
        snapshot, action = self.templates
        batched = jax.tree.map(
            lambda x: jnp.zeros((cfg.num_envs, *x.shape), x.dtype), (snapshot, action)
        )
        buffer = ReplayBuffer.create(cfg.buffer_size, *batched)
        runner_state = RunnerState(
            training=jax.device_put(
                jax.tree.map(jnp.copy, self.training), self.replicated
            ),
            env_state=env_state,
            obs=obs,
            episode_stats=jax.device_put(
                EpisodeStats.create(cfg.num_envs), self.sharded
            ),
            buffer=jax.device_put(
                buffer,
                jax.tree.map(
                    lambda s: NamedSharding(self.sharded.mesh, s), _SHARDED_BUFFER
                ),
            ),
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


# Helpers #


def _muon(
    learning_rate: optax.ScalarOrSchedule, max_grad_norm: float, b2: float = 0.999
):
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
            consistent_rms=0.2,
            muon_weight_dimension_numbers=dims,
        ),
    )


def _value(critic: TrainState, critic_obs: jax.Array) -> jax.Array:
    return jnp.squeeze(critic.apply_fn({"params": critic.params}, critic_obs), axis=-1)


def _metrics(rollout, update_metrics: dict[str, jax.Array]) -> dict[str, jax.Array]:
    """Training metrics for one iteration, averaged across devices"""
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
