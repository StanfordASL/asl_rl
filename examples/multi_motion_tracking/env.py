"""Whole-body tracking of many motions for the Unitree G1, for model-based training

Based on the BeyondMimic implementation in MJLab, as in examples/tracking
"""

from dataclasses import dataclass

import g1_constants as g1
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import reference_starts as rs
from adaptive_sampling import AdaptiveSampler
from flax import struct
from motion import Motion
from mujoco import mjx

from asl_rl import ENV_AXIS, Observation
from asl_rl import symmetry as sym
from asl_rl.extras import math_utils as mu
from asl_rl.extras.supermimic import ModelBasedEnvironment, Snapshot
from asl_rl.extras.world_model import FloatingBase


@dataclass(frozen=True)
class TrackingConfig:
    motion_files: tuple[str, ...]
    """One or more reference clips (frax .npz)"""

    # Timing (200 Hz physics, 50 Hz control, 10 s episodes)
    ctrl_dt: float = 0.02
    sim_dt: float = 0.005
    episode_length: int = 500

    # Upcoming reference frames in the observations, so the policy knows which way
    # each clip is going
    # TODO(teleop): a live reference has no future. Pad with the current frame, or
    # track with a fixed lag
    future_frames: int = 10

    # Actor observation noise (uniform half-widths)
    noise_anchor_ori: float = 0.05
    noise_base_ang_vel: float = 0.2
    noise_joint_pos: float = 0.01
    noise_joint_vel: float = 0.5

    # Tracking rewards: weights and exp(-err / std^2) bandwidths
    w_root_pos: float = 0.5
    w_root_ori: float = 0.5
    w_body_pos: float = 1.0
    w_body_ori: float = 1.0
    w_body_lin_vel: float = 1.0
    w_body_ang_vel: float = 1.0
    w_action_rate: float = -0.1
    w_joint_limit: float = -10.0
    std_root_pos: float = 0.3
    std_root_ori: float = 0.4
    std_body_pos: float = 0.3
    std_body_ori: float = 0.4
    std_body_lin_vel: float = 1.0
    std_body_ang_vel: float = 3.14
    soft_joint_pos_limit_factor: float = 0.9

    # Tracking terminations
    anchor_pos_threshold: float = 0.25  # z only
    anchor_ori_threshold: float = 0.8  # projected gravity z
    ee_body_pos_threshold: float = 0.25  # z only
    # Smooth terminations for model-based training: sigmoid width, as a fraction of
    # each threshold
    termination_softness: float = 0.05

    # Reference state initialization noise, (x, y, z, roll, pitch, yaw)
    rsi_pose: tuple[float, ...] = (0.05, 0.05, 0.01, 0.1, 0.1, 0.2)
    rsi_vel: tuple[float, ...] = (0.5, 0.5, 0.2, 0.52, 0.52, 0.78)
    rsi_joint_pos: float = 0.1

    # Start-frame sampling over 1 s bins (see AdaptiveSampler)
    adaptive_uniform_ratio: float = 0.5
    adaptive_kernel_size: int = 3
    adaptive_kernel_decay: float = 0.8
    adaptive_ema_alpha: float = 0.001
    adaptive_max_ratio: float = 100.0
    # Shares of start frames before risky moments, and spread over postures, both
    # found from the reference alone (see reference_starts). 0 to turn off
    risky_start_ratio: float = 0.2
    posture_start_ratio: float = 0.1

    # Actuation delay: the PD target follows the previous action for this many
    # physics substeps (sampled per episode). Off by default, as in BeyondMimic; try
    # (1, 3) for some robustness to delays on hardware
    action_delay_substeps: tuple[int, int] = (0, 0)

    # Pushes and domain randomization. Random pushes are off by default, as the world
    # model can't predict them (try (0.5, 0.5, 0.2, 0.52, 0.52, 0.78) for evaluation)
    push_interval_range: tuple[float, float] = (1.0, 3.0)
    push_velocity: tuple[float, ...] = (0.0,) * 6
    dr_com_offset_half: tuple[float, float, float] = (0.025, 0.05, 0.05)
    dr_foot_friction_range: tuple[float, float] = (0.3, 1.6)
    dr_encoder_bias_range: tuple[float, float] = (-0.01, 0.01)

    # Guards against a diverged simulation poisoning training
    obs_clip: float = 100.0
    reward_clip: float = 100.0


@struct.dataclass
class DRParams:
    """Sampled domain randomization parameters for a single env"""

    com_offset: jax.Array
    foot_friction: jax.Array
    encoder_bias: jax.Array


@struct.dataclass
class TrackingState:
    data: mjx.Data
    start_frame: jax.Array
    step: jax.Array
    last_act: jax.Array
    action_delay: jax.Array
    push_interval_steps: jax.Array
    dr_params: DRParams
    sampler_failure_ema: jax.Array


@struct.dataclass
class ModelTask:
    """What observations and rewards need, besides the physics (for model-based training)"""

    frame: jax.Array
    last_act: jax.Array
    encoder_bias: jax.Array


class TrackingEnv(ModelBasedEnvironment):
    """Whole-body motion tracking for the Unitree G1"""

    def __init__(
        self,
        cfg: TrackingConfig,
        # MJWarp contact buffer sizing args below
        num_envs_per_device: int,
        nconmax: int = 64,
        njmax: int = 256,
    ):
        self.cfg = cfg
        model = mujoco.MjModel.from_xml_path(str(g1.SCENE_XML))
        model.opt.timestep = cfg.sim_dt
        self.mjx_model = mjx.put_model(model, impl="warp")
        # Data buffers are allocated once and only their state fields are
        # overwritten on reset (allocating inside the traced reset leaks memory)
        self.data_template = mjx.make_data(
            model,
            impl="warp",
            naconmax=nconmax * num_envs_per_device,
            njmax=njmax,
        )
        # Differentiable (pure JAX) kinematics, for the world model's predictions
        self.mjx_model_jax = mjx.put_model(model, impl="jax")
        self.data_template_jax = mjx.make_data(model, impl="jax")
        self.n_substeps = round(cfg.ctrl_dt / cfg.sim_dt)
        self.nu = model.nu

        self.default_pose = jnp.array(model.keyframe("home").qpos[7:])
        self.joint_mirror = sym.joint_mirror(model)
        self.action_scale = jnp.array(g1.ACTION_SCALE)
        self.soft_lowers, self.soft_uppers = soft_joint_limits(
            model, cfg.soft_joint_pos_limit_factor
        )

        self.body_ids = np.array([model.body(n).id for n in g1.TRACKED_BODY_NAMES])
        self.body_root_ids = jnp.array(model.body_rootid[self.body_ids])
        self.torso_id = model.body(g1.COM_RANDOMIZATION_BODY).id
        self.foot_geom_ids = np.array([model.geom(n).id for n in g1.FOOT_GEOM_NAMES])
        self.linvel_adr = int(model.sensor(g1.LOCAL_LINVEL_SENSOR).adr[0])
        self.gyro_adr = int(model.sensor(g1.GYRO_SENSOR).adr[0])

        self.motion, self.clip_end = Motion.load_clips(
            cfg.motion_files, model, self.body_ids
        )
        prior_ratio = cfg.risky_start_ratio + cfg.posture_start_ratio
        prior_cdf = None
        if prior_ratio > 0:
            prior_cdf = rs.start_cdf(self._start_prior(model))
        self.sampler = AdaptiveSampler(
            num_frames=self.motion.num_frames,
            num_bins=self.motion.num_frames // round(1 / cfg.ctrl_dt) + 1,
            kernel_size=cfg.adaptive_kernel_size,
            kernel_decay=cfg.adaptive_kernel_decay,
            uniform_ratio=cfg.adaptive_uniform_ratio,
            ema_alpha=cfg.adaptive_ema_alpha,
            max_ratio=cfg.adaptive_max_ratio,
            pool_axis=ENV_AXIS,
            prior_cdf=prior_cdf,
            prior_ratio=prior_ratio,
        )

    def _start_prior(self, model: mujoco.MjModel) -> np.ndarray:
        """Start-frame probabilities before risky moments and over postures"""
        cfg, names = self.cfg, g1.TRACKED_BODY_NAMES
        clip_id = np.searchsorted(np.unique(self.clip_end), np.asarray(self.clip_end))
        pelvis = names.index("pelvis")
        clearance = rs.clearances(
            model,
            self.motion,
            self.body_ids,
            names.index("left_ankle_roll_link"),
            names.index("right_ankle_roll_link"),
            # These sit just above the ankles, so they're part of the feet here
            exclude=[model.geom(n).id for n in g1.ANKLE_BRACE_GEOM_NAMES],
        )
        moments = rs.risky_moments(self.motion, clearance, clip_id, pelvis)
        return cfg.risky_start_ratio * rs.before_risky_moments(
            moments, clip_id
        ) + cfg.posture_start_ratio * rs.rare_postures(self.motion, clip_id, pelvis)

    @property
    def action_dim(self) -> int:
        return self.nu

    def _frame(self, state: TrackingState) -> jax.Array:
        return jnp.minimum(
            state.start_frame + state.step, self.clip_end[state.start_frame]
        )

    def _data_to_robot_motion(self, data: mjx.Data) -> Motion:
        # Extract the motion-relevant quantities from the current mjx-warp sim data
        ids = self.body_ids
        cvel = data.cvel[ids]  # cvel is [ang, lin] about subtree CoM
        com = data.subtree_com[self.body_root_ids]
        lin_vel = cvel[:, 3:] - jnp.cross(cvel[:, :3], com - data.xpos[ids])
        return Motion(
            joint_pos=data.qpos[7:],
            joint_vel=data.qvel[6:],
            body_pos_w=data.xpos[ids],
            body_quat_w=data.xquat[ids],
            body_lin_vel_w=lin_vel,
            body_ang_vel_w=cvel[:, :3],
        )

    def reset(self, key: jax.Array, ctx=None) -> tuple[Observation, TrackingState]:
        return self._reset(key, self.sampler.init())

    def reset_from(self, key: jax.Array, state: TrackingState, ctx=None):
        # Carry the start-frame failure statistics into the next episode
        return self._reset(key, state.sampler_failure_ema)

    def _reset(self, key: jax.Array, failure_ema: jax.Array):
        cfg = self.cfg
        frame_key, rsi_key, push_key, dr_key, delay_key, obs_key = jax.random.split(
            key, 6
        )

        dr_params = sample_dr(dr_key, cfg, self.nu)
        model = randomize_model(
            self.mjx_model, dr_params, self.torso_id, self.foot_geom_ids
        )
        frame = self.sampler.sample(failure_ema, frame_key)
        qpos, qvel = reference_state(
            self.motion[frame], cfg, self.soft_lowers, self.soft_uppers, rsi_key
        )
        data = self.data_template.replace(qpos=qpos, qvel=qvel, ctrl=qpos[7:])
        data = mjx.forward(model, data)

        push_interval = jax.random.uniform(
            push_key,
            minval=cfg.push_interval_range[0],
            maxval=cfg.push_interval_range[1],
        )
        low, high = cfg.action_delay_substeps
        state = TrackingState(
            data=data,
            start_frame=frame,
            step=jnp.array(0, dtype=jnp.int32),
            last_act=jnp.zeros(self.nu),
            action_delay=jax.random.randint(delay_key, (), low, high + 1),
            push_interval_steps=jnp.round(push_interval / cfg.ctrl_dt).astype(
                jnp.int32
            ),
            dr_params=dr_params,
            sampler_failure_ema=failure_ema,
        )
        return self._state_obs(state, obs_key), state

    def step(self, key: jax.Array, state: TrackingState, action: jax.Array, ctx=None):
        push_key, obs_key = jax.random.split(key)
        model = randomize_model(
            self.mjx_model, state.dr_params, self.torso_id, self.foot_geom_ids
        )
        data = push(
            state.data,
            state.step,
            state.push_interval_steps,
            push_key,
            self.cfg.push_velocity,
        )
        data = self._sim_step(model, data, state, action)
        next_state = state.replace(data=data, step=state.step + 1, last_act=action)
        frame = self._frame(next_state)
        ref_motion = self.motion[frame]
        robot_motion = self._data_to_robot_motion(data)
        reanchored_motion = reanchor(ref_motion, robot_motion)

        errors = self._failure_errors(ref_motion, robot_motion, reanchored_motion)
        reasons = {k: jnp.any(v > 1.0) for k, v in errors.items()}
        reasons["nan"] = jnp.isnan(data.qpos).any() | jnp.isnan(data.qvel).any()
        terminated = jnp.any(jnp.stack(list(reasons.values())))
        terms = self._reward_terms(
            ref_motion, robot_motion, reanchored_motion, action, state.last_act
        )
        reward = jnp.nan_to_num(sum(terms.values()) * self.cfg.ctrl_dt)
        reward = jnp.clip(reward, -self.cfg.reward_clip, self.cfg.reward_clip)
        truncated = (next_state.step >= self.cfg.episode_length) | (
            frame >= self.clip_end[state.start_frame]
        )
        next_state = next_state.replace(
            sampler_failure_ema=self.sampler.update(
                state.sampler_failure_ema, frame, terminated
            )
        )

        info = {f"reward/{k}": v for k, v in terms.items()}
        info |= {f"termination/{k}": v.astype(jnp.float32) for k, v in reasons.items()}
        info |= {
            f"tracking/{k}": v
            for k, v in self._metrics(
                ref_motion, robot_motion, reanchored_motion
            ).items()
        }
        info |= {
            f"sampler/{k}": v
            for k, v in self.sampler.metrics(next_state.sampler_failure_ema).items()
        }
        obs = self._state_obs(next_state, obs_key)
        return obs, next_state, reward, terminated, truncated, info

    def _sim_step(self, model, data, state: TrackingState, action) -> mjx.Data:
        def substep(d, i):
            delayed = jnp.where(i < state.action_delay, state.last_act, action)
            ctrl = (
                self.default_pose
                + delayed * self.action_scale
                - state.dr_params.encoder_bias
            )
            return mjx.step(model, d.replace(ctrl=ctrl)), None

        data, _ = jax.lax.scan(substep, data, jnp.arange(self.n_substeps))
        return mjx.forward(model, data)  # refresh xpos, sensors, ... for the obs

    # Model-based training (see asl_rl/extras/supermimic.py) #

    def model_snapshot(self, state: TrackingState) -> Snapshot:
        dr = state.dr_params
        return Snapshot(
            physics=FloatingBase(state.data.qpos, state.data.qvel),
            # Everything else that the dynamics depend on
            context=jnp.concatenate(
                [
                    dr.com_offset,
                    dr.foot_friction[None],
                    dr.encoder_bias,
                    state.action_delay[None].astype(jnp.float32),
                ]
            ),
            task=ModelTask(self._frame(state), state.last_act, dr.encoder_bias),
        )

    def mirrors(self) -> tuple[Observation, sym.Mirror, sym.Mirror]:
        # Left-right mirror maps, matching the layouts of _get_obs and model_snapshot
        joints, one = self.joint_mirror, sym.Mirror.identity(1)
        future = sym.Mirror.concat(sym.VECTOR, sym.ROTATION_6D, joints)
        future = future.repeat(self.cfg.future_frames)
        actor = sym.Mirror.concat(
            joints,  # reference joint pos, vel
            joints,
            sym.ROTATION_6D,  # anchor orientation
            sym.PSEUDOVECTOR,  # angular velocity
            joints,  # joint pos, vel, last action
            joints,
            joints,
            future,
        )
        bodies = g1.TRACKED_BODY_NAMES
        critic = sym.Mirror.concat(
            joints,
            joints,
            sym.VECTOR,  # anchor position, orientation
            sym.ROTATION_6D,
            sym.body_mirror(bodies, sym.VECTOR),  # body positions, orientations
            sym.body_mirror(bodies, sym.ROTATION_6D),
            sym.VECTOR,  # linear, angular velocity
            sym.PSEUDOVECTOR,
            joints,
            joints,
            joints,
            future,
        )
        # COM offset, foot friction, encoder bias, action delay
        context = sym.Mirror.concat(sym.VECTOR, one, joints, one)
        return Observation(actor=actor, critic=critic), joints, context

    def model_observation(self, key: jax.Array, snapshot: Snapshot) -> Observation:
        task = snapshot.task
        data = self._kinematics(snapshot.physics)
        return self._get_obs(data, task.frame, task.last_act, task.encoder_bias, key)

    def model_step(
        self,
        key: jax.Array,
        snapshot: Snapshot,
        action: jax.Array,
        physics: FloatingBase,
    ) -> tuple[Observation, Snapshot, jax.Array, jax.Array]:
        # As in step, but on the predicted physics, and with smooth terminations
        cfg, task = self.cfg, snapshot.task
        frame = jnp.minimum(task.frame + 1, self.clip_end[task.frame])
        ref_motion = self.motion[frame]
        data = self._kinematics(physics)
        robot_motion = self._data_to_robot_motion(data)
        reanchored_motion = reanchor(ref_motion, robot_motion)
        terms = self._reward_terms(
            ref_motion, robot_motion, reanchored_motion, action, task.last_act
        )
        reward = jnp.clip(
            sum(terms.values()) * cfg.ctrl_dt, -cfg.reward_clip, cfg.reward_clip
        )
        errors = self._failure_errors(ref_motion, robot_motion, reanchored_motion)
        errors = jnp.concatenate([jnp.atleast_1d(e) for e in errors.values()])
        survival = jnp.prod(jax.nn.sigmoid((1.0 - errors) / cfg.termination_softness))
        next_snapshot = snapshot._replace(
            physics=physics, task=task.replace(frame=frame, last_act=action)
        )
        obs = self._get_obs(data, frame, action, task.encoder_bias, key)
        return obs, next_snapshot, reward, 1.0 - survival

    def _kinematics(self, physics: FloatingBase) -> mjx.Data:
        # Body poses, velocities, and sensors of a (predicted) state, differentiably
        model, data = self.mjx_model_jax, self.data_template_jax
        data = data.replace(qpos=physics.qpos, qvel=physics.qvel)
        for fn in (mjx.kinematics, mjx.com_pos, mjx.com_vel, mjx.sensor_pos):
            data = fn(model, data)
        return mjx.sensor_vel(model, data)

    def _state_obs(self, state: TrackingState, key: jax.Array) -> Observation:
        return self._get_obs(
            state.data,
            self._frame(state),
            state.last_act,
            state.dr_params.encoder_bias,
            key,
        )

    def _get_obs(
        self,
        data: mjx.Data,
        frame: jax.Array,
        last_act: jax.Array,
        encoder_bias: jax.Array,
        key: jax.Array,
    ) -> Observation:
        cfg = self.cfg
        ref_motion = self.motion[frame]
        robot_motion = self._data_to_robot_motion(data)
        anchor = g1.ANCHOR_IDX
        anchor_pos, anchor_quat = (
            robot_motion.body_pos_w[anchor],
            robot_motion.body_quat_w[anchor],
        )
        ang_vel = data.sensordata[self.gyro_adr : self.gyro_adr + 3]
        lin_vel = data.sensordata[self.linvel_adr : self.linvel_adr + 3]
        joint_pos_rel = robot_motion.joint_pos - self.default_pose
        joint_vel = robot_motion.joint_vel
        anchor_ori = anchor_orientation_6d(ref_motion, anchor_quat)

        def noisy(x, scale, noise_key):
            return x + jax.random.uniform(
                noise_key, x.shape, minval=-scale, maxval=scale
            )

        keys = jax.random.split(key, 4)
        actor = actor_observation(
            ref_motion.joint_pos,
            ref_motion.joint_vel,
            noisy(anchor_ori, cfg.noise_anchor_ori, keys[0]),
            noisy(ang_vel, cfg.noise_base_ang_vel, keys[1]),
            # The actor reads biased encoders; the critic the true joint positions
            noisy(
                joint_pos_rel + encoder_bias,
                cfg.noise_joint_pos,
                keys[2],
            ),
            noisy(joint_vel, cfg.noise_joint_vel, keys[3]),
            last_act,
        )
        future = future_reference(
            self.motion, self.clip_end, frame, self.cfg.future_frames
        )

        # Privileged critic
        anchor_pos_b, _ = mu.subtract_frame_transforms(
            anchor_pos,
            anchor_quat,
            ref_motion.body_pos_w[anchor],
            ref_motion.body_quat_w[anchor],
        )
        body_pos_b, body_quat_b = mu.subtract_frame_transforms(
            jnp.broadcast_to(anchor_pos, robot_motion.body_pos_w.shape),
            jnp.broadcast_to(anchor_quat, robot_motion.body_quat_w.shape),
            robot_motion.body_pos_w,
            robot_motion.body_quat_w,
        )
        critic = jnp.concatenate(
            [
                ref_motion.joint_pos,
                ref_motion.joint_vel,
                anchor_pos_b,
                anchor_ori,
                body_pos_b.reshape(-1),
                mu.matrix_from_quat(body_quat_b)[..., :2].reshape(-1),
                lin_vel,
                ang_vel,
                joint_pos_rel,
                joint_vel,
                last_act,
            ]
        )
        actor = jnp.concatenate([actor, future])
        critic = jnp.concatenate([critic, future])

        def clean(x):
            return jnp.clip(jnp.nan_to_num(x), -cfg.obs_clip, cfg.obs_clip).astype(
                jnp.float32
            )

        return Observation(actor=clean(actor), critic=clean(critic))

    def _reward_terms(
        self,
        ref_motion: Motion,
        robot_motion: Motion,
        reanchored_motion: Motion,
        action: jax.Array,
        prev_action: jax.Array,
    ) -> dict[str, jax.Array]:
        cfg, anchor = self.cfg, g1.ANCHOR_IDX
        joint_limit = jnp.sum(
            jnp.clip(self.soft_lowers - robot_motion.joint_pos, min=0.0)
            + jnp.clip(robot_motion.joint_pos - self.soft_uppers, min=0.0)
        )
        return {
            "root_pos": exp_reward(
                sq_dist(ref_motion.body_pos_w[anchor], robot_motion.body_pos_w[anchor]),
                cfg.w_root_pos,
                cfg.std_root_pos,
            ),
            "root_ori": exp_reward(
                sq_ori_err(
                    ref_motion.body_quat_w[anchor], robot_motion.body_quat_w[anchor]
                ),
                cfg.w_root_ori,
                cfg.std_root_ori,
            ),
            "body_pos": exp_reward(
                sq_dist(reanchored_motion.body_pos_w, robot_motion.body_pos_w),
                cfg.w_body_pos,
                cfg.std_body_pos,
            ),
            "body_ori": exp_reward(
                sq_ori_err(reanchored_motion.body_quat_w, robot_motion.body_quat_w),
                cfg.w_body_ori,
                cfg.std_body_ori,
            ),
            # World-frame velocities, not reanchored (as in BeyondMimic)
            # TODO: decide on changing this?
            "body_lin_vel": exp_reward(
                sq_dist(ref_motion.body_lin_vel_w, robot_motion.body_lin_vel_w),
                cfg.w_body_lin_vel,
                cfg.std_body_lin_vel,
            ),
            "body_ang_vel": exp_reward(
                sq_dist(ref_motion.body_ang_vel_w, robot_motion.body_ang_vel_w),
                cfg.w_body_ang_vel,
                cfg.std_body_ang_vel,
            ),
            "action_rate": cfg.w_action_rate * sq_dist(action, prev_action),
            "joint_limit": cfg.w_joint_limit * joint_limit,
        }

    def _failure_errors(
        self,
        ref_motion: Motion,
        robot_motion: Motion,
        reanchored_motion: Motion,
    ) -> dict[str, jax.Array]:
        # Tracking errors relative to their termination thresholds (> 1 = failure)
        cfg, anchor, ee = self.cfg, g1.ANCHOR_IDX, np.array(g1.EE_IDX)
        gravity = jnp.array([0.0, 0.0, -1.0])
        ori_error = (
            mu.quat_apply_inverse(ref_motion.body_quat_w[anchor], gravity)[2]
            - mu.quat_apply_inverse(robot_motion.body_quat_w[anchor], gravity)[2]
        )
        anchor_z_error = (
            ref_motion.body_pos_w[anchor, 2] - robot_motion.body_pos_w[anchor, 2]
        )
        ee_z_error = (
            reanchored_motion.body_pos_w[ee, 2] - robot_motion.body_pos_w[ee, 2]
        )
        return {
            "bad_anchor_pos": jnp.abs(anchor_z_error) / cfg.anchor_pos_threshold,
            "bad_anchor_ori": jnp.abs(ori_error) / cfg.anchor_ori_threshold,
            "bad_ee_pos": jnp.abs(ee_z_error) / cfg.ee_body_pos_threshold,
        }

    def _metrics(
        self,
        ref_motion: Motion,
        robot_motion: Motion,
        reanchored_motion: Motion,
    ) -> dict[str, jax.Array]:
        anchor = g1.ANCHOR_IDX
        return {
            "error_body_pos": jnp.mean(
                jnp.linalg.norm(
                    reanchored_motion.body_pos_w - robot_motion.body_pos_w, axis=-1
                )
            ),
            "error_body_ori": jnp.mean(
                mu.quat_error_magnitude(
                    reanchored_motion.body_quat_w, robot_motion.body_quat_w
                )
            ),
            "error_anchor_pos": jnp.linalg.norm(
                ref_motion.body_pos_w[anchor] - robot_motion.body_pos_w[anchor]
            ),
        }


# Helpers #


def reanchor(ref_motion: Motion, robot_motion: Motion) -> Motion:
    """The reference motion, moved to the robot's anchor xy position and yaw"""
    anchor = g1.ANCHOR_IDX
    ref_anchor_pos = ref_motion.body_pos_w[anchor]
    ref_anchor_quat = ref_motion.body_quat_w[anchor]
    delta_pos = robot_motion.body_pos_w[anchor].at[2].set(ref_anchor_pos[2])
    delta_ori = mu.yaw_quat(
        mu.quat_mul(robot_motion.body_quat_w[anchor], mu.quat_inv(ref_anchor_quat))
    )
    delta_ori = jnp.broadcast_to(delta_ori, ref_motion.body_quat_w.shape)
    return ref_motion.replace(
        body_pos_w=delta_pos
        + mu.quat_apply(delta_ori, ref_motion.body_pos_w - ref_anchor_pos),
        body_quat_w=mu.quat_mul(delta_ori, ref_motion.body_quat_w),
        body_lin_vel_w=mu.quat_apply(delta_ori, ref_motion.body_lin_vel_w),
        body_ang_vel_w=mu.quat_apply(delta_ori, ref_motion.body_ang_vel_w),
    )


# TODO: decide if this should take in a yaw-invariant orientation?
# TODO: This is just a concatenate wrapper, decide if necessary. It
# does help enforce the right order, I suppose
def actor_observation(
    ref_joint_pos: jax.Array,
    ref_joint_vel: jax.Array,
    anchor_ori_6d: jax.Array,
    base_ang_vel: jax.Array,
    joint_pos: jax.Array,
    joint_vel: jax.Array,
    last_action: jax.Array,
) -> jax.Array:
    return jnp.concatenate(
        [
            ref_joint_pos,
            ref_joint_vel,
            anchor_ori_6d,
            base_ang_vel,
            joint_pos,
            joint_vel,
            last_action,
        ]
    )


def future_reference(
    motion: Motion, clip_end: jax.Array, frame: jax.Array, num: int
) -> jax.Array:
    """The next ``num`` reference frames (held at the end of the clip): anchor pose
    relative to the current reference anchor's heading, and joint positions"""
    if num == 0:
        return jnp.zeros(0)
    anchor = g1.ANCHOR_IDX
    frames = jnp.minimum(frame + jnp.arange(1, num + 1), clip_end[frame])
    ref, future = motion[frame], motion[frames]
    heading = jnp.broadcast_to(mu.yaw_quat(ref.body_quat_w[anchor]), (num, 4))
    pos = mu.quat_apply_inverse(
        heading, future.body_pos_w[:, anchor] - ref.body_pos_w[anchor]
    )
    quat = mu.quat_mul(mu.quat_inv(heading), future.body_quat_w[:, anchor])
    ori = mu.matrix_from_quat(quat)[..., :2].reshape(num, -1)
    return jnp.concatenate([pos, ori, future.joint_pos], axis=-1).reshape(-1)


def anchor_orientation_6d(
    ref_motion: Motion, robot_anchor_quat: jax.Array
) -> jax.Array:
    ref_quat = ref_motion.body_quat_w[g1.ANCHOR_IDX]
    relative = mu.quat_mul(mu.quat_inv(robot_anchor_quat), ref_quat)
    return mu.matrix_from_quat(relative)[..., :2].reshape(-1)


def reference_state(
    ref_motion: Motion,
    cfg: TrackingConfig,
    joint_lowers: jax.Array,
    joint_uppers: jax.Array,
    key: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """(qpos, qvel) matching a reference instant. With `key`, adds RSI noise"""
    joint_pos = ref_motion.joint_pos
    pose_noise = jnp.zeros(6)
    vel_noise = jnp.zeros(6)
    joint_noise = jnp.zeros_like(joint_pos)
    if key is not None:  # Sample noise to add
        pose_key, vel_key, joint_key = jax.random.split(key, 3)
        pose_range, vel_range = jnp.array(cfg.rsi_pose), jnp.array(cfg.rsi_vel)
        pose_noise = jax.random.uniform(
            pose_key, (6,), minval=-pose_range, maxval=pose_range
        )
        vel_noise = jax.random.uniform(
            vel_key, (6,), minval=-vel_range, maxval=vel_range
        )
        joint_noise = jax.random.uniform(
            joint_key,
            joint_pos.shape,
            minval=-cfg.rsi_joint_pos,
            maxval=cfg.rsi_joint_pos,
        )
    root_pos = ref_motion.body_pos_w[0] + pose_noise[:3]
    root_quat = mu.quat_mul(
        mu.quat_from_euler_xyz(pose_noise[3], pose_noise[4], pose_noise[5]),
        ref_motion.body_quat_w[0],
    )
    lin_vel = ref_motion.body_lin_vel_w[0] + vel_noise[:3]
    ang_vel = ref_motion.body_ang_vel_w[0] + vel_noise[3:]
    joint_pos = jnp.clip(joint_pos + joint_noise, joint_lowers, joint_uppers)
    qpos = jnp.concatenate([root_pos, root_quat, joint_pos])
    # Free-joint angular velocity is in the body frame
    ang_vel_b = mu.quat_apply_inverse(root_quat, ang_vel)
    return qpos, jnp.concatenate([lin_vel, ang_vel_b, ref_motion.joint_vel])


def sample_dr(key: jax.Array, cfg: TrackingConfig, nu: int) -> DRParams:
    """Sample one env's domain randomization parameters"""
    com_key, friction_key, bias_key = jax.random.split(key, 3)
    com_half = jnp.array(cfg.dr_com_offset_half)
    friction_low, friction_high = cfg.dr_foot_friction_range
    bias_low, bias_high = cfg.dr_encoder_bias_range
    return DRParams(
        com_offset=jax.random.uniform(com_key, (3,), minval=-com_half, maxval=com_half),
        foot_friction=jax.random.uniform(
            friction_key, minval=friction_low, maxval=friction_high
        ),
        encoder_bias=jax.random.uniform(
            bias_key, (nu,), minval=bias_low, maxval=bias_high
        ),
    )


def randomize_model(
    model: mjx.Model, dr_params: DRParams, torso_id: int, foot_geom_ids: np.ndarray
) -> mjx.Model:
    """Copy of the model with the torso CoM and foot friction randomized"""
    body_ipos = model.body_ipos.at[torso_id].add(dr_params.com_offset)
    # Index 0 is the tangential friction
    geom_friction = model.geom_friction.at[foot_geom_ids, 0].set(
        dr_params.foot_friction
    )
    return model.tree_replace({"body_ipos": body_ipos, "geom_friction": geom_friction})


def push(data: mjx.Data, step, interval, key: jax.Array, velocity) -> mjx.Data:
    """Random base velocity kick every ``interval`` steps."""
    limit = jnp.array(velocity)
    kick = jax.random.uniform(key, (6,), minval=-limit, maxval=limit)
    apply = jnp.mod(step + 1, interval) == 0
    return data.replace(qvel=data.qvel.at[:6].add(jnp.where(apply, kick, 0.0)))


def soft_joint_limits(m: mujoco.MjModel, factor: float) -> tuple[jax.Array, jax.Array]:
    lowers, uppers = m.jnt_range[1:].T
    center, half = (lowers + uppers) / 2, (uppers - lowers) / 2
    return jnp.array(center - half * factor), jnp.array(center + half * factor)


def sq_dist(a: jax.Array, b: jax.Array) -> jax.Array:
    return jnp.sum(jnp.square(a - b), axis=-1)


def sq_ori_err(q1: jax.Array, q2: jax.Array) -> jax.Array:
    return mu.quat_error_magnitude(q1, q2) ** 2


def exp_reward(err: jax.Array, weight: float, std: float) -> jax.Array:
    return weight * jnp.exp(-jnp.mean(err) / std**2)
