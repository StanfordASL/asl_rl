"""Whole-body tracking of many motions for the Unitree G1, for model-based training

SuperMimic's task: BeyondMimic's (as in examples/tracking), with a sensor-only actor,
a strided goal window, a smaller privileged critic, no end-effector termination, and
a weaker joint-limit penalty
"""

from dataclasses import dataclass

import g1_constants as g1
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from flax import struct
from mujoco import mjx

from asl_rl import ENV_AXIS, Observation
from asl_rl.extras import math_utils as mu
from asl_rl.extras.adaptive_sampling import AdaptiveSampler
from asl_rl.extras.motion import Motion
from asl_rl.extras.supermimic import ModelBasedEnvironment, ModelState
from asl_rl.symmetry import PSEUDOVECTOR, ROTATION_6D, VECTOR, Mirror, joint_mirror


@dataclass(frozen=True)
class TrackingConfig:
    motion_files: tuple[str, ...]
    """One or more reference clips (frax .npz)"""

    # Timing (200 Hz physics, 50 Hz control, 10 s training episodes)
    ctrl_dt: float = 0.02
    sim_dt: float = 0.005
    episode_length: int = 500

    # The goal: goal_frames reference frames goal_stride steps apart (0.9 s ahead),
    # starting from the frame the next reward scores
    # TODO(teleop): a live reference has no future. Pad with the current frame, or
    # track with a fixed lag
    goal_frames: int = 10
    goal_stride: int = 5
    # How many of its last sensor frames the actor sees (SuperMimic's paper: 10,
    # its code: 1)
    history_length: int = 1

    # Actor proprioception noise (uniform half-widths). The goal is noise-free
    noise_projected_gravity: float = 0.05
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
    w_joint_limit: float = -2.0
    std_root_pos: float = 0.3
    std_root_ori: float = 0.4
    std_body_pos: float = 0.3
    std_body_ori: float = 0.4
    std_body_lin_vel: float = 1.0
    std_body_ang_vel: float = 3.14
    soft_joint_pos_limit_factor: float = 0.9
    # Leg clearance cost (MimicNow's, in QMimic's form), for legs closer than the
    # margin, or than the reference's legs if those are closer. Differentiable in the
    # joint positions, for the world model's imagined rewards
    w_leg_clearance: float = -2.5  # 0 turns it off
    leg_clearance_margin: float = 0.05

    # Tracking terminations
    anchor_pos_threshold: float = 0.25  # z only
    anchor_ori_threshold: float = 0.8  # projected gravity z
    # BeyondMimic's end-effector (feet, hands) height termination, which SuperMimic
    # drops. On BONES-SEED it halved the clips whose feet or hands drift > 0.25 m
    ee_termination: bool = False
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

    # Actuation delay: the PD target follows the previous action for this many
    # physics substeps (sampled per episode). Off by default, as in BeyondMimic; try
    # (1, 3) for some robustness to delays on hardware
    action_delay_substeps: tuple[int, int] = (0, 0)

    # Pushes and domain randomization. Random pushes are off by default, as the world
    # model can't predict them (try (0.5, 0.5, 0.2, 0.52, 0.52, 0.78) for evaluation)
    push_interval_range: tuple[float, float] = (1.0, 3.0)
    push_velocity: tuple[float, ...] = (0.0,) * 6
    dr_com_offset_half: tuple[float, float, float] = (0.025, 0.05, 0.05)
    dr_foot_friction_range: tuple[float, float] = (0.3, 1.2)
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
    sensors: jax.Array  # the actor's last history_length sensor frames, oldest first


@struct.dataclass
class ModelTask:
    """What observations and rewards need, besides qpos and qvel (for model-based
    training)"""

    frame: jax.Array
    last_act: jax.Array
    encoder_bias: jax.Array
    sensors: jax.Array | None = None  # as TrackingState's, only while imagining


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
        # Left-right mirroring of the joints, from their positions and axes
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        hinges = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
        self.joint_mirror = joint_mirror(data.xanchor[hinges], data.xaxis[hinges])
        self.action_scale = jnp.array(g1.ACTION_SCALE)
        self.soft_lowers, self.soft_uppers = soft_joint_limits(
            model, cfg.soft_joint_pos_limit_factor
        )

        self.body_ids = np.array([model.body(n).id for n in g1.TRACKED_BODY_NAMES])
        self.body_root_ids = jnp.array(model.body_rootid[self.body_ids])
        self.torso_id = model.body(g1.COM_RANDOMIZATION_BODY).id
        self.foot_geom_ids = np.array([model.geom(n).id for n in g1.FOOT_GEOM_NAMES])
        self.gyro_adr = int(model.sensor(g1.GYRO_SENSOR).adr[0])

        self.history_length = cfg.history_length
        # Uniform noise half-widths on the actor's sensors (layout of
        # sensor_observation; none on the last action)
        nu = self.nu
        self.actor_noise = jnp.concatenate(
            [
                jnp.full(3, cfg.noise_projected_gravity),
                jnp.full(3, cfg.noise_base_ang_vel),
                jnp.full(nu, cfg.noise_joint_pos),
                jnp.full(nu, cfg.noise_joint_vel),
                jnp.zeros(nu),
            ]
        )
        # Domain randomization ranges (layout of _sim_params), to normalize the critic's
        com_half = np.array(cfg.dr_com_offset_half)
        ranges = [
            (-com_half, com_half),
            ([cfg.dr_foot_friction_range[0]], [cfg.dr_foot_friction_range[1]]),
            (
                np.full(nu, cfg.dr_encoder_bias_range[0]),
                np.full(nu, cfg.dr_encoder_bias_range[1]),
            ),
            ([cfg.action_delay_substeps[0]], [cfg.action_delay_substeps[1]]),
        ]
        self.sim_params_low = jnp.concatenate(
            [jnp.asarray(lo, float) for lo, _ in ranges]
        )
        self.sim_params_high = jnp.concatenate(
            [jnp.asarray(hi, float) for _, hi in ranges]
        )

        self.motion, self.clip_end = Motion.load_clips(
            cfg.motion_files, model, self.body_ids
        )
        self.leg_geom_ids = np.array(
            [[model.geom(n).id for n in side] for side in g1.LEG_GEOM_NAMES]
        )
        if cfg.w_leg_clearance:
            root = jnp.array([0, 0, 0, 1, 0, 0, 0.0])
            self.ref_leg_gap = jax.lax.map(
                lambda joint_pos: self._leg_gap(
                    self._kinematics(
                        jnp.concatenate([root, joint_pos]), jnp.zeros(model.nv)
                    )
                ),
                self.motion.joint_pos,
                batch_size=4096,
            )
        self.sampler = AdaptiveSampler(
            num_frames=self.motion.num_frames,
            num_bins=self.motion.num_frames // round(1 / cfg.ctrl_dt) + 1,
            kernel_size=cfg.adaptive_kernel_size,
            kernel_decay=cfg.adaptive_kernel_decay,
            uniform_ratio=cfg.adaptive_uniform_ratio,
            ema_alpha=cfg.adaptive_ema_alpha,
            max_ratio=cfg.adaptive_max_ratio,
            pool_axis=ENV_AXIS,
        )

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
        dr_key, key = jax.random.split(key)
        return self._reset(
            key, self.sampler.init(), sample_dr(dr_key, self.cfg, self.nu)
        )

    def reset_from(self, key: jax.Array, state: TrackingState, ctx=None):
        # Carry the start-frame failure statistics into the next episode. Each env
        # keeps its domain randomization, as mjlab's startup events
        return self._reset(key, state.sampler_failure_ema, state.dr_params)

    def _reset(self, key: jax.Array, failure_ema: jax.Array, dr_params: DRParams):
        cfg = self.cfg
        frame_key, rsi_key, push_key, delay_key, sensor_key = jax.random.split(key, 5)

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
            # The first reading, repeated with fresh noise, as model_start pads
            sensors=jax.vmap(self._sensors, (None, None, None, 0))(
                data,
                jnp.zeros(self.nu),
                dr_params.encoder_bias,
                jax.random.split(sensor_key, cfg.history_length),
            ),
        )
        return self._state_obs(state), state

    def step(self, key: jax.Array, state: TrackingState, action: jax.Array, ctx=None):
        push_key, sensor_key = jax.random.split(key)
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
        sensors = self._sensors(data, action, state.dr_params.encoder_bias, sensor_key)
        next_state = state.replace(
            data=data,
            step=state.step + 1,
            last_act=action,
            sensors=jnp.concatenate([state.sensors[1:], sensors[None]]),
        )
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
        if self.cfg.w_leg_clearance:
            terms["leg_clearance"] = self._leg_clearance(data, frame)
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
        obs = self._state_obs(next_state)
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

    # Model-based training (see asl_rl/extras/supermimic) #

    def model_state(self, state: TrackingState) -> ModelState:
        return ModelState(
            qpos=state.data.qpos,
            qvel=state.data.qvel,
            sim_params=self._sim_params(state),
            task=ModelTask(
                self._frame(state), state.last_act, state.dr_params.encoder_bias
            ),
        )

    def _sim_params(self, state: TrackingState) -> jax.Array:
        # Everything else that the dynamics depend on
        dr = state.dr_params
        return jnp.concatenate(
            [
                dr.com_offset,
                dr.foot_friction[None],
                dr.encoder_bias,
                state.action_delay[None].astype(jnp.float32),
            ]
        )

    def mirrors(self) -> tuple[Observation, Mirror]:
        # Left-right mirrors, matching the layouts of _get_obs
        joints, one = self.joint_mirror, Mirror.identity(1)
        goal = Mirror.concat(joints, joints, VECTOR, ROTATION_6D)
        goal = goal.repeat(self.cfg.goal_frames)
        sensors = Mirror.concat(
            VECTOR,  # projected gravity
            PSEUDOVECTOR,  # angular velocity
            joints,  # joint pos, vel, last action
            joints,
            joints,
        )
        actor = Mirror.concat(sensors.repeat(self.cfg.history_length), goal)
        critic = Mirror.concat(
            one,  # root height
            VECTOR,  # projected gravity, linear velocity
            VECTOR,
            PSEUDOVECTOR,  # angular velocity
            joints,  # joint pos, vel
            joints,
            goal,
            self.sim_params_mirror(),
        )
        return Observation(actor=actor, critic=critic), joints

    def sim_params_mirror(self) -> Mirror:
        # COM offset, foot friction, encoder bias, action delay (see _sim_params)
        one = Mirror.identity(1)
        return Mirror.concat(VECTOR, one, self.joint_mirror, one)

    def model_start(
        self, key: jax.Array, window: ModelState
    ) -> tuple[Observation, ModelState]:
        # The sensor history of the window, with fresh noise
        datas = jax.vmap(self._kinematics)(window.qpos, window.qvel)
        keys = jax.random.split(key, self.history_length)
        task = window.task
        sensors = jax.vmap(self._sensors)(datas, task.last_act, task.encoder_bias, keys)
        state, data = jax.tree.map(lambda x: x[-1], (window, datas))
        state = state._replace(task=state.task.replace(sensors=sensors))
        obs = self._get_obs(data, state.task.frame, sensors, state.sim_params)
        return obs, state

    def model_step(
        self,
        key: jax.Array,
        state: ModelState,
        action: jax.Array,
        qpos: jax.Array,
        qvel: jax.Array,
    ) -> tuple[Observation, ModelState, jax.Array, jax.Array]:
        # As in step, but on the predicted state, and with smooth terminations
        cfg, task = self.cfg, state.task
        frame = jnp.minimum(task.frame + 1, self.clip_end[task.frame])
        ref_motion = self.motion[frame]
        data = self._kinematics(qpos, qvel)
        robot_motion = self._data_to_robot_motion(data)
        reanchored_motion = reanchor(ref_motion, robot_motion)
        terms = self._reward_terms(
            ref_motion, robot_motion, reanchored_motion, action, task.last_act
        )
        if cfg.w_leg_clearance:
            terms["leg_clearance"] = self._leg_clearance(data, frame)
        reward = jnp.clip(
            sum(terms.values()) * cfg.ctrl_dt, -cfg.reward_clip, cfg.reward_clip
        )
        errors = self._failure_errors(ref_motion, robot_motion, reanchored_motion)
        errors = jnp.concatenate([jnp.atleast_1d(e) for e in errors.values()])
        survival = jnp.prod(jax.nn.sigmoid((1.0 - errors) / cfg.termination_softness))
        sensors = self._sensors(data, action, task.encoder_bias, key)
        sensors = jnp.concatenate([task.sensors[1:], sensors[None]])
        next_state = state._replace(
            qpos=qpos,
            qvel=qvel,
            task=task.replace(frame=frame, last_act=action, sensors=sensors),
        )
        obs = self._get_obs(data, frame, sensors, state.sim_params)
        return obs, next_state, reward, 1.0 - survival

    def _kinematics(self, qpos: jax.Array, qvel: jax.Array) -> mjx.Data:
        # Body poses, velocities, and sensors of a (predicted) state, differentiably
        model, data = self.mjx_model_jax, self.data_template_jax
        data = data.replace(qpos=qpos, qvel=qvel)
        for fn in (mjx.kinematics, mjx.com_pos, mjx.com_vel, mjx.sensor_pos):
            data = fn(model, data)
        return mjx.sensor_vel(model, data)

    def _state_obs(self, state: TrackingState) -> Observation:
        return self._get_obs(
            state.data, self._frame(state), state.sensors, self._sim_params(state)
        )

    def _sensors(
        self,
        data: mjx.Data,
        last_act: jax.Array,
        encoder_bias: jax.Array,
        key: jax.Array,
    ) -> jax.Array:
        # What the robot reads, with noise. The actor reads biased encoders, the
        # critic the true joint positions
        sensors = sensor_observation(
            data.xquat[self.body_ids[g1.ANCHOR_IDX]],
            data.sensordata[self.gyro_adr : self.gyro_adr + 3],
            data.qpos[7:] - self.default_pose + encoder_bias,
            data.qvel[6:],
            last_act,
        )
        return sensors + jax.random.uniform(key, sensors.shape, minval=-1) * (
            self.actor_noise
        )

    def _get_obs(
        self,
        data: mjx.Data,
        frame: jax.Array,
        sensors: jax.Array,
        sim_params: jax.Array,
    ) -> Observation:
        cfg = self.cfg
        pelvis = self.body_ids[g1.ANCHOR_IDX]  # the anchor and the floating base
        anchor_pos, anchor_quat = data.xpos[pelvis], data.xquat[pelvis]
        joint_pos, joint_vel = data.qpos[7:], data.qvel[6:]

        # Sensor-only actor: its last sensor readings, and the goal
        actor = actor_observation(
            self.motion, self.clip_end, frame, cfg, anchor_quat, sensors
        )

        # Privileged critic: the floating base state, the goal relative to the robot,
        # and the normalized domain randomization
        robot_goal = goal_window(
            self.motion,
            self.clip_end,
            frame,
            cfg,
            anchor_quat,
            origin=(anchor_pos, anchor_quat),
        )
        sim_params = jnp.where(
            self.sim_params_high > self.sim_params_low,
            (2 * sim_params - self.sim_params_high - self.sim_params_low)
            / (self.sim_params_high - self.sim_params_low),
            0.0,
        )
        critic = jnp.concatenate(
            [
                anchor_pos[2:],
                projected_gravity(anchor_quat),
                mu.quat_apply_inverse(anchor_quat, data.qvel[:3]),
                data.qvel[3:6],  # body frame
                joint_pos,
                joint_vel,
                robot_goal,
                sim_params,
            ]
        )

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
            # Velocities rotated into the robot's heading, as positions
            "body_lin_vel": exp_reward(
                sq_dist(reanchored_motion.body_lin_vel_w, robot_motion.body_lin_vel_w),
                cfg.w_body_lin_vel,
                cfg.std_body_lin_vel,
            ),
            "body_ang_vel": exp_reward(
                sq_dist(reanchored_motion.body_ang_vel_w, robot_motion.body_ang_vel_w),
                cfg.w_body_ang_vel,
                cfg.std_body_ang_vel,
            ),
            "action_rate": cfg.w_action_rate * sq_dist(action, prev_action),
            "joint_limit": cfg.w_joint_limit * joint_limit,
        }

    def _leg_clearance(self, data: mjx.Data, frame: jax.Array) -> jax.Array:
        """The weighted leg clearance cost. Only what is closer than the reference
        counts, so that motions with crossed legs aren't charged for the reference's
        own pose"""
        cfg = self.cfg
        margin = jnp.clip(self.ref_leg_gap[frame], 0.0, cfg.leg_clearance_margin)
        cost = (
            jnp.clip(margin - self._leg_gap(data), min=0.0) / cfg.leg_clearance_margin
        )
        return cfg.w_leg_clearance * cost

    def _leg_gap(self, data: mjx.Data) -> jax.Array:
        """Smallest distance between the surfaces of a left and a right leg capsule
        (m), negative if they overlap"""
        left, right = self.leg_geom_ids
        radius, half_length = self.mjx_model_jax.geom_size[:, :2].T
        # A capsule's segment runs half_length along its z axis, either way
        center = data.geom_xpos
        half_axis = data.geom_xmat[:, :, 2] * half_length[:, None]
        # Every left capsule against every right one
        distance = segment_distance(
            center[left, None], half_axis[left, None], center[right], half_axis[right]
        )
        return jnp.min(distance - radius[left, None] - radius[right])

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
        errors = {
            "bad_anchor_pos": jnp.abs(anchor_z_error) / cfg.anchor_pos_threshold,
            "bad_anchor_ori": jnp.abs(ori_error) / cfg.anchor_ori_threshold,
        }
        if cfg.ee_termination:
            ee_z_error = (
                reanchored_motion.body_pos_w[ee, 2] - robot_motion.body_pos_w[ee, 2]
            )
            errors["bad_ee_pos"] = jnp.abs(ee_z_error) / cfg.ee_body_pos_threshold
        return errors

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


def sensor_observation(
    anchor_quat: jax.Array,
    base_ang_vel: jax.Array,
    joint_pos_rel: jax.Array,
    joint_vel: jax.Array,
    last_action: jax.Array,
) -> jax.Array:
    """One frame of what the actor reads (before noise): projected gravity, IMU angular
    velocity, joint positions (relative to the default pose) and velocities, and the
    last action"""
    gravity = projected_gravity(anchor_quat)
    return jnp.concatenate(
        [gravity, base_ang_vel, joint_pos_rel, joint_vel, last_action]
    )


def actor_observation(
    motion: Motion,
    clip_end: jax.Array,
    frame: jax.Array,
    cfg: TrackingConfig,
    anchor_quat: jax.Array,
    sensors: jax.Array,
) -> jax.Array:
    """The actor's input: its last ``cfg.history_length`` sensor frames (oldest
    first), and the goal with its positions relative to the reference"""
    goal = goal_window(motion, clip_end, frame, cfg, anchor_quat, origin=None)
    return jnp.concatenate([sensors.reshape(-1), goal])


def goal_window(
    motion: Motion,
    clip_end: jax.Array,
    frame: jax.Array,
    cfg: TrackingConfig,
    robot_anchor_quat: jax.Array,
    origin: tuple[jax.Array, jax.Array] | None,
) -> jax.Array:
    """SuperMimic's goal: ``cfg.goal_frames`` reference frames ``cfg.goal_stride``
    apart, from the one the next reward scores (held at the end of the clip). Per
    frame, joint positions and velocities, the anchor position in the ``origin``
    frame (default: the reference anchor at the first goal frame), and the anchor
    orientation relative to the robot's"""
    anchor = g1.ANCHOR_IDX
    offsets = 1 + cfg.goal_stride * jnp.arange(cfg.goal_frames)
    window = motion[jnp.minimum(frame + offsets, clip_end[frame])]
    pos, quat = window.body_pos_w[:, anchor], window.body_quat_w[:, anchor]
    origin_pos, origin_quat = (pos[0], quat[0]) if origin is None else origin
    n = cfg.goal_frames
    pos = mu.quat_apply_inverse(jnp.broadcast_to(origin_quat, (n, 4)), pos - origin_pos)
    robot_inv = jnp.broadcast_to(mu.quat_inv(robot_anchor_quat), (n, 4))
    ori = mu.matrix_from_quat(mu.quat_mul(robot_inv, quat))[..., :2].reshape(n, -1)
    joints = [window.joint_pos, window.joint_vel]
    return jnp.concatenate([*joints, pos, ori], axis=-1).reshape(-1)


def projected_gravity(quat: jax.Array) -> jax.Array:
    return mu.quat_apply_inverse(quat, jnp.array([0.0, 0.0, -1.0]))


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


def segment_distance(p, d, q, e) -> jax.Array:
    """Distance between the segments p + s d and q + t e, s and t in [-1, 1]: the
    closest points of the lines, clamped to the segments (Ericson, Real-Time Collision
    Detection, 5.1.9)"""
    r = p - q
    a, b, c = jnp.sum(d * d, -1), jnp.sum(d * e, -1), jnp.sum(e * e, -1)
    f, g = jnp.sum(d * r, -1), jnp.sum(e * r, -1)
    denom = a * c - b * b
    parallel = denom < 1e-9 * a * c  # then any s will do
    s = jnp.where(parallel, 0.0, (b * g - c * f) / jnp.where(parallel, 1.0, denom))
    t = jnp.clip((b * jnp.clip(s, -1, 1) + g) / c, -1, 1)
    s = jnp.clip((b * t - f) / a, -1, 1)
    closest = r + s[..., None] * d - t[..., None] * e
    return jnp.sqrt(jnp.sum(closest * closest, -1) + 1e-12)


def sq_dist(a: jax.Array, b: jax.Array) -> jax.Array:
    return jnp.sum(jnp.square(a - b), axis=-1)


def sq_ori_err(q1: jax.Array, q2: jax.Array) -> jax.Array:
    return mu.quat_error_magnitude(q1, q2) ** 2


def exp_reward(err: jax.Array, weight: float, std: float) -> jax.Array:
    return weight * jnp.exp(-jnp.mean(err) / std**2)
