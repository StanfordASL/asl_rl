"""Velocity-tracking locomotion for the Unitree G1, on flat or bumpy ground

Based on the velocity task in MJLab
"""

from dataclasses import dataclass
from typing import Any, NamedTuple

import g1_constants as g1
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from flax import struct
from mujoco import mjx
from terrain import BumpyTerrain

from asl_rl import Environment, Observation
from asl_rl.extras import math_utils as mu


@dataclass(frozen=True)
class LocomotionConfig:
    # Bumpy terrain (None: flat ground)
    terrain: BumpyTerrain | None = None
    # Margin around the terrain's edge (m): robots do not spawn in it, and episodes
    # end, as timeouts, when they enter it
    terrain_border: float = 1.0

    # Timing (200 Hz physics, 50 Hz control, 20 s episodes)
    ctrl_dt: float = 0.02
    sim_dt: float = 0.005
    episode_length: int = 1000

    # Body-frame velocity commands (vx, vy, wz), resampled every few seconds. Some
    # envs are commanded to stand still, some to only walk forward, and some to
    # only turn in place. In case of overlap, standing takes priority, then forward,
    # so the actual forward and turn fractions are slightly lower
    cmd_lin_vel_x: tuple[float, float] = (-1.0, 1.0)
    cmd_lin_vel_y: tuple[float, float] = (-1.0, 1.0)
    cmd_ang_vel_z: tuple[float, float] = (-1.0, 1.0)
    cmd_resample_interval_range: tuple[float, float] = (3.0, 8.0)
    cmd_standing_fraction: float = 0.1
    cmd_forward_only_fraction: float = 0.2
    cmd_turn_only_fraction: float = 0.2
    # Slowest forward-only and turn-only commands
    cmd_min_forward_speed: float = 0.3
    cmd_min_turn_rate: float = 0.2

    # Actor observation noise (uniform half-widths)
    noise_base_ang_vel: float = 0.2
    noise_projected_gravity: float = 0.05
    noise_joint_pos: float = 0.01
    noise_joint_vel: float = 1.5

    # Rewards: weights, and exp(-err / std^2) bandwidths
    w_track_lin_vel: float = 2.0
    w_track_ang_vel: float = 2.0
    # Narrow yaw-rate tracking, so that small turn commands are not ignored
    w_track_yaw_rate: float = 1.0
    w_upright: float = 1.0
    w_pose: float = 1.0
    w_action_rate: float = -0.1
    w_joint_limit: float = -1.0
    w_body_ang_vel: float = -0.05
    w_angular_momentum: float = -0.02
    w_foot_slip: float = -0.1
    w_foot_clearance: float = -2.0
    w_air_time: float = 0.25
    w_foot_tilt: float = -1.0
    std_track_lin_vel: float = 0.5
    std_track_ang_vel: float = 0.5
    std_track_yaw_rate: float = 0.2
    std_upright: float = 0.4472
    soft_joint_pos_limit_factor: float = 0.9
    # Command speeds (|v_xy| + |w_z|) that switch the posture reward's stds
    pose_walking_threshold: float = 0.05
    pose_running_threshold: float = 1.5
    # Foot rewards (except tilt) only apply when the command speed exceeds this
    foot_cmd_threshold: float = 0.05
    foot_clearance_height: float = 0.1
    # Air time is rewarded per foot while within this range (seconds)
    air_time_range: tuple[float, float] = (0.05, 0.5)

    # Terminations
    max_tilt: float = 1.2217  # 70 degrees

    # Reset pose randomization (plus a uniformly random yaw). On terrain, envs
    # are spread uniformly over it (inside the border) instead of the xy range
    reset_xy_range: tuple[float, float] = (-0.5, 0.5)
    reset_z_range: tuple[float, float] = (0.01, 0.05)

    # Pushes and domain randomization
    push_interval_range: tuple[float, float] = (1.0, 3.0)
    push_velocity: tuple[float, ...] = (0.5, 0.5, 0.4, 0.52, 0.52, 0.78)
    dr_com_offset_half: tuple[float, float, float] = (0.025, 0.025, 0.03)
    dr_foot_friction_range: tuple[float, float] = (0.3, 1.2)
    dr_encoder_bias_range: tuple[float, float] = (-0.015, 0.015)

    # Guards against a diverged simulation poisoning training
    obs_clip: float = 100.0
    reward_clip: float = 100.0


@dataclass(frozen=True)
class AMPLocomotionConfig(LocomotionConfig):
    """Changes to the defaults when training with a motion prior (AMP)"""

    # The demos have little fast sideways walking
    cmd_lin_vel_y: tuple[float, float] = (-0.5, 0.5)

    # The style comes from the demos, instead of hand-designed gait rewards
    w_pose: float = 0.0
    w_foot_clearance: float = 0.0
    w_air_time: float = 0.0


class ActorObs(NamedTuple):
    """Terms of the actor observation, which are concatenated in this order"""

    base_ang_vel: Any
    projected_gravity: Any
    joint_pos: Any  # relative to the default pose
    joint_vel: Any
    last_action: Any
    command: Any

    @classmethod
    def split(cls, obs: jax.Array, nu: int) -> "ActorObs":
        """Recover the terms from a concatenated observation"""
        sizes = cls(
            base_ang_vel=3,
            projected_gravity=3,
            joint_pos=nu,
            joint_vel=nu,
            last_action=nu,
            command=3,
        )
        return cls(*jnp.split(obs, np.cumsum(sizes)[:-1]))


class PrivilegedObs(NamedTuple):
    """Terms that only the critic observes, concatenated in this order

    The critic observation is the actor's terms (without noise or bias), then these
    """

    base_lin_vel: Any  # not reliably measured on hardware
    foot_friction: Any
    encoder_bias: Any
    foot_contact: Any  # (left, right)
    air_time: Any  # (left, right)

    @classmethod
    def split(cls, obs: jax.Array, nu: int) -> "PrivilegedObs":
        """Recover the terms from a concatenated observation"""
        sizes = cls(
            base_lin_vel=3,
            foot_friction=1,
            encoder_bias=nu,
            foot_contact=2,
            air_time=2,
        )
        return cls(*jnp.split(obs, np.cumsum(sizes)[:-1]))


@struct.dataclass
class DRParams:
    """Sampled domain randomization parameters for a single env"""

    com_offset: jax.Array
    foot_friction: jax.Array
    encoder_bias: jax.Array


@struct.dataclass
class LocomotionState:
    data: mjx.Data
    step: jax.Array
    last_act: jax.Array
    command: jax.Array
    cmd_resample_steps: jax.Array
    push_interval_steps: jax.Array
    dr_params: DRParams
    # Time since each foot left the ground (0 while in contact)
    air_time: jax.Array


class LocomotionEnv(Environment):
    """Velocity-tracking locomotion for the Unitree G1, on flat or bumpy ground"""

    def __init__(
        self,
        cfg: LocomotionConfig,
        # MJWarp contact buffer sizing args below
        num_envs_per_device: int,
        nconmax: int = 64,
        njmax: int = 300,
    ):
        self.cfg = cfg
        model = load_model(cfg.sim_dt, cfg.terrain)
        self.mjx_model = mjx.put_model(model, impl="warp")
        # Data buffers are allocated once and only their state fields are
        # overwritten on reset (allocating inside the traced reset leaks memory)
        self.data_template = mjx.make_data(
            model,
            impl="warp",
            naconmax=nconmax * num_envs_per_device,
            njmax=njmax,
        )
        self.n_substeps = round(cfg.ctrl_dt / cfg.sim_dt)
        self.nu = model.nu
        if cfg.terrain is not None:
            self.xy_limit = cfg.terrain.size / 2 - cfg.terrain_border

        self.home_qpos = jnp.array(model.keyframe("home").qpos)
        self.default_pose = self.home_qpos[7:]
        self.action_scale = jnp.array(g1.ACTION_SCALE)
        self.soft_lowers, self.soft_uppers = soft_joint_limits(
            model, cfg.soft_joint_pos_limit_factor
        )
        self.pose_stds = jnp.array(
            [g1.POSE_STD_STANDING, g1.POSE_STD_WALKING, g1.POSE_STD_RUNNING]
        )

        self.linvel_adr = int(model.sensor(g1.LOCAL_LINVEL_SENSOR).adr[0])
        self.gyro_adr = int(model.sensor(g1.GYRO_SENSOR).adr[0])
        self.angmom_adr = int(model.sensor(g1.ANGMOM_SENSOR).adr[0])
        self.contact_adrs = np.array(
            [model.sensor(f"{b}_contact").adr[0] for b in g1.FOOT_BODY_NAMES]
        )
        self.torso_id = model.body(g1.TORSO_BODY).id
        self.foot_body_ids = np.array([model.body(n).id for n in g1.FOOT_BODY_NAMES])
        self.root_id = int(model.body_rootid[self.foot_body_ids[0]])
        self.foot_site_ids = np.array([model.site(n).id for n in g1.FOOT_SITE_NAMES])
        self.foot_geom_ids = np.array([model.geom(n).id for n in g1.FOOT_GEOM_NAMES])

        # Left-right mirroring: swap each joint with its counterpart, and flip
        # the sign of roll and yaw joints (pitch joints are unchanged)
        joints = [model.joint(i).name for i in range(1, model.njnt)]
        self.joint_names = joints
        self.mirror_perm = np.array([joints.index(mirror_name(j)) for j in joints])
        self.mirror_sign = np.array(
            [-1.0 if "roll" in j or "yaw" in j else 1.0 for j in joints]
        )

    @property
    def action_dim(self) -> int:
        return self.nu

    def mirror_action(self, action: jax.Array) -> jax.Array:
        return action[self.mirror_perm] * self.mirror_sign

    def mirror_observation(self, obs: Observation) -> Observation:
        # Reflecting across the robot's xz plane negates the y component of
        # (polar) vectors, and the x and z components of angular velocities
        polar, axial = jnp.array([1.0, -1.0, 1.0]), jnp.array([-1.0, 1.0, -1.0])
        joints = self.mirror_action

        def mirror_actor(x):
            terms = ActorObs.split(x, self.nu)
            return jnp.concatenate(
                ActorObs(
                    base_ang_vel=terms.base_ang_vel * axial,
                    projected_gravity=terms.projected_gravity * polar,
                    joint_pos=joints(terms.joint_pos),
                    joint_vel=joints(terms.joint_vel),
                    last_action=joints(terms.last_action),
                    command=terms.command * jnp.array([1.0, -1.0, -1.0]),  # vx, vy, wz
                )
            )

        def mirror_privileged(x):
            terms = PrivilegedObs.split(x, self.nu)
            return jnp.concatenate(
                PrivilegedObs(
                    base_lin_vel=terms.base_lin_vel * polar,
                    foot_friction=terms.foot_friction,
                    encoder_bias=joints(terms.encoder_bias),
                    foot_contact=terms.foot_contact[::-1],
                    air_time=terms.air_time[::-1],
                )
            )

        clean_actor, privileged = jnp.split(obs.critic, [obs.actor.shape[-1]])
        critic = jnp.concatenate(
            [mirror_actor(clean_actor), mirror_privileged(privileged)]
        )
        return Observation(actor=mirror_actor(obs.actor), critic=critic)

    def amp_observation(self, obs: Observation, next_obs: Observation) -> jax.Array:
        # What the AMP discriminator sees of a transition (see also: amp_features).
        # From the actor's terms in the critic obs, which have no noise
        def amp_pose(o):
            clean_actor = o.critic[: o.actor.shape[-1]]
            terms = ActorObs.split(clean_actor, self.nu)
            return jnp.concatenate([terms.projected_gravity, terms.joint_pos])

        return amp_features(amp_pose(obs), amp_pose(next_obs), self.cfg.ctrl_dt)

    def mirror_amp_pose(self, amp_pose: jax.Array) -> jax.Array:
        gravity, joint_pos = amp_pose[:3], amp_pose[3:]
        return jnp.concatenate(
            [gravity * jnp.array([1.0, -1.0, 1.0]), self.mirror_action(joint_pos)]
        )

    def reset(self, key: jax.Array, ctx=None) -> tuple[Observation, LocomotionState]:
        # Stagger the initial episode phase so that envs don't all time out at once
        key, phase_key = jax.random.split(key)
        step = jax.random.randint(phase_key, (), 0, self.cfg.episode_length)
        return self._reset(key, step)

    def reset_from(self, key: jax.Array, state: LocomotionState, ctx=None):
        return self._reset(key, jnp.array(0, dtype=jnp.int32))

    def _reset(self, key: jax.Array, step: jax.Array):
        cfg = self.cfg
        (
            xy_key,
            z_key,
            yaw_key,
            cmd_key,
            cmd_interval_key,
            push_key,
            dr_key,
            obs_key,
        ) = jax.random.split(key, 8)

        # Home pose, at a random xy offset, height offset, and yaw
        if cfg.terrain is None:
            xy_low, xy_high = cfg.reset_xy_range
        else:
            xy_low, xy_high = -self.xy_limit, self.xy_limit
        z_low, z_high = cfg.reset_z_range
        xy = jax.random.uniform(xy_key, (2,), minval=xy_low, maxval=xy_high)
        z = jax.random.uniform(z_key, minval=z_low, maxval=z_high)
        xyz = jnp.append(xy, self._ground_height(xy) + z)
        yaw = jax.random.uniform(yaw_key, minval=-jnp.pi, maxval=jnp.pi)
        quat = mu.quat_from_euler_xyz(0.0, 0.0, yaw)
        qpos = self.home_qpos.at[:3].add(xyz).at[3:7].set(quat)

        state = LocomotionState(
            data=self.data_template.replace(
                qpos=qpos, qvel=jnp.zeros_like(self.data_template.qvel), ctrl=qpos[7:]
            ),
            step=step,
            last_act=jnp.zeros(self.nu),
            air_time=jnp.zeros(2),
            command=sample_command(cmd_key, cfg),
            cmd_resample_steps=sample_steps(
                cmd_interval_key, cfg.cmd_resample_interval_range, cfg.ctrl_dt
            ),
            push_interval_steps=sample_steps(
                push_key, cfg.push_interval_range, cfg.ctrl_dt
            ),
            dr_params=sample_dr(dr_key, cfg, self.nu),
        )
        model = randomize_model(
            self.mjx_model, state.dr_params, self.torso_id, self.foot_geom_ids
        )
        data = mjx.forward(model, state.data)
        state = state.replace(data=data)
        return self._get_obs(state, obs_key), state

    def step(self, key: jax.Array, state: LocomotionState, action: jax.Array, ctx=None):
        cfg = self.cfg
        push_key, cmd_key, obs_key = jax.random.split(key, 3)
        data = push(
            state.data,
            state.step,
            state.push_interval_steps,
            push_key,
            cfg.push_velocity,
        )
        data = self._sim_step(data, state, action)

        step = state.step + 1
        resample = jnp.mod(step, state.cmd_resample_steps) == 0
        command = jnp.where(resample, sample_command(cmd_key, cfg), state.command)
        in_air = 1 - self._foot_contact(data)
        next_state = state.replace(
            data=data,
            step=step,
            last_act=action,
            command=command,
            air_time=(state.air_time + cfg.ctrl_dt) * in_air,
        )

        reasons = self._failures(data)
        terminated = jnp.any(jnp.stack(list(reasons.values())))
        truncated = step >= cfg.episode_length
        if cfg.terrain is not None:
            out_of_bounds = jnp.any(jnp.abs(data.qpos[:2]) > self.xy_limit)
            truncated |= out_of_bounds
        terms = self._reward_terms(state, next_state)
        reward = jnp.nan_to_num(sum(terms.values()) * cfg.ctrl_dt)
        reward = jnp.clip(reward, -cfg.reward_clip, cfg.reward_clip)

        lin_vel = self._sensor(data, self.linvel_adr)
        ang_vel = self._sensor(data, self.gyro_adr)
        info = {f"reward/{k}": v for k, v in terms.items()}
        info |= {f"termination/{k}": v.astype(jnp.float32) for k, v in reasons.items()}
        info["tracking/error_lin_vel"] = jnp.linalg.norm(
            state.command[:2] - lin_vel[:2]
        )
        info["tracking/error_ang_vel"] = jnp.abs(state.command[2] - ang_vel[2])
        obs = self._get_obs(next_state, obs_key)
        return obs, next_state, reward, terminated, truncated, info

    def _sim_step(self, data: mjx.Data, state: LocomotionState, action) -> mjx.Data:
        model = randomize_model(
            self.mjx_model, state.dr_params, self.torso_id, self.foot_geom_ids
        )
        ctrl = (
            self.default_pose
            + action * self.action_scale
            - state.dr_params.encoder_bias
        )

        def substep(d, _):
            return mjx.step(model, d.replace(ctrl=ctrl)), None

        data, _ = jax.lax.scan(substep, data, length=self.n_substeps)
        return mjx.forward(model, data)  # refresh xpos, sensors, ... for the obs

    def _sensor(self, data: mjx.Data, adr: int) -> jax.Array:
        return data.sensordata[adr : adr + 3]

    def _foot_contact(self, data: mjx.Data) -> jax.Array:
        return (data.sensordata[self.contact_adrs] > 0).astype(jnp.float32)

    def _ground_height(self, xy: jax.Array) -> jax.Array:
        if self.cfg.terrain is None:
            return jnp.zeros(xy.shape[:-1])
        return self.cfg.terrain.height_at(xy)

    def _foot_vel(self, data: mjx.Data) -> jax.Array:
        # cvel is [ang, lin] about the (whole-robot) subtree CoM
        cvel = data.cvel[self.foot_body_ids]
        com = data.subtree_com[self.root_id]
        return cvel[:, 3:] - jnp.cross(
            cvel[:, :3], com - data.site_xpos[self.foot_site_ids]
        )

    def _get_obs(self, state: LocomotionState, key: jax.Array) -> Observation:
        cfg, data = self.cfg, state.data
        lin_vel = self._sensor(data, self.linvel_adr)
        ang_vel = self._sensor(data, self.gyro_adr)
        gravity = projected_gravity(data.qpos[3:7])
        joint_pos_rel = data.qpos[7:] - self.default_pose
        joint_vel = data.qvel[6:]

        keys = jax.random.split(key, 4)
        actor = jnp.concatenate(
            ActorObs(
                base_ang_vel=noisy(ang_vel, cfg.noise_base_ang_vel, keys[0]),
                projected_gravity=noisy(gravity, cfg.noise_projected_gravity, keys[1]),
                # The actor reads biased encoders; the critic the true joint positions
                joint_pos=noisy(
                    joint_pos_rel + state.dr_params.encoder_bias,
                    cfg.noise_joint_pos,
                    keys[2],
                ),
                joint_vel=noisy(joint_vel, cfg.noise_joint_vel, keys[3]),
                last_action=state.last_act,
                command=state.command,
            )
        )
        clean_actor = ActorObs(
            base_ang_vel=ang_vel,
            projected_gravity=gravity,
            joint_pos=joint_pos_rel,
            joint_vel=joint_vel,
            last_action=state.last_act,
            command=state.command,
        )
        privileged = PrivilegedObs(
            base_lin_vel=lin_vel,
            foot_friction=state.dr_params.foot_friction[None],
            encoder_bias=state.dr_params.encoder_bias,
            foot_contact=self._foot_contact(data),
            air_time=state.air_time,
        )
        critic = jnp.concatenate([*clean_actor, *privileged])

        def clean(x):
            return jnp.clip(jnp.nan_to_num(x), -cfg.obs_clip, cfg.obs_clip).astype(
                jnp.float32
            )

        return Observation(actor=clean(actor), critic=clean(critic))

    def _reward_terms(
        self, state: LocomotionState, next_state: LocomotionState
    ) -> dict[str, jax.Array]:
        # Rewards use the command that the action was chosen for
        cfg, data, command = self.cfg, next_state.data, state.command
        action, prev_action = next_state.last_act, state.last_act
        lin_vel = self._sensor(data, self.linvel_adr)
        ang_vel = self._sensor(data, self.gyro_adr)
        # Track commanded vx, vy, wz, and keep vz, wx, wy near zero
        lin_vel_err = jnp.sum(jnp.square(lin_vel[:2] - command[:2])) + lin_vel[2] ** 2
        yaw_rate_err = (ang_vel[2] - command[2]) ** 2
        ang_vel_err = yaw_rate_err + jnp.sum(jnp.square(ang_vel[:2]))
        torso_tilt = jnp.sum(
            jnp.square(projected_gravity(data.xquat[self.torso_id])[:2])
        )

        # Posture: tolerance for deviating from the default pose grows with speed
        speed = jnp.linalg.norm(command[:2]) + jnp.abs(command[2])
        regime = (speed >= cfg.pose_walking_threshold).astype(int) + (
            speed >= cfg.pose_running_threshold
        ).astype(int)
        pose_err = jnp.mean(
            jnp.square((data.qpos[7:] - self.default_pose) / self.pose_stds[regime])
        )

        joint_pos = data.qpos[7:]
        joint_limit = jnp.sum(
            jnp.clip(self.soft_lowers - joint_pos, min=0.0)
            + jnp.clip(joint_pos - self.soft_uppers, min=0.0)
        )

        # Feet: no slipping while in contact, lift to the target height while
        # swinging (weighted by foot speed), and take steps (reward each foot
        # while its air time is in range), but only when commanded to move
        moving = speed > cfg.foot_cmd_threshold
        contact = self._foot_contact(data)
        foot_speed = jnp.linalg.norm(self._foot_vel(data)[:, :2], axis=-1)
        foot_pos = data.site_xpos[self.foot_site_ids]
        foot_height = foot_pos[:, 2] - self._ground_height(foot_pos[:, :2])
        foot_slip = jnp.sum(jnp.square(foot_speed) * contact)
        foot_clearance = jnp.sum(
            jnp.abs(foot_height - cfg.foot_clearance_height)
            * foot_speed
            * (1 - contact)
        )
        low, high = cfg.air_time_range
        air_time = jnp.sum((next_state.air_time > low) & (next_state.air_time < high))
        # Keep the soles flat (sine of each foot's tilt from horizontal)
        foot_gravity = projected_gravity(data.xquat[self.foot_body_ids])
        foot_tilt = jnp.sum(jnp.linalg.norm(foot_gravity[:, :2], axis=-1))

        return {
            "track_lin_vel": exp_reward(
                lin_vel_err, cfg.w_track_lin_vel, cfg.std_track_lin_vel
            ),
            "track_ang_vel": exp_reward(
                ang_vel_err, cfg.w_track_ang_vel, cfg.std_track_ang_vel
            ),
            "track_yaw_rate": exp_reward(
                yaw_rate_err, cfg.w_track_yaw_rate, cfg.std_track_yaw_rate
            ),
            "upright": exp_reward(torso_tilt, cfg.w_upright, cfg.std_upright),
            "pose": cfg.w_pose * jnp.exp(-pose_err),
            "action_rate": cfg.w_action_rate
            * jnp.sum(jnp.square(action - prev_action)),
            "joint_limit": cfg.w_joint_limit * joint_limit,
            # Torso roll/pitch rate (cvel angular velocity is in the world frame)
            "body_ang_vel": cfg.w_body_ang_vel
            * jnp.sum(jnp.square(data.cvel[self.torso_id, :2])),
            "angular_momentum": cfg.w_angular_momentum
            * jnp.sum(jnp.square(self._sensor(data, self.angmom_adr))),
            "foot_slip": cfg.w_foot_slip * moving * foot_slip,
            "foot_clearance": cfg.w_foot_clearance * moving * foot_clearance,
            "air_time": cfg.w_air_time * moving * air_time,
            "foot_tilt": cfg.w_foot_tilt * foot_tilt,
        }

    def _failures(self, data: mjx.Data) -> dict[str, jax.Array]:
        up = -projected_gravity(data.xquat[self.torso_id])[2]  # cos(tilt angle)
        return {
            "fell_over": up < jnp.cos(self.cfg.max_tilt),
            "nan": jnp.isnan(data.qpos).any() | jnp.isnan(data.qvel).any(),
        }


# Helpers #


def load_model(sim_dt: float, terrain: BumpyTerrain | None = None) -> mujoco.MjModel:
    """The G1 scene, optionally with bumpy terrain, plus foot-ground contact sensors"""
    spec = mujoco.MjSpec.from_file(str(g1.SCENE_XML))
    if terrain is not None:
        # Sink the floor just below the terrain's deepest dip, so that only
        # robots walking off the edge touch it
        spec.geom("floor").pos[2] = terrain.heights.min() - 0.01
        terrain.add_to_spec(spec, "terrain", material="grid")
    for body in g1.FOOT_BODY_NAMES:
        spec.add_sensor(
            name=f"{body}_contact",
            type=mujoco.mjtSensor.mjSENS_CONTACT,
            objtype=mujoco.mjtObj.mjOBJ_XBODY,  # Any geom in the body's subtree
            objname=body,
            reftype=mujoco.mjtObj.mjOBJ_BODY,  # Any world geom (floor, terrain)
            refname="world",
            intprm=[1, 0, 1],  # data="found", reduce="none", num=1
        )
    model = spec.compile()
    model.opt.timestep = sim_dt
    return model


def mirror_name(name: str) -> str:
    """left_* <-> right_* (other names are unchanged)"""
    if name.startswith("left_"):
        return "right_" + name.removeprefix("left_")
    if name.startswith("right_"):
        return "left_" + name.removeprefix("right_")
    return name


def amp_features(amp_pose: jax.Array, next_amp_pose: jax.Array, dt: float) -> jax.Array:
    """What the AMP discriminator sees of a transition, for both sim and motion data

    An AMP pose is the projected gravity, then the joint positions relative to the default.
    Rates are finite differences, so that sim and motion data cannot be told apart by
    how their velocities were computed. The base linear velocity and yaw rate are left
    out, since the tracking rewards should decide how fast to move
    """
    return jnp.concatenate([next_amp_pose, (next_amp_pose - amp_pose) / dt])


def projected_gravity(quat: jax.Array) -> jax.Array:
    """The world's down direction, in the frame with orientation `quat` (w, x, y, z)"""
    return mu.quat_apply_inverse(quat, jnp.array([0.0, 0.0, -1.0]))


def sample_command(key: jax.Array, cfg: LocomotionConfig) -> jax.Array:
    """Random body-frame (vx, vy, wz) velocity command"""
    vel_key, standing_key, forward_key, turn_key = jax.random.split(key, 4)
    ranges = jnp.array([cfg.cmd_lin_vel_x, cfg.cmd_lin_vel_y, cfg.cmd_ang_vel_z])
    command = jax.random.uniform(
        vel_key, (3,), minval=ranges[:, 0], maxval=ranges[:, 1]
    )
    vx, _, wz = command

    # Forward-only and turn-only commands, with a minimum speed
    forward_speed = jnp.maximum(jnp.abs(vx), cfg.cmd_min_forward_speed)
    turn_rate = jnp.sign(wz) * jnp.maximum(jnp.abs(wz), cfg.cmd_min_turn_rate)
    forward_command = jnp.array([forward_speed, 0.0, 0.0])
    turn_command = jnp.array([0.0, 0.0, turn_rate])
    standing_command = jnp.zeros(3)

    # Pick the type of command. If several apply, the last one here wins
    is_turn = jax.random.uniform(turn_key) < cfg.cmd_turn_only_fraction
    is_forward = jax.random.uniform(forward_key) < cfg.cmd_forward_only_fraction
    is_standing = jax.random.uniform(standing_key) < cfg.cmd_standing_fraction
    command = jnp.where(is_turn, turn_command, command)
    command = jnp.where(is_forward, forward_command, command)
    return jnp.where(is_standing, standing_command, command)


def sample_steps(key: jax.Array, time_range: tuple[float, float], dt: float):
    """Random number of control steps, for a duration within `time_range`"""
    t = jax.random.uniform(key, minval=time_range[0], maxval=time_range[1])
    return jnp.round(t / dt).astype(jnp.int32)


def noisy(x: jax.Array, scale: float, key: jax.Array) -> jax.Array:
    return x + jax.random.uniform(key, x.shape, minval=-scale, maxval=scale)


def sample_dr(key: jax.Array, cfg: LocomotionConfig, nu: int) -> DRParams:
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


def exp_reward(err: jax.Array, weight: float, std: float) -> jax.Array:
    return weight * jnp.exp(-err / std**2)
