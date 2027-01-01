"""Reference motion loading/processing

We assume that a motion is stored in the frax.ik .npz format, with:
- q: (T, 7 + nj) floating-base qpos, with quaternion in wxyz order
- fps: the frame rate of q
- joint_names: (nj,) the joint order of q[:, 7:]

On load, q is reordered to the model's joint order and resampled to 50 Hz (FPS: the
control rate of the tracking examples), and
the BeyondMimic reference terms are derived from it:
- joint_pos: q[:, 7:]
- joint_vel: finite differences of joint_pos
and for each tracked body, from MuJoCo forward kinematics,
- body_pos_w
- body_quat_w
- body_lin_vel_w
- body_ang_vel_w

Alternatively, load_concatenated_clips keeps only the floating-base qpos and qvel of
each frame, from which the body terms can be computed when needed (Motion.from_data)
"""

from collections.abc import Sequence
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from flax import struct

from asl_rl.extras import math_utils as mu

FPS = 50.0


@struct.dataclass
class Motion:
    """Joint and tracked-body kinematics

    Either a reference trajectory (leading time axis), or a single instant, such
    as motion[frame] or the robot's current state
    """

    joint_pos: jax.Array
    joint_vel: jax.Array
    body_pos_w: jax.Array
    body_quat_w: jax.Array
    body_lin_vel_w: jax.Array
    body_ang_vel_w: jax.Array

    @classmethod
    def load(
        cls, motion_file: str | Path, model: mujoco.MjModel, body_ids: Sequence[int]
    ) -> "Motion":
        """Load a frax.ik motion, keeping the bodies with these MuJoCo body ids"""
        joint_names = [model.joint(i).name for i in range(1, model.njnt)]
        q = load_qpos(motion_file, joint_names)
        terms = reference_terms(model, q, np.asarray(body_ids))
        return cls(**{k: jnp.asarray(v, dtype=jnp.float32) for k, v in terms.items()})

    @classmethod
    def from_data(cls, data, body_ids: jax.Array, root_ids: jax.Array) -> "Motion":
        """A simulated robot's motion (a single instant), for these bodies, from (mjx)
        data after kinematics and com_vel. `root_ids`: the bodies' model.body_rootid"""
        cvel = data.cvel[body_ids]  # [angular, linear] about the subtree COM
        offset = data.subtree_com[root_ids] - data.xpos[body_ids]
        return cls(
            joint_pos=data.qpos[7:],
            joint_vel=data.qvel[6:],
            body_pos_w=data.xpos[body_ids],
            body_quat_w=data.xquat[body_ids],
            body_lin_vel_w=cvel[:, 3:] - jnp.cross(cvel[:, :3], offset),
            body_ang_vel_w=cvel[:, :3],
        )

    @property
    def num_frames(self) -> int:
        """Trajectory length"""
        self._assert_is_trajectory()
        return self.joint_pos.shape[0]

    def __getitem__(self, frame) -> "Motion":
        self._assert_is_trajectory()
        return jax.tree.map(lambda x: x[frame], self)

    def _assert_is_trajectory(self):
        assert self.joint_pos.ndim == 2, "Expected the trajectory to have a time axis"


def load_concatenated_clips(
    motion_files: Sequence[str | Path], model: mujoco.MjModel
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Several motions' qpos and qvel, concatenated in time, and the last frame of
    the clip that each frame belongs to"""
    joint_names = [model.joint(i).name for i in range(1, model.njnt)]
    qpos = [load_qpos(f, joint_names) for f in motion_files]
    qvel = [reference_qvel(q) for q in qpos]
    lengths = [len(q) for q in qpos]
    clip_end = np.repeat(np.cumsum(lengths) - 1, lengths)
    # Concatenated on the host, so that the device only ever holds one copy
    return (
        jnp.asarray(np.concatenate(qpos), dtype=jnp.float32),
        jnp.asarray(np.concatenate(qvel), dtype=jnp.float32),
        jnp.asarray(clip_end, dtype=jnp.int32),
    )


def load_qpos(motion_file: str | Path, joint_names: Sequence[str]) -> np.ndarray:
    """A frax.ik motion's qpos, with the joints in this order, resampled to FPS"""
    with np.load(motion_file) as f:
        q = np.asarray(f["q"], dtype=np.float64)
        fps = float(f["fps"])
        names = [str(n) for n in f["joint_names"]]
    q = np.concatenate([q[:, :7], q[:, [7 + names.index(n) for n in joint_names]]], 1)
    return resample(q, fps)


def reanchor(ref_motion: Motion, robot_motion: Motion, anchor: int) -> Motion:
    """The reference motion (an instant), moved to the xy position and yaw of the
    robot's anchor body (an index into the tracked bodies), as BeyondMimic"""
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


def reference_terms(
    model: mujoco.MjModel, q: np.ndarray, body_ids: np.ndarray
) -> dict[str, np.ndarray]:
    """Tracking terms for a qpos trajectory at FPS, for these bodies"""
    qvel = reference_qvel(q)
    data = mujoco.MjData(model)
    root = model.body_rootid[body_ids]
    pos, quat, lin_vel, ang_vel = [], [], [], []
    for qpos, v in zip(q, qvel):
        data.qpos[:], data.qvel[:] = qpos, v
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_comVel(model, data)
        # cvel is [angular, linear] about the subtree COM; shift to body origin
        cvel = data.cvel[body_ids]
        offset = data.subtree_com[root] - data.xpos[body_ids]
        pos.append(data.xpos[body_ids].copy())
        quat.append(data.xquat[body_ids].copy())
        lin_vel.append(cvel[:, 3:] - np.cross(cvel[:, :3], offset))
        ang_vel.append(cvel[:, :3].copy())
    return {
        "joint_pos": q[:, 7:],
        "joint_vel": qvel[:, 6:],
        "body_pos_w": np.asarray(pos),
        "body_quat_w": np.asarray(quat),
        "body_lin_vel_w": np.asarray(lin_vel),
        "body_ang_vel_w": np.asarray(ang_vel),
    }


def reference_qvel(q: np.ndarray) -> np.ndarray:
    """The qvel of a qpos trajectory at FPS, from finite differences"""
    dt = 1.0 / FPS
    ang_vel_w = _angular_velocity_w(q[:, 3:7], dt)
    return np.concatenate(
        [
            np.gradient(q[:, :3], dt, axis=0),
            _rotate_inverse(q[:, 3:7], ang_vel_w),  # free-joint ang vel is local
            np.gradient(q[:, 7:], dt, axis=0),
        ],
        axis=1,
    )


def resample(q: np.ndarray, fps: float) -> np.ndarray:
    """Resample a qpos trajectory from fps to FPS (lerp, and slerp for the quat)"""
    times = np.arange(0.0, (len(q) - 1) / fps + 1e-9, 1.0 / FPS)
    src = times * fps
    i0 = np.minimum(np.floor(src).astype(int), len(q) - 2)
    t = (src - i0)[:, None]
    out = (1.0 - t) * q[i0] + t * q[i0 + 1]
    out[:, 3:7] = _slerp(q[i0, 3:7], q[i0 + 1, 3:7], t)
    return out


def _slerp(q0: np.ndarray, q1: np.ndarray, t: np.ndarray) -> np.ndarray:
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)
    dot = np.clip(np.abs(dot), -1.0, 1.0)
    theta = np.arccos(dot)
    sin = np.sin(theta)
    small = sin < 1e-6
    w0 = np.where(small, 1.0 - t, np.sin((1.0 - t) * theta) / np.where(small, 1.0, sin))
    w1 = np.where(small, t, np.sin(t * theta) / np.where(small, 1.0, sin))
    q = w0 * q0 + w1 * q1
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def _rotate_inverse(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    xyz = quat[..., 1:]
    t = 2.0 * np.cross(xyz, vec)
    return vec - quat[..., :1] * t + np.cross(xyz, t)


def _angular_velocity_w(quat: np.ndarray, dt: float) -> np.ndarray:
    """World angular velocity from central differences of a quat trajectory"""
    rel = _quat_mul(quat[2:], quat[:-2] * np.array([1.0, -1.0, -1.0, -1.0]))
    rel *= np.where(rel[:, :1] < 0.0, -1.0, 1.0)
    sin_half = np.linalg.norm(rel[:, 1:], axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(sin_half, rel[:, :1])
    omega = rel[:, 1:] / np.maximum(sin_half, 1e-12) * angle / (2.0 * dt)
    return np.concatenate([omega[:1], omega, omega[-1:]])
