"""A learned world model of a floating-base robot, for model-based training

The state is MuJoCo's (qpos, qvel), for a robot with a free root joint followed by
hinge joints (most legged robots):
qpos = (root position, root quaternion (w, x, y, z), joint positions), and
qvel = (root linear velocity (world frame), root angular velocity (body frame),
joint velocities). The network sees a heading- and position-invariant version of
the state, and predicts the change over one control step, in the root's frame.
Positions are integrated semi-implicitly from the old and new velocities (as the
simulator does over its substeps), so the network only learns a residual there.

As in SuperMimic (https://arxiv.org/abs/2610.28480) and XMimic
(https://github.com/nico-bohlinger/xmimic)
"""

from dataclasses import dataclass
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
from flax.linen.initializers import zeros

from asl_rl.extras import math_utils as mu
from asl_rl.normalizer import NORMALIZATION_EPS, Normalizer
from asl_rl.symmetry import PSEUDOVECTOR, VECTOR, Mirror

# Lower bounds on the scale of each error (position, rotation, linear and angular
# velocity, joint position, joint velocity), so that dims that barely change in the
# data don't dominate the loss
ERROR_FLOORS = (3e-3, 5e-3, 2e-2, 5e-2, 3e-3, 5e-2)


def _unpack(qpos: jax.Array, qvel: jax.Array):
    """Root position, quat, world linear and angular velocity, joint pos and vel"""
    quat = qpos[..., 3:7]
    ang_vel_w = mu.quat_apply(quat, qvel[..., 3:6])
    return qpos[..., :3], quat, qvel[..., :3], ang_vel_w, qpos[..., 7:], qvel[..., 6:]


def _pack(pos, quat, lin_vel_w, ang_vel_w, joint_pos, joint_vel):
    """(qpos, qvel), from the quantities of _unpack"""
    ang_vel_b = mu.quat_apply_inverse(quat, ang_vel_w)
    return (
        jnp.concatenate([pos, quat, joint_pos], axis=-1),
        jnp.concatenate([lin_vel_w, ang_vel_b, joint_vel], axis=-1),
    )


class WorldModelNet(nn.Module):
    """MLP with LayerNorm; the output starts at zero (the semi-implicit prediction)"""

    out_dim: int
    hidden_dims: tuple[int, ...]
    dtype: Any = jnp.bfloat16  # of the matmuls (the params and outputs are float32)

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        for dim in self.hidden_dims:
            x = nn.Dense(dim, dtype=self.dtype)(x)
            x = nn.silu(nn.LayerNorm(dtype=jnp.float32)(x))
        x = nn.Dense(self.out_dim, dtype=self.dtype, kernel_init=zeros)(x)
        return x.astype(jnp.float32)


def features(qpos: jax.Array, qvel: jax.Array) -> jax.Array:
    """Heading- and position-invariant state: height, tilt, body-frame velocities, joints"""
    pos, quat, lin_vel, ang_vel, joint_pos, joint_vel = _unpack(qpos, qvel)
    gravity = jnp.broadcast_to(jnp.array([0.0, 0.0, -1.0]), pos.shape)
    return jnp.concatenate(
        [
            pos[..., 2:],
            mu.quat_apply_inverse(quat, gravity),
            mu.quat_apply_inverse(quat, lin_vel),
            mu.quat_apply_inverse(quat, ang_vel),
            joint_pos,
            joint_vel,
        ],
        axis=-1,
    )


def increments(qpos, qvel, next_qpos, next_qvel) -> jax.Array:
    """Change in state, in the frame of the first: position in the heading frame,
    rotation as a body-frame rotation vector, velocities in the body frame"""
    pos, quat, lin_vel, ang_vel, joint_pos, joint_vel = _unpack(qpos, qvel)
    pos1, quat1, lin_vel1, ang_vel1, joint_pos1, joint_vel1 = _unpack(
        next_qpos, next_qvel
    )
    return jnp.concatenate(
        [
            mu.quat_apply_inverse(mu.yaw_quat(quat), pos1 - pos),
            mu.axis_angle_from_quat(mu.quat_mul(mu.quat_conjugate(quat), quat1)),
            mu.quat_apply_inverse(quat, lin_vel1 - lin_vel),
            mu.quat_apply_inverse(quat, ang_vel1 - ang_vel),
            joint_pos1 - joint_pos,
            joint_vel1 - joint_vel,
        ],
        axis=-1,
    )


def _drift(qpos, qvel, lin_vel1, ang_vel1, joint_vel1, dt, weight):
    # Semi-implicit position change (in the frames of `increments`), from a blend of
    # the old and new velocities
    _, quat, lin_vel, ang_vel, _, joint_vel = _unpack(qpos, qvel)
    a, b = dt * (1.0 - weight), dt * weight
    return (
        mu.quat_apply_inverse(mu.yaw_quat(quat), a * lin_vel + b * lin_vel1),
        mu.quat_apply_inverse(quat, a * ang_vel + b * ang_vel1),
        a * joint_vel + b * joint_vel1,
    )


def targets(qpos, qvel, next_qpos, next_qvel, dt, weight) -> jax.Array:
    """What the network predicts: the increments, minus the semi-implicit drift"""
    _, _, lin_vel1, ang_vel1, _, joint_vel1 = _unpack(next_qpos, next_qvel)
    dpos, drot, dq = _drift(qpos, qvel, lin_vel1, ang_vel1, joint_vel1, dt, weight)
    zero3, zero_joints = jnp.zeros_like(dpos), jnp.zeros_like(dq)
    drift = jnp.concatenate([dpos, drot, zero3, zero3, dq, zero_joints], axis=-1)
    return increments(qpos, qvel, next_qpos, next_qvel) - drift


def integrate(qpos, qvel, target: jax.Array, dt, weight):
    """Inverse of `targets`: the next (qpos, qvel) from the network's prediction"""
    nj = qpos.shape[-1] - 7
    pos, quat, lin_vel, ang_vel, joint_pos, joint_vel = _unpack(qpos, qvel)
    dpos, drot, dv, dw, dq, dqd = jnp.split(target, [3, 6, 9, 12, 12 + nj], axis=-1)
    lin_vel1 = lin_vel + mu.quat_apply(quat, dv)
    ang_vel1 = ang_vel + mu.quat_apply(quat, dw)
    joint_vel1 = joint_vel + dqd
    drift_pos, drift_rot, drift_q = _drift(
        qpos, qvel, lin_vel1, ang_vel1, joint_vel1, dt, weight
    )
    pos1 = pos + mu.quat_apply(mu.yaw_quat(quat), dpos + drift_pos)
    quat1 = mu.normalize(mu.quat_mul(quat, mu.quat_from_axis_angle(drot + drift_rot)))
    return _pack(pos1, quat1, lin_vel1, ang_vel1, joint_pos + dq + drift_q, joint_vel1)


def error_floors(num_joints: int) -> jax.Array:
    widths = (3, 3, 3, 3, num_joints, num_joints)
    return jnp.concatenate([jnp.full((w,), f) for w, f in zip(widths, ERROR_FLOORS)])


@dataclass(frozen=True)
class WorldModel:
    """Predicts a floating-base robot's next (qpos, qvel) from its (qpos, qvel), action
    and sim_params (anything fixed per episode that the dynamics depend on, e.g.
    domain randomization parameters)
    """

    num_joints: int
    dt: float
    """Control period"""
    num_substeps: int
    """Physics steps per control step (for the semi-implicit drift)"""
    hidden_dims: tuple[int, ...] = (1024, 1024, 1024)

    @property
    def out_dim(self) -> int:
        # Root position, rotation, linear and angular velocity, joint pos and vel
        return 12 + 2 * self.num_joints

    @property
    def net(self) -> WorldModelNet:
        return WorldModelNet(self.out_dim, self.hidden_dims)

    @property
    def drift_weight(self) -> float:
        # Weight on the new velocity of n semi-implicit (velocity first) substeps
        return (self.num_substeps + 1) / (2 * self.num_substeps)

    def init(self, key, qpos, qvel, action, sim_params):
        """(params, normalizer), from a single (unbatched) state, action and sim_params"""
        x = _inputs(qpos, qvel, action, sim_params)
        params = self.net.init(key, x)["params"]
        zeros = jnp.zeros(self.out_dim)
        stats = {"input": x, "target": zeros, "increment": zeros}
        return params, Normalizer.create(stats)

    def predict(self, params, normalizer: Normalizer, qpos, qvel, action, sim_params):
        """Next (qpos, qvel), for a batch of states, actions and sim_params"""
        x = _standardize(normalizer, "input", _inputs(qpos, qvel, action, sim_params))
        y = self.net.apply({"params": params}, x)
        target = y * _std(normalizer, "target") + normalizer.mean["target"]
        return integrate(qpos, qvel, target, self.dt, self.drift_weight)

    def loss(self, params, normalizer, qpos, qvel, actions, sim_params, valid):
        """Open-loop prediction error over windows of states, of shape (batch, window +
        1, ...) (actions and sim_params: (batch, window, ...)), in the frame of the true
        state, per dim and scaled by the spread of the data. `valid` (batch, window)
        masks out predictions past the end of an episode"""

        def step(state, x):
            action, sim_params = x
            next_state = self.predict(params, normalizer, *state, action, sim_params)
            return next_state, next_state

        time_major = jax.tree.map(
            lambda x: jnp.swapaxes(x, 0, 1), (actions, sim_params)
        )
        first = (qpos[:, 0], qvel[:, 0])
        _, predicted = jax.lax.scan(step, first, time_major, unroll=True)
        predicted = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), predicted)
        scale = jnp.maximum(
            _std(normalizer, "increment"), error_floors(self.num_joints)
        )
        error = increments(qpos[:, 1:], qvel[:, 1:], *predicted) / scale
        error = jnp.mean(jnp.square(error), axis=-1)
        return jnp.sum(error * valid) / jnp.maximum(jnp.sum(valid), 1.0)

    def mirrors(self, joints: Mirror, sim_params: Mirror) -> tuple[Mirror, Mirror]:
        """The network's input and output mirror maps (for symmetric training), from
        those of the joints (and actions) and the sim_params"""
        inputs = Mirror.concat(
            Mirror.identity(1),
            VECTOR,
            VECTOR,
            PSEUDOVECTOR,
            joints,
            joints,
            joints,
            sim_params,
        )
        outputs = Mirror.concat(
            VECTOR, PSEUDOVECTOR, VECTOR, PSEUDOVECTOR, joints, joints
        )
        return inputs, outputs

    def update_normalizer(
        self, normalizer, qpos, qvel, next_qpos, next_qvel, action, sim_params
    ):
        """Running statistics of the inputs and targets, from a batch of transitions"""
        next_state = (next_qpos, next_qvel)
        return normalizer.update(
            {
                "input": _inputs(qpos, qvel, action, sim_params),
                "target": targets(qpos, qvel, *next_state, self.dt, self.drift_weight),
                "increment": increments(qpos, qvel, *next_state),
            }
        )


def _inputs(qpos, qvel, action, sim_params) -> jax.Array:
    return jnp.concatenate([features(qpos, qvel), action, sim_params], axis=-1)


def _std(normalizer: Normalizer, name: str) -> jax.Array:
    return jnp.sqrt(normalizer.var[name] + NORMALIZATION_EPS)


def _standardize(normalizer: Normalizer, name: str, x: jax.Array) -> jax.Array:
    return (x - normalizer.mean[name]) / _std(normalizer, name)
