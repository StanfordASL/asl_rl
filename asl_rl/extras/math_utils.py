"""Quaternion (w, x, y, z) and frame-transform utilities"""

import jax
import jax.numpy as jnp


def normalize(x: jax.Array, eps: float = 1e-9) -> jax.Array:
    """Normalize a vector to unit length along the last axis"""
    norm = jnp.linalg.norm(x, axis=-1, keepdims=True)
    return x / jnp.clip(norm, min=eps)


def safe_norm(x: jax.Array, eps: float = 1e-12) -> jax.Array:
    """Norm along the last axis, with a finite gradient at zero"""
    return jnp.sqrt(jnp.sum(jnp.square(x), axis=-1) + eps)


def quat_conjugate(q: jax.Array) -> jax.Array:
    """Conjugate of a quaternion in (w, x, y, z)"""
    return jnp.concatenate([q[..., 0:1], -q[..., 1:]], axis=-1)


def quat_inv(q: jax.Array, eps: float = 1e-9) -> jax.Array:
    """Inverse of a quaternion in (w, x, y, z)"""
    sq = jnp.sum(jnp.square(q), axis=-1, keepdims=True)
    return quat_conjugate(q) / jnp.clip(sq, min=eps)


def quat_mul(q1: jax.Array, q2: jax.Array) -> jax.Array:
    """Hamilton product of two (w, x, y, z) quaternions, broadcasting"""
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return jnp.stack([w, x, y, z], axis=-1)


def quat_apply(quat: jax.Array, vec: jax.Array) -> jax.Array:
    """Rotate `vec` by `quat` (w, x, y, z)"""
    xyz = quat[..., 1:]
    t = 2.0 * jnp.cross(xyz, vec)
    return vec + quat[..., 0:1] * t + jnp.cross(xyz, t)


def quat_apply_inverse(quat: jax.Array, vec: jax.Array) -> jax.Array:
    """Rotate `vec` by the inverse of `quat` (w, x, y, z)"""
    xyz = quat[..., 1:]
    t = 2.0 * jnp.cross(xyz, vec)
    return vec - quat[..., 0:1] * t + jnp.cross(xyz, t)


def matrix_from_quat(quat: jax.Array) -> jax.Array:
    """Convert a (w, x, y, z) quaternion to a 3x3 rotation matrix"""
    r, i, j, k = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    two_s = 2.0 / jnp.sum(jnp.square(quat), axis=-1)
    o = jnp.stack(
        [
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ],
        axis=-1,
    )
    return o.reshape(quat.shape[:-1] + (3, 3))


def quat_from_euler_xyz(roll: jax.Array, pitch: jax.Array, yaw: jax.Array) -> jax.Array:
    """Convert XYZ Euler angles (radians) to a (w, x, y, z) quaternion"""
    cy = jnp.cos(yaw * 0.5)
    sy = jnp.sin(yaw * 0.5)
    cr = jnp.cos(roll * 0.5)
    sr = jnp.sin(roll * 0.5)
    cp = jnp.cos(pitch * 0.5)
    sp = jnp.sin(pitch * 0.5)
    qw = cy * cr * cp + sy * sr * sp
    qx = cy * sr * cp - sy * cr * sp
    qy = cy * cr * sp + sy * sr * cp
    qz = sy * cr * cp - cy * sr * sp
    return jnp.stack([qw, qx, qy, qz], axis=-1)


def yaw_quat(quat: jax.Array) -> jax.Array:
    """Extract the yaw-only component of a (w, x, y, z) quaternion"""
    qw = quat[..., 0]
    qx = quat[..., 1]
    qy = quat[..., 2]
    qz = quat[..., 3]
    yaw = jnp.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    zeros = jnp.zeros_like(yaw)
    quat_yaw = jnp.stack([jnp.cos(yaw / 2), zeros, zeros, jnp.sin(yaw / 2)], axis=-1)
    return normalize(quat_yaw)


def axis_angle_from_quat(quat: jax.Array, eps: float = 1.0e-6) -> jax.Array:
    """Convert a (w, x, y, z) quaternion to an axis-angle (rotation vector)"""
    # Make the scalar part non-negative for the shortest rotation.
    quat = quat * (1.0 - 2.0 * (quat[..., 0:1] < 0.0))
    mag = safe_norm(quat[..., 1:])
    half_angle = jnp.arctan2(mag, quat[..., 0])
    angle = 2.0 * half_angle
    sin_half_over_angle = jnp.where(
        jnp.abs(angle) > eps,
        jnp.sin(half_angle) / jnp.where(angle == 0.0, 1.0, angle),
        0.5 - angle * angle / 48,
    )
    return quat[..., 1:4] / sin_half_over_angle[..., None]


def quat_from_axis_angle(vec: jax.Array, eps: float = 1.0e-6) -> jax.Array:
    """Convert an axis-angle (rotation vector) to a (w, x, y, z) quaternion"""
    # eps keeps the gradient finite at zero rotation
    angle = jnp.sqrt(jnp.sum(jnp.square(vec), axis=-1, keepdims=True) + eps**2)
    return jnp.concatenate(
        [jnp.cos(angle / 2), vec * jnp.sin(angle / 2) / angle], axis=-1
    )


def quat_box_minus(q1: jax.Array, q2: jax.Array) -> jax.Array:
    """Box-minus (q1 * q2^-1 in log space) returning a rotation vector"""
    quat_diff = quat_mul(q1, quat_conjugate(q2))
    return axis_angle_from_quat(quat_diff)


def quat_error_magnitude(q1: jax.Array, q2: jax.Array) -> jax.Array:
    """Angular distance (radians) between two (w, x, y, z) quaternions"""
    return safe_norm(quat_box_minus(q1, q2))


def subtract_frame_transforms(
    t01: jax.Array,
    q01: jax.Array,
    t02: jax.Array,
    q02: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Pose of frame 2 expressed in frame 1: T_12 = T_01^-1 * T_02"""
    q10 = quat_inv(q01)
    q12 = quat_mul(q10, q02)
    t12 = quat_apply(q10, t02 - t01)
    return t12, q12
