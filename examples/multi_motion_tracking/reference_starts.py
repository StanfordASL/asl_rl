"""Episode start frames chosen from the reference motion alone, as in XMimic

Most falls happen at a few kinds of risky moments (in the air, standing on one foot,
getting up from the floor, ...), and in postures that are rare in the dataset (lying,
rolling, ...), which uniform start frames reach too rarely to learn. Both are found
once, from the reference, so they need no failure statistics:
- before_risky_moments: start frames 1.5 to 3 s before each risky moment, with an
  equal share for each kind of moment
- rare_postures: start frames spread evenly over postures (the direction of gravity in
  the pelvis frame, and the pelvis height), rather than over time
"""

from collections.abc import Sequence

import jax.numpy as jnp
import mujoco
import numpy as np
from motion import FPS, Motion

# Heights of the lowest point above the floor: in contact below, clear above
CONTACT, CLEAR = 0.03, 0.05


def clearances(
    model: mujoco.MjModel,
    motion: Motion,
    body_ids: np.ndarray,
    left_foot: int,
    right_foot: int,
    exclude: Sequence[int] = (),
) -> np.ndarray:
    """(frames, 3) heights above the floor of the lowest collision point (of spheres
    and capsules) of the left foot, the right foot, and the rest of the tracked bodies,
    leaving out the geoms in exclude"""
    pos, row_z = np.asarray(motion.body_pos_w), _row_z(motion.body_quat_w)
    lowest = np.full((len(pos), 3), np.inf)
    for i, body in enumerate(body_ids):
        part = 0 if i == left_foot else 1 if i == right_foot else 2
        for g in np.flatnonzero(model.geom_bodyid == body):
            if g in exclude or not (model.geom_contype[g] or model.geom_conaffinity[g]):
                continue
            mat = np.zeros(9)
            mujoco.mju_quat2Mat(mat, model.geom_quat[g])
            axis_z = row_z[:, i] @ mat.reshape(3, 3)[:, 2]  # of the capsule's axis
            centre_z = pos[:, i, 2] + row_z[:, i] @ model.geom_pos[g]
            radius, half = model.geom_size[g, :2]
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
                half = 0.0
            low = centre_z - np.abs(axis_z) * half - radius
            lowest[:, part] = np.minimum(lowest[:, part], low)
    return lowest


def risky_moments(
    motion: Motion, clearance: np.ndarray, clip_id: np.ndarray, pelvis: int
) -> list[np.ndarray]:
    """For each kind of risky moment, the (frames,) mask of where it holds"""
    feet, rest = clearance[:, :2], clearance[:, 2]
    height = np.asarray(motion.body_pos_w[:, pelvis, 2])
    yaw_rate = np.asarray(motion.body_ang_vel_w[:, pelvis, 2])
    one_foot = (feet.min(1) < CONTACT) & (feet.max(1) > CLEAR) & (rest > CONTACT)
    # Pelvis moving up or down by 0.25 m within 0.8 s
    rises = np.zeros(len(height), bool)
    for lag in range(1, round(0.8 * FPS) + 1):
        same_clip = clip_id[lag:] == clip_id[:-lag]
        rises[lag:] |= same_clip & (np.abs(height[lag:] - height[:-lag]) > 0.25)
    return [
        _min_duration(
            clearance.min(1) > CLEAR, clip_id, round(0.1 * FPS)
        ),  # in the air
        rises,
        _min_duration(one_foot, clip_id, round(0.5 * FPS)),  # on one foot for 0.5 s
        rest < CONTACT,  # hands, knees or trunk on the floor
        height < 0.5,  # pelvis low
        np.abs(yaw_rate) > 3.0,  # turning fast
    ]


def before_risky_moments(
    moments: list[np.ndarray],
    clip_id: np.ndarray,
    lead: tuple[float, float] = (1.5, 3.0),
) -> np.ndarray:
    """(frames,) start-frame probabilities: uniform over the frames from lead[1] to
    lead[0] seconds before the end of each stretch of a moment (where falls tend to
    happen), with an equal share for each stretch of a kind, and for each kind"""
    clip_start = np.searchsorted(clip_id, clip_id)
    near, far = round(lead[0] * FPS), round(lead[1] * FPS)
    kinds = []
    for mask in moments:
        _, ends = _stretches(mask, clip_id)
        if len(ends) == 0:
            continue
        lo = np.maximum(ends - far, clip_start[ends])
        hi = np.maximum(ends - near, clip_start[ends])
        steps = np.zeros(len(mask) + 1)
        np.add.at(steps, lo, 1.0 / (hi - lo + 1))
        np.add.at(steps, hi + 1, -1.0 / (hi - lo + 1))
        kinds.append(np.cumsum(steps[:-1]) / len(ends))
    return np.mean(kinds, axis=0)


def rare_postures(
    motion: Motion,
    clip_id: np.ndarray,
    pelvis: int,
    directions: int = 32,
    heights: tuple[float, ...] = (0.2, 0.4, 0.6),
    min_clips: int = 8,
) -> np.ndarray:
    """(frames,) start-frame probabilities with an equal share for each posture: the
    nearest of evenly spread directions of gravity in the pelvis frame, and a range of
    pelvis heights. Postures in fewer than min_clips clips are left out, so a few
    unusual clips don't take the whole share"""
    k = np.arange(directions) + 0.5  # Fibonacci lattice
    polar, around = np.arccos(1 - 2 * k / directions), np.pi * (1 + 5**0.5) * k
    lattice = np.stack(
        [np.cos(around) * np.sin(polar), np.sin(around) * np.sin(polar), np.cos(polar)],
        1,
    )
    height = np.asarray(motion.body_pos_w[:, pelvis, 2])
    direction = np.argmax(_row_z(motion.body_quat_w[:, pelvis]) @ lattice.T, 1)
    posture = direction * (len(heights) + 1) + np.digitize(height, heights)
    _, index, frames = np.unique(posture, return_inverse=True, return_counts=True)
    clips = np.bincount(np.unique(np.stack([index, clip_id], 1), axis=0)[:, 0])
    counts = clips >= min_clips
    return np.where(counts[index], 1.0 / (frames[index] * counts.sum()), 0.0)


def start_cdf(probabilities: np.ndarray) -> jnp.ndarray:
    """Cumulative distribution over frames, for sampling by inverse transform"""
    cdf = np.cumsum(probabilities)
    return jnp.asarray(cdf / cdf[-1], dtype=jnp.float32)


def _row_z(quat) -> np.ndarray:
    """Last row of the rotation matrix of wxyz quaternions: the world z of a vector in
    the rotated frame (and the world's vertical axis seen from that frame)"""
    w, x, y, z = np.moveaxis(np.asarray(quat), -1, 0)
    return np.stack(
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1
    )


def _stretches(mask: np.ndarray, clip_id: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First and last frames of the runs of True within each clip"""
    new = np.r_[True, (mask[1:] != mask[:-1]) | (clip_id[1:] != clip_id[:-1])]
    starts = np.flatnonzero(new)
    ends = np.r_[starts[1:], len(mask)] - 1
    keep = mask[starts]
    return starts[keep], ends[keep]


def _min_duration(mask: np.ndarray, clip_id: np.ndarray, frames: int) -> np.ndarray:
    """mask, keeping only the runs at least this many frames long"""
    out = np.zeros_like(mask)
    for start, end in zip(*_stretches(mask, clip_id)):
        if end - start + 1 >= frames:
            out[start : end + 1] = True
    return out
