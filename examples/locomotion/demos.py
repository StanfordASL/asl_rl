"""Locomotion demos for the AMP style reward, from retargeted LAFAN1 or BONES-SEED
motions

Motions are stored in the frax.ik .npz format, with:
- q: (T, 7 + nj) floating-base qpos, with quaternion in wxyz order
- fps: the frame rate of q
- joint_names: (nj,) the joint order of q[:, 7:]
"""

import csv
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from env import LocomotionEnv, amp_features, projected_gravity

# Clip name -> (start, end) in seconds. These ranges skip the T-poses at the start
# and end of each clip, and the end of walk1_subject1, with arms held out sideways
WALKING_CLIPS = {
    "walk1_subject1": (3.0, 215.0),
    "walk1_subject2": (3.0, 259.0),
    "walk1_subject5": (3.0, 260.0),
}

# BONES-SEED content name pattern -> number of clips (whole clips, about 45 min in
# all), chosen to cover the commands: standing, turning in place, walking in all
# directions with starts and stops, turning while walking, and some jogging
BONES_CLIPS = {
    r"idle_(loop|left|right)(_[LR])?": 15,
    r"idle_to_idle_(left|right)(_[LR])?|idle_(left|right)_to_idle(_[LR])?": 25,
    r"idle_turn(_\d+)?(_[LR])?(_long)?": 40,
    r"walk_ff_(start|loop|stop)(_\d+)?(_[LR])?(_(very_slow|slow|normal_pace))?": 150,
    r"(walk|turn_walk(_\d+)?|walk_arc_c?cw_(start|loop|stop))(_[LR])?": 60,
    r"(jog_ff_(start|loop|stop)|jog_arc_c?cw_(start|loop|stop))(_\d+)?(_[LR])?": 80,
}


def bones_clips(
    metadata: str | Path, patterns: dict[str, int] = BONES_CLIPS, seed: int = 0
) -> dict[str, tuple[float, float | None]]:
    """Whole clips of neutral-style basic locomotion, at random from those whose
    content name matches each pattern. Mirrored clips are left out, since
    load_demos mirrors every clip"""
    with open(metadata, newline="") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["category"] == "Basic Locomotion Neutral" and r["is_mirror"] == "False"
        ]
    rng = np.random.default_rng(seed)
    clips = {}
    for pattern, n in patterns.items():
        names = [
            r["filename"] for r in rows if re.fullmatch(pattern, r["content_name"])
        ]
        for name in rng.choice(names, min(n, len(names)), replace=False):
            clips[str(name)] = (0.0, None)
    return clips


def resample(x: np.ndarray, fps: float, dt: float) -> np.ndarray:
    """Linear interpolation of frames x, recorded at fps, to a period of dt"""
    t = np.arange(0.0, (len(x) - 1) / fps, dt) * fps
    i = np.minimum(t.astype(int), len(x) - 2)
    w = (t - i)[:, None]
    return (1 - w) * x[i] + w * x[i + 1]


def load_motions(
    motion_dir: str | Path,
    clips: dict[str, tuple[float, float | None]],
    model: mujoco.MjModel,
    dt: float,
) -> list[np.ndarray]:
    """qpos trajectories of the clips (name -> start and end time, None for the end
    of the clip), in the model's joint order and resampled to a period of dt"""
    joints = [model.joint(i).name for i in range(1, model.njnt)]
    motions = []
    for name, (start, end) in clips.items():
        with np.load(Path(motion_dir) / f"{name}.npz") as f:
            q, fps = np.asarray(f["q"], np.float64), float(f["fps"])
            names = [str(n) for n in f["joint_names"]]
        q = q[round(start * fps) : None if end is None else round(end * fps)]
        q = np.concatenate([q[:, :7], q[:, [7 + names.index(n) for n in joints]]], 1)
        q = resample(q, fps, dt)
        q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
        motions.append(q)
    return motions


def load_demos(motions: list[np.ndarray], env: LocomotionEnv) -> jax.Array:
    """AMP features for every transition in the motions (from load_motions, at the
    control rate), and their mirror images"""
    demos = []
    for q in motions:
        gravity = jax.vmap(projected_gravity)(jnp.asarray(q[:, 3:7]))
        amp_poses = jnp.concatenate([gravity, q[:, 7:] - env.default_pose], axis=1)
        # Human walking is not perfectly symmetric, but the policy should be
        mirrored_poses = jax.vmap(env.mirror_amp_pose)(amp_poses)
        vmap_features = jax.vmap(amp_features, in_axes=(0, 0, None))
        for x in (amp_poses, mirrored_poses):
            demos.append(vmap_features(x[:-1], x[1:], env.cfg.ctrl_dt))
    return jnp.concatenate(demos).astype(jnp.float32)
