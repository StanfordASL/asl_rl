"""Locomotion demos for the AMP style reward, from retargeted BONES-SEED motions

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
import numpy as np
from env import LocomotionEnv, amp_features, projected_gravity

# Content name pattern -> number of clips (about 45 min in all), chosen to cover the
# commands: standing, turning in place, walking in all directions with starts and
# stops, turning while walking, and some jogging
CLIPS = {
    r"idle_(loop|left|right)(_[LR])?": 15,
    r"idle_to_idle_(left|right)(_[LR])?|idle_(left|right)_to_idle(_[LR])?": 25,
    r"idle_turn(_\d+)?(_[LR])?(_long)?": 40,
    r"walk_ff_(start|loop|stop)(_\d+)?(_[LR])?(_(very_slow|slow|normal_pace))?": 150,
    r"(walk|turn_walk(_\d+)?|walk_arc_c?cw_(start|loop|stop))(_[LR])?": 60,
    r"(jog_ff_(start|loop|stop)|jog_arc_c?cw_(start|loop|stop))(_\d+)?(_[LR])?": 80,
}


def select_clips(metadata: str | Path, seed: int = 0) -> list[str]:
    """Neutral-style basic locomotion clips, at random from those whose content name
    matches each pattern. Mirrored clips are left out, since load_demos mirrors
    every clip"""
    with open(metadata, newline="") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["category"] == "Basic Locomotion Neutral" and r["is_mirror"] == "False"
        ]
    rng = np.random.default_rng(seed)
    clips = []
    for pattern, n in CLIPS.items():
        names = [
            r["filename"] for r in rows if re.fullmatch(pattern, r["content_name"])
        ]
        clips += [str(x) for x in rng.choice(names, min(n, len(names)), replace=False)]
    return clips


def load_demos(
    motion_dir: str | Path, metadata: str | Path, env: LocomotionEnv
) -> jax.Array:
    """AMP features for every transition in the clips, and their mirror images"""
    demos = []
    for name in select_clips(metadata):
        with np.load(Path(motion_dir) / f"{name}.npz") as f:
            q, fps = f["q"], float(f["fps"])
            names = [str(n) for n in f["joint_names"]]
        # Match the policy's transitions, which are one control step apart
        q = resample(q, fps, env.cfg.ctrl_dt)
        quat = q[:, 3:7] / np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
        gravity = jax.vmap(projected_gravity)(jnp.asarray(quat))
        joint_pos = q[:, [7 + names.index(n) for n in env.joint_names]]
        amp_poses = jnp.concatenate([gravity, joint_pos - env.default_pose], axis=1)
        # Human walking is not perfectly symmetric, but the policy should be
        mirrored_poses = jax.vmap(env.mirror_amp_pose)(amp_poses)
        vmap_features = jax.vmap(amp_features, in_axes=(0, 0, None))
        for x in (amp_poses, mirrored_poses):
            demos.append(vmap_features(x[:-1], x[1:], env.cfg.ctrl_dt))
    return jnp.concatenate(demos).astype(jnp.float32)


def resample(x: np.ndarray, fps: float, dt: float) -> np.ndarray:
    """Linear interpolation of frames x, recorded at fps, to a period of dt"""
    t = np.arange(0.0, (len(x) - 1) / fps, dt) * fps
    i = np.minimum(t.astype(int), len(x) - 2)
    w = (t - i)[:, None]
    return (1 - w) * x[i] + w * x[i + 1]
