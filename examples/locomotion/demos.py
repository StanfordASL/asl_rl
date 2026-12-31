"""Locomotion demos for the AMP style reward, from retargeted BONES-SEED motions in
the frax.ik .npz format (see asl_rl/extras/motion.py)"""

import csv
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from env import LocomotionEnv, amp_features, projected_gravity

from asl_rl.extras import motion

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
    matches each pattern. Mirrored clips are left out, since the discriminator is
    symmetric"""
    with open(metadata, newline="") as f:
        rows = [
            row
            for row in csv.DictReader(f)
            if row["category"] == "Basic Locomotion Neutral"
            and row["is_mirror"] == "False"
        ]
    rng = np.random.default_rng(seed)
    clips = []
    for pattern, max_clips in CLIPS.items():
        names = [
            row["filename"]
            for row in rows
            if re.fullmatch(pattern, row["content_name"])
        ]
        num_clips = min(max_clips, len(names))
        clips += [str(name) for name in rng.choice(names, num_clips, replace=False)]
    return clips


def load_demos(
    motion_dir: str | Path, metadata: str | Path, env: LocomotionEnv
) -> jax.Array:
    """AMP features for every transition in the clips"""
    # Match the policy's transitions, which are one control step apart
    assert env.cfg.ctrl_dt == 1.0 / motion.FPS
    vmap_features = jax.vmap(amp_features, in_axes=(0, 0, None))
    demos = []
    for name in select_clips(metadata):
        q = motion.load_qpos(Path(motion_dir) / f"{name}.npz", env.joint_names)
        # AMP pose (projected gravity, joint pos) of each frame
        gravity = projected_gravity(jnp.asarray(q[:, 3:7]))
        amp_poses = jnp.concatenate([gravity, q[:, 7:] - env.default_pose], axis=1)
        demos.append(vmap_features(amp_poses[:-1], amp_poses[1:], env.cfg.ctrl_dt))
    return jnp.concatenate(demos).astype(jnp.float32)
