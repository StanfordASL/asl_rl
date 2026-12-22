"""Walking demos for the AMP style reward, from retargeted LAFAN1 motions

Motions are stored in the frax.ik .npz format, with:
- q: (T, 7 + nj) floating-base qpos, with quaternion in wxyz order
- fps: the frame rate of q
- joint_names: (nj,) the joint order of q[:, 7:]
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from env import LocomotionEnv, amp_features, projected_gravity

# Clip name -> (start, end) in seconds. These ranges skip the T-poses at the start
# and end of each clip, and the end of walk1_subject1, with arms held out sideways
WALKING_CLIPS = {
    "walk1_subject1": (3.0, 215.0),
    "walk1_subject2": (3.0, 259.0),
    "walk1_subject5": (3.0, 260.0),
}


def load_demos(
    motion_dir: str | Path,
    env: LocomotionEnv,
    clips: dict[str, tuple[float, float]] = WALKING_CLIPS,
) -> jax.Array:
    """AMP features for every transition in the clips, and their mirror images"""
    demos = []
    for name, (start, end) in clips.items():
        with np.load(Path(motion_dir) / f"{name}.npz") as f:
            q, fps = f["q"], float(f["fps"])
            names = [str(n) for n in f["joint_names"]]
        q = q[round(start * fps) : round(end * fps)]
        gravity = jax.vmap(projected_gravity)(jnp.asarray(q[:, 3:7]))
        joint_pos = q[:, [7 + names.index(n) for n in env.joint_names]]
        amp_poses = jnp.concatenate([gravity, joint_pos - env.default_pose], axis=1)
        # Human walking is not perfectly symmetric, but the policy should be
        mirrored_poses = jax.vmap(env.mirror_amp_pose)(amp_poses)
        # The features only use finite differences, so there is no need to resample
        # the motion to the control rate
        vmap_features = jax.vmap(amp_features, in_axes=(0, 0, None))
        for x in (amp_poses, mirrored_poses):
            demos.append(vmap_features(x[:-1], x[1:], 1 / fps))
    return jnp.concatenate(demos)
