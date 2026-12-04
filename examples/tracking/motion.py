"""Reference motions in the mjlab / BeyondMimic .npz format

At 50 Hz, this contains:
- joint_pos
- joint_vel
and for each tracked G1 body,
- body_pos_w
- body_quat_w
- body_lin_vel_w
- body_ang_vel_w

See `convert_frax_motion.py` to convert a motion retargeted from frax.ik
to this format
"""

from collections.abc import Sequence
from pathlib import Path

import jax.numpy as jnp
import numpy as np

FPS = 50.0


class MotionLoader:
    def __init__(self, motion_file: str | Path, body_ids: Sequence[int]) -> None:
        """Load a motion, keeping the bodies with these MuJoCo body ids"""
        with np.load(motion_file) as data:
            fps = float(np.asarray(data["fps"]).reshape(-1)[0])
            if fps != FPS:
                raise ValueError(f"{motion_file} is at {fps} fps, expected {FPS}")
            arrays = {k: np.asarray(data[k], dtype=np.float32) for k in data.files}
        # The motion excludes the world body, so model body i is motion body i - 1
        body_indexes = np.asarray(body_ids) - 1
        self.time_step_total = int(arrays["joint_pos"].shape[0])
        self.joint_pos = jnp.asarray(arrays["joint_pos"])
        self.joint_vel = jnp.asarray(arrays["joint_vel"])
        self.body_pos_w = jnp.asarray(arrays["body_pos_w"][:, body_indexes])
        self.body_quat_w = jnp.asarray(arrays["body_quat_w"][:, body_indexes])
        self.body_lin_vel_w = jnp.asarray(arrays["body_lin_vel_w"][:, body_indexes])
        self.body_ang_vel_w = jnp.asarray(arrays["body_ang_vel_w"][:, body_indexes])
