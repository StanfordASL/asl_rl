"""Reference motions in the mjlab / BeyondMimic ``.npz`` format

A motion holds, per frame at 50 Hz: ``joint_pos``, ``joint_vel`` (T, 29) and the
world-frame ``body_pos_w``, ``body_quat_w``, ``body_lin_vel_w``,
``body_ang_vel_w`` (T, num_bodies, ...) of every G1 body except the world.

See ``convert_frax_motion.py`` to produce one from a ``frax`` retargeted motion.
"""

from collections.abc import Sequence
from pathlib import Path

import jax.numpy as jnp
import numpy as np

FPS = 50.0


class MotionLoader:
    """A reference motion sliced to the given bodies, as JAX arrays."""

    def __init__(self, motion_file: str | Path, body_indexes: Sequence[int]) -> None:
        with np.load(motion_file) as data:
            fps = float(np.asarray(data["fps"]).reshape(-1)[0])
            if fps != FPS:
                raise ValueError(f"{motion_file} is at {fps} fps, expected {FPS}")
            arrays = {k: np.asarray(data[k], dtype=np.float32) for k in data.files}
        body_indexes = np.asarray(body_indexes)
        self.time_step_total = int(arrays["joint_pos"].shape[0])
        self.joint_pos = jnp.asarray(arrays["joint_pos"])
        self.joint_vel = jnp.asarray(arrays["joint_vel"])
        self.body_pos_w = jnp.asarray(arrays["body_pos_w"][:, body_indexes])
        self.body_quat_w = jnp.asarray(arrays["body_quat_w"][:, body_indexes])
        self.body_lin_vel_w = jnp.asarray(arrays["body_lin_vel_w"][:, body_indexes])
        self.body_ang_vel_w = jnp.asarray(arrays["body_ang_vel_w"][:, body_indexes])
