"""Domain randomization for the tracking example

Based on the BeyondMimic implementation in MJLab
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import struct
from mujoco import mjx


@struct.dataclass
class DomainRandomization:
    """Sampled DR parameters for a single tracking env"""

    com_offset: jax.Array
    foot_friction: jax.Array
    encoder_bias: jax.Array


@dataclass(frozen=True)
class DomainRandomizer:
    """Domain randomization for the tracking example"""

    nu: int 
    """Number of actuated joints"""

    torso_body_id: int 
    """ID of the torso body in the MuJoCo model (for CoM randomization)"""

    foot_geom_ids: tuple[int, ...]
    """IDs of the foot geoms in the MuJoCo model (for friction randomization)"""

    enable: bool = True
    """Whether to enable DR. Turn off for deterministic play/eval"""

    com_offset_half: tuple[float, float, float] = (0.025, 0.05, 0.05)
    """Additive CoM offsets on the torso body, half-widths in XYZ, meters"""
    
    foot_friction_range: tuple[float, float] = (0.3, 1.2)
    """Range of tangential friction values to sample from, for the foot geoms"""

    encoder_bias_range: tuple[float, float] = (-0.01, 0.01)
    """Range of additive per-joint position bias to sample from, in radians"""

    def sample(self, key: jax.Array) -> DomainRandomization:
        """Sample one environment's DR parameters"""

        if not self.enable:
            return DomainRandomization(
                com_offset=jnp.zeros(3),
                foot_friction=jnp.zeros(()),
                encoder_bias=jnp.zeros(self.nu),
            )

        com_key, friction_key, bias_key = jax.random.split(key, 3)
        com_half = jnp.array(self.com_offset_half)
        com_offset = jax.random.uniform(
            com_key, (3,), minval=-com_half, maxval=com_half
        )
        foot_friction = jax.random.uniform(
            friction_key,
            (),
            minval=self.foot_friction_range[0],
            maxval=self.foot_friction_range[1],
        )
        encoder_bias = jax.random.uniform(
            bias_key,
            (self.nu,),
            minval=self.encoder_bias_range[0],
            maxval=self.encoder_bias_range[1],
        )
        return DomainRandomization(
            com_offset=com_offset,
            foot_friction=foot_friction,
            encoder_bias=encoder_bias,
        )

    def randomize_model(self, model: mjx.Model, dr: DomainRandomization) -> mjx.Model:
        """Return a copy of the model with DR terms applied"""
        if not self.enable:
            return model
        foot_geom_ids = jnp.array(self.foot_geom_ids)
        body_ipos = model.body_ipos.at[self.torso_body_id].add(dr.com_offset)
        geom_friction = model.geom_friction.at[foot_geom_ids, 0].set(dr.foot_friction)
        return model.tree_replace(
            {"body_ipos": body_ipos, "geom_friction": geom_friction}
        )
