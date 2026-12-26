"""Bumpy terrain: a large heightfield of smoothed random bumps

By default, the bumps grow from zero height (flat) at -x to full height at +x, so that
envs spread over the terrain see a range of difficulties, and can learn on easy ground
"""

from dataclasses import dataclass
from functools import cached_property

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass(frozen=True)
class BumpyTerrain:
    """Smooth random bumps, whose height can vary from one side to the other"""

    size: float = 30.0
    """Side length of the square terrain (m)"""
    resolution: float = 0.1
    """Grid spacing (m)"""
    bump_height: tuple[float, float] = (0.0, 0.2)
    """Max bump height (m) at the -x and +x sides, interpolated in between.
    Use equal values for uniform bumps"""
    smoothing: float = 0.2
    """Length scale of the bumps (m): larger is smoother"""
    border: float = 1.0
    """Flat margin around the edge, which meets the floor (m)"""
    seed: int = 0

    @cached_property
    def heights(self) -> np.ndarray:
        """Ground height (m) on the grid, indexed [y, x]"""
        n = round(self.size / self.resolution) + 1
        noise = np.random.default_rng(self.seed).standard_normal((n, n))
        bumps = gaussian_filter(noise, self.smoothing / self.resolution)
        bumps = (bumps - bumps.min()) / (bumps.max() - bumps.min())
        # Fade to zero height over the border, and vary the bump height along x
        edge = np.minimum(np.arange(n), np.arange(n)[::-1]) * self.resolution
        fade = np.clip(edge / self.border - 1.0, 0.0, 1.0)
        return bumps * np.minimum.outer(fade, fade) * np.linspace(*self.bump_height, n)

    def add_to(self, spec: mujoco.MjSpec, name: str, material: str = "") -> None:
        """Add the terrain to a scene, as a world geom"""
        n = self.heights.shape[0]
        half = self.size / 2
        # MuJoCo rescales the data to [0, 1], then scales it by the peak height
        peak = float(self.heights.max())
        spec.add_hfield(
            name=name,
            size=[half, half, peak, 0.05],
            nrow=n,
            ncol=n,
            userdata=(self.heights / peak).ravel().tolist(),
        )
        spec.worldbody.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_HFIELD,
            hfieldname=name,
            material=material,
        )

    def sample_xy(self, key: jax.Array) -> jax.Array:
        """Uniformly random position on the terrain, inside the border"""
        half = self.size / 2 - self.border
        return jax.random.uniform(key, (2,), minval=-half, maxval=half)

    def height_at(self, xy: jax.Array) -> jax.Array:
        """Ground height (m) below each (..., 2) position, bilinearly interpolated"""
        n = self.heights.shape[0]
        grid = (xy + self.size / 2) / self.resolution
        grid = jnp.clip(grid, 0.0, n - 1.001)
        x0, y0 = grid[..., 0].astype(int), grid[..., 1].astype(int)
        fx, fy = grid[..., 0] % 1, grid[..., 1] % 1
        h = jnp.asarray(self.heights, dtype=jnp.float32)
        top = h[y0, x0] * (1 - fx) + h[y0, x0 + 1] * fx
        bottom = h[y0 + 1, x0] * (1 - fx) + h[y0 + 1, x0 + 1] * fx
        return top * (1 - fy) + bottom * fy
