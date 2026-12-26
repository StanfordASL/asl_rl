"""Bumpy terrain: a large heightfield of smoothed random bumps

By default, the ground goes from flat at -x to its roughest at +x, so that envs spread
over the terrain see a range of difficulties, and can learn on easy ground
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
    """Smooth random bumps and dips around z = 0, which can vary in size along x"""

    size: float = 30.0
    """Side length of the square terrain (m)"""
    resolution: float = 0.1
    """Grid spacing (m)"""
    roughness: tuple[float, float] = (0.0, 0.025)
    """Standard deviation of the ground height (m) at the -x and +x sides, interpolated
    in between. The highest bumps and deepest dips are about 4x this. Use equal values
    for uniform roughness"""
    smoothing: float = 0.2
    """Length scale of the bumps (m): larger is smoother"""
    seed: int = 0

    @cached_property
    def heights(self) -> np.ndarray:
        """Ground height (m) on the grid, indexed [y, x]"""
        n = round(self.size / self.resolution) + 1
        noise = np.random.default_rng(self.seed).standard_normal((n, n))
        bumps = gaussian_filter(noise, self.smoothing / self.resolution)
        bumps = (bumps - bumps.mean()) / bumps.std()
        return bumps * np.linspace(*self.roughness, n)  # Vary the roughness along x

    def add_to_spec(self, spec: mujoco.MjSpec, name: str, material: str = "") -> None:
        """Add the terrain to a MuJoCo spec, as a heightfield geom on the world body"""
        n = self.heights.shape[0]
        half = self.size / 2
        # MuJoCo heightfields start at zero: shift and scale the data to [0, 1], then
        # undo this with the heightfield's size and the geom's position
        low, high = float(self.heights.min()), float(self.heights.max())
        spec.add_hfield(
            name=name,
            size=[half, half, high - low, 0.05],
            nrow=n,
            ncol=n,
            userdata=((self.heights - low) / (high - low)).ravel().tolist(),
        )
        spec.worldbody.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_HFIELD,
            hfieldname=name,
            pos=[0.0, 0.0, low],
            material=material,
        )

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
