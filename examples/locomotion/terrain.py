"""Terrains (for locomotion, etc.)"""

from dataclasses import dataclass
from functools import cached_property

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass(frozen=True)
class BumpyTerrain:
    """A random heightfield of smooth bumps, with the option to vary size along x"""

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
        heights = jnp.asarray(self.heights, dtype=jnp.float32)

        # Position in units of grid cells, from the (-x, -y) corner of the terrain
        grid_xy = (xy + self.size / 2) / self.resolution
        # Clamp to the map. The 0.001 keeps the edge inside the last cell, so col + 1 exists
        grid_xy = jnp.clip(grid_xy, 0.0, heights.shape[0] - 1.001)

        # Split into the cell's indices, and the fractional position within the cell
        cell = grid_xy.astype(int)
        col, row = cell[..., 0], cell[..., 1]
        frac = grid_xy % 1
        frac_x, frac_y = frac[..., 0], frac[..., 1]

        # Heights at the cell's corners, named by their (x, y) side
        low_low, high_low = heights[row, col], heights[row, col + 1]
        low_high, high_high = heights[row + 1, col], heights[row + 1, col + 1]

        # Interpolate along x on the cell's two y sides, then along y between them
        height_low_y = low_low * (1 - frac_x) + high_low * frac_x
        height_high_y = low_high * (1 - frac_x) + high_high * frac_x
        return height_low_y * (1 - frac_y) + height_high_y * frac_y
