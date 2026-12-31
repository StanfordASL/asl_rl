"""Adaptive reference-state-initialization start-frame sampling

Based on the BeyondMimic implementation in MJLab
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from asl_rl.env import DEVICE_AXIS


@dataclass(frozen=True)
class AdaptiveSampler:
    num_frames: int
    """Number of frames in the reference motion"""
    num_bins: int
    """Number of bins to divide the motion into"""
    kernel_size: int
    """Non-causal kernel window, in bins"""
    kernel_decay: float
    """Non-causal kernel exponential decay"""
    uniform_ratio: float
    """Share of uniform sampling. 1.0 = fully uniform, 0.0 = fully failure-driven"""
    ema_alpha: float
    """EMA smoothing factor for failure rate updates over time"""
    max_ratio: float = float("inf")
    """Cap on a bin's failure-driven probability, as a multiple of uniform, so that a
    few hard bins don't take all of the failure-driven starts"""

    def init(self) -> jax.Array:
        """Zero failure statistics: sampling starts uniform"""
        return jnp.zeros(self.num_bins)

    def frame_bin(self, frame: jax.Array) -> jax.Array:
        """Motion frame index => bin index"""
        return jnp.clip(frame * self.num_bins // self.num_frames, 0, self.num_bins - 1)

    def probabilities(self, failure_ema: jax.Array) -> jax.Array:
        """Per-bin sampling probabilities"""
        # Non-causal smoothing: a bin is credited with (decayed) failures of future bins
        kernel = self.kernel_decay ** jnp.arange(self.kernel_size)
        padded = jnp.concatenate(
            [failure_ema, jnp.full(self.kernel_size - 1, failure_ema[-1])]
        )
        smoothed = jnp.correlate(padded, kernel / kernel.sum(), mode="valid")
        total = smoothed.sum()
        uniform = jnp.full(self.num_bins, 1.0 / self.num_bins)
        adaptive = jnp.where(total > 0.0, smoothed / jnp.maximum(total, 1e-12), uniform)
        # The share above the cap goes to uniform sampling
        capped = jnp.minimum(adaptive, self.max_ratio / self.num_bins)
        adaptive = capped + (1.0 - capped.sum()) * uniform
        return (1.0 - self.uniform_ratio) * adaptive + self.uniform_ratio * uniform

    def metrics(self, failure_ema: jax.Array) -> dict[str, jax.Array]:
        """Diagnostics for logging"""
        probs = self.probabilities(failure_ema)
        return {
            "max_prob_ratio": probs.max() * self.num_bins,
        }

    def sample(self, failure_ema: jax.Array, key: jax.Array) -> jax.Array:
        """Sample an episode start frame index"""
        bin_key, offset_key = jax.random.split(key)
        # Draw a bin from the probabilities (based on relative difficulty of each
        # bin), by inverting their CDF: for a batch of envs, the CDF (over all bins)
        # is computed once, rather than drawing a value for every bin of every env
        cdf = jnp.cumsum(self.probabilities(failure_ema))
        u = jax.random.uniform(bin_key) * cdf[-1]
        bin_idx = jnp.minimum(jnp.searchsorted(cdf, u, side="right"), self.num_bins - 1)
        # Draw frame uniformly from that bin
        offset = jax.random.uniform(offset_key)
        frame = (bin_idx + offset) / self.num_bins * (self.num_frames - 1)
        return frame.astype(jnp.int32)

    def update(
        self, failure_ema: jax.Array, frame: jax.Array, failed: jax.Array
    ) -> jax.Array:
        """Update the failure statistics from a step of this device's envs (each env's
        frame and whether it failed). The failures are pooled across devices, so that
        each device holds the same statistics (as the runners' shard_map requires)"""
        fail = jnp.bincount(
            self.frame_bin(frame),
            weights=failed.astype(jnp.float32),
            length=self.num_bins,
        )
        fail = jax.lax.psum(fail, DEVICE_AXIS)
        return (1.0 - self.ema_alpha) * failure_ema + self.ema_alpha * fail
