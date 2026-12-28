"""Adaptive reference-state-initialization start-frame sampling

Based on the BeyondMimic implementation in MJLab
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np


@dataclass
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
    pool_axis: str | None = None
    """vmap axis to pool failure counts, typically asl_rl.ENV_AXIS. None: keep per-env stats"""
    prior_cdf: jax.Array | None = None
    """Optional fixed start-frame distribution (cumulative, over frames), e.g. from
    reference_starts"""
    prior_ratio: float = 0.0
    """Share of start frames drawn from prior_cdf. The others follow uniform_ratio"""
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
        bin_key, offset_key, prior_key, choice_key = jax.random.split(key, 4)
        # Draw bins from probabilities (based on relative difficulty of each bin)
        bin_idx = jax.random.categorical(
            bin_key, jnp.log(self.probabilities(failure_ema))
        )
        # Draw frame uniformly from that bin
        offset = jax.random.uniform(offset_key)
        frame = ((bin_idx + offset) / self.num_bins * (self.num_frames - 1)).astype(
            jnp.int32
        )
        if self.prior_cdf is None:
            return frame
        prior_frame = _search(self.prior_cdf, jax.random.uniform(prior_key))
        use_prior = jax.random.uniform(choice_key) < self.prior_ratio
        return jnp.where(use_prior, prior_frame, frame).astype(jnp.int32)

    def update(
        self, failure_ema: jax.Array, frame: jax.Array, failed: jax.Array
    ) -> jax.Array:
        """Update the failure rate tracking at each env step"""
        fail = jax.nn.one_hot(self.frame_bin(frame), self.num_bins) * failed
        if self.pool_axis is not None:
            # Pool failure statistics across envs
            fail = jax.lax.psum(fail, self.pool_axis)
        return (1.0 - self.ema_alpha) * failure_ema + self.ema_alpha * fail


def _search(cdf: jax.Array, u: jax.Array) -> jax.Array:
    """First index with cdf >= u, by binary search (as jnp.searchsorted, which doesn't
    support the runner's sharding of cdf)"""

    def halve(_, bounds):
        lo, hi = bounds
        mid = (lo + hi) // 2
        right = cdf[mid] < u
        return jnp.where(right, mid + 1, lo), jnp.where(right, hi, mid)

    steps = int(np.ceil(np.log2(len(cdf)))) + 1
    return jax.lax.fori_loop(0, steps, halve, (0, len(cdf) - 1))[0]
