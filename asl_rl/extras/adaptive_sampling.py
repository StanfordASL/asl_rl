"""Adaptive reference-state-initialization start-frame sampling

Based on the BeyondMimic implementation in MJLab. With several motion clips
(concatenated in time), each clip is divided into bins separately, so that no bin
spans two clips
"""

from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from asl_rl.env import DEVICE_AXIS


@struct.dataclass
class AdaptiveSampler:
    bin_start: jax.Array
    """First frame of each bin"""
    bin_length: jax.Array
    """Number of frames in each bin"""
    clip_last_bin: jax.Array
    """Last bin of the clip that each bin belongs to"""
    frame_bin_index: jax.Array
    """Bin of each frame"""
    num_frames: int = struct.field(pytree_node=False)
    """Number of frames in the reference motion (all clips)"""
    kernel_size: int = struct.field(pytree_node=False)
    """Non-causal kernel window, in bins"""
    kernel_decay: float = struct.field(pytree_node=False)
    """Non-causal kernel exponential decay"""
    uniform_ratio: float = struct.field(pytree_node=False)
    """Share of uniform sampling. 1.0 = fully uniform, 0.0 = fully failure-driven"""
    ema_alpha: float = struct.field(pytree_node=False)
    """EMA smoothing factor for failure rate updates over time"""
    max_share: float = struct.field(pytree_node=False, default=1.0)
    """Cap on a bin's share of the failure-driven starts, so that a few hard bins
    don't take all of them. A share rather than a multiple of uniform, so that the
    hardest bins get as much practice however many clips there are"""

    @classmethod
    def create(
        cls, clip_lengths: Sequence[int], bin_frames: int, **kwargs
    ) -> "AdaptiveSampler":
        """Each clip (of these lengths, in frames, in the order they are concatenated)
        divided into length // bin_frames + 1 bins of (about) equal length"""
        bin_start, clip_last_bin = [], []
        offset, num_bins = 0, 0
        for length in clip_lengths:
            n = length // bin_frames + 1
            bin_start.append(offset - (-np.arange(n) * length // n))  # ceil(i L / n)
            num_bins += n
            clip_last_bin.append(np.full(n, num_bins - 1))
            offset += length
        bin_start = np.concatenate(bin_start)
        bin_length = np.diff(bin_start, append=offset)
        return cls(
            bin_start=jnp.asarray(bin_start, dtype=jnp.int32),
            bin_length=jnp.asarray(bin_length, dtype=jnp.int32),
            clip_last_bin=jnp.asarray(np.concatenate(clip_last_bin), dtype=jnp.int32),
            frame_bin_index=jnp.asarray(
                np.repeat(np.arange(len(bin_start)), bin_length), dtype=jnp.int32
            ),
            num_frames=offset,
            **kwargs,
        )

    @property
    def num_bins(self) -> int:
        return self.bin_start.shape[0]

    def init(self) -> jax.Array:
        """Zero failure statistics: sampling starts uniform"""
        return jnp.zeros(self.num_bins)

    def frame_bin(self, frame: jax.Array) -> jax.Array:
        """Motion frame index => bin index"""
        return self.frame_bin_index[frame]

    def uniform(self) -> jax.Array:
        """Per-bin probabilities of sampling frames uniformly"""
        return self.bin_length / self.num_frames

    def probabilities(self, failure_ema: jax.Array) -> jax.Array:
        """Per-bin sampling probabilities"""
        # Non-causal smoothing: a bin is credited with (decayed) failures of the next
        # bins of its clip (the clip's last bin stands in for those past its end)
        kernel = self.kernel_decay ** jnp.arange(self.kernel_size)
        ahead = jnp.arange(self.num_bins)[:, None] + jnp.arange(self.kernel_size)
        ahead = jnp.minimum(ahead, self.clip_last_bin[:, None])
        smoothed = failure_ema[ahead] @ (kernel / kernel.sum())
        total = smoothed.sum()
        uniform = self.uniform()
        adaptive = jnp.where(total > 0.0, smoothed / jnp.maximum(total, 1e-12), uniform)
        # The share above the cap goes to uniform sampling
        capped = jnp.minimum(adaptive, self.max_share)
        adaptive = capped + (1.0 - capped.sum()) * uniform
        return (1.0 - self.uniform_ratio) * adaptive + self.uniform_ratio * uniform

    def metrics(self, failure_ema: jax.Array) -> dict[str, jax.Array]:
        """Diagnostics for logging"""
        probs = self.probabilities(failure_ema)
        return {
            "max_prob_ratio": jnp.max(probs / self.uniform()),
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
        length = self.bin_length[bin_idx]
        offset = (jax.random.uniform(offset_key) * length).astype(jnp.int32)
        return self.bin_start[bin_idx] + jnp.minimum(offset, length - 1)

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
