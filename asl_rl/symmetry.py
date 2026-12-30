"""Left-right symmetry, as defined by an env (see Environment.mirrors)

A robot that is symmetric about its sagittal plane should act the same way in a
mirrored situation: the action for a mirrored observation is the mirrored action. What
mirroring means depends on the task, so the env gives a Mirror of each observation
array and of the action. These are signed permutations, x -> sign * x[perm]: each term
maps to its mirror image (left <-> right joints, feet, ...), possibly negated (lateral
velocities, yaw rates, ...). Training can then use them in two ways:

- A symmetry loss (PPOConfig.symmetry_loss_coef), which pushes the policy towards
  mirrored actions for mirrored observations
- Exactly symmetric networks (PPOConfig.symmetric), by tying their weights (see tie)
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax


@dataclass
class Mirror:
    """A signed permutation of the last axis, x -> sign * x[..., perm]

    It must be an involution (mirroring twice is the identity). Not a pytree, so
    trees of Mirrors (e.g. an Observation of Mirrors) have Mirrors as leaves"""

    perm: np.ndarray
    sign: np.ndarray

    def __post_init__(self):
        self.perm = np.asarray(self.perm)
        self.sign = np.asarray(self.sign, np.float32)
        assert self.perm.shape == self.sign.shape
        assert np.array_equal(self.perm[self.perm], np.arange(len(self.perm))) and (
            np.all(self.sign * self.sign[self.perm] == 1.0)
        ), "a Mirror must be an involution"

    def __len__(self) -> int:
        return len(self.perm)

    def __call__(self, x: jax.Array) -> jax.Array:
        return x[..., self.perm] * self.sign

    @classmethod
    def identity(cls, n: int) -> "Mirror":
        return cls(np.arange(n), np.ones(n))

    @classmethod
    def concat(cls, *mirrors: "Mirror") -> "Mirror":
        """The mirror of the concatenation of the mirrored terms"""
        offsets = np.cumsum([0] + [len(m) for m in mirrors[:-1]])
        return cls(
            np.concatenate([m.perm + o for m, o in zip(mirrors, offsets)]),
            np.concatenate([m.sign for m in mirrors]),
        )

    def repeat(self, n: int) -> "Mirror":
        return Mirror.concat(*[self] * n)

    def unsigned(self) -> "Mirror":
        """The permutation only, e.g. for standard deviations"""
        return Mirror(self.perm, np.ones(len(self)))


def mirror_tree(mirrors, tree):
    """Mirror each array of a pytree, given a matching pytree of Mirrors"""
    return jax.tree.map(lambda m, x: m(x), mirrors, tree)


# Components of 3D quantities in a frame that is itself mirrored. We use the robot
# convention of x forward, y left, z up: the mirror is the reflection y -> -y, M
_M = np.array([1.0, -1.0, 1.0])
VECTOR = Mirror(np.arange(3), _M)
"""Positions, linear velocities, gravity, ...: M v"""
PSEUDOVECTOR = Mirror(np.arange(3), -_M)
"""Angular velocities, rotation axes, ...: det(M) M v = -M v"""
ROTATION_6D = Mirror(np.arange(6), np.outer(_M, _M)[:, :2].ravel())
"""The first two columns of a rotation matrix, flattened: M R M"""


def joint_mirror(anchors: np.ndarray, axes: np.ndarray) -> Mirror:
    """The mirror of a robot's hinge joints, from their world positions and axes (N, 3)
    in a left-right symmetric pose (in MuJoCo: data.xanchor and data.xaxis)

    Each joint maps to the joint at its mirrored position with a (anti)parallel
    mirrored axis, with a sign flip if the axes are antiparallel"""
    perm, sign = [], []
    for anchor, axis in zip(anchors, axes):
        dist = np.linalg.norm(anchors - VECTOR(anchor), axis=-1)
        dots = axes @ PSEUDOVECTOR(axis)
        (match,) = np.flatnonzero((dist < 1e-3) & (np.abs(dots) > 0.99))
        perm.append(match)
        sign.append(np.sign(dots[match]))
    return Mirror(perm, sign)


# Exactly symmetric networks #
#
# Given the Mirrors of an MLP's input and output, we keep it exactly equivariant,
# f(in_mirror(x)) = out_mirror(f(x)), by tying its weights. Hidden units come in mirror
# pairs (unit i with unit i + width / 2), which commutes with elementwise activations
# and LayerNorm. A Dense kernel W (in, out) then has to satisfy
# W[j, o] = s_in[j] s_out[o] W[p_in[j], p_out[o]]. We project the initial params onto
# these ties, and every update before the optimizer step (Adam is elementwise and Muon
# a matrix polynomial, so both keep tied updates tied). As in XMimic
# (https://github.com/nico-bohlinger/xmimic)


def tie(params, mirrors, init: bool = False):
    """The nearest params that satisfy the ties

    `mirrors` describes params: an (in_mirror, out_mirror) pair for the params of an
    asl_rl MLP (Dense_i, with optional LayerNorm_i), a Mirror for an array, or a dict
    of these for a dict of params. With init=True, randomly initialized weights keep
    their variance"""
    if isinstance(mirrors, Mirror):
        return 0.5 * (params + mirrors(params))
    if isinstance(mirrors, tuple):
        return _tie_mlp(params, *mirrors, scale=np.sqrt(0.5) if init else 0.5)
    assert set(mirrors) == set(params), (set(mirrors), set(params))
    return {name: tie(params[name], mirrors[name], init) for name in params}


def tie_updates(mirrors) -> optax.GradientTransformation:
    """An optax transformation that keeps tied params tied (chain it first)"""

    def update(updates, state, params=None):
        return tie(updates, mirrors), state

    return optax.GradientTransformation(lambda _: optax.EmptyState(), update)


def symmetrize_normalizer(normalizer, mirrors):
    """A Normalizer's running stats pooled with their mirror images, so that it
    commutes with the mirror. `mirrors` is a pytree of Mirrors, matching the stats"""

    def mean(mirror: Mirror, m):
        return 0.5 * (m + mirror(m))

    def var(mirror: Mirror, m, v):
        return 0.5 * (v + v[mirror.perm]) + 0.25 * jnp.square(m - mirror(m))

    return normalizer.replace(
        mean=jax.tree.map(mean, mirrors, normalizer.mean),
        var=jax.tree.map(var, mirrors, normalizer.mean, normalizer.var),
    )


def _tie_mlp(params, in_mirror: Mirror, out_mirror: Mirror, scale: float):
    num_dense = sum(name.startswith("Dense_") for name in params)
    tied = {}
    inp = in_mirror
    for i in range(num_dense):
        dense = params[f"Dense_{i}"]
        width = dense["kernel"].shape[1]
        out = out_mirror if i == num_dense - 1 else _hidden(width)
        kernel = dense["kernel"]
        mirrored = kernel[inp.perm][:, out.perm] * np.outer(inp.sign, out.sign)
        tied[f"Dense_{i}"] = {
            "kernel": scale * (kernel + mirrored),
            "bias": scale * (dense["bias"] + out(dense["bias"])),
        }
        if f"LayerNorm_{i}" in params:  # hidden units: unsigned, not rescaled
            tied[f"LayerNorm_{i}"] = jax.tree.map(
                lambda x, out=out: 0.5 * (x + x[out.perm]), params[f"LayerNorm_{i}"]
            )
        inp = out
    assert set(tied) == set(params), (set(tied), set(params))
    return tied


def _hidden(width: int) -> Mirror:
    assert width % 2 == 0, "symmetric networks need even hidden widths"
    return Mirror((np.arange(width) + width // 2) % width, np.ones(width))
