"""Left-right symmetry, as defined by an env (see Environment.mirrors)

A robot that is symmetric about its sagittal plane should act the same way in a
mirrored situation: the action for a mirrored observation is the mirrored action. What
mirroring means depends on the task, so the env gives a Mirror of each observation
array and of the action. These are signed permutations, x -> sign * x[perm]: each term
maps to its mirror image (left <-> right joints, feet, ...), possibly negated (lateral
velocities, yaw rates, ...). Training can then use them in two ways:

- A symmetry loss (PPOConfig.symmetry_loss_coef), which pushes the policy towards
  mirrored actions for mirrored observations
- Exactly symmetric networks, by tying their weights (asl_rl/extras/equivariance.py)
"""

from dataclasses import dataclass

import jax
import numpy as np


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
