"""Exact left-right symmetry of MLPs, by tying their weights

(Rather than PPO's symmetry loss, PPOConfig.symmetry_loss_coef, which only pushes the
policy towards symmetric actions.)

A robot that is symmetric under the sagittal mirror (y -> -y) should act the same
way on a mirrored situation. With a mirror map of each network's input and output,
a signed permutation P x = sign * x[perm], we keep the network exactly equivariant:

    f(P_in x) = P_out f(x)

Hidden units come in mirror pairs (unit i with unit i + width / 2), which commutes
with elementwise activations and LayerNorm. A Dense kernel W (in, out) then has to
satisfy W[j, o] = s_in[j] s_out[o] W[p_in[j], p_out[o]]. We project the initial
params onto these ties (tie_params), and every gradient before the optimizer step (tie_gradients; Adam is
elementwise and Muon a matrix polynomial, so both keep tied updates tied). The
observation normalizer is symmetrized after each update.

As in XMimic (https://github.com/nico-bohlinger/xmimic)
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import optax


class Mirror(NamedTuple):
    """A signed permutation of the last axis: x -> sign * x[..., perm]"""

    perm: np.ndarray
    sign: np.ndarray

    def __call__(self, x: jax.Array) -> jax.Array:
        return x[..., self.perm] * self.sign

    @classmethod
    def identity(cls, n: int) -> "Mirror":
        return cls(np.arange(n), np.ones(n, np.float32))

    @classmethod
    def concat(cls, *mirrors: "Mirror") -> "Mirror":
        offsets = np.cumsum([0] + [len(m.perm) for m in mirrors[:-1]])
        return cls(
            np.concatenate([m.perm + o for m, o in zip(mirrors, offsets)]),
            np.concatenate([m.sign for m in mirrors]).astype(np.float32),
        )

    def repeat(self, n: int) -> "Mirror":
        return Mirror.concat(*[self] * n)


# Components of 3D quantities, expressed in a frame that is itself mirrored
VECTOR = Mirror(np.arange(3), np.array([1.0, -1.0, 1.0], np.float32))
PSEUDOVECTOR = Mirror(np.arange(3), np.array([-1.0, 1.0, -1.0], np.float32))
# The first two columns of a rotation matrix, flattened (M R M)
ROTATION_6D = Mirror(np.arange(6), np.outer(VECTOR.sign, VECTOR.sign)[:, :2].ravel())


def joint_mirror(model: mujoco.MjModel) -> Mirror:
    """The mirror map of a robot's hinge joints (in qpos order, after a free root),
    from their positions and axes in the default pose"""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    hinges = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
    anchors, axes = data.xanchor[hinges], data.xaxis[hinges]
    perm, sign = [], []
    for anchor, axis in zip(anchors, axes):
        # A mirrored point is (x, -y, z), a mirrored rotation axis (-x, y, -z)
        dist = np.linalg.norm(anchors - anchor * VECTOR.sign, axis=-1)
        dots = axes @ (axis * PSEUDOVECTOR.sign)
        (match,) = np.flatnonzero((dist < 1e-3) & (np.abs(dots) > 0.99))
        perm.append(match)
        sign.append(np.sign(dots[match]))
    return Mirror(np.array(perm), np.array(sign, np.float32))


def body_mirror(names: list[str] | tuple[str, ...], per_body: Mirror) -> Mirror:
    """The mirror map of a per-body quantity (flattened, bodies first), from the
    left_ / right_ prefixes of the body names"""

    def partner(name: str) -> str:
        if name.startswith("left_"):
            return "right_" + name[5:]
        if name.startswith("right_"):
            return "left_" + name[6:]
        return name

    n = len(per_body.perm)
    order = [names.index(partner(name)) for name in names]
    return Mirror.concat(*[per_body] * len(names))._replace(
        perm=np.concatenate([i * n + per_body.perm for i in order])
    )


# MLPs #


def _hidden(width: int) -> Mirror:
    assert width % 2 == 0, "symmetric networks need even hidden widths"
    return Mirror((np.arange(width) + width // 2) % width, np.ones(width, np.float32))


def _layer_mirrors(params, in_mirror: Mirror, out_mirror: Mirror) -> dict:
    """{flax module name: mirror of its output units}, plus each Dense's input"""
    num_dense = sum(name.startswith("Dense_") for name in params)
    outputs = {}
    previous = in_mirror
    for i in range(num_dense):
        width = params[f"Dense_{i}"]["kernel"].shape[1]
        out = out_mirror if i == num_dense - 1 else _hidden(width)
        outputs[f"Dense_{i}"] = (previous, out)
        if f"LayerNorm_{i}" in params:
            outputs[f"LayerNorm_{i}"] = (None, out)
        previous = out
    return outputs


def tie_params(params, in_mirror: Mirror, out_mirror: Mirror, init: bool = False):
    """The nearest equivariant params of a flax MLP (Dense_i, optional LayerNorm_i)

    With init=True, the result is rescaled so that randomly initialized weights keep
    their variance"""
    scale = np.sqrt(0.5) if init else 0.5
    mirrors = _layer_mirrors(params, in_mirror, out_mirror)

    def tie(name, leaf_name, x):
        inp, out = mirrors[name]
        if leaf_name == "kernel":
            mirrored = x[inp.perm][:, out.perm] * np.outer(inp.sign, out.sign)
        elif name.startswith("LayerNorm_"):  # hidden units: unsigned
            return 0.5 * (x + x[out.perm])
        else:
            mirrored = x[out.perm] * out.sign
        return scale * (x + mirrored)

    return {
        name: {leaf: tie(name, leaf, x) for leaf, x in layer.items()}
        for name, layer in params.items()
    }


def tie_gradients(in_mirror: Mirror, out_mirror: Mirror):
    """An optax transformation that keeps an MLP's params tied: chain it first"""

    def update(updates, state, params=None):
        return tie_params(updates, in_mirror, out_mirror), state

    return optax.GradientTransformation(lambda params: optax.EmptyState(), update)


def symmetrize_normalizer(normalizer, mirrors):
    """A Normalizer's running stats pooled with their mirror images, so that it
    commutes with the mirror. `mirrors` has the structure of the normalized pytree"""

    def is_mirror(x) -> bool:
        return isinstance(x, Mirror)

    def mean(mirror: Mirror, m):
        return 0.5 * (m + mirror(m))

    def var(mirror: Mirror, m, v):
        return 0.5 * (v + v[mirror.perm]) + 0.25 * jnp.square(m - mirror(m))

    return normalizer.replace(
        mean=jax.tree.map(mean, mirrors, normalizer.mean, is_leaf=is_mirror),
        var=jax.tree.map(
            var, mirrors, normalizer.mean, normalizer.var, is_leaf=is_mirror
        ),
    )
