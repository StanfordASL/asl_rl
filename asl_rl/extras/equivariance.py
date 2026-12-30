"""Exactly symmetric MLPs, by tying their weights

Given the Mirrors of an MLP's input and output (see asl_rl/mirror.py), we keep it
exactly equivariant, f(in_mirror(x)) = out_mirror(f(x)), rather than pushing it towards
this with a symmetry loss (PPOConfig.symmetry_loss_coef):

    params, tx = equivariance.tie(params, tx, in_mirror, out_mirror)
    # ... and after each update of the input normalizer's statistics:
    normalizer = equivariance.symmetrize_normalizer(normalizer, in_mirror)

How: hidden units come in mirror pairs (unit i with unit i + width / 2), which commutes
with elementwise activations and LayerNorm. A Dense kernel W (in, out) then has to
satisfy W[j, o] = s_in[j] s_out[o] W[p_in[j], p_out[o]]. We project the initial params
onto these ties, and every update before the optimizer step (Adam is elementwise and
Muon a matrix polynomial, so both keep tied updates tied).

This is for asl_rl MLPs (flax params Dense_i, with optional LayerNorm_i). As in XMimic
(https://github.com/nico-bohlinger/xmimic)
"""

import jax
import jax.numpy as jnp
import numpy as np
import optax

from asl_rl.mirror import Mirror


def tie(
    params, tx: optax.GradientTransformation, in_mirror: Mirror, out_mirror: Mirror
):
    """An MLP's params projected onto the ties (keeping the variance of randomly
    initialized weights), and an optimizer that keeps them tied"""
    mirrors = _layer_mirrors(params, in_mirror, out_mirror)

    def update(updates, state, params=None):
        return _project(updates, mirrors), state

    tie_updates = optax.GradientTransformation(lambda _: optax.EmptyState(), update)
    params = _project(params, mirrors, scale=np.sqrt(0.5))
    return params, optax.chain(tie_updates, tx)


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


def _hidden(width: int) -> Mirror:
    assert width % 2 == 0, "symmetric networks need even hidden widths"
    return Mirror((np.arange(width) + width // 2) % width, np.ones(width))


def _layer_mirrors(params, in_mirror: Mirror, out_mirror: Mirror) -> dict:
    """{flax module name: (mirror of its inputs, mirror of its outputs)}"""
    num_dense = sum(name.startswith("Dense_") for name in params)
    mirrors = {}
    previous = in_mirror
    for i in range(num_dense):
        width = params[f"Dense_{i}"]["kernel"].shape[1]
        out = out_mirror if i == num_dense - 1 else _hidden(width)
        mirrors[f"Dense_{i}"] = (previous, out)
        if f"LayerNorm_{i}" in params:
            mirrors[f"LayerNorm_{i}"] = (out, out)
        previous = out
    return mirrors


def _project(params, mirrors: dict, scale: float = 0.5):
    """scale * (params + their mirror images). With scale = 0.5 (the default), the
    nearest tied params"""

    def project(name, leaf_name, x):
        inp, out = mirrors[name]
        if leaf_name == "kernel":
            mirrored = x[inp.perm][:, out.perm] * np.outer(inp.sign, out.sign)
        elif name.startswith("LayerNorm_"):  # hidden units: unsigned, not rescaled
            return 0.5 * (x + x[out.perm])
        else:  # Dense bias
            mirrored = out(x)
        return scale * (x + mirrored)

    return {
        name: {leaf: project(name, leaf, x) for leaf, x in layer.items()}
        for name, layer in params.items()
    }
