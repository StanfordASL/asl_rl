"""Checkpointing and policy loading"""

import glob
import os
import pickle
from collections.abc import Callable

import flax.linen as nn
import jax
import jax.numpy as jnp

from asl_rl.model import MLP
from asl_rl.normalizer import Normalizer


def checkpoint_iteration(path: str) -> int:
    # Parse the iteration number from a model_iter.pkl filename
    name = os.path.basename(path)
    return int(name.removeprefix("model_").removesuffix(".pkl"))


def latest_checkpoint(log_dir: str) -> str:
    # Select the highest-numbered model_iter.pkl in log_dir
    paths = glob.glob(os.path.join(log_dir, "model_*.pkl"))
    if not paths:
        raise FileNotFoundError(
            f"No checkpoints found in {log_dir}. Run train.py first."
        )
    return max(paths, key=checkpoint_iteration)


def load_policy(
    checkpoint_path: str, actor: nn.Module | None = None
) -> tuple[Callable[[jax.Array], jax.Array], int]:
    with open(checkpoint_path, "rb") as f:
        save = pickle.load(f)

    params = jax.tree.map(jnp.asarray, save["params"]["actor"])

    if actor is None:
        spec = save.get("actor")
        if spec is None:
            raise ValueError(
                f"{checkpoint_path} was trained with a custom actor; "
                "pass it to load_policy(actor=...)"
            )
        actor = MLP.from_dict(spec)

    mean = jnp.asarray(save["normalizer"]["mean"]["actor"])
    normalizer = Normalizer(
        mean=mean,
        var=jnp.asarray(save["normalizer"]["var"]["actor"]),
        count=jnp.asarray(save["normalizer"]["count"]),
        enabled=save["cfg"]["obs_normalization"],
    )
    obs_dim = int(mean.shape[-1])

    def policy(obs: jax.Array) -> jax.Array:
        return actor.apply({"params": params}, normalizer.normalize(obs))

    return policy, obs_dim
