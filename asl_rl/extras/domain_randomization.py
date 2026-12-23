"""Per-episode domain randomization, for envs that use MJX

Each term is a uniformly random value, which typically modifies part of the MJX model.
"""

from dataclasses import dataclass
from typing import Any, Literal

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class DRTerm:
    """One randomized quantity"""

    low: float | tuple[float, ...]
    """Lower bound: a scalar, or one value per component of the sample"""
    high: float | tuple[float, ...]
    """Upper bound, likewise"""
    shape: tuple[int, ...] = ()
    """Shape of the sample. It is broadcast to the part of the field being modified, so
    () applies one shared value to all of it"""
    field: str | None = None
    """Field of the MJX model to modify, e.g. "geom_friction". None: only sample the
    value, and leave it to the env to use it (encoder bias, for instance)"""
    index: Any = ...
    """Which part of the field to modify, as in field[index]. Default: all of it"""
    operation: Literal["add", "scale", "set"] = "add"
    """How the sample modifies the nominal value: "add", "scale", or "set" (replace)"""

    def __post_init__(self):
        assert self.operation in ("add", "scale", "set"), self.operation


@dataclass(frozen=True)
class DomainRandomizer:
    terms: dict[str, DRTerm]
    """What to randomize, by name. Terms on the same field are applied in order"""

    def sample(self, key: jax.Array) -> dict[str, jax.Array]:
        """Sample one environment's DR parameters, by term name"""
        keys = jax.random.split(key, len(self.terms))
        return {
            name: jax.random.uniform(
                k, term.shape, minval=jnp.array(term.low), maxval=jnp.array(term.high)
            )
            for k, (name, term) in zip(keys, self.terms.items())
        }

    def randomize_model(self, model: Any, params: dict[str, jax.Array]) -> Any:
        """Return a copy of the MJX model with the sampled DR parameters applied"""
        fields = {}
        for name, term in self.terms.items():
            if term.field is None:
                continue
            value = fields.get(term.field, getattr(model, term.field))
            ref, sample = value.at[term.index], params[name]
            if term.operation == "add":
                value = ref.add(sample)
            elif term.operation == "scale":
                value = ref.multiply(sample)
            else:
                value = ref.set(sample)
            fields[term.field] = value
        return model.tree_replace(fields)
