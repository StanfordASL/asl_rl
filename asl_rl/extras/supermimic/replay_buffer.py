from typing import NamedTuple

import jax
import jax.numpy as jnp

from asl_rl.extras.supermimic.env import ModelState


class ReplayBuffer(NamedTuple):
    """Ring buffer of transitions, with leading dims (buffer_size, num_envs)"""

    state: ModelState
    action: jax.Array
    done: jax.Array  # the episode ended with this transition
    index: jax.Array  # next write position
    count: jax.Array  # number of stored steps

    @classmethod
    def create(cls, size: int, num_envs: int, state: ModelState, action: jax.Array):
        # state and action: a single env's, as templates
        def empty(x):
            return jnp.zeros((size, num_envs, *x.shape), x.dtype)

        return cls(
            state=jax.tree.map(empty, state),
            action=empty(action),
            done=jnp.zeros((size, num_envs), bool),
            index=jnp.array(0, jnp.int32),
            count=jnp.array(0, jnp.int32),
        )

    def add(self, state: ModelState, action: jax.Array, done: jax.Array):
        def write(buf, x):
            return buf.at[self.index].set(x)

        size = self.done.shape[0]
        return ReplayBuffer(
            state=jax.tree.map(write, self.state, state),
            action=write(self.action, action),
            done=write(self.done, done),
            index=(self.index + 1) % size,
            count=jnp.minimum(self.count + 1, size),
        )

    def sample(self, key: jax.Array, batch_size: int, length: int):
        """Random windows of `length` consecutive steps of single envs, as leaves of
        shape (batch_size, length, ...). Each window's first transition is within an
        episode (later ones may cross into the next: see `done`)"""
        size, num_envs = self.done.shape
        time_key, env_key = jax.random.split(key)
        oldest = self.index - self.count
        start = jax.random.randint(time_key, (batch_size, 1), 0, self.count - length)
        envs = jax.random.randint(env_key, (batch_size, 1), 0, num_envs)
        # If an episode ends at the first step, start at the next one instead
        start += self.done[(oldest + start) % size, envs]
        times = (oldest + start + jnp.arange(length)) % size

        def take(x):
            return x[times, envs]

        return jax.tree.map(take, (self.state, self.action, self.done))
