# Cartpole

Cartpole is incredibly simple, but this gives a great introduction of how to work with `asl-rl`.

Currently, we support three different physics backends for cartpole, each selectable via the `--backend` flag:

- `jax` (default): Analytical dynamics model of cartpole in JAX
- `frax`: Fast robot kinematics and dynamics in JAX: see [StanfordASL/frax](https://github.com/StanfordASL/frax)
- `mjwarp`: MuJoCo MJX-Warp. Note: we focus on the Warp implementation exclusively, as this gives much better performance and simulation quality than the original JAX implementation

Note that for more complex robotics environments (i.e. not cartpole), you'll primarily want to use MJX-Warp. `jax` and `frax` really only work for cartpole because there is an analytical model of the dynamics (see: `jax`), and it can also be modeled as a pure kinematic tree with no contact dynamics (see: `frax`). 


## Training

```
python examples/cartpole/train.py
```
(Or, add the backend flag, e.g. `python examples/cartpole/train.py --backend mjwarp`)

On an RTX 4090, I'm getting the following steps/second (cartpole, 16384 envs), depending on the physics backend:

- `jax`: 31 million steps/second
- `frax`: 14 million steps/second
- `mjwarp`: 6 million steps/second

If you don't have a GPU, each of these will run on CPU, but much slower.

## Playback

To play the trained policy in an interactive MuJoCo viewer:
```
python examples/cartpole/play.py
```
(Or, add the backend flag, e.g. `python examples/cartpole/play.py --backend mjwarp`. You'll need to have already trained a policy with that backend.)
