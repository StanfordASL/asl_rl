# Humanoid locomotion (velocity tracking)

This example trains a Unitree G1 to walk on flat or bumpy terrain, following a body-frame "joystick" velocity command (forward, sideways, and rotation). This is roughly based on the velocity task in [MJLab](https://github.com/mujocolab/mjlab/tree/a982b2105607524dd5f3567e12ae6cbc325113de/src/mjlab/tasks/velocity), with a few changes for a more natural/precise/symmetric gait and better sim-to-real deployment.

## Training

```
python examples/locomotion/train.py
```

As with the tracking example, you may want to adjust the number of envs and GPUs, e.g. `--num-envs 16384 --num-gpus 4`. Though, this policy trained just fine on a single 4090 GPU at around 305k steps/second, taking about 65 minutes total for 20k iterations

The actor and critic are exactly left-right symmetric, by tying their weights (see [`asl_rl/symmetry.py`](../../asl_rl/symmetry.py)). Compared with a symmetry loss (`--symmetry-loss`, which only encourages a symmetric policy), this reached a higher return sooner (81.5 rather than 75.2 after 5k iterations, and 86.7 rather than 83.3 after 20k), tracked the commands about as well (0.180 rather than 0.184 m/s linear and 0.085 rather than 0.091 rad/s yaw rate error, with no falls for either), turns equally in both directions, and trains about 7% faster. A policy that is exactly symmetric can't break the symmetry of a perfectly symmetric standing robot by itself, but in practice the sim does, and it starts walking normally

### Bumpy terrain

```
python examples/locomotion/train.py --terrain --log-dir logs/locomotion_terrain
```

This adds a heightfield of smoothed random bumps, with a slight ramp in bump height across the terrain for a range of sampled difficulties during training. This policy trains at about 165k steps/second on a 4090, taking about 2 hours total for 20k iterations.

### Motion prior (AMP)

```
python examples/locomotion/train.py --amp --motion-dir <RETARGETED_BONES_SEED_DIRECTORY> --metadata <BONES_SEED_DIRECTORY>/metadata/seed_metadata_v004.csv --log-dir logs/locomotion_amp
```

For a more natural gait, consider trying out an [adversarial motion prior](https://arxiv.org/abs/2104.02180). For this, you'll first need some retargeted locomotion reference data for the G1, which can be computed efficiently with [frax](https://github.com/StanfordASL/frax). BONES-SEED if a good source for the original (human) mocap reference data, and you can follow the [frax.ik guide](https://github.com/StanfordASL/frax/blob/main/docs/ik.md) for more details on how to download and retarget this data. 


## Playback

```
python examples/locomotion/play.py
```

This will load the latest checkpoint and play the policy in MuJoCo (CPU), with interactive keyboard control. 

You can also add the optional `--terrain` arg to evaluate the policy on our bumpy terrain, or use `--checkpoint` to specify a specific trained policy to use.
