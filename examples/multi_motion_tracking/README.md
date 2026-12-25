# Humanoid multi-motion tracking with SuperMimic

This example trains a single policy to track many motions at once, using [SuperMimic](https://arxiv.org/abs/2610.28480) rather than PPO. The task itself (rewards, terminations, domain randomization, adaptive sampling) is the BeyondMimic task from the [tracking example](../tracking/README.md). Check that out first, including for how to retarget the LAFAN1 motions with `frax`.

On top of the tracking example, this example adds:
- **Many clips**: the clips are concatenated, and each episode starts somewhere in one clip, and ends with it
- **Upcoming reference frames**: the next 10 reference frames (anchor pose relative to the current reference heading, and joint positions) are added to the observations, so the policy knows which way the motion is going
- **Model-based training**: the env implements the extra methods needed by `asl_rl/extras/supermimic.py`

## SuperMimic

SuperMimic fits a world model to the simulator's transitions as it trains, and trains the policy by backpropagating its return through short imagined rollouts of the world model (with a critic to bootstrap the value past the end of the rollout). Since the reward is a differentiable function of the predicted state, the policy gets an analytic gradient, rather than PPO's sampled one.

The algorithm lives in [`asl_rl/extras/supermimic.py`](../../asl_rl/extras/supermimic.py), with the world model in [`asl_rl/extras/world_model.py`](../../asl_rl/extras/world_model.py). The env only needs three extra (differentiable) methods: `model_snapshot` (what to keep of a state in the replay buffer), `model_observation` and `model_step` (the observation, reward and a smooth version of the termination, for a predicted state). Here, these reuse the same observation and reward code as `step`, on body poses from MuJoCo's own (JAX) forward kinematics of the predicted state, so the imagined task is the same as the simulated one.

On a single clip, SuperMimic is much faster than PPO. On a single RTX 4090, with 4096 envs on `dance1_subject1` (measured with no upcoming reference frames, and the tracking example's 512-256-128 actor):

| (deterministic policy, 2048 envs, no pushes) | Fall rate (per episode) | Body position error | Body orientation error |
|---|---|---|---|
| PPO, 5000 iterations (33 min) | 12.1% | 4.7 cm | 0.19 rad |
| SuperMimic, 3000 iterations (10 min) | 9.1% | 4.0 cm | 0.16 rad |
| SuperMimic, 10000 iterations (30 min) | 2.8% | 3.2 cm | 0.14 rad |

## Training

[`lafan1_40_clips.txt`](lafan1_40_clips.txt) lists the 40 LAFAN1 clips (about 2.5 hours of motion) used as a benchmark by XMimic. To train on these:

```
python examples/multi_motion_tracking/train.py --motion-files \
    $(sed "s|.*|<YOUR_FRAX_DIRECTORY>/data/lafan1_frax/&.npz|" examples/multi_motion_tracking/lafan1_40_clips.txt)
```

To evaluate, we play each clip in full from its first frame (4 times each, as the simulator isn't bit-deterministic), and count a clip as failed if any training termination triggers. On a single RTX 4090 (about 35 minutes per 10000 iterations):

| (deterministic policy, nominal sim) | Failed clips (of 40) | Body position error |
|---|---|---|
| 10000 iterations | 7.5 | 3.9 cm |
| 20000 iterations | 2.0 | 3.6 cm |
| 30000 iterations | 2.25 | 3.4 cm |
| 30000 iterations, second seed | 5.0 | 3.4 cm |

Across seeds, the hardest clips are `jumps1_subject2` and `sprint1_subject4`. With the training domain randomization, observation noise and pushes all turned on, 9-13 clips fail; most of this comes from the domain randomization (low foot friction and action delay).

To watch the policy on one of the clips:

```
python examples/multi_motion_tracking/play.py --motion-file <YOUR_FRAX_DIRECTORY>/data/lafan1_frax/dance1_subject1.npz
```

A few notes:
- Random pushes are off by default, as the world model can't predict them. The policy is still fairly robust to them: on the 40 clips, 4-11 fail with pushes, depending on the seed. Training with pushes (and leaving the pushed transitions out of the world model's training) didn't make a noticeable difference
- The policy is deterministic (with a little action noise when collecting data), and the checkpointed policy is an exponential moving average of the trained one. Checkpoints load with `load_policy` as usual
- See also the fast follow-ups to SuperMimic, [XMimic](https://github.com/nico-bohlinger/xmimic) and [MimicNow](https://github.com/wangyenjen/MimicNow), which this implementation borrows from
