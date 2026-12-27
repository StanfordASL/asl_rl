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

To evaluate, we play each clip in full from its first frame (8 times each, as the simulator isn't bit-deterministic), and count a clip as failed if any training termination triggers. On a single RTX 4090 (about 45 minutes per 10000 iterations):

| (deterministic policy, nominal sim) | Failed clips (of 40) | Body position error |
|---|---|---|
| 10000 iterations | 3.6 | 3.6 cm |
| 20000 iterations | 4.0 | 3.3 cm |
| 30000 iterations | 0.9 | 3.2 cm |

At 30000 iterations, with the training domain randomization turned on, about 3.5 clips fail, and with random pushes (see below), 4-5.

Ablations at 30000 iterations (the failed clips vary by about ±1.5 between seeds and checkpoints, so smaller differences are noise; where noted, we also average the 26000, 28000 and 30000 checkpoints):

| | Failed clips (of 40) | Training time |
|---|---|---|
| This example | 0.9 (1.5 averaged over checkpoints) | 133 min |
| 1024-512-256 actor | 1.1 (2 seeds; 1.9 averaged over checkpoints) | 121 min |
| 1024-wide world model | 2.6 (3 seeds) | 91 min |
| 512-wide world model | 5.4 | 82 min |
| Imagined rollouts of 16 steps, rather than 32 | 6.3 | 58 min |
| 512-256-128 actor | 4.4 | 87 min |
| Uniform rather than adaptive sampling | 3.0 (2 seeds) | 92 min |
| Without the end-effector termination | 3.1, vs 1.5 for the 1024-wide world model (counting falls only) | 91 min |
| Linearly decaying the policy's learning rate to a tenth | 1.4 (1.3 averaged over checkpoints) | 132 min |

(The ablations from the 1024-wide world model down use a 1024-512-256 actor, and all but the world model's width use the 1024-wide world model. With uniform sampling, the same few hard clips fail every time. A cosine learning rate decay didn't clearly help either, with either actor.)

To watch the policy on one of the clips:

```
python examples/multi_motion_tracking/play.py --motion-file <YOUR_FRAX_DIRECTORY>/data/lafan1_frax/dance1_subject1.npz
```

A few notes:
- Random pushes are off by default, as the world model can't predict them. Training with pushes (and leaving the pushed transitions out of the world model's training) didn't make a noticeable difference
- The policy is deterministic (with a little action noise when collecting data), and the checkpointed policy is an exponential moving average of the trained one. Checkpoints load with `load_policy` as usual
- See also the fast follow-ups to SuperMimic, [XMimic](https://github.com/nico-bohlinger/xmimic) and [MimicNow](https://github.com/wangyenjen/MimicNow), which this implementation borrows from
