# Humanoid whole-body motion tracking

This example reimplements [BeyondMimic](https://beyondmimic.github.io/), following the reference implementation in [MJLab](https://github.com/mujocolab/mjlab/tree/a982b2105607524dd5f3567e12ae6cbc325113de/src/mjlab/tasks/tracking). Check out these excellent resources for more info!

This code is also adapted from [amazon-far/safe_motion_tracking](https://github.com/amazon-far/safe_motion_tracking) (Apache-2.0). This repo was the first major project to use `asl-rl` for successful sim-to-real transfer on humanoids, including with added collision avoidance. Check out the code and paper to learn more!

*Safety-Conditioned Motion Tracking for Humanoid Robots:*

- Project webpage: https://amazon-far.github.io/safe_motion_tracking/
- arXiv: https://arxiv.org/abs/2612.03087
- Code: https://github.com/amazon-far/safe_motion_tracking


## Motion Retargeting

To get this example running, first you'll need a motion to track. LAFAN1 is a great place to get started, and my favorite of the dataset is `dance1_subject1` -- this motion provides a nice range of easy and hard segments, with hard-to-model contact modes, for good stress-testing of the method.

The LAFAN1 dataset is available [here](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) (CC BY-NC-ND 4.0). These motions are not retargeted to the G1, and to do this, I recommend using [frax](https://github.com/StanfordASL/frax). `frax` provides a few convenient scripts to retarget this full dataset in seconds on CPU:

```
git clone https://github.com/StanfordASL/frax
cd frax
# (activate your venv)
uv pip install -e ".[ik]"
python examples/ik/lafan1/download.py
python examples/ik/lafan1/retarget.py
```

The results will be stored in the `frax/data/lafan1_frax` folder. 

This `tracking` example can directly load these retargeted files from `frax`. Note that LAFAN1 is a 30 Hz motion, but our policy runs at 50 Hz, so on load, the motion is upsampled. Also on load, we compute the reference body poses and velocities with forward kinematics, which are needed for the tracking task.

## Training

To train, run the following (Remember to replace the `--motion-file` path with the actual path to your motion)

```
python examples/tracking/train.py --motion-file <YOUR_FRAX_DIRECTORY>/data/lafan1_frax/dance1_subject1.npz
```

You may also want to adjust the number of envs and GPUs you train with (if you have them available). For most of my work, I use `--num-envs 16384` and `--num-gpus 4`. These CLI args can be passed to the `train.py` call just as `--motion-file` was, i.e.

```
python examples/tracking/train.py --motion-file <YOUR_FRAX_DIRECTORY>/data/lafan1_frax/dance1_subject1.npz --num-envs <YOUR_NUM_ENVS> --num-gpus <YOUR_NUM_GPUS>
```

## SuperMimic (model-based training)

This example can also be trained with [SuperMimic](https://arxiv.org/abs/2610.28480), instead of PPO:

```
python examples/tracking/train.py --supermimic --motion-file <YOUR_FRAX_DIRECTORY>/data/lafan1_frax/dance1_subject1.npz --iterations 10000
```

SuperMimic fits a world model to the simulator's transitions as it trains, and trains the policy by backpropagating its return through short imagined rollouts of the world model (with a critic to bootstrap the value past the end of the rollout). Since the reward is a differentiable function of the predicted state, the policy gets an analytic gradient, rather than PPO's sampled one. On a single RTX 4090, with 4096 envs on `dance1_subject1`, it reaches PPO's 30-minute performance in about 5 minutes, and keeps improving from there:

| (deterministic policy, 2048 envs, no pushes) | Fall rate (per episode) | Body position error | Body orientation error |
|---|---|---|---|
| PPO, 5000 iterations (33 min) | 12.1% | 4.7 cm | 0.19 rad |
| SuperMimic, 3000 iterations (10 min) | 9.1% | 4.0 cm | 0.16 rad |
| SuperMimic, 10000 iterations (30 min) | 2.8% | 3.2 cm | 0.14 rad |

The algorithm lives in [`asl_rl/extras/supermimic.py`](../../asl_rl/extras/supermimic.py), with the world model in [`asl_rl/extras/world_model.py`](../../asl_rl/extras/world_model.py). The env only needs three extra (differentiable) methods: `model_snapshot` (what to keep of a state in the replay buffer), `model_observation` and `model_step` (the observation, reward and a smooth version of the termination, for a predicted state). Here, these reuse the same observation and reward code as `step`, on body poses from MuJoCo's own (JAX) forward kinematics of the predicted state, so the imagined task is the same as the simulated one.

A few notes:
- Random pushes are turned off with `--supermimic`, as the world model can't predict them. The policy is still fairly robust to them (a 3.8% fall rate with pushes after 10000 iterations, vs. 21% for PPO trained without pushes for 33 minutes)
- The policy is deterministic (with a little action noise when collecting data), and the checkpointed policy is an exponential moving average of the trained one. Checkpoints load with `load_policy` as usual, so `play.py` works unchanged
- See also the fast follow-ups to SuperMimic, [XMimic](https://github.com/nico-bohlinger/xmimic) and [MimicNow](https://github.com/wangyenjen/MimicNow), which this implementation borrows from

### Many clips

`--motion-file` also takes several clips, which are trained on together. [`lafan1_40_clips.txt`](lafan1_40_clips.txt) lists the 40 LAFAN1 clips (about 2.5 hours of motion) used as a benchmark by XMimic. With many clips, the policy also needs to see where the motion is going, so we add upcoming reference frames to the observations (and the actor is made wider):

```
python examples/tracking/train.py --supermimic --future-frames 10 --iterations 30000 \
    --motion-file $(sed "s|.*|<YOUR_FRAX_DIRECTORY>/data/lafan1_frax/&.npz|" examples/tracking/lafan1_40_clips.txt)
```

To evaluate, we play each clip in full from its first frame (4 times each, as the simulator isn't bit-deterministic), and count a clip as failed if any training termination triggers. On a single RTX 4090 (about 35 minutes per 10000 iterations):

| (deterministic policy, nominal sim) | Failed clips (of 40) | Body position error |
|---|---|---|
| 10000 iterations | 7.5 | 3.9 cm |
| 20000 iterations | 2.0 | 3.6 cm |
| 30000 iterations | 2.25 | 3.4 cm |
| 30000 iterations, second seed | 5.0 | 3.4 cm |

Across seeds, the hardest clips are `jumps1_subject2` and `sprint1_subject4`. With the training domain randomization, observation noise and pushes all turned on, 9-13 clips fail; most of this comes from the domain randomization (low foot friction and action delay).

To watch one clip, pass the same `--future-frames` to `play.py`, along with `--log-dir logs/40clips-supermimic`.
