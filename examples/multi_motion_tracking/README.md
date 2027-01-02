# Humanoid multi-motion tracking with SuperMimic

This example trains a single policy to track many motions at once, using [SuperMimic](https://arxiv.org/abs/2610.28480) rather than PPO. The task is SuperMimic's version of the BeyondMimic task from the [tracking example](../tracking/README.md). Check that out first, including for how to retarget the LAFAN1 motions with `frax`.

On top of the tracking example, this example adds:
- **Many clips**: the clips are concatenated, and each episode starts somewhere in one clip, and ends with it (or after 10 s)
- **SuperMimic's task** (as its `proprio` actor, appendix A of the paper):
  - The actor sees only its sensors (projected gravity, IMU angular velocity, joint positions and velocities, all noisy, and the last action), and a goal of 10 reference frames, 5 steps apart, from the one the next reward scores. Each goal frame holds the joint positions and velocities, the anchor position relative to the first goal frame, and the anchor orientation relative to the robot's (as a 6D rotation). The goal is noise-free. For teleoperation, where the reference has no future, `--teleop` gives the actor only the first goal frame (the critic still sees all 10); this tracked as well on BONES-SEED (1.75 rather than 1.78 cm after 10000 iterations), while giving neither of them the future did worse (2.05 cm). The actor sees only its latest sensor readings, as in SuperMimic's code (its paper uses the last 10; see below)
  - The critic sees the robot's state, the same goal relative to the robot's anchor, and the (normalized) domain randomization parameters, with a 256-128 MLP
  - A joint-limit penalty of -2 rather than -10, and no end-effector termination (it fails acrobatic motions whose hands or feet briefly lag the reference)
  - SuperMimic has no self-collision penalty (the policy is deterministic, so it can't exploit near-contacts to lower its action noise, the paper argues). We add a leg clearance cost (see below), as MimicNow and QMimic do, to keep the legs from knocking together on hardware
  - Foot friction from 0.3 to 1.2, as SuperMimic's. SuperMimic keeps each env's domain randomization for its lifetime (mjlab's startup events); we resample it every episode, which did as well (on LAFAN1 after 5000 iterations and on BONES-SEED after 20000, also when evaluated with domain randomization) and is simpler
- **Model-based training**: the env implements the extra methods needed by `asl_rl/extras/supermimic`
- **Pelvis anchor**: the reference is anchored to the pelvis rather than the torso (as in SuperMimic and XMimic). The pelvis is the root of the world model's state, and where the IMU is, so the anchor's reward and termination terms don't depend on the waist joints. In a short test, this gave slightly lower tracking errors (about 0.25 cm) and fewer failed clips early on
- **Left-right symmetry**: the env also gives the Mirrors (see [`asl_rl/symmetry.py`](../../asl_rl/symmetry.py)) of its observations, actions and sim parameters, so the actor, critic and world model can be kept exactly symmetric (see below)

## SuperMimic

SuperMimic fits a world model to the simulator's transitions as it trains, and trains the policy by backpropagating its return through short imagined rollouts of the world model (with a critic to bootstrap the value past the end of the rollout). Since the reward is a differentiable function of the predicted state, the policy gets an analytic gradient, rather than PPO's sampled one.

The algorithm lives in [`asl_rl/extras/supermimic`](../../asl_rl/extras/supermimic): the updates in `algorithm.py`, the training loop in `runner.py`, the world model in `world_model.py` and the replay buffer in `replay_buffer.py`. The env needs three extra methods (see `env.py` there), plus, for symmetric training, a `sim_params_mirror`: `model_state` (what to keep of a state in the replay buffer: `qpos`, `qvel`, the `sim_params` that the dynamics depend on, and anything else the task needs), `model_start` (the observation of a stored state, to start imagining from) and `model_step` (the next observation, reward and a smooth version of the termination, for the world model's predicted `qpos` and `qvel`, as `step` returns them). Here, these reuse the same observation and reward code as `step`, on body poses from MuJoCo's own (JAX) forward kinematics of the predicted state, so the imagined task is the same as the simulated one. Backpropagating through the imagined rollouts is the bulk of each iteration's time; each imagined step is checkpointed (`jax.checkpoint`, in `algorithm.imagine`), so that its intermediate values are recomputed in the backward pass rather than stored, which is much faster here.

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

To train on our recommended BONES-SEED clips (64,777 clips, 131 hours of motion: the originals of those used by MimicNow, whose mirrors the symmetric policy doesn't need), retargeted with `frax`, [`bones_seed_clips.py`](bones_seed_clips.py) lists them from MimicNow's clip numbers and BONES-SEED's extracted G1 clips (`@` reads the arguments from a file, as there are too many for the command line):

```
python examples/multi_motion_tracking/bones_seed_clips.py --bones-seed-dir <YOUR_BONES_SEED_DIRECTORY> \
    --frax-dir <YOUR_BONES_FRAX_DIRECTORY>
python examples/multi_motion_tracking/train.py --motion-files @bones_seed_clips.txt
```

This takes about 30 minutes for the default 10000 iterations on an RTX 4090. Trained this way without the 427 clips we hold out for evaluation (see below), it fails none of them.

To evaluate, we play each clip in full from its first frame (8 times each, as the simulator isn't bit-deterministic), and count a clip as failed if any training termination triggers. We also evaluate on 427 BONES-SEED clips that the policy never trains on (sampled across its categories, from the clips used by MimicNow, 4 times each), to see how well the policy generalizes to new motions. On a single RTX 4090, after 10000 iterations (measured with the torso anchor, a 2048-wide world model and float32 actor, which took 51 minutes; see below for the faster defaults):

| (deterministic policy, nominal sim) | Failed clips (of 40) | Body position error | Failed held-out clips (of 427) | Body position error |
|---|---|---|---|---|
| This example | 1.4 | 3.0 cm | 22.0 | 3.2 cm |
| Adam rather than Muon, no symmetry | 3.6 | 3.6 cm | | |
| Adam, no symmetry, 30000 iterations (133 min) | 0.9 | 3.2 cm | 33.8 | 3.3 cm |
| No symmetry | 3.0 | 3.1 cm | 24.3 | 3.5 cm |

(The failed clips vary by about ±1.5 of 40 between seeds and checkpoints, so smaller differences are noise.)

- **Muon**: the weight matrices of the actor, critic and world model are trained with [Muon](https://kellerjordan.github.io/posts/muon/) (`optax.contrib.muon`), as in XMimic, rather than Adam (measured here with Muon on the hidden layers of the actor and world model only; see below for all layers). This is the biggest single speedup: the return Adam reaches at about 27000 iterations, Muon reaches by about 5000. Using Muon only for the actor gives most of this, and trains about 12% faster
- **Symmetry**: with `symmetric=True`, the actor, critic and world model are kept exactly left-right equivariant (see [`asl_rl/symmetry.py`](../../asl_rl/symmetry.py)), as in XMimic: the weights are tied in mirrored pairs at initialization, the gradients are projected onto the tied weights, and the observation normalizers are symmetrized. This costs no training time, and learns faster early on (5 rather than 15 failed clips after 2000 iterations)
- **Clipping the state gradients**: XMimic also clips each imagined rollout's gradient at each step, to a multiple of the batch's RMS. On top of the above, this gave noticeably lower tracking errors (2.5 rather than 3.0 cm, and 2.7 rather than 3.2 cm on the held-out clips), but no fewer failures (24.5 of the held-out clips), so we left it out

**Faster training.** This example now trains at about 56000 env steps per second (5000 iterations in about 12 minutes), rather than 27500, with the same results. On 5000-iteration runs (evaluated every 500 iterations, 4 times per clip):

| At 3000 / 4000 / 5000 iterations | Failed clips (of 40) | Body position error | Env steps per second |
|---|---|---|---|
| This example (seed 43) | 1.5 / 2.8 / 1.0 | 3.1 / 2.9 / 2.9 cm | 56500 |
| 10% rather than 50% uniform start frames | 3.0 / 2.3 / 1.5 | 3.1 / 3.1 / 3.1 cm | 56500 |
| Fully uniform start frames | 4.0 / 5.5 / 3.8 | 3.0 / 2.8 / 2.7 cm | 56500 |
| 2048-wide world model, float32 actor and critic | 3.3 / 2.0 / 3.0 | 3.0 / 3.0 / 3.0 cm | 33400 |
| 1024-wide world model at the default learning rate (4e-4) | 7.8 / 5.8 / 6.8 | 3.1 / 3.1 / 3.4 cm | 49000 |

- **A smaller world model, with a higher learning rate (1e-3)**: a 1024-wide world model is 4 times cheaper than a 2048-wide one. At the default learning rate it learns too slowly, and falls behind; at 1e-3 it does as well (2e-3 was no better)
- **bfloat16 matmuls in the actor and critic** (`MLP(..., dtype="bfloat16")`, as the world model already does): about 10% faster, with the same results, also when the trained actor is run in float32
- **Checkpointing the imagined steps** (see above), and computing the kinematics of each predicted state once: about 18% faster
- **Half the start frames sampled uniformly** (`adaptive_uniform_ratio=0.5`, as XMimic), rather than 10%: higher returns and lower tracking errors, with about as few failures. Fully uniform sampling tracks best, but fails more clips
- **Leg clearance cost** (`w_leg_clearance=-2.5`, 0 turns it off; MimicNow's, in [QMimic](https://github.com/thomasbi1/qmimic)'s form): a penalty for the closest pair of left and right leg capsules, from 5 cm apart (or the reference's own gap, if smaller, so that motions with crossed legs aren't charged for the reference's pose). It's computed from the geom poses of MuJoCo's kinematics, so it's differentiable in the (predicted) state, and the imagined rewards include it. Without it, the legs touch on 0.30% of steps on the held-out BONES-SEED clips, against 0.02% of the reference frames; with it, on none. Tracking is the same after 20000 iterations on 4000 BONES-SEED clips (2 of 427 held-out clips failed, normalized return 0.959 rather than 0.960), and on LAFAN1 after 5000. It trains about 7% slower (and isn't computed at all with `w_leg_clearance=0`)
- Things that didn't work: 3 rather than 5 Newton-Schulz steps in Muon (6% faster, but worse tracking), and disabling self-collisions, as XMimic does on LAFAN1 (the world model predicts self-collisions poorly, and without them a 1024-wide world model does fine at the default learning rate, but the policy then fails 18 of 40 clips when they're simulated)

**Longer training.** Trained for 70000 iterations (171 minutes), this example tracks all 40 clips from about 20000 iterations (50 minutes) on, and its body position error levels off at about 2.3 cm by 40000. On the held-out clips, it fails 14 to 18 of 427 throughout (from 17 at 5000 iterations), with the body position error falling from 2.7 to about 2.3 cm: training longer on the same clips mostly improves precision, not generalization.

| (4 times per clip) | 5000 | 10000 | 20000 | 40000 | 70000 |
|---|---|---|---|---|---|
| Failed clips (of 40) | 0.5 | 0.5 | 0 | 0 | 0 |
| Body position error | 2.9 cm | 2.6 cm | 2.5 cm | 2.3 cm | 2.3 cm |
| Failed held-out clips (of 427) | 17.0 | 16.5 | 14.8 | 17.8 | 14.0 |
| Body position error, held-out | 2.7 cm | 2.5 cm | 2.5 cm | 2.3 cm | 2.4 cm |

**Training on BONES-SEED.** On 4000 BONES-SEED clips (8.2 hours of motion: originals only, as the policy is symmetric, sampled from those used by MimicNow, without the 427 held-out clips), the policy fails 7.0 of the held-out clips after 20000 iterations (51 minutes), and 4.0 after 70000 (181 minutes), with a body position error of 2.3 and 2.0 cm. It fails most of the long LAFAN1 clips (about 30 of 40, as one fall in 2 to 4.5 minutes fails a clip), mostly falling, jumping and fighting motions that BONES-SEED has few of.

With this many clips, the failure-driven sampling put about 9% of all episodes in a single 1 s bin. Capping each bin at 100 times its uniform probability (as XMimic limits the share of each motion), with the rest sampled uniformly, reached by 20000 iterations the tracking of 70000 iterations without the cap:

| After 20000 iterations (seed 43) | Failed held-out clips (of 427) | Return | Body position error | With pushes: failed, body position error |
|---|---|---|---|---|
| With the cap | 5.0 | 0.947 | 2.0 cm | 6.3, 2.4 cm |
| Without the cap | 7.0 | 0.931 | 2.3 cm | 8.3, 2.6 cm |

(With pushes: random base velocity changes of up to 0.5 m/s every 1 to 3 s, applied by the evaluation, as the env has none.)

A multiple of uniform, though, shrinks as a share of the starts as the clips grow: on 40000 clips (311000 bins), it let the hardest bins take only 0.03% of the failure-driven starts each, and the failing flips were started no more often than uniformly. The cap is now a share of the failure-driven starts (`adaptive_max_share=0.001`), the same on any dataset, and each clip is divided into its own bins, so that no bin spans two clips. On 40000 BONES-SEED clips (seed 43, 40000 iterations, 110 minutes):

| 4 times per clip | Failed held-out clips (of 427) | Body position error | Failed training clips (random 4000, 2 times) | Failed LAFAN1 clips (of 40) |
|---|---|---|---|---|
| Share cap, clip bins | 1.0 | 1.6 cm | 1.0 | 15.3 |
| 100 times uniform | 2.0 | 1.5 cm | 3.0 | 16.0 |

On LAFAN1 after 5000 iterations, it fails none of the 40 clips, as before, with a body position error of 2.4 rather than 2.5 cm (a share of 0.01 failed 0.25).

**Muon on all layers, a learning rate decay and shorter episodes.** Three changes, each a few lines, then made training both faster and more precise:
- **Muon on every weight matrix** (the input and output layers, and the critic, too), rather than only the hidden layers of the actor and world model: fewer failures from the middle of training on, and lower tracking errors
- **Linearly decaying the policy's learning rate to a tenth over the run** (`lr_decay_iterations`, set to the number of iterations by `train.py`, and `lr_final_ratio`): no effect until the learning rate is small, then fewer failures and lower tracking errors. (Under Adam, this didn't clearly help; see below)
- **Training episodes of 5 s (250 steps) rather than 10 s**: more episodes start, so the hard parts of the clips are visited more often, which mostly speeds up the middle of training. 150 steps (as XMimic) did about as well, with slightly higher tracking errors

On the 40 LAFAN1 clips, after 5000 iterations (failed clips averaged over the 2000-3000 and 4000-5000 checkpoints, 4 times per clip, seeds 43 and 44):

| | Failed clips (of 40), 2000-3000 | 4000-5000 | Return | Body position error |
|---|---|---|---|---|
| This example | 1.8 / 2.8 | 0.5 / 0.7 | 0.868 / 0.842 | 2.7 / 2.7 cm |
| Before these changes | 4.6 / 5.5 | 1.7 / 3.0 | 0.818 / 0.827 | 2.8 / 2.8 cm |
| Only the learning rate decay | 4.8 / 5.5 | 0.7 / 1.9 | 0.865 / 0.843 | 2.8 / 2.7 cm |
| Episodes of 150 steps | 2.5 / 2.0 | 1.3 / 1.3 | 0.866 / 0.863 | 2.8 / 2.7 cm |

And on BONES-SEED, after 20000 iterations (56 minutes, about 5% slower than before), these changes don't reduce the few held-out failures, but track more precisely, on the held-out clips, with pushes, and on the LAFAN1 clips (which the policy doesn't train on). After 5000 iterations, the tracking is as precise as it was after 20000:

| After 20000 iterations (seeds 43 and 44) | Failed held-out clips (of 427) | Return | Body position error | With pushes: failed, body position error | LAFAN1: failed (of 40), body position error |
|---|---|---|---|---|---|
| This example | 5.5 / 5.3 | 0.958 / 0.958 | 1.6 / 1.6 cm | 5.8 / 6.0, 2.2 / 2.2 cm | 25.3 / 27.0, 2.8 / 2.7 cm |
| Before these changes | 5.0 / 3.5 | 0.947 / 0.948 | 2.0 / 2.0 cm | 6.3 / 4.8, 2.4 / 2.4 cm | 28.0 / 28.0, 3.2 / 3.2 cm |

**SuperMimic's task.** The results above use BeyondMimic's task (its actor and critic observations, the end-effector termination, and episodes of 5 s). Switching to SuperMimic's task (see the top), with episodes of 10 s (5 and 10 s did about as well with its task), and counting a clip as failed only on SuperMimic's terminations (anchor height and tilt, as SuperMimic and XMimic evaluate), on the 40 LAFAN1 clips after 5000 iterations, and on BONES-SEED after 20000 (seeds 43 and 44):

| | LAFAN1: failed (of 40), body position error | BONES-SEED held-out: failed (of 427), body position error | With pushes | LAFAN1, trained on BONES-SEED |
|---|---|---|---|---|
| SuperMimic's task (this example) | 0.3 / 1.0, 2.5 / 2.5 cm | 2.0 / 2.3, 1.7 / 1.7 cm | 2.3 / 2.3, 2.3 / 2.3 cm | 23.3 / 20.5, 3.2 / 3.1 cm |
| BeyondMimic's task | 0 / 1.5, 2.7 / 2.7 cm | 4.3 / 3.5, 1.7 / 1.7 cm | 3.5 / 2.5, 2.3 / 2.2 cm | 21.3 / 23.8, 2.9 / 2.9 cm |
| 10 sensor frames (as SuperMimic's paper) | 0 / 0, 2.3 / 2.4 cm | 2.5 / 3.0, 2.3 / 2.4 cm | 2.3 / 2.8, 2.6 / 2.8 cm | 20.3 / 21.0, 3.1 / 3.3 cm |
| SuperMimic's return-based start sampler | 0.5 / 1.5, 2.6 / 2.6 cm | 2.0 / 3.0, 1.7 / 1.7 cm | 2.5 / 3.5, 2.3 / 2.3 cm | 23.8 / 22.0, 3.2 / 3.3 cm |

Training takes about 5% less time. Without the end-effector termination, though, the feet or hands drift more than 0.25 m from the reference (BeyondMimic's end-effector termination) in about 2.5 times as many held-out clips (13 rather than 5).

The observation history helps on LAFAN1, but on BONES-SEED its held-out error rises after about 10000 iterations (from 1.8 to 2.3 cm, in both seeds), while its training reward keeps rising, and it trains about 9% slower, so we removed it. SuperMimic's start sampler (bins of 1 s weighted by a softmax of their estimated returns, rather than by their failure rates) did about as well after 20000 iterations, but learned more slowly early on (3.3 / 7.0 failed held-out clips at 5000 iterations, rather than 2.0 / 2.5), so we keep BeyondMimic's. SuperMimic's feasibility filters for BONES-SEED (elevated support, ground penetration and floating feet) flag none of the held-out clips that fail here, which are mostly acrobatics, so we don't filter.

Earlier ablations, with Adam and no symmetry, at 30000 iterations (where noted, we also average the 26000, 28000 and 30000 checkpoints):

| | Failed clips (of 40) | Training time |
|---|---|---|
| 2048-1024-512-256 actor, 2048-wide world model | 0.9 (1.5 averaged over checkpoints) | 133 min |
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
- The env has no random pushes, as the world model can't predict them. Training with pushes (and leaving the pushed transitions out of the world model's training) didn't make a noticeable difference
- The policy is deterministic (with a little action noise when collecting data), and the checkpointed policy is an exponential moving average of the trained one. Checkpoints load with `load_policy` as usual
- See also the fast follow-ups to SuperMimic, [XMimic](https://github.com/nico-bohlinger/xmimic) and [MimicNow](https://github.com/wangyenjen/MimicNow), which this implementation borrows from
