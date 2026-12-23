# Humanoid velocity-tracking locomotion

This example trains the Unitree G1 to walk on flat or rough ground, following body-frame velocity commands (forward, sideways, and turning), as from a joystick. It is based on the velocity task in [MJLab](https://github.com/mujocolab/mjlab/tree/main/src/mjlab/tasks/velocity), with a few changes for a more natural gait and for hardware deployment:

- Foot air time and flat-foot (sole tilt) rewards, for longer, flat-footed steps (plus an optional soft landing penalty, off by default)
- Wider turning commands (up to ±1 rad/s), including some turn-in-place commands, plus a narrow yaw-rate tracking reward so that slow turns in place are not ignored
- The actor does not observe the base linear velocity, which is not reliably measured on hardware (the critic still does)
- Left-right symmetry is enforced with a mirror loss

## Training

```
python examples/locomotion/train.py
```

As with the tracking example, you may want to adjust the number of envs and GPUs, e.g. `--num-envs 16384 --num-gpus 4`. On a single RTX 4090 with 4096 envs, this runs at ~290k steps/second. The robot walks reliably within a few minutes of training, and the default 20k iterations takes about 70 minutes.

### Rough terrain

```
python examples/locomotion/train.py --terrain --log-dir logs/locomotion_terrain
```

This adds a 30 x 30 m heightfield of smoothed random bumps, generated in [terrain.py](terrain.py) (see `Terrain` for the size and roughness parameters). The bumps grow from flat ground on one side to 20 cm on the other, so the policy can first learn on easy ground (without this, it never learned to turn in place). Episodes end when a robot reaches the edge of the terrain. The policy is still blind: it feels the terrain only through its body. Training runs at ~165k steps/second, so the default 20k iterations takes about 2 hours. Play back with `play.py --terrain --log-dir logs/locomotion_terrain`.

### Motion prior (AMP)

```
python examples/locomotion/train.py --amp --motion-dir <RETARGETED_BONES_SEED_DIRECTORY> --metadata <BONES_SEED_DIRECTORY>/metadata/seed_metadata_v004.csv --log-dir logs/locomotion_amp
```

This adds an [adversarial motion prior](https://arxiv.org/abs/2104.02180): a discriminator learns to tell the policy's transitions apart from human motion, and the policy gets a style reward for fooling it. The style reward replaces the hand-designed posture, air time, and foot clearance rewards, and sideways commands are narrowed to ±0.5 m/s, since the motions have little fast sideways walking (see `AMPLocomotionConfig` in [env.py](env.py)).

The demos are about 45 minutes of standing, turning, walking, and jogging clips from [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed), retargeted to the G1 with [frax](https://github.com/StanfordASL/frax). The dataset requires agreeing to its license on Hugging Face: see the frax IK docs for how to download and retarget it. The clips are chosen at random from the content name patterns in [demos.py](demos.py), and mirrored copies are added to match the symmetry loss.

The main thing to tune is `reward_scale` in `AMPConfig`. Here, the style is weighted as much as the task rewards. With less, the policy trades style away once it tracks the commands, and `amp/style_reward` (from 0 to 1, logged separately from the task returns) climbs early and then slides toward 0. With more, the policy stands still for commands that the demos rarely cover, such as slow or sideways walking.

To use AMP in your own env, write a function that maps `(obs, next_obs)` to the discriminator's features, and pass an `AMP` from `asl_rl.extras.amp` (config, discriminator, demos, and this function) to the `OnPolicyRunner` as its `reward_module`. The demos are an array of the same features, with one row per transition.

## Playback

```
python examples/locomotion/play.py
```

This loads the latest checkpoint and runs the policy in MuJoCo on CPU. Drive the robot with the keyboard:

| Key | Command |
| --- | --- |
| Up / Down | Forward / backward velocity |
| Home / End | Left / right velocity |
| Left / Right | Turn left / right |
| Space | Stop |
| Backspace | Reset |
