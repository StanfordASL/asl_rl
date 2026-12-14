# Humanoid velocity-tracking locomotion

This example trains the Unitree G1 to walk on flat ground, following body-frame velocity commands (forward, sideways, and turning), as from a joystick. It follows the velocity task in [MJLab](https://github.com/mujocolab/mjlab/tree/main/src/mjlab/tasks/velocity), with the same rewards, observations, pushes, and domain randomization.

## Training

```
python examples/locomotion/train.py
```

As with the tracking example, you may want to adjust the number of envs and GPUs, e.g. `--num-envs 16384 --num-gpus 4`. On a single RTX 4090 with 4096 envs, this runs at ~320k steps/second, and the robot walks reliably within a few minutes of training.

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
