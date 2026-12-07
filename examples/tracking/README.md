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
python examples/tracking/train.py --motion-file <YOUR_FRAX_DIRECTORY>/data/lafan1_frax/dance1_subject1.npz --num-envs <YOUR_NUM_ENVS> --num_gpus <YOUR_NUM_GPUS>
```
