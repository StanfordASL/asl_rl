# Humanoid whole-body motion tracking

This example reimplements [BeyondMimic](https://beyondmimic.github.io/), following the reference implementation in [MJLab](https://github.com/mujocolab/mjlab/tree/a982b2105607524dd5f3567e12ae6cbc325113de/src/mjlab/tasks/tracking). Check out these excellent resources for more info!

This code is also adapted from [amazon-far/safe_motion_tracking](https://github.com/amazon-far/safe_motion_tracking) (Apache-2.0). This repo was the first major project to use `asl-rl` for successful sim-to-real transfer on humanoids, including with added collision avoidance. Check out the code and paper to learn more!

*Safety-Conditioned Motion Tracking for Humanoid Robots:*

- Project webpage: https://amazon-far.github.io/safe_motion_tracking/
- arXiv: https://arxiv.org/abs/2612.03087
- Code: https://github.com/amazon-far/safe_motion_tracking


## Tips

To get this example running, first you'll need a motion to track.

### Motion retargeting

First, you'll need to have a motion you're interested in tracking. LAFAN1 is a great place to get started, and my favorite of the dataset is `dance1_subject1` -- this motion provides a nice range of easy and hard segments, with hard-to-model contact modes, for good stress-testing of the method.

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

Note that LAFAN1 is a 30 Hz motion, but since our policy will run at 50 Hz, we'll upsample it. We have a helper script in this repo that will convert the `frax` format to the BeyondMimic MJLab format and store it in a `motions` folder:

```
# Remember to replace this with the actual path to your frax folder
python examples/tracking/convert_frax_motion.py path/to/frax/data/lafan1_frax/dance1_subject1.npz motions/dance1_subject1.npz
```
