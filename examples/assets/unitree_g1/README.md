# Unitree G1 MuJoCo model

These assets are derived from the [mujoco_warp benchmarks](https://github.com/google-deepmind/mujoco_warp/tree/46d1c8017137cb63a709883b7de2ed5654b39b77/benchmarks/unitree_g1), which was also originally derived from [mjlab](https://github.com/mujocolab/mjlab/blob/a982b2105607524dd5f3567e12ae6cbc325113de/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml).

The mujoco_warp benchmarks notes the following changes from mjlab:

- option: timestep=0.005, iterations=10, ls_iterations=20, integrator=implicitfast, eulerdamp=disable
- armature: baked in per-joint from g1_constants.py motor specs
- actuators: per-actuator kp/kv/ctrlrange/forcerange from mjlab
- foot_capsule: condim=3, friction=0.6, priority=1 (from FULL_COLLISION)

I've made my own limited changes as well:

- Changed the actuator ordering to match the joint ordering
- Set the "home" keyframe to match the KNEES_BENT_KEYFRAME used by BeyondMimic
- Raised the solver iterations to iterations=20, ls_iterations=35 in `scene_flat.xml` -- otherwise, mjwarp throws a bunch of convergence warnings
