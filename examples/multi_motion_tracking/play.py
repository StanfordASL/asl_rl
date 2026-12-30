"""Visualize a trained multi-motion tracking policy on one clip in MuJoCo (CPU)"""

import os

# Configure flags for fast cpu inference (see: frax)
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["JAX_ENABLE_X64"] = "True"
os.environ["JAX_PLATFORMS"] = "cpu"

import argparse
import time
from pathlib import Path

import g1_constants as g1
import jax
import jax.numpy as jnp
import mujoco
import mujoco.viewer
import numpy as np
from env import TrackingConfig, actor_observation, reference_state, sensor_observation

from asl_rl import latest_checkpoint, load_policy
from asl_rl.extras.motion import Motion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-file", type=str, required=True, help="Clip to play")
    parser.add_argument("--checkpoint", type=str, help="Default: latest in log dir")
    parser.add_argument("--log-dir", type=str, default="logs/40clips-supermimic")
    parser.add_argument("--sim-dt", type=float, default=0.001)
    args = parser.parse_args()

    repo_dir = Path(__file__).parent.parent.parent
    log_dir = repo_dir / args.log_dir
    checkpoint_path = args.checkpoint or latest_checkpoint(log_dir)
    policy = load_policy(checkpoint_path)
    print(f"Loaded policy from {checkpoint_path}")

    cfg = TrackingConfig(motion_files=(args.motion_file,), sim_dt=args.sim_dt)
    m = mujoco.MjModel.from_xml_path(str(g1.SCENE_XML))
    m.opt.timestep = cfg.sim_dt
    d = mujoco.MjData(m)
    n_substeps = round(cfg.ctrl_dt / cfg.sim_dt)

    default_pose = m.keyframe("home").qpos[7:]
    action_scale = np.array(g1.ACTION_SCALE)
    anchor_id = m.body(g1.ANCHOR_BODY).id
    gyro_adr = m.sensor(g1.GYRO_SENSOR).adr[0]
    body_ids = np.array([m.body(n).id for n in g1.TRACKED_BODY_NAMES])
    motion = Motion.load(args.motion_file, m, body_ids)
    clip_end = jnp.full(motion.num_frames, motion.num_frames - 1)

    @jax.jit
    def act(frame, sensors, anchor_quat):
        # sensors: the last history_length sensor frames, oldest first
        obs = actor_observation(motion, clip_end, frame, cfg, anchor_quat, sensors)
        obs = jnp.clip(jnp.nan_to_num(obs), -cfg.obs_clip, cfg.obs_clip)
        return policy(obs.astype(jnp.float32))

    def read_sensors(last_action):
        return sensor_observation(
            d.xquat[anchor_id],
            d.sensordata[gyro_adr : gyro_adr + 3],
            d.qpos[7:] - default_pose,
            d.qvel[6:],
            last_action,
        )

    lowers, uppers = m.jnt_range[1:].T

    def reset():
        qpos, qvel = reference_state(motion[0], cfg, lowers, uppers)
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:] = qpos, qvel
        mujoco.mj_forward(m, d)

    reset()
    step, last_action = 0, np.zeros(m.nu)
    sensors = jnp.tile(read_sensors(last_action), (cfg.history_length, 1))
    with mujoco.viewer.launch_passive(m, d) as viewer:
        while viewer.is_running():
            step_start = time.time()
            frame = min(step, motion.num_frames - 1)
            action = np.asarray(act(frame, sensors, d.xquat[anchor_id]))
            d.ctrl[:] = default_pose + action * action_scale
            mujoco.mj_step(m, d, nstep=n_substeps)
            viewer.sync()
            step, last_action = step + 1, action
            sensors = jnp.concatenate([sensors[1:], read_sensors(action)[None]])

            if step >= motion.num_frames - 1:
                reset()
                step, last_action = 0, np.zeros(m.nu)
                sensors = jnp.tile(read_sensors(last_action), (cfg.history_length, 1))

            elapsed = time.time() - step_start
            if elapsed < cfg.ctrl_dt:
                time.sleep(cfg.ctrl_dt - elapsed)


if __name__ == "__main__":
    main()
