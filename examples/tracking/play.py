"""Visualize a trained motion tracking policy in MuJoCo (CPU)"""

import os

# Configure flags for fast cpu inference (see: frax)
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["JAX_ENABLE_X64"] = "True"
os.environ["JAX_PLATFORMS"] = "cpu"

import argparse
import dataclasses
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import mujoco.viewer
import numpy as np

from asl_rl import latest_checkpoint, load_policy

import g1_constants as g1
from env import (
    TrackingConfig,
    actor_observation,
    anchor_orientation_6d,
    reference_state,
)
from motion import MotionLoader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-file", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, help="Default: latest in log dir")
    parser.add_argument("--log-dir", type=str, help="Default: logs/<motion>-tracking")
    parser.add_argument("--sim-dt", type=float, default=0.001)
    args = parser.parse_args()

    # Same defaults as train.py
    repo_dir = Path(__file__).parent.parent.parent
    log_dir = (
        args.log_dir or repo_dir / "logs" / f"{Path(args.motion_file).stem}-tracking"
    )
    checkpoint_path = args.checkpoint or latest_checkpoint(log_dir)
    policy, obs_dim = load_policy(checkpoint_path)
    print(f"Loaded policy from {checkpoint_path}")

    cfg = TrackingConfig(motion_file=args.motion_file, sim_dt=args.sim_dt)
    m = mujoco.MjModel.from_xml_path(str(g1.SCENE_XML))
    m.opt.timestep = cfg.sim_dt
    m.opt.iterations = cfg.solver_iterations
    m.opt.ls_iterations = cfg.solver_ls_iterations
    d = mujoco.MjData(m)
    n_substeps = round(cfg.ctrl_dt / cfg.sim_dt)

    default_pose = m.keyframe("home").qpos[7:]
    action_scale = np.array(g1.ACTION_SCALE)
    anchor_id = m.body(g1.ANCHOR_BODY).id
    gyro_adr = m.sensor(g1.GYRO_SENSOR).adr[0]
    body_ids = np.array([m.body(n).id for n in g1.TRACKED_BODY_NAMES])
    motion = MotionLoader(args.motion_file, body_ids - 1)

    # The deployed controller: the same actor observation the env builds,
    # minus the training noise
    @jax.jit
    def act(frame, anchor_quat, gyro, joint_pos, joint_vel, last_action):
        anchor_ori = anchor_orientation_6d(motion, frame, anchor_quat)
        obs = actor_observation(
            motion, frame, anchor_ori, gyro, joint_pos, joint_vel, last_action
        )
        assert obs.shape == (obs_dim,), "Obs layout doesn't match checkpoint"
        obs = jnp.clip(jnp.nan_to_num(obs), -cfg.obs_clip, cfg.obs_clip)
        return policy(obs.astype(jnp.float32))

    # Start exactly on the reference (RSI noise off)
    no_rsi = dataclasses.replace(
        cfg, rsi_pose=(0.0,) * 6, rsi_vel=(0.0,) * 6, rsi_joint_pos=0.0
    )
    lowers, uppers = m.jnt_range[1:].T

    def reset():
        qpos, qvel = reference_state(
            motion, 0, jax.random.key(0), no_rsi, lowers, uppers
        )
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:] = qpos, qvel
        mujoco.mj_forward(m, d)

    reset()
    step, last_action = 0, np.zeros(m.nu)
    with mujoco.viewer.launch_passive(m, d) as viewer:
        while viewer.is_running():
            step_start = time.time()
            frame = min(step, motion.time_step_total - 1)
            action = np.asarray(
                act(
                    frame,
                    d.xquat[anchor_id],
                    d.sensordata[gyro_adr : gyro_adr + 3],
                    d.qpos[7:] - default_pose,
                    d.qvel[6:],
                    last_action,
                )
            )
            d.ctrl[:] = default_pose + action * action_scale
            mujoco.mj_step(m, d, nstep=n_substeps)
            viewer.sync()
            step, last_action = step + 1, action

            if step >= motion.time_step_total - 1:
                reset()
                step, last_action = 0, np.zeros(m.nu)

            elapsed = time.time() - step_start
            if elapsed < cfg.ctrl_dt:
                time.sleep(cfg.ctrl_dt - elapsed)


if __name__ == "__main__":
    main()
