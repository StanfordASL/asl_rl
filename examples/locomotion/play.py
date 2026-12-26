"""Drive a trained locomotion policy with the keyboard in MuJoCo (CPU)

Controls (letter keys are taken by the viewer, so we use these instead):
    Up / Down     forward / backward velocity
    Home / End    left / right velocity
    Left / Right  turn left / right
    Space         stop
    Backspace     reset
"""

import os

# Configure flags for fast cpu inference (see: frax)
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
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
from env import ActorObs, LocomotionConfig, load_model, projected_gravity
from terrain import BumpyTerrain

from asl_rl import latest_checkpoint, load_policy

# GLFW key code -> (command index, increment)
KEYMAP = {
    265: (0, 0.2),  # Up
    264: (0, -0.2),  # Down
    268: (1, 0.2),  # Home
    269: (1, -0.2),  # End
    263: (2, 0.1),  # Left
    262: (2, -0.1),  # Right
}
KEY_SPACE, KEY_BACKSPACE = 32, 259


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=str, help="Default: latest in log dir")
    parser.add_argument("--log-dir", type=str, help="Default: logs/locomotion")
    parser.add_argument("--terrain", action="store_true", help="Play on bumpy terrain")
    args = parser.parse_args()

    repo_dir = Path(__file__).parent.parent.parent
    log_dir = args.log_dir or repo_dir / "logs" / "locomotion"
    checkpoint_path = args.checkpoint or latest_checkpoint(log_dir)
    policy = load_policy(checkpoint_path)
    print(f"Loaded policy from {checkpoint_path}")

    cfg = LocomotionConfig(terrain=BumpyTerrain() if args.terrain else None)
    m = load_model(cfg.sim_dt, cfg.terrain)
    d = mujoco.MjData(m)
    n_substeps = round(cfg.ctrl_dt / cfg.sim_dt)

    default_pose = m.keyframe("home").qpos[7:]
    action_scale = np.array(g1.ACTION_SCALE)
    gyro_adr = m.sensor(g1.GYRO_SENSOR).adr[0]

    @jax.jit
    def act(ang_vel, quat, joint_pos, joint_vel, last_action, command):
        obs = jnp.concatenate(
            ActorObs(
                base_ang_vel=ang_vel,
                projected_gravity=projected_gravity(quat),
                joint_pos=joint_pos,
                joint_vel=joint_vel,
                last_action=last_action,
                command=command,
            )
        )
        obs = jnp.clip(jnp.nan_to_num(obs), -cfg.obs_clip, cfg.obs_clip)
        return policy(obs.astype(jnp.float32))

    command = np.zeros(3)
    reset_requested = True

    def key_callback(keycode):
        nonlocal reset_requested
        if keycode in KEYMAP:
            i, delta = KEYMAP[keycode]
            command[i] += delta
        elif keycode == KEY_SPACE:
            command[:] = 0.0
        elif keycode == KEY_BACKSPACE:
            reset_requested = True
        print(
            f"Command: vx={command[0]:+.1f}  vy={command[1]:+.1f}  wz={command[2]:+.1f}"
        )

    print(__doc__)
    with mujoco.viewer.launch_passive(m, d, key_callback=key_callback) as viewer:
        while viewer.is_running():
            step_start = time.time()
            if reset_requested:
                mujoco.mj_resetDataKeyframe(m, d, m.keyframe("home").id)
                if cfg.terrain is not None:  # Start on top of the terrain
                    d.qpos[2] += float(cfg.terrain.height_at(jnp.zeros(2)))
                mujoco.mj_forward(m, d)
                last_action, reset_requested = np.zeros(m.nu), False

            action = np.asarray(
                act(
                    d.sensordata[gyro_adr : gyro_adr + 3],
                    d.qpos[3:7],
                    d.qpos[7:] - default_pose,
                    d.qvel[6:],
                    last_action,
                    command,
                )
            )
            d.ctrl[:] = default_pose + action * action_scale
            mujoco.mj_step(m, d, nstep=n_substeps)
            viewer.sync()
            last_action = action

            elapsed = time.time() - step_start
            if elapsed < cfg.ctrl_dt:
                time.sleep(cfg.ctrl_dt - elapsed)


if __name__ == "__main__":
    main()
