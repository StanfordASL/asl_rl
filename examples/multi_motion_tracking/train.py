"""Train a motion tracking policy on many clips with SuperMimic"""

import argparse
import dataclasses
import os
from pathlib import Path

# JAX preallocates 75% of GPU memory by default, which isn't enough for the large actor
# with 4096 envs on a 24 GB GPU. 95% leaves too little for MuJoCo Warp next to a desktop
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9")

from env import TrackingConfig, TrackingEnv

from asl_rl import MLP
from asl_rl.extras.supermimic import SuperMimicConfig, SuperMimicRunner, WorldModel
from asl_rl.wandb_utils import Logger


def main():
    # fromfile_prefix_chars: "@file" reads arguments (e.g. motion files) from file, one per line
    parser = argparse.ArgumentParser(description=__doc__, fromfile_prefix_chars="@")
    parser.add_argument("--motion-files", type=str, nargs="+", required=True)
    parser.add_argument("--checkpoint", type=str, help="Resume from this checkpoint")
    # Can increase iterations to improve tracking precision
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--num-envs", type=int, default=4096, help="Total, all GPUs")
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-dir", type=str, help="Default: logs/<n>clips-supermimic")
    parser.add_argument(
        "--teleop", action="store_true", help="The actor sees no future reference"
    )
    args = parser.parse_args()

    cfg = SuperMimicConfig(
        num_envs=args.num_envs,
        seed=args.seed,
        num_devices=args.num_gpus,
        # Decaying the policy's learning rate over the run tracks more precisely
        lr_decay_iterations=args.iterations,
    )
    env_cfg = TrackingConfig(motion_files=tuple(args.motion_files), teleop=args.teleop)
    env = TrackingEnv(env_cfg, num_envs_per_device=cfg.num_envs_per_device)
    # The actor is wider than the single-clip default: slower, but fewer failed clips
    # at convergence. bfloat16 matmuls (as the world model's) are about 10% faster
    actor = MLP(
        env.action_dim,
        hidden_dims=(2048, 1024, 512, 256),
        activation="elu",
        output_init_scale=0.01,
        dtype="bfloat16",
    )
    critic = MLP(
        1,
        hidden_dims=(256, 128),
        activation="elu",
        output_init_scale=1.0,
        dtype="bfloat16",
    )
    world_model = WorldModel(env.action_dim, env_cfg.ctrl_dt, env.n_substeps)

    # We'll use wandb for this example, as training takes a while
    run_name = f"{len(args.motion_files)}clips-supermimic"
    logger = Logger(
        project="asl-rl-tracking",
        name=run_name,
        config={
            "supermimic": cfg,
            "actor": actor.to_dict(),
            "critic": critic.to_dict(),
            "world_model": dataclasses.asdict(world_model),
            "env": env.cfg,
        },
    )
    repo_dir = Path(__file__).parent.parent.parent
    log_dir = args.log_dir or repo_dir / "logs" / run_name
    runner = SuperMimicRunner(
        env, cfg, actor, critic, world_model, log_dir=log_dir, logger=logger
    )
    if args.checkpoint:
        runner.load(args.checkpoint)
    runner.learn(args.iterations)
    logger.finish()


if __name__ == "__main__":
    main()
