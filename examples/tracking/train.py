import argparse
import dataclasses
from pathlib import Path

from env import TrackingConfig, TrackingEnv

from asl_rl import MLP, OnPolicyRunner, PPOConfig
from asl_rl.extras.supermimic import SuperMimicConfig, SuperMimicRunner
from asl_rl.extras.world_model import WorldModel
from asl_rl.wandb_utils import Logger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-file", type=str, nargs="+", required=True)
    parser.add_argument(
        "--future-frames",
        type=int,
        default=0,
        help="Upcoming reference frames to observe",
    )
    parser.add_argument("--checkpoint", type=str, help="Resume from this checkpoint")
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--num-envs", type=int, default=4096, help="Total, all GPUs")
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-dir", type=str, help="Default: logs/<motion>-tracking")
    parser.add_argument(
        "--supermimic", action="store_true", help="Train through a world model"
    )
    args = parser.parse_args()

    files = args.motion_file
    motion_name = Path(files[0]).stem if len(files) == 1 else f"{len(files)}clips"
    if args.supermimic:
        return train_supermimic(args, motion_name)

    ppo_cfg = PPOConfig(
        num_envs=args.num_envs,
        num_steps_per_env=24,
        update_epochs=5,
        num_minibatches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        desired_kl=0.01,
        max_grad_norm=1.0,
        gamma=0.99,
        lam=0.95,
        clip_param=0.2,
        entropy_coef=0.005,
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        obs_normalization=True,
        save_interval=500,
        seed=args.seed,
        num_devices=args.num_gpus,
    )

    env_cfg = TrackingConfig(
        motion_files=tuple(args.motion_file), future_frames=args.future_frames
    )
    env = TrackingEnv(
        env_cfg, num_envs_per_device=ppo_cfg.num_envs // ppo_cfg.num_devices
    )

    actor = MLP(
        env.action_dim,
        hidden_dims=(512, 256, 128),
        activation="elu",
        output_init_scale=0.01,
    )
    critic = MLP(
        1,
        hidden_dims=(512, 256, 128),
        activation="elu",
        output_init_scale=1.0,
    )

    # We'll use wandb for this example, as training takes a while
    wandb_project = "asl-rl-tracking"
    run_name = f"{motion_name}-tracking"

    logger = Logger(
        project=wandb_project,
        name=run_name,
        config={
            "ppo": ppo_cfg,
            "actor": actor.to_dict(),
            "critic": critic.to_dict(),
            "env": env.cfg,
        },
    )
    repo_dir = Path(__file__).parent.parent.parent
    log_dir = args.log_dir or repo_dir / "logs" / run_name
    runner = OnPolicyRunner(env, ppo_cfg, actor, critic, log_dir=log_dir, logger=logger)
    if args.checkpoint:
        runner.load(args.checkpoint)
    runner.learn(args.iterations)
    logger.finish()


def train_supermimic(args, motion_name: str):
    cfg = SuperMimicConfig(
        num_envs=args.num_envs, seed=args.seed, num_devices=args.num_gpus
    )
    # Random pushes can't be predicted by the world model
    env_cfg = TrackingConfig(
        motion_files=tuple(args.motion_file),
        future_frames=args.future_frames,
        push_velocity=(0.0,) * 6,
    )
    env = TrackingEnv(env_cfg, num_envs_per_device=cfg.num_envs_per_device)
    # A wider actor for many clips
    hidden = (512, 256, 128) if len(args.motion_file) == 1 else (1024, 512, 256)
    actor = MLP(env.action_dim, hidden, "elu", output_init_scale=0.01)
    critic = MLP(1, (512, 256, 128), "elu", output_init_scale=1.0)
    world_model = WorldModel(env.action_dim, env_cfg.ctrl_dt, env.n_substeps)

    run_name = f"{motion_name}-supermimic"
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
