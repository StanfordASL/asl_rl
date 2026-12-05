import argparse
from pathlib import Path

from env import TrackingConfig, TrackingEnv

from asl_rl import ActorCritic, OnPolicyRunner, PPOConfig
from asl_rl.wandb_utils import Logger


def get_config(num_envs: int, num_gpus: int, seed: int) -> PPOConfig:
    return PPOConfig(
        num_envs=num_envs,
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
        seed=seed,
        num_devices=num_gpus,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-file", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, help="Resume from this checkpoint")
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--num-envs", type=int, default=4096, help="Total, all GPUs")
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-dir", type=str, help="Default: logs/<motion>-tracking")
    args = parser.parse_args()

    env = TrackingEnv(
        TrackingConfig(
            motion_file=args.motion_file,
            num_envs=args.num_envs // args.num_gpus,
        )
    )
    motion_name = Path(args.motion_file).stem

    cfg = get_config(args.num_envs, args.num_gpus, args.seed)
    network = ActorCritic(
        action_dim=env.action_dim,
        actor_hidden_dims=(512, 256, 128),
        critic_hidden_dims=(512, 256, 128),
        activation="elu",
        init_std=1.0,
    )

    # We'll use wandb for this example, as training takes a while
    wandb_project = "asl-rl-tracking"
    run_name = f"{motion_name}-tracking"

    logger = Logger(
        project=wandb_project,
        name=run_name,
        config={"ppo": cfg, "network": network.to_dict(), "env": env.cfg},
    )
    repo_dir = Path(__file__).parent.parent.parent
    log_dir = args.log_dir or repo_dir / "logs" / run_name
    runner = OnPolicyRunner(env, cfg, network, log_dir=log_dir, logger=logger)
    if args.checkpoint:
        runner.load(args.checkpoint)
    runner.learn(args.iterations)
    logger.finish()


if __name__ == "__main__":
    main()
