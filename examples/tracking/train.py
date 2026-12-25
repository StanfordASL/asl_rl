import argparse
from pathlib import Path

from env import TrackingConfig, TrackingEnv

from asl_rl import MLP, OnPolicyRunner, PPOConfig
from asl_rl.wandb_utils import Logger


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

    motion_name = Path(args.motion_file).stem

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

    env_cfg = TrackingConfig(motion_file=args.motion_file)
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


if __name__ == "__main__":
    main()
