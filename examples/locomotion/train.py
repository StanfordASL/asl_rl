import argparse
from pathlib import Path

from demos import load_demos
from env import AMPLocomotionConfig, LocomotionConfig, LocomotionEnv
from terrain import BumpyTerrain

from asl_rl import MLP, OnPolicyRunner, PPOConfig
from asl_rl.extras.amp import AMP, AMPConfig
from asl_rl.wandb_utils import Logger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=str, help="Resume from this checkpoint")
    parser.add_argument("--iterations", type=int, default=20000)
    parser.add_argument("--num-envs", type=int, default=4096, help="Total, all GPUs")
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-dir", type=str, help="Default: logs/locomotion")
    parser.add_argument("--terrain", action="store_true", help="Train on bumpy terrain")
    parser.add_argument("--amp", action="store_true", help="Train with a motion prior")
    parser.add_argument(
        "--symmetry-loss",
        action="store_true",
        help="Encourage symmetry with a loss, instead of exactly symmetric networks",
    )
    parser.add_argument(
        "--motion-dir", type=str, help="Retargeted BONES-SEED, for --amp"
    )
    parser.add_argument(
        "--metadata", type=str, help="BONES-SEED metadata CSV, for --amp"
    )
    args = parser.parse_args()
    if args.amp and (args.motion_dir is None or args.metadata is None):
        parser.error("--amp requires --motion-dir and --metadata")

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
        entropy_coef=0.01,
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        symmetry_loss_coef=1.0 if args.symmetry_loss else 0.0,
        symmetric=not args.symmetry_loss,
        obs_normalization=True,
        save_interval=500,
        seed=args.seed,
        num_devices=args.num_gpus,
    )

    config_cls = AMPLocomotionConfig if args.amp else LocomotionConfig
    env_cfg = config_cls(terrain=BumpyTerrain() if args.terrain else None)
    env = LocomotionEnv(env_cfg, num_envs_per_device=ppo_cfg.num_envs_per_device)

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

    amp = None
    if args.amp:
        amp = AMP(
            # Weighted as much as the task rewards, which sum to at most 6 (* dt)
            cfg=AMPConfig(reward_scale=6.0 * env_cfg.ctrl_dt),
            discriminator=MLP(
                1,
                hidden_dims=(512, 256),
                activation="elu",
                output_init_scale=1.0,
            ),
            demos=load_demos(args.motion_dir, args.metadata, env),
            observation_fn=env.amp_observation,
            # Human walking is not perfectly symmetric, but the policy should be
            mirror=env.amp_mirror,
        )

    # We'll use wandb for this example, as training takes a while
    logger = Logger(
        project="asl-rl-locomotion",
        name="locomotion",
        config={
            "ppo": ppo_cfg,
            "actor": actor.to_dict(),
            "critic": critic.to_dict(),
            "env": env.cfg,
            "amp": amp.cfg if amp is not None else None,
            "discriminator": (amp.discriminator.to_dict() if amp is not None else None),
        },
    )
    repo_dir = Path(__file__).parent.parent.parent
    log_dir = args.log_dir or repo_dir / "logs" / "locomotion"
    runner = OnPolicyRunner(
        env, ppo_cfg, actor, critic, log_dir=log_dir, logger=logger, learned_reward=amp
    )
    if args.checkpoint:
        runner.load(args.checkpoint)
    runner.learn(args.iterations)
    logger.finish()


if __name__ == "__main__":
    main()
