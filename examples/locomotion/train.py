import argparse
from pathlib import Path

from demos import WALKING_CLIPS, bones_clips, load_demos, load_motions
from env import AMPLocomotionConfig, LocomotionConfig, LocomotionEnv, load_model
from terrain import Terrain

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
    parser.add_argument("--terrain", action="store_true", help="Train on rough terrain")
    parser.add_argument("--amp", action="store_true", help="Train with a motion prior")
    parser.add_argument(
        "--motion-dir",
        type=str,
        help="Retargeted LAFAN1 or BONES-SEED motions, for --amp",
    )
    parser.add_argument(
        "--bones-metadata",
        type=str,
        help="BONES-SEED metadata CSV, if --motion-dir is retargeted BONES-SEED",
    )
    args = parser.parse_args()
    if args.amp and args.motion_dir is None:
        parser.error("--amp requires --motion-dir")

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
        symmetry_loss_coef=1.0,
        obs_normalization=True,
        save_interval=500,
        seed=args.seed,
        num_devices=args.num_gpus,
    )

    config_cls = AMPLocomotionConfig if args.amp else LocomotionConfig
    env_cfg = config_cls(terrain=Terrain() if args.terrain else None)
    motions = None
    if args.amp:
        clips = (
            bones_clips(args.bones_metadata) if args.bones_metadata else WALKING_CLIPS
        )
        model = load_model(env_cfg.sim_dt)
        motions = load_motions(args.motion_dir, clips, model, env_cfg.ctrl_dt)
    env = LocomotionEnv(
        env_cfg, num_envs_per_device=ppo_cfg.num_envs_per_device, motions=motions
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

    amp = None
    if args.amp:
        amp = AMP(
            cfg=AMPConfig(
                # Weighted like the env's rewards (scaled by the timestep), and as
                # much as the task rewards, which sum to at most 6 per step. With
                # less, the policy trades style away once it tracks the commands
                reward_scale=6.0 * env_cfg.ctrl_dt,
                num_updates=2,
            ),
            discriminator=MLP(
                1,
                hidden_dims=(512, 256),
                activation="elu",
                output_init_scale=1.0,
            ),
            demos=load_demos(motions, env),
            observation_fn=env.amp_observation,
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
        env, ppo_cfg, actor, critic, log_dir=log_dir, logger=logger, reward_module=amp
    )
    if args.checkpoint:
        runner.load(args.checkpoint)
    runner.learn(args.iterations)
    logger.finish()


if __name__ == "__main__":
    main()
