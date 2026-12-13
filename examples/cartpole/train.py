import argparse
from pathlib import Path

from asl_rl import MLP, OnPolicyRunner, PPOConfig


def make_env(backend, swing_up):
    # Import lazily so each backend only needs its own physics dependency
    if backend == "jax":
        from env import CartpoleEnv

        return CartpoleEnv(swing_up)
    if backend == "frax":
        from frax_env import FraxCartpoleEnv

        return FraxCartpoleEnv(swing_up)
    from mjwarp_env import MJWarpCartpoleEnv

    return MJWarpCartpoleEnv(swing_up)


def main():
    parser = argparse.ArgumentParser(description="Train PPO on Cartpole.")
    parser.add_argument("--backend", choices=["jax", "frax", "mjwarp"], default="jax")
    parser.add_argument("--swing-up", action="store_true", help="Start hanging down")
    args = parser.parse_args()

    ppo_cfg = PPOConfig(
        num_envs=1024,
        num_steps_per_env=32,
        update_epochs=4,
        num_minibatches=4,
        learning_rate=5e-4,
        gamma=0.95,
        lam=0.95,
        clip_param=0.2,
        entropy_coef=0.01,
        value_loss_coef=1.0,
        max_grad_norm=0.5,
        use_clipped_value_loss=True,
        obs_normalization=False,
        save_interval=50,
        seed=42,
        log_interval=10,
    )

    env = make_env(args.backend, args.swing_up)
    task = "cartpole_swingup" if args.swing_up else "cartpole"

    actor = MLP(
        env.action_dim,
        hidden_dims=(64, 64),
        activation="elu",
        output_init_scale=0.01,
    )
    critic = MLP(
        1,
        hidden_dims=(64, 64),
        activation="elu",
        output_init_scale=1.0,
    )

    repo_dir = Path(__file__).parent.parent.parent
    log_dir = repo_dir / "logs" / f"{task}_{args.backend}"
    runner = OnPolicyRunner(env, ppo_cfg, actor, critic, log_dir=log_dir)

    num_iterations = 250
    print(f"Starting training for {num_iterations} iterations...")
    runner.learn(num_iterations)
    print("Training finished!")


if __name__ == "__main__":
    main()
