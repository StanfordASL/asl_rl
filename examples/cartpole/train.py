import argparse
from pathlib import Path

from config import get_config

from asl_rl import OnPolicyRunner


def make_env(backend, swing_up):
    # Import lazily so each backend only needs its own physics dependency
    if backend == "jax":
        from env import CartpoleEnv

        return CartpoleEnv(swing_up)
    if backend == "frax":
        from frax_env import FraxCartpoleEnv

        return FraxCartpoleEnv(swing_up)
    from mjx_env import MjxCartpoleEnv

    return MjxCartpoleEnv(swing_up)


def main():
    parser = argparse.ArgumentParser(description="Train PPO on Cartpole.")
    parser.add_argument("--backend", choices=["jax", "frax", "mjx"], default="jax")
    parser.add_argument("--swing-up", action="store_true", help="Start hanging down")
    args = parser.parse_args()

    cfg = get_config()
    env = make_env(args.backend, args.swing_up)
    task = "cartpole_swingup" if args.swing_up else "cartpole"

    # Initialize runner with log output directory
    repo_dir = Path(__file__).parent.parent.parent
    log_dir = repo_dir / "logs" / f"{task}_{args.backend}"
    runner = OnPolicyRunner(env, cfg, log_dir=log_dir)

    num_iterations = 250
    print(f"Starting training for {num_iterations} iterations...")
    runner.learn(num_iterations)
    print("Training finished!")


if __name__ == "__main__":
    main()
