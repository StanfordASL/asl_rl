from asl_rl import PPOConfig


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
        actor_hidden_dims=(512, 256, 128),
        critic_hidden_dims=(512, 256, 128),
        activation="elu",
        init_std=1.0,
        obs_normalization=True,
        save_interval=500,
        seed=seed,
        num_devices=num_gpus,
    )
