from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecFrameStack

if __name__ == "__main__":
    # 1. Raw CarRacing-v3 training environments (no grass penalty) with 4 stacked frames
    env = make_vec_env(
        "CarRacing-v3",
        n_envs=8,
        vec_env_cls=SubprocVecEnv,
        env_kwargs={"continuous": True},
    )
    env = VecFrameStack(env, n_stack=4)

    # 2. Raw CarRacing-v3 evaluation environment
    eval_env = make_vec_env(
        "CarRacing-v3",
        n_envs=1,
        vec_env_cls=DummyVecEnv,
        env_kwargs={"continuous": True},
    )
    eval_env = VecFrameStack(eval_env, n_stack=4)

    # 3. Evaluate over 20 tracks every 40,000 steps and save the best checkpoint
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./best_model_unshaped/",
        log_path="./eval_logs_unshaped/",
        eval_freq=5000,  # 5,000 * 8 envs = every 40,000 steps
        n_eval_episodes=10,
        deterministic=True,
    )

    # 4. Load the 300k stacked model with a gentler learning rate and KL safeguard
    model = PPO.load(
        "ppo_carracing_300k_stacked.zip",
        env=env,
        device="cuda",
        custom_objects={
            "learning_rate": 5e-5,
            "clip_range": 0.1,
        },
    )
    model.target_kl = 0.03

    # 5. Train for 300k more steps (300k -> 600k total)
    model.learn(
        total_timesteps=300000,
        callback=eval_callback,
        reset_num_timesteps=False,
    )
    model.save("ppo_carracing_600k_stacked")

    env.close()
    eval_env.close()
    print("Saved ppo_carracing_600k_stacked.zip successfully!")