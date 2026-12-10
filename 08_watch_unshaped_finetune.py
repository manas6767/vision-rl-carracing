from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

if __name__ == "__main__":
    env = make_vec_env(
        "CarRacing-v3",
        n_envs=1,
        vec_env_cls=DummyVecEnv,
        env_kwargs={"continuous": True, "render_mode": "human"},
    )
    env = VecFrameStack(env, n_stack=4)

    model = PPO.load("./best_model_unshaped/best_model.zip", env=env)

    for ep in range(5):
        obs = env.reset()
        total_reward = 0.0
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            total_reward += reward[0]
            if done[0]:
                print(f"Episode {ep + 1} Reward: {total_reward:.1f}")
                break

    env.close()