import gymnasium as gym
from stable_baselines3 import PPO

# 1. Boilerplate: Open a visible window and load your trained weights
env = gym.make("CarRacing-v3", render_mode="human", continuous=True)
model = PPO.load("ppo_carracing_50k", device="cuda")

obs, info = env.reset(seed=42)
total_reward = 0.0

while True:
    action, _states = model.predict(obs, deterministic = True)
    # deterministic true turns off the exploration part

    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward

    if truncated or terminated:
        break


print(f"50k Model Evaluation Reward: {total_reward:.2f}")
env.close()