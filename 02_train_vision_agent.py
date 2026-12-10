import gymnasium as gym
from stable_baselines3 import PPO

env = gym.make("CarRacing-v3", continuous = True, render_mode = None)

model = PPO(policy = "CnnPolicy", env = env, verbose = 1, device = "cuda")
# verbose prints live training table to out terminal
# cuda forces pytorch on the gpu

model.learn(total_timesteps = 50000)
model.save("ppo_carracing_50k")
env.close()
