from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecFrameStack

# 1. Boilerplate: Create 1 visible environment and apply the exact same 4-frame stack
env = make_vec_env(
    "CarRacing-v3",
    n_envs=1,
    seed=42,
    env_kwargs={"continuous": True, "render_mode": "human"},
)
env = VecFrameStack(env, n_stack=4)

model = PPO.load("ppo_carracing_300k_stacked", device = "cuda")

obs = env.reset()
total_reward = 0.0

while True:
    action, _states = model.predict(obs, deterministic=True)
    obs, rewards, dones, infos = env.step(action)

    total_reward += rewards[0]
    if dones[0] == True:
        break
print(f"300k Stacked Model Evaluation Reward: {total_reward:.2f}")
env.close()