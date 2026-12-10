import gymnasium as gym

# 1. Boilerplate: Initialize the simulator and inspect tensor shapes
env = gym.make("CarRacing-v3", render_mode="human", continuous=True)

print("Observation Space:", env.observation_space)
print("Action Space:", env.action_space)
print("Action Bounds [steer, gas, brake]:", env.action_space.low, "to", env.action_space.high)

obs, info = env.reset(seed = 42)
print(f"Frame Shape = {obs.shape},  dtype = {obs.dtype}")

total_reward = 0.0



for i in range(300):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action = action)

    total_reward += reward
    if (terminated == True) or (truncated == True):
        break


print(f"300-step Random Baseline Reward: {total_reward:.2f}")
env.close()