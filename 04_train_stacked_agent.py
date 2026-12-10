from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecFrameStack

# 1. Boilerplate: Launch 4 parallel CarRacing environments across CPU cores
#    env_kwargs passes continuous=True into each CarRacing-v3 instance
vec_env = make_vec_env("CarRacing-v3", n_envs=4, env_kwargs={"continuous": True})

# 2. Boilerplate: Stack the last 4 frames so the CNN perceives speed & momentum
#    Observation shape changes from (96, 96, 3) -> (96, 96, 12)
vec_env = VecFrameStack(vec_env, n_stack=4)

model = PPO(policy="CnnPolicy", env = vec_env, verbose = 1, device = "cuda")


model.learn(total_timesteps = 300000)
model.save("ppo_carracing_300k_stacked")
vec_env.close()