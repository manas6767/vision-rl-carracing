import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback


class OffTrackPenaltyWrapper(gym.Wrapper):
    def __init__(self, env, penalty=0.2):
        super().__init__(env)
        self.penalty = penalty

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Extract the 12x12 pixel patch directly around the car's tires
        tire_patch = obs[65:77, 42:54]

        green = tire_patch[:, :, 1] # all rows and columns G value form RGB
        red = tire_patch[:, :, 0] # all rows and columns R value form RGB

        grass_mask = (green > 160) & (green > red + 40) # because white also has a high green

        if np.mean(grass_mask) > 0.25: # more than 25% of the square si grass
            reward -= self.penalty

        return obs, reward, terminated, truncated, info


if __name__ == "__main__":
    # 1. Create 8 parallel environments running on separate CPU cores + our custom wrapper
    env = make_vec_env(
        "CarRacing-v3",
        n_envs=8,
        vec_env_cls=SubprocVecEnv,
        wrapper_class=OffTrackPenaltyWrapper,
        env_kwargs={"continuous": True},
    )

    # 2. Stack 4 frames per environment -> (8, 96, 96, 12)
    env = VecFrameStack(env, n_stack=4)


    #sets up an automated judge (EvalCallback) on a dedicated test track (eval_env) that periodically pauses training, 
    # tests your agent's true driving skill without random noise, and saves a backup copy to disk every time it beats its 
    # all-time high score.
    eval_env = make_vec_env(
    "CarRacing-v3",
    n_envs=1,
    vec_env_cls=DummyVecEnv,
    wrapper_class=OffTrackPenaltyWrapper,
    env_kwargs={"continuous": True},
    )
    eval_env = VecFrameStack(eval_env, n_stack=4)

    eval_callback = EvalCallback(
    eval_env,
    best_model_save_path="./best_model/", # whenever 5 track abg beats previous recorrd
    log_path="./eval_logs/",
    eval_freq=5000,  # 5,000 * 8 envs = runs every 40,000 steps
    n_eval_episodes=5, # 5 eps just to be sure in case 1 ep gives extreme data
    deterministic=True,
    )
    # log path saves every evaluatoino scre so we can plot it later if we want

    model = PPO(policy = "CnnPolicy", env = env, verbose = 1, device = "cuda", target_kl = 0.03, batch_size = 256, 
                learning_rate = 1e-4, clip_range = 0.1)
    # target_kl is how much the new netwoirk varies form the previous one
    ### IMP - this wasnt included first but when i ran it, rewards wwent abv 500 and then dropped to 2.93 because target_kl 
    # value shot up to 8

    # 8 cars just finished a round of driving and handed your GPU a big stack of 16,384 driving snapshots 
    # (each snapshot is what the car saw, how it steered, and the reward it got) to learn from.
    # batch_size is simply how many snapshots the GPU looks at together before making one adjustment to the car's brain.
    # default batch_size is 64

    model.learn(total_timesteps = 800000, callback = eval_callback)
    model.save("ppo_carracing_800k_shaped")
    env.close()
    eval_env.close()
    print("Saved ppo_carracing_800k_shaped.zip successfully!")