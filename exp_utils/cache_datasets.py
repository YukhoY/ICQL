import gym
import numpy as np
from pathlib import Path
import collections
import pickle

import d4rl


datasets = []
# env_names = ['hopper', 'halfcheetah']  # 'walker2d', 
# dataset_names = ['medium', 'medium-replay', 'medium-expert', 'expert', 'random', 'full-replay']

# env_names = ['door', 'hammer', 'relocate', 'pen']
# dataset_names = ['human', 'expert', 'cloned']

# env_names = ['kitchen']
# dataset_names = ['complete', 'partial', 'mixed']

# env_names = ['maze2d']
# dataset_names = ['umaze', 'medium', 'large', 'umaze-diverse', 'medium-play', 'medium-diverse', 'large-play', 'large-diverse']
env_names = ['antmaze']
dataset_names = ['umaze', 'umaze-diverse', 'medium-play', 'medium-diverse', 'large-play', 'large-diverse']
# for env_name in names:
for env_name in env_names:
    for dataset_name in dataset_names:
        name = env_name + '-' + dataset_name + '-v2'
        env = gym.make(name)
        print(name)
        print(env.observation_space)
        # d4rl_ql_dataset = d4rl.qlearning_dataset(env)
        dataset = env.get_dataset()
        # print(d4rl_ql_dataset.keys())

        # if dataset is None:
        #     dataset = env.get_dataset(**kwargs)

        N = dataset["rewards"].shape[0]
        obs_ = []
        next_obs_ = []
        action_ = []
        next_action_ = []
        reward_ = []
        done_ = []
        returns_ = []
        lengths_ = []

        # The newer version of the dataset adds an explicit
        # timeouts field. Keep old method for backwards compatability.
        use_timeouts = "timeouts" in dataset

        episode_step = 0
        episode_returns = 0
        episode_length = 0
        for i in range(N - 1):
            obs = dataset["observations"][i].astype(np.float32)
            new_obs = dataset["observations"][i + 1].astype(np.float32)
            action = dataset["actions"][i].astype(np.float32)
            new_action = dataset["actions"][i + 1].astype(np.float32)
            reward = dataset["rewards"][i].astype(np.float32)
            done_bool = bool(dataset["terminals"][i])

            if use_timeouts:
                final_timestep = dataset["timeouts"][i]
            else:
                final_timestep = episode_step == env._max_episode_steps - 1
            if final_timestep:
                # Skip this transition
                episode_step = 0
                returns_.append(episode_returns)
                lengths_.append(episode_length)
                episode_returns = 0
                episode_length = 0
                continue
            
            episode_step += 1
            episode_returns += reward
            episode_length += 1
            if done_bool or final_timestep or i == N - 2:
                episode_step = 0
                returns_.append(episode_returns)
                lengths_.append(episode_length)
                episode_returns = 0
                episode_length = 0

            obs_.append(obs)
            next_obs_.append(new_obs)
            action_.append(action)
            next_action_.append(new_action)
            reward_.append(reward)
            done_.append(done_bool)

        d4rl_ql_dataset =  {
            "observations": np.array(obs_),
            "actions": np.array(action_),
            "next_observations": np.array(next_obs_),
            "next_actions": np.array(next_action_),
            "rewards": np.array(reward_),
            "terminals": np.array(done_),
            "episode_returns": np.array(returns_),
            "episode_lengths": np.array(lengths_),
        }
        path = Path(f'/mnt/storage/d4rl_ql_data')
        path.mkdir(parents=True, exist_ok=True)
        with open(f'/mnt/storage/d4rl_ql_data/{name}.pkl', 'wb') as f:
            pickle.dump(d4rl_ql_dataset, f)