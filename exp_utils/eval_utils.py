import numpy as np
import torch
from decision_transformer.envs import create_env

def evaluate_policy(env, model, num_episodes, max_ep_len, seed=None):
    """Evaluate model performance with specified seed strategy"""
    returns = []
    
    for ep in range(num_episodes):
        if seed is not None:
            if isinstance(seed, int):
                env.seed(seed + ep)  # Different seed for each episode
            else:
                env.seed(seed)
                
        state = env.reset()
        total_reward = 0
        done = False
        
        for _ in range(max_ep_len):
            action = model.select_action(state)
            state, reward, done, _ = env.step(action)
            total_reward += reward
            if done:
                break
                
        returns.append(total_reward)
    
    stats = {
        'mean': np.mean(returns),
        'std': np.std(returns),
        'max': np.max(returns),
        'min': np.min(returns)
    }
    return stats 

def eval_episodes(env_name, dataset_name):
    """完全复刻原始评估流程"""
    def evaluate(model, device, num_episodes=100, max_ep_len=1000):
        env = create_env(env_name, dataset_name)
        returns = []
        
        for _ in range(num_episodes):
            # 原始状态初始化
            state = env.reset()
            states = torch.FloatTensor(state).to(device).unsqueeze(0)
            actions = torch.zeros((0, env.action_space.shape[0]), device=device)
            rewards = torch.zeros(0, device=device)
            
            for t in range(max_ep_len):
                # 原始动作生成逻辑
                action = model.get_action(
                    states.to(dtype=torch.float32),
                    actions.to(dtype=torch.float32),
                    rewards.to(dtype=torch.float32),
                    timestep=t
                )
                next_state, reward, done, _ = env.step(action)
                
                # 原始轨迹更新
                states = torch.cat([
                    states, 
                    torch.FloatTensor(next_state).to(device).unsqueeze(0)
                ], dim=0)
                actions = torch.cat([
                    actions,
                    torch.FloatTensor(action).to(device).unsqueeze(0)
                ], dim=0)
                rewards = torch.cat([
                    rewards,
                    torch.FloatTensor([reward]).to(device)
                ], dim=0)
                
                if done:
                    break
            
            # 原始得分计算
            returns.append(env.get_normalized_score(rewards.sum().item()))
        
        return {
            'mean_return': np.mean(returns),
            'std_return': np.std(returns),
            'max_return': np.max(returns),
            'returns': returns
        }
    return evaluate 