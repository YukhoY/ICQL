"""
OGBench-specific evaluation functions.
These functions are designed to work with OGBench environments and return success rates.
Following the pattern from fql/utils/evaluation.py
"""

from collections import defaultdict

import numpy as np
import torch


def flatten(d, parent_key='', sep='.'):
    """Flatten a dictionary."""
    items = []
    for k, v in d.items():
        new_key = parent_key + sep + k if parent_key else k
        if hasattr(v, 'items'):
            items.extend(flatten(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def add_to(dict_of_lists, single_dict):
    """Append values to the corresponding lists in the dictionary."""
    for k, v in single_dict.items():
        dict_of_lists[k].append(v)


def evaluate_ogbench(
    env,
    state_dim,
    act_dim,
    model,
    critic,
    num_eval_episodes=50,
    max_ep_len=2000,
    state_mean=0.,
    state_std=1.,
    device='cuda',
    mode='normal',
    return_detailed=False,
):
    """Evaluate model on OGBench environment for multiple episodes.
    
    This function follows the pattern from fql/utils/evaluation.py.
    It collects statistics from the environment's info dict and computes averages.
    
    Args:
        env: OGBench environment (gymnasium API)
        state_dim: State dimension
        act_dim: Action dimension
        model: Actor model
        critic: Critic model
        num_eval_episodes: Number of episodes to evaluate (default: 50)
        max_ep_len: Maximum episode length
        state_mean: State mean for normalization
        state_std: State std for normalization
        device: Device to run on
        mode: Evaluation mode ('normal' or 'noise')
        return_detailed: If True, also return per-episode results (returns, lengths, successes)
    
    Returns:
        dict: Statistics dictionary containing averaged metrics from info dict.
            All keys from the flattened info dict are included with their mean values.
            If return_detailed=True, also includes:
            - returns: List of per-episode returns
            - lengths: List of per-episode lengths
            - successes: List of per-episode success flags
    """
    model.eval()
    model.to(device=device)
    critic.eval()
    critic.to(device=device)

    state_mean = torch.from_numpy(state_mean).to(device=device)
    state_std = torch.from_numpy(state_std).to(device=device)

    stats = defaultdict(list)
    returns = []
    lengths = []
    successes = []

    for i in range(num_eval_episodes):
        # Reset environment (gymnasium API)
        reset_result = env.reset()
        if isinstance(reset_result, tuple):
            state, info = reset_result  # gymnasium API returns (observation, info)
        else:
            state = reset_result  # gym API returns observation only
            info = {}
        
        if mode == 'noise':
            state = state + np.random.normal(0, 0.1, size=state.shape)

        # Keep state history on device
        states = torch.from_numpy(state).reshape(1, state_dim).to(device=device, dtype=torch.float32)

        episode_return = 0.0
        episode_length = 0
        final_info = None

        with torch.no_grad():
            for t in range(max_ep_len):
                # Get action from model
                action = model.get_action(
                    critic,
                    (states - state_mean) / state_std,
                )
                action = action.detach().float().cpu().numpy().flatten()
                action = np.clip(action, -1, 1)  # Clip actions to valid range

                # Step environment (gymnasium API)
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                
                states = torch.from_numpy(next_state).unsqueeze(0).to(device=device, dtype=torch.float32)

                episode_return += reward
                episode_length += 1

                if done:
                    final_info = info
                    break

        # Collect statistics from final info (following fql's pattern)
        if final_info is not None:
            # Use add_to and flatten to collect all info statistics (like fql)
            add_to(stats, flatten(final_info))
            
            # Extract success for detailed tracking
            success = final_info.get('is_success', 
                                   final_info.get('success',
                                                 final_info.get('episode', {}).get('is_success', False)))
            successes.append(float(success))
        else:
            successes.append(False)

        returns.append(episode_return)
        lengths.append(episode_length)

    # Compute mean statistics (following fql's pattern)
    result_stats = {}
    for k, v in stats.items():
        # Convert to float and compute mean
        try:
            # Handle numpy arrays and scalars
            if len(v) > 0:
                float_values = []
                for x in v:
                    if isinstance(x, (np.ndarray, np.generic)):
                        float_values.append(float(x.item() if x.size == 1 else x))
                    else:
                        float_values.append(float(x))
                result_stats[k] = np.mean(float_values)
        except (ValueError, TypeError) as e:
            # Skip values that can't be converted
            pass

    # Add episode return and length from our tracking (if not already in stats)
    if 'episode.return' not in result_stats and len(returns) > 0:
        result_stats['episode.return'] = np.mean(returns)
    if 'episode.length' not in result_stats and len(lengths) > 0:
        result_stats['episode.length'] = np.mean(lengths)
    if 'is_success' not in result_stats and len(successes) > 0:
        result_stats['is_success'] = np.mean(successes)

    # Add detailed per-episode results if requested
    if return_detailed:
        result_stats['returns'] = returns
        result_stats['lengths'] = lengths
        result_stats['successes'] = successes

    return result_stats
