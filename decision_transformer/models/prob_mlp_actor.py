import torch
import torch.nn as nn
from torch.distributions import Normal, Independent
from decision_transformer.models.linear_twin_critic_transformer import Critic

def move_to_device(batch, device):
    return tuple(tensor.to(device) for tensor in batch)

class Actor(nn.Module):
    def __init__(self, state_dim, act_dim, hidden_dim=256, log_std_bounds=(-5, 2), prob_q_max=False, 
                 scale=1, r_scale=1, temperature=1, max_action=1, dropout=0.1, prob_repeat=50, **kwargs):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.action_mean = nn.Linear(hidden_dim, act_dim)
        # self.action_logstd = nn.Parameter(torch.zeros(1, act_dim)) 
        self.action_logstd = nn.Parameter(torch.zeros(1, act_dim)) 
        self.log_std_min, self.log_std_max = log_std_bounds
        self.prob_q_max = prob_q_max
        self.scale = scale
        self.r_scale = r_scale
        self.temperature = temperature
        self.max_action = max_action
        self.dropout = dropout
        self.prob_repeat = prob_repeat
        self.retriever = None
        
    def forward(self, obs):
        x = self.net(obs)
        mean = torch.tanh(self.action_mean(x)) * self.max_action
        log_std = torch.clamp(self.action_logstd, self.log_std_min, self.log_std_max)
        std = log_std.exp() # * self.temperature

        dist = Normal(mean, std)
        return dist

    def register_retriever(self, retriever):
        self.retriever = retriever
        
    def sample(self, obs, deterministic=False):
        """
        Returns:
            action: tensor [batch, act_dim]
            log_prob: tensor [batch]
        """
        dist = self(obs)
        if deterministic:
            action = dist.mean
        else:
            action = dist.rsample()  # for reparameterization trick
        log_prob = dist.log_prob(action)
        action = torch.clamp(action, -self.max_action, self.max_action)
        return action, log_prob
    
    def get_action(self, critic: Critic, states, **kwargs):
        # we don't care about the past rewards in this model
        
        if self.prob_q_max:
            repeat = self.prob_repeat
        else:
            repeat = 1
            
        if self.retriever is not None:
            retri_result = move_to_device(self.retriever(states[-1].detach().cpu().numpy(), None), states.device)
            if len(retri_result) == 5:
                all_retri_s, all_retri_a, all_retri_r, all_retri_s1, all_retri_a1 = retri_result
            elif len(retri_result) == 6:
                all_retri_s, all_retri_a, all_retri_r, all_retri_s1, all_retri_a1, all_retri_rtg = retri_result
            else:
                raise ValueError(f"Retriever returned {len(retri_result)} elements, expected 5 or 6")
            
        # all_retri_rtg = all_retri_rtg / self.scale
        # all_retri_t[:] = timesteps[-1, -1]
        # bs = returns_to_go.shape[0]
        
        states = states.reshape(1, self.state_dim).repeat_interleave(repeats=repeat, dim=0)
        # actions = actions.reshape(1, -1, self.act_dim).repeat_interleave(repeats=repeat, dim=0)
        # rewards = rewards.reshape(1, -1, 1).repeat_interleave(repeats=repeat, dim=0)
        # timesteps = timesteps.reshape(1, -1).repeat_interleave(repeats=repeat, dim=0)
        
        # traj_states = states
        # traj_actions = actions

        if self.prob_q_max:
            action_preds, _ = self.sample(states, deterministic=False)
            # state_rpt = traj_states[:, -1, :]
            
            if self.retriever is not None:
                all_retri_s = all_retri_s.repeat(repeat, 1, 1)
                all_retri_a = all_retri_a.repeat(repeat, 1, 1)
                all_retri_r = all_retri_r.repeat(repeat, 1, 1)
                all_retri_s1 = all_retri_s1.repeat(repeat, 1, 1)
                all_retri_a1 = all_retri_a1.repeat(repeat, 1, 1)
                # action_preds = action_preds + torch.randn_like(action_preds, device=action_preds.device) * 0.01
                q = critic.q_min(states, action_preds, 
                                all_retri_s, all_retri_a, 
                                all_retri_s1, all_retri_a1, 
                                all_retri_r/self.r_scale) * self.r_scale
            else:
                q = critic.q_min(states, action_preds)
            
            q_value = q.flatten()
            # q_value_softmax = F.softmax(q_value, dim=-1)
            idx = torch.argmax(q_value)
            return action_preds[idx]
        else:
            action_preds, _ = self.sample(states, deterministic=True)
            return action_preds[0]
        # action_dist = self.forward(states, actions, rewards, None, returns_to_go=returns_to_go, timesteps=timesteps, attention_mask=attention_mask if not self.actor_use_retrieve else None, **kwargs)
    
        
