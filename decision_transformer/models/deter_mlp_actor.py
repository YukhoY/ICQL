import torch
import torch.nn as nn
from torch.distributions import Normal, Independent
from decision_transformer.models.linear_twin_critic_transformer import Critic

def move_to_device(batch, device):
    return tuple(tensor.to(device) for tensor in batch)

class Actor(nn.Module):
    def __init__(self, state_dim, act_dim, hidden_dim=256, n_layer=2, log_std_bounds=(-5, 2), prob_q_max=False, 
                 scale=1, r_scale=1, temperature=1, max_action=1, dropout=0.1, **kwargs):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        for _ in range(n_layer - 1):
            self.net.append(nn.Linear(hidden_dim, hidden_dim))
            self.net.append(nn.ReLU())
            self.net.append(nn.Dropout(dropout))
        self.net.append(nn.Linear(hidden_dim, act_dim))
        self.net.append(nn.Tanh())
        
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.scale = scale
        self.r_scale = r_scale
        self.max_action = max_action
        self.dropout = dropout
        
    def forward(self, obs):
        x = self.net(obs) * self.max_action
        return x

    def register_retriever(self, retriever):
        pass
        
    
    def get_action(self, critic: Critic, states, **kwargs):
        # we don't care about the past rewards in this model
        
        states = states.reshape(1, self.state_dim)

        action_preds = self(states)
        
        return action_preds[0]
    
        
