import torch
import torch.nn as nn
from decision_transformer.models.linear_attention_transformer import NewerTransformer as TD0Transformer

class Value(nn.Module):
    def __init__(self, state_dim, hidden_size, q_dim, q_layer, q_head, 
                 use_softmax=False, q_weight_norm=False, gamma=0.95, normr=False):
        super().__init__()
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.state_dim = state_dim
        self.hidden_size = hidden_size
        self.q_dim = q_dim
        self.q_layer = q_layer
        self.q_head = q_head
        self.gamma = gamma
        self.normr = normr
        
        self.v_embed_state = nn.Sequential(
            nn.Linear(state_dim, self.hidden_size),
            nn.ELU(),
            nn.LayerNorm(self.hidden_size),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ELU(),
            nn.LayerNorm(self.hidden_size),
            nn.Linear(self.hidden_size, q_dim),
            nn.Tanh()
        )
        self.linear_transformer = TD0Transformer(q_layer, q_head, self.q_dim, use_softmax=use_softmax, q_weight_norm=q_weight_norm)

    def forward(self, state, context_state, context_next_state, context_reward, context_mask=None):
        B, _ = state.shape
        T = 1
        
        s = torch.cat([context_state, state[:, None, :]], dim=1)
        phi_s = self.v_embed_state(s)
        
        phi_next_s = self.gamma * self.v_embed_state(context_next_state)
        phi_next_s = torch.cat([phi_next_s, torch.zeros_like(phi_next_s)[:,0:1,:]], dim=1) # * context_next_mask  # (bs, context_len+1, hidden_dim)
        
        reward_seq = torch.cat([context_reward, torch.zeros((B, T, 1)).to(self.device)], dim=1)  # (bs, context_len+1, 1)
        if self.normr:
            reward_mean, reward_std = context_reward.mean(), context_reward.std() + 1e-6
            reward_seq = (reward_seq - reward_mean) / reward_std
            
        stacked_input = torch.cat([phi_s, phi_next_s, reward_seq], dim=2)  # (bs, context_len+1, hidden_dim*2+1)
        
        value = - self.linear_transformer(stacked_input, mask=context_mask)[:,-1,-1,None]
        
        return value