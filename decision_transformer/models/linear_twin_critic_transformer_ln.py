import torch
import torch.nn as nn
from decision_transformer.models.linear_attention_transformer import NewestTransformer as TD0Transformer

class Critic(nn.Module):

    """
    This model uses GPT to model (Return_1, state_1, action_1, Return_2, state_2, ...)
    """

    def __init__(
            self,
            state_dim,
            act_dim,
            hidden_size,
            max_action=1,
            q_layer=1,
            q_head=1,
            q_dim=64,
            use_softmax=False,
            ctx_len=None,
            min_ctx_len=10,
            max_length=None,
            max_ep_len=4096,
            scale=1.,
            gamma=0.95,
            r_scale=None,
            normr=False,
            q_weight_norm=False,
            dropout=0.1,
            **kwargs
    ):
        super().__init__()
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.hidden_size = hidden_size
        self.max_length = max_length
        self.ctx_len = ctx_len
        self.max_action = max_action
        self.scale = scale
        self.gamma = gamma
        if r_scale is not None:
            self.r_scale = r_scale
        else:
            self.r_scale = scale
        self.normr = normr
        self.use_softmax = use_softmax
        self.min_ctx_len = min_ctx_len
        self.q_weight_norm = q_weight_norm
        self.hidden_size = hidden_size
        self.q_dim = q_dim
        self.dropout = dropout
        self.q1_embed = nn.Sequential(
            nn.Linear(state_dim+act_dim, self.hidden_size),
            nn.ELU(),
            nn.LayerNorm(self.hidden_size),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ELU(),
            nn.LayerNorm(self.hidden_size),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_size, q_dim),
            nn.Tanh()
        )
        
        self.q2_embed = nn.Sequential(
            nn.Linear(state_dim+act_dim, self.hidden_size),
            nn.ELU(),
            nn.LayerNorm(self.hidden_size),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ELU(),
            nn.LayerNorm(self.hidden_size),
            nn.Linear(self.hidden_size, q_dim),
            nn.Tanh()
        )
        
        self.q1_model = TD0Transformer(q_layer, q_head, self.q_dim, use_softmax=use_softmax, q_weight_norm=q_weight_norm)
        self.q2_model = TD0Transformer(q_layer, q_head, self.q_dim, use_softmax=use_softmax, q_weight_norm=q_weight_norm)
        
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # self.retriever = retriever
        
    def forward(self, state, action, context_state, context_action, context_next_state, context_next_action, context_reward, context_mask=None, causal_mask=None):
        
        return self.critic_forward(state, action, context_state, context_action, context_next_state, context_next_action, context_reward, context_mask, causal_mask)

    def compose_state_action_reward(self, state, action, context_state, context_action, context_next_state, context_next_action, context_reward):
        B, T, _ = state.shape

        phi_s = torch.cat([context_state, state], dim=1)
        phi_a = torch.cat([context_action, action], dim=1)

        phi_next_s = context_next_state  # (bs, context_len, hidden_dim)
        phi_next_a = context_next_action  # (bs, context_len, hidden_dim)

        reward_seq = torch.cat([context_reward, torch.zeros((B, T, 1)).to(self.device)], dim=1)  # (bs, context_len+1, 1)
        if self.normr:
            reward_mean, reward_std = context_reward.mean(), context_reward.std() + 1e-6
            reward_seq = (reward_seq - reward_mean) / reward_std

        return phi_s, phi_a, phi_next_s, phi_next_a, reward_seq

    def critic_forward(self, state, action, context_state, context_action, context_next_state, context_next_action, context_reward, context_mask=None, causal_mask=None):
        # state and action are the queries, assume to have shape (batch_size, {state/action}_dim)
        # context_state: (B, T-1, ds), state: (B, ds)

        phi_s, phi_a, phi_next_s, phi_next_a, reward_seq = self.compose_state_action_reward(state[:,None,:], action[:,None,:], context_state, context_action, context_next_state, context_next_action, context_reward)
        q1_phi_sa = self.q1_embed(torch.cat([phi_s, phi_a], dim=2))  # (bs, context_len+1, hidden_dim*2) --> (bs, context_len+1, hidden_dim)
        q1_phi_next_sa = self.gamma * self.q1_embed(torch.cat([phi_next_s, phi_next_a], dim=2))  # (bs, context_len, hidden_dim*2) --> (bs, context_len, hidden_dim)
        q1_phi_next_sa = torch.cat([q1_phi_next_sa, torch.zeros_like(q1_phi_next_sa)[:,0:1,:]], dim=1) # * context_next_mask  # (bs, context_len+1, hidden_dim)
        
        q1_stacked_input = torch.cat([q1_phi_sa, q1_phi_next_sa, reward_seq], dim=2)  # (bs, context_len+1, hidden_dim*2+1)
        q1_q = - self.q1_model(q1_stacked_input, mask=context_mask)[:,-1,-1,None]  # (bs,1)

        q2_phi_sa = self.q2_embed(torch.cat([phi_s, phi_a], dim=2))  # (bs, context_len+1, hidden_dim*2) --> (bs, context_len+1, hidden_dim)
        q2_phi_next_sa = self.gamma * self.q2_embed(torch.cat([phi_next_s, phi_next_a], dim=2))  # (bs, context_len, hidden_dim*2) --> (bs, context_len, hidden_dim)
        q2_phi_next_sa = torch.cat([q2_phi_next_sa, torch.zeros_like(q2_phi_next_sa)[:,0:1,:]], dim=1) # * context_next_mask  # (bs, context_len+1, hidden_dim)
        
        q2_stacked_input = torch.cat([q2_phi_sa, q2_phi_next_sa, reward_seq], dim=2)  # (bs, context_len+1, hidden_dim*2+1)
        q2_q = - self.q2_model(q2_stacked_input, mask=context_mask)[:,-1,-1,None]  # (bs,1)

        return q1_q, q2_q
    
    def q1(self, state, action, context_state, context_action, context_next_state, context_next_action, context_reward, context_mask=None, causal_mask=None):
        phi_s, phi_a, phi_next_s, phi_next_a, reward_seq = self.compose_state_action_reward(state[:,None,:], action[:,None,:], context_state, context_action, context_next_state, context_next_action, context_reward)
        q1_phi_sa = self.q1_embed(torch.cat([phi_s, phi_a], dim=2))  # (bs, context_len+1, hidden_dim*2) --> (bs, context_len+1, hidden_dim)
        q1_phi_next_sa = self.gamma * self.q1_embed(torch.cat([phi_next_s, phi_next_a], dim=2))  # (bs, context_len, hidden_dim*2) --> (bs, context_len, hidden_dim)
        q1_phi_next_sa = torch.cat([q1_phi_next_sa, torch.zeros_like(q1_phi_next_sa)[:,0:1,:]], dim=1) # * context_next_mask  # (bs, context_len+1, hidden_dim)
        
        q1_stacked_input = torch.cat([q1_phi_sa, q1_phi_next_sa, reward_seq], dim=2)  # (bs, context_len+1, hidden_dim*2+1)
        q1_q = - self.q1_model(q1_stacked_input, mask=context_mask)[:,-1,-1,None]  # (bs,1)
        return q1_q
    
    def q_min(self, state, action, context_state, context_action, context_next_state, context_next_action, context_reward, context_mask=None, causal_mask=None):
        q1, q2 = self(state, action, context_state, context_action, context_next_state, context_next_action, context_reward, context_mask, causal_mask)
        return torch.min(q1, q2)
