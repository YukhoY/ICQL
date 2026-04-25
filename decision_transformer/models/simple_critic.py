import torch
import torch.nn as nn
from decision_transformer.models.linear_attention_transformer import NewerTransformer as TD0Transformer
# from decision_transformer.models.linear_attention_transformer import AccTD0Transformer as TD0Transformer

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
            q_layer=2,
            q_head=1,
            q_dim=64,
            use_softmax=False,
            use_ln=False,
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
            nn.ReLU(),
            nn.LayerNorm(self.hidden_size) if use_ln else nn.Identity(),
            nn.Dropout(dropout),
        )
        self.q2_embed = nn.Sequential(
            nn.Linear(state_dim+act_dim, self.hidden_size),
            nn.ReLU(),
            nn.LayerNorm(self.hidden_size) if use_ln else nn.Identity(),
            nn.Dropout(dropout),
        )
        
        for i in range(q_layer - 1):
            self.q1_embed.append(nn.Linear(self.hidden_size, self.hidden_size))
            self.q1_embed.append(nn.ReLU())
            if use_ln:
                self.q1_embed.append(nn.LayerNorm(self.hidden_size))
            self.q1_embed.append(nn.Dropout(dropout))
            
            self.q2_embed.append(nn.Linear(self.hidden_size, self.hidden_size))
            self.q2_embed.append(nn.ReLU())
            if use_ln:
                self.q2_embed.append(nn.LayerNorm(self.hidden_size))
            self.q2_embed.append(nn.Dropout(dropout))
        
        
        self.q1_model = nn.Linear(self.hidden_size, 1)
        self.q2_model = nn.Linear(self.hidden_size, 1)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # self.retriever = retriever
        
    def forward(self, state, action, **kwargs):
        sa = torch.cat([state, action], dim=1)
        sa1 = self.q1_embed(sa)
        sa2 = self.q2_embed(sa)
        q1 = self.q1_model(sa1)
        q2 = self.q2_model(sa2)
        return q1, q2
    
    def q1(self, state, action, **kwargs):
        sa = torch.cat([state, action], dim=1)
        q1 = self.q1_embed(sa)
        q1 = self.q1_model(q1)
        return q1
        
    def q_min(self, state, action, **kwargs):
        q1, q2 = self(state, action, **kwargs)
        return torch.min(q1, q2)
