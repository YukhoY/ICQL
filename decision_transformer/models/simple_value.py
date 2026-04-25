import torch
import torch.nn as nn
class Value(nn.Module):

    def __init__(
            self,
            state_dim,
            hidden_size,
            max_action=1,
            q_layer=2,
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
        self.hidden_size = hidden_size
        self.max_length = max_length
        self.ctx_len = ctx_len
        self.max_action = max_action
        self.scale = scale
        self.gamma = gamma
        self.normr = normr
        self.use_softmax = use_softmax
        self.min_ctx_len = min_ctx_len
        self.q_weight_norm = q_weight_norm
        self.hidden_size = hidden_size
        self.q_dim = q_dim
        self.dropout = dropout
        self.v_embed = nn.Sequential(
            nn.Linear(state_dim, self.hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        
        for i in range(q_layer - 1):
            self.v_embed.append(nn.Linear(self.hidden_size, self.hidden_size))
            self.v_embed.append(nn.ReLU())
            self.v_embed.append(nn.Dropout(dropout))
            
        self.v_model = nn.Linear(self.hidden_size, 1)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # self.retriever = retriever
        
    def forward(self, state, *args, **kwargs):
        embed = self.v_embed(state)
        v = self.v_model(embed)
        return v
    
