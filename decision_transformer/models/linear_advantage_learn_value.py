import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import transformers
import copy
from decision_transformer.models.model import TrajectoryModel
from decision_transformer.models.trajectory_gpt2 import GPT2Model

def move_to_device(batch, device):
    return tuple(tensor.to(device) for tensor in batch)

class TD0Transformer(nn.Module):
    def __init__(self, n_layer, n_head, d, var=1, mean=0, use_softmax=False, q_weight_norm=False):
        super(TD0Transformer, self).__init__()
        self.register_parameter('allC', torch.nn.Parameter(torch.zeros(n_layer, n_head, d, d)))
        self.register_parameter('allP', torch.nn.Parameter(torch.zeros(n_layer, n_head, 2*d, 2*d)))
        self.allP.requires_grad = False
        with torch.no_grad():
            # self.allC.normal_(mean,var)
            for i in range(n_layer):
                for j in range(n_head):
                    torch.nn.init.xavier_normal_(self.allC[i,j,:,:], gain=0.1)
        print(f"Register C with shape: {self.allC.shape}, mean: {self.allC.mean()}, std: {self.allC.std()}")
        self.n_layer = n_layer
        self.n_head = n_head
        self.d = d
        self.use_softmax = use_softmax
        self.q_weight_norm = q_weight_norm
        if self.q_weight_norm:
            self.g = nn.Parameter(torch.ones(n_layer, n_head, 2*d, 2*d))
            # self.allC = torch.nn.utils.weight_norm(self.allC, dim=None)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def forward(self, Z, mask=None, causal_mask=None, output_mask=None):
        # print(Z[0,:,self.d*2:].detach().cpu().numpy())
        for i in range(self.n_layer):
            Zi = Z
            residues = 0
            # the forwarad map of each layer is given by F(Z) = Z + attention(Z)
            for j in range(self.n_head):
                Pij = self.allP[i,j,:,:]
                Cij = self.allC[i,j,:,:]
                if self.q_weight_norm:
                    gi = self.g[i,j,:,:]
                    Cij = gi * Cij / (torch.norm(Cij, dim=None, keepdim=True) + 1e-6)
                # if self.q_weight_norm:
                #     Cij = (Cij - Cij.mean().detach())/ (np.sqrt(self.d)*Cij.std().detach())
                Qij_C = torch.cat([-Cij,Cij],axis=1)
                Qij = torch.cat([Qij_C, torch.zeros_like(Qij_C).to(self.device)],axis=0).T
                residues = residues + self.attention(Pij,Qij,Zi, mask=mask, causal_mask=causal_mask, output_mask=output_mask)
            Z = Zi + residues
            # print(Z[0,:,Qij.shape[0]:].detach().cpu().numpy())
            # Z = residues
        return Z
    
    def sequential_forward(self, Z, mask=None, causal_mask=None, output_mask=None):
        # print(Z[0,:,self.d*2:].detach().cpu().numpy())
        all_Z = []
        for i in range(self.n_layer):
            Zi = Z
            residues = 0
            # the forwarad map of each layer is given by F(Z) = Z + attention(Z)
            for j in range(self.n_head):
                Pij = self.allP[i,j,:,:]
                Cij = self.allC[i,j,:,:]
                if self.q_weight_norm:
                    gi = self.g[i,j,:,:]
                    Cij = gi * Cij / (torch.norm(Cij, dim=None, keepdim=True) + 1e-6)
                # if self.q_weight_norm:
                #     Cij = (Cij - Cij.mean().detach())/ (np.sqrt(self.d)*Cij.std().detach())
                Qij_C = torch.cat([-Cij,Cij],axis=1)
                Qij = torch.cat([Qij_C, torch.zeros_like(Qij_C).to(self.device)],axis=0).T
                residues = residues + self.attention(Pij,Qij,Zi, mask=mask, causal_mask=causal_mask, output_mask=output_mask)
            Z = Zi + residues
            all_Z.append(Z)
        return all_Z

    def attention(self,P,Q,Z, mask=None, causal_mask=None, output_mask=None, activation = None):
        B = Z.shape[0]
        # d = Z.shape[2]-1
        ext = Z.shape[2] - P.shape[1]
        d = Z.shape[2] - ext
        N = Z.shape[1] - ext
        P_up =  torch.cat([P,torch.zeros(d,ext).to(self.device)],dim=1)
        P_btm = torch.cat([torch.zeros(ext,d).to(self.device), torch.eye(ext).to(self.device)],dim=1)
        P_full = torch.cat([P_up,P_btm],dim=0)
        # P_full =  torch.cat([P_full,torch.zeros(d+1,1).to(self.device)],dim=1)
        # P_full[d,d] = 1
        Q_full = torch.cat([Q, torch.zeros(ext,d).to(self.device)],dim=0)
        Q_full = torch.cat([Q_full, torch.zeros(d+ext,ext).to(self.device)],dim=1)
        
        Attn = torch.einsum('BNi, ij, BMj -> BNM', (Z,Q_full,Z))
        if causal_mask is not None:
            Attn = Attn * causal_mask
        if activation is not None:
            Attn = activation(Attn)
        # print(Attn[0].detach().cpu().numpy())
        key = torch.einsum('ij, BNj -> BNi', (P_full,Z))
        
        if mask is not None:
            A = torch.eye(mask.shape[1]).to(self.device).repeat(B,1,1)
            A = A * mask
            # A[:,-ext:,-ext:] = 0
            if self.use_softmax:
                Attn = F.softmax(Attn - Attn.max() - (1-mask)*1e8, dim=-1)
            Output = torch.einsum('BNM, BML, BLi -> BNi', (Attn,A,key))
        else:
            A = torch.eye(N+1).to(self.device)
            A[N,N] = 0
            if self.use_softmax:
                Attn = F.softmax(Attn - Attn.max(), dim=-1)
            # if self.use_softmax:
            #     Attn[:,:,-1] = -1e8
            #     Attn = F.softmax(Attn - Attn.max(), dim=-1)
            Output = torch.einsum('BNM, ML, BLi -> BNi', (Attn,A,key))
        if output_mask is not None:
            output_mask = torch.cat([torch.zeros(output_mask.shape[0], d).to(self.device), output_mask], dim=1)
            Output = Output * output_mask
        return Output / d # / N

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
            critic_extra_emb=False,
            use_softmax=False,
            ctx_len=None,
            min_ctx_len=10,
            max_length=None,
            max_ep_len=4096,
            action_tanh=True,
            sar=False,
            scale=1.,
            gamma=0.95,
            r_scale=None,
            rtg_no_q=False,
            infer_no_q=False,
            normr=False,
            q_weight_norm=False,
            retriever=None,
            actor_use_retrieve=False,
            random_act=False,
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
        self.rtg_no_q = rtg_no_q
        self.infer_no_q = infer_no_q
        self.normr = normr
        self.use_softmax = use_softmax
        self.min_ctx_len = min_ctx_len
        self.q_weight_norm = q_weight_norm
        self.random_act = random_act
        self.hidden_size = hidden_size
        # note: the only difference between this GPT2Model and the default Huggingface version

        self.critic_embed_state_action = nn.Sequential(
            nn.Linear(state_dim+act_dim, self.hidden_size),
            nn.Mish(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Mish(),
            nn.Linear(self.hidden_size, q_dim),
            nn.Mish()
        )
        self.v_embed_state = nn.Sequential(
            nn.Linear(state_dim, self.hidden_size),
            nn.Mish(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.Mish(),
            nn.Linear(self.hidden_size, q_dim),
        )
        
        self.q_dim = q_dim

        self.q_transformer = TD0Transformer(q_layer, q_head, self.q_dim, use_softmax=use_softmax, q_weight_norm=q_weight_norm)
        
        self.v_transformer = TD0Transformer(q_layer, q_head, self.q_dim, use_softmax=use_softmax, q_weight_norm=q_weight_norm)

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
        q_phi_sa = self.critic_embed_state_action(torch.cat([phi_s, phi_a], dim=2))  # (bs, context_len+1, hidden_dim*2) --> (bs, context_len+1, hidden_dim)
        q_phi_next_sa = self.gamma * self.critic_embed_state_action(torch.cat([phi_next_s, phi_next_a], dim=2))  # (bs, context_len, hidden_dim*2) --> (bs, context_len, hidden_dim)
        q_phi_next_sa = torch.cat([q_phi_next_sa, torch.zeros_like(q_phi_next_sa)[:,0:1,:]], dim=1)  # * context_next_mask  # (bs, context_len+1, hidden_dim)
        
        stacked_q_input = torch.cat([q_phi_sa, q_phi_next_sa, reward_seq], dim=2)  # (bs, context_len+1, hidden_dim*2+1)
        q_sa = - self.q_transformer(stacked_q_input, mask=context_mask)[:,-1,-1,None]  # (bs,1)

        v_phi_s = self.v_embed_state(phi_s)  # (bs, context_len+1, hidden_dim)
        v_phi_next_s = self.gamma * self.v_embed_state(phi_next_s)  # (bs, context_len, hidden_dim)
        v_phi_next_s = torch.cat([v_phi_next_s, torch.zeros_like(v_phi_next_s)[:,0:1,:]], dim=1)  # * context_next_mask  # (bs, context_len+1, hidden_dim)
        
        stacked_v_input = torch.cat([v_phi_s, v_phi_next_s, reward_seq], dim=2)  # (bs, context_len+1, hidden_dim*2+1)
        v_s = - self.v_transformer(stacked_v_input, mask=context_mask)[:,-1,-1,None]  # (bs,1)
        
        advantage = q_sa - v_s

        return advantage, q_sa, v_s
    
    def forward_q_sequence(self, state, action, context_state, context_action, context_next_state, context_next_action, context_reward, context_mask=None, causal_mask=None):
        # state and action are the queries, assume to have shape (batch_size, {state/action}_dim)
        # context_state: (B, T-1, ds), state: (B, ds)

        phi_s, phi_a, phi_next_s, phi_next_a, reward_seq = self.compose_state_action_reward(state[:,None,:], action[:,None,:], context_state, context_action, context_next_state, context_next_action, context_reward)
        phi_sa = self.critic_embed_state_action(torch.cat([phi_s, phi_a], dim=2))  # (bs, context_len+1, hidden_dim*2) --> (bs, context_len+1, hidden_dim)
        phi_next_sa = self.gamma * self.critic_embed_state_action(torch.cat([phi_next_s, phi_next_a], dim=2))  # (bs, context_len, hidden_dim*2) --> (bs, context_len, hidden_dim)
        phi_next_sa = torch.cat([phi_next_sa, torch.zeros_like(phi_next_sa)[:,0:1,:]], dim=1)  # * context_next_mask  # (bs, context_len+1, hidden_dim)
        
        stacked_input = torch.cat([phi_sa, phi_next_sa, reward_seq], dim=2)  # (bs, context_len+1, hidden_dim*2+1)
        outputs = self.q_transformer.sequential_forward(stacked_input, mask=context_mask)
        q_sa = []
        for Z in outputs:
            q_sa.append(-Z[:,-1,-1,None])  # (bs,1)
        # q_sa = - self.transformer(stacked_input, mask=context_mask)[:,-1,-1,None]  # (bs,1)

        return q_sa, outputs
    
    def batch_forward(self, state, action, context_state, context_action, context_next_state, context_next_action, context_reward, context_mask=None, causal_mask=None, output_mask=None):
        B, T, _ = state.shape
        # state and action are the queries, assume to have shape (batch_size, {state/action}_dim)
        phi_s, phi_a, phi_next_s, phi_next_a, reward_seq = self.compose_state_action_reward(state, action, context_state, context_action, context_next_state, context_next_action, context_reward)
        phi_sa = self.critic_embed_state_action(torch.cat([phi_s, phi_a], dim=2))  # (bs, context_len+L, hidden_dim*2) --> (bs, context_len+L, hidden_dim)
        phi_next_sa = self.critic_embed_state_action(torch.cat([phi_next_s, phi_next_a], dim=2))  # (bs, context_len, hidden_dim*2) --> (bs, context_len, hidden_dim)
        phi_next_sa = torch.cat([phi_next_sa, torch.zeros_like(phi_sa)[:,0:state.shape[1],:]], dim=1) # * context_next_mask  # (bs, context_len+L, hidden_dim)
        
        reward_seq = (reward_seq.repeat(1,1,T) * output_mask)  # (bs, context_len+L, 1)
        stacked_input = torch.cat([phi_sa, phi_next_sa, reward_seq], dim=2)  # (bs, context_len+L, hidden_dim*2+L)
        
        q_sa = self.q_transformer(stacked_input, mask=context_mask, causal_mask=causal_mask, output_mask=output_mask)
        q_sa = - q_sa[:,-T:,-T:].sum(dim=-1, keepdim=True)  # (bs, T, 1)
        return q_sa
    
   
class Actor(TrajectoryModel):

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
            critic_extra_emb=False,
            use_softmax=False,
            ctx_len=None,
            min_ctx_len=10,
            max_length=None,
            max_ep_len=4096,
            action_tanh=True,
            sar=False,
            scale=1.,
            r_scale=None,
            rtg_no_q=False,
            infer_no_q=False,
            normr=False,
            q_weight_norm=False,
            prob_q_max=False,
            retriever=None,
            actor_use_retrieve=False,
            actor_mix_retrieve=False,
            random_act=False,
            **kwargs
    ):
        super().__init__(state_dim, act_dim, max_length=max_length)

        self.hidden_size = hidden_size
        config = transformers.GPT2Config(
            vocab_size=1,  # doesn't matter -- we don't use the vocab
            n_embd=hidden_size,
            **kwargs
        )
        self.config = config
        self.sar = sar
        self.scale = scale
        self.r_scale = r_scale
        self.rtg_no_q = rtg_no_q
        self.infer_no_q = infer_no_q
        self.normr = normr
        self.critic_extra_emb = critic_extra_emb
        self.use_softmax = use_softmax
        self.min_ctx_len = min_ctx_len
        self.ctx_len = ctx_len
        self.q_weight_norm = q_weight_norm
        self.prob_q_max = prob_q_max
        self.random_act = random_act
        # note: the only difference between this GPT2Model and the default Huggingface version
        # is that the positional embeddings are removed (since we'll add those ourselves)
        self.transformer = GPT2Model(config)
        self.actor_use_retrieve = actor_use_retrieve
        self.actor_mix_retrieve = actor_mix_retrieve

        self.embed_timestep = nn.Embedding(max_ep_len, hidden_size)
        self.embed_return = torch.nn.Linear(1, hidden_size)
        self.embed_rewards = torch.nn.Linear(1, hidden_size)
        self.embed_state = torch.nn.Linear(self.state_dim, hidden_size)
        self.embed_action = torch.nn.Linear(self.act_dim, hidden_size)

        self.embed_ln = nn.LayerNorm(hidden_size)
        # self.critic_ln = nn.LayerNorm(self.q_dim)

        # note: we don't predict states or returns for the paper
        self.predict_state = torch.nn.Linear(hidden_size, self.state_dim)
        self.predict_action = nn.Sequential(
            *([nn.Linear(hidden_size, self.act_dim)] + ([nn.Tanh()] if action_tanh else []))
        )
        self.predict_rewards = torch.nn.Linear(hidden_size, 1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.retriever = retriever

    def register_retriever(self, retriever):
        self.retriever = retriever
        
    def forward(self, states, actions, rewards=None, targets=None, returns_to_go=None, timesteps=None, attention_mask=None):

        batch_size, seq_length = states.shape[0], states.shape[1]

        if attention_mask is None:
            # attention mask for GPT: 1 if can be attended to, 0 if not
            attention_mask = torch.ones((batch_size, seq_length), dtype=torch.long, device=states.device)

        # embed each modality with a different head
        state_embeddings = self.embed_state(states)
        action_embeddings = self.embed_action(actions)
        returns_embeddings = self.embed_return(returns_to_go)
        reward_embeddings = self.embed_rewards(rewards / self.scale)
        if timesteps is not None:
            time_embeddings = self.embed_timestep(timesteps)

            # time embeddings are treated similar to positional embeddings
            state_embeddings = state_embeddings + time_embeddings
            action_embeddings = action_embeddings + time_embeddings
            returns_embeddings = returns_embeddings + time_embeddings
            reward_embeddings = reward_embeddings + time_embeddings

        # this makes the sequence look like (R_1, s_1, a_1, R_2, s_2, a_2, ...)
        # which works nice in an autoregressive sense since states predict actions
        if self.sar:
            stacked_inputs = torch.stack(
                (state_embeddings, action_embeddings, reward_embeddings), dim=1
            ).permute(0, 2, 1, 3).reshape(batch_size, 3*seq_length, self.hidden_size)
        else:
            stacked_inputs = torch.stack(
                (returns_embeddings, state_embeddings, action_embeddings), dim=1
            ).permute(0, 2, 1, 3).reshape(batch_size, 3*seq_length, self.hidden_size)
        stacked_inputs = self.embed_ln(stacked_inputs)

        # to make the attention mask fit the stacked inputs, have to stack it as well
        stacked_attention_mask = torch.stack(
            (attention_mask, attention_mask, attention_mask), dim=1
        ).permute(0, 2, 1).reshape(batch_size, 3*seq_length)

        # we feed in the input embeddings (not word indices as in NLP) to the model
        transformer_outputs = self.transformer(
            inputs_embeds=stacked_inputs,
            attention_mask=stacked_attention_mask,
        )
        x = transformer_outputs['last_hidden_state']

        # reshape x so that the second dimension corresponds to the original
        # returns (0), states (1), or actions (2); i.e. x[:,1,t] is the token for s_t
        x = x.reshape(batch_size, seq_length, 3, self.hidden_size).permute(0, 2, 1, 3)

        # get predictions
        if self.sar:
            action_preds = self.predict_action(x[:, 0])
            rewards_preds = self.predict_rewards(x[:, 1])
            state_preds = self.predict_state(x[:, 2])
        else:
            action_preds = self.predict_action(x[:, 1])
            state_preds = self.predict_state(x[:, 2])
            rewards_preds = None


        return state_preds, action_preds, rewards_preds

    
    def get_action(self, critic, states, actions, rewards=None, returns_to_go=None, timesteps=None, **kwargs):
        # we don't care about the past rewards in this model

        traj_states = states
        traj_actions = actions
        crt_ctx_len = states.shape[1]
        if self.prob_q_max:
            repeat = 50
        else:
            repeat = 1
        all_retri_s, all_retri_a, all_retri_rtg, all_retri_t, all_retri_r, all_retri_s1, all_retri_a1, _ = move_to_device(self.retriever(states[-1].detach().cpu().numpy(), actions[-1].detach().cpu().numpy()), states.device)
        all_retri_rtg = all_retri_rtg / self.scale
        all_retri_t[:] = timesteps[-1, -1]
        bs = returns_to_go.shape[0]
        if self.actor_use_retrieve:
            states = torch.cat([all_retri_s, states[-1:, None]], dim=1).reshape(1, -1, self.state_dim).repeat_interleave(repeats=repeat, dim=0)
            actions = torch.cat([all_retri_a, actions[-1:, None]], dim=1).reshape(1, -1, self.act_dim).repeat_interleave(repeats=repeat, dim=0)
            rewards = torch.cat([all_retri_r.reshape(1, -1, 1), rewards[-1:, None]], dim=1).repeat_interleave(repeats=repeat, dim=0)
            timesteps = torch.cat([all_retri_t.reshape(1, -1), timesteps[-1:, -1:]], dim=1).reshape(1, -1).repeat_interleave(repeats=repeat, dim=0)
            retri_rtg = all_retri_rtg.reshape(1,-1, 1).repeat_interleave(repeats=repeat, dim=0) 
            # retri_fmr = all_retri_fmr.reshape(1,-1, 1).repeat_interleave(repeats=50, dim=0)
            bs = returns_to_go.shape[0]
            if repeat == 1:
                returns_to_go = returns_to_go[0,0,None].reshape(1, -1, 1)
            else:
                returns_to_go = returns_to_go[:,0,None].reshape(bs, -1, 1).repeat_interleave(repeats=repeat // bs, dim=0)
                returns_to_go = torch.cat([returns_to_go, torch.randn((repeat-returns_to_go.shape[0], returns_to_go.shape[1], 1), device=returns_to_go.device)], dim=0)
            returns_to_go = torch.cat([retri_rtg, returns_to_go], dim=1)
            # returns_to_go = torch.cat([retri_fmr, returns_to_go], dim=1)
            traj_states = traj_states.reshape(1, -1, self.state_dim).repeat_interleave(repeats=repeat, dim=0)
            traj_actions = traj_actions.reshape(1, -1, self.act_dim).repeat_interleave(repeats=repeat, dim=0)
        elif self.actor_mix_retrieve:
            states = torch.cat([states[None, :], all_retri_s], dim=1).reshape(1, -1, self.state_dim)
            actions = torch.cat([actions[None, :], all_retri_a], dim=1).reshape(1, -1, self.act_dim)
            rewards = torch.cat([rewards[None, :], all_retri_r.reshape(1, -1, 1)], dim=1)
            timesteps = torch.cat([timesteps[None, :, 0], all_retri_t.reshape(1, -1)], dim=1).reshape(1, -1)
            retri_rtg = all_retri_rtg.reshape(1,-1, 1)
            # retri_fmr = all_retri_fmr.reshape(1,-1, 1).repeat_interleave(repeats=50, dim=0)
            # bs = returns_to_go.shape[0]
            traj_rtg = returns_to_go[0,:-1].reshape(1, -1, 1)
            target_rtg = returns_to_go[0,0].reshape(1, -1, 1)
            returns_to_go = torch.cat([traj_rtg, retri_rtg, target_rtg], dim=1)
            # returns_to_go = torch.cat([retri_fmr, returns_to_go], dim=1)
            traj_states = traj_states.reshape(1, -1, self.state_dim)
            traj_actions = traj_actions.reshape(1, -1, self.act_dim)
            
        else:
            states = states.reshape(1, -1, self.state_dim).repeat_interleave(repeats=repeat, dim=0)
            actions = actions.reshape(1, -1, self.act_dim).repeat_interleave(repeats=repeat, dim=0)
            rewards = rewards.reshape(1, -1, 1).repeat_interleave(repeats=repeat, dim=0)
            timesteps = timesteps.reshape(1, -1).repeat_interleave(repeats=repeat, dim=0)
            
            traj_states = states
            traj_actions = actions
            

            if repeat == 1:
                returns_to_go = returns_to_go[0,0,None].reshape(1, -1, 1)
            else:
                returns_to_go = returns_to_go[:,0,None].reshape(bs, -1, 1).repeat_interleave(repeats=repeat // bs, dim=0)
                returns_to_go = torch.cat([returns_to_go, torch.randn((repeat-returns_to_go.shape[0], returns_to_go.shape[1], 1), device=returns_to_go.device)], dim=0)
            
        # returns_to_go = returns_to_go + torch.randn_like(returns_to_go, device=returns_to_go.device) * 1
        if self.actor_use_retrieve:
            max_length = self.ctx_len + 1
        elif self.actor_mix_retrieve:
            max_length = self.max_length + self.ctx_len
        else:
            max_length = self.max_length
            
        if max_length is not None:
            states = states[:,-max_length:]
            actions = actions[:,-max_length:]
            traj_states = traj_states[:, -max_length:]
            traj_actions = traj_actions[:, -max_length:]
            returns_to_go = returns_to_go[:,-max_length:]
            rewards = rewards[:,-max_length:]
            timesteps = timesteps[:,-max_length:]

            # padding
            attention_mask = torch.cat([torch.zeros(max_length-states.shape[1]), torch.ones(states.shape[1])])
            attention_mask = attention_mask.to(dtype=torch.long, device=states.device).reshape(1, -1).repeat_interleave(repeats=repeat, dim=0)
            states = torch.cat(
                [torch.zeros((states.shape[0], max_length-states.shape[1], self.state_dim), device=states.device), states],
                dim=1).to(dtype=torch.float32)
            traj_states = torch.cat(
                [torch.zeros((traj_states.shape[0], max_length-traj_states.shape[1], self.state_dim), device=traj_states.device), traj_states],
                dim=1).to(dtype=torch.float32)
            traj_actions = torch.cat(
                [torch.zeros((traj_actions.shape[0], max_length-traj_actions.shape[1], self.act_dim), device=traj_actions.device), traj_actions],
                dim=1).to(dtype=torch.float32)
            returns_to_go = torch.cat(
                [torch.zeros((returns_to_go.shape[0], max_length-returns_to_go.shape[1], 1), device=returns_to_go.device), returns_to_go],
                dim=1).to(dtype=torch.float32)
            timesteps = torch.cat(
                [torch.zeros((timesteps.shape[0], max_length-timesteps.shape[1]), device=timesteps.device), timesteps],
                dim=1
            ).to(dtype=torch.long)
            rewards = torch.cat(
                [torch.zeros((rewards.shape[0], max_length-rewards.shape[1], 1), device=rewards.device), rewards],
                dim=1
            ).to(dtype=torch.float32)

            actions = torch.cat(
                [torch.zeros((actions.shape[0], max_length-actions.shape[1], self.act_dim), device=actions.device), actions],
                dim=1).to(dtype=torch.float32)
        else:
            attention_mask = None

        # returns_to_go[bs:, -1] = returns_to_go[bs:, -1] + torch.randn_like(returns_to_go[bs:, -1]) * 0.1
        # if not self.rtg_no_q:
        #     # returns_to_go[-1, -1] = critic.q_min(states[-1:, -2], actions[-1:, -2]).flatten() - rewards[-1, -2] / self.scale
        #     q = critic(traj_states[-1:, -1], traj_actions[-1:, -1], 
        #                             all_retri_s, all_retri_a, 
        #                             all_retri_s1, all_retri_a1, 
        #                             all_retri_r.unsqueeze(0)/self.r_scale)
        #     returns_to_go[-1, -1] = q.flatten() - rewards[-1, -2] / self.r_scale 
        _, action_preds, return_preds = self.forward(states, actions, rewards, None, returns_to_go=returns_to_go, timesteps=timesteps, attention_mask=attention_mask if not self.actor_use_retrieve else None, **kwargs)
    
        

        state_rpt = traj_states[:, -1, :]
        action_preds = action_preds[:, -1, :]

        # with retrieve, we always use the selected context
        # if crt_ctx_len < self.min_ctx_len:
        #     return action_preds[0]
        
        all_retri_s = all_retri_s.repeat(repeat, 1, 1)
        all_retri_a = all_retri_a.repeat(repeat, 1, 1)
        all_retri_r = all_retri_r.repeat(repeat, 1, 1)
        all_retri_s1 = all_retri_s1.repeat(repeat, 1, 1)
        all_retri_a1 = all_retri_a1.repeat(repeat, 1, 1)
        # action_preds = action_preds + torch.randn_like(action_preds, device=action_preds.device) * 0.01
        adv, q, v = critic(state_rpt, action_preds, 
                                    all_retri_s, all_retri_a, 
                                    all_retri_s1, all_retri_a1, 
                                    all_retri_r/self.r_scale) * self.r_scale
        q_value = q.flatten()
        # q_value_softmax = F.softmax(q_value, dim=-1)
        idx = torch.argmax(q_value)
        return action_preds[idx]