import torch
import torch.nn as nn
import torch.nn.functional as F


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
        return Output / N # / N


class AccTD0Transformer(nn.Module):
    def __init__(self, n_layer, n_head, d, var=1, mean=0, use_softmax=False, q_weight_norm=False):
        super(AccTD0Transformer, self).__init__()
        self.register_parameter('allC', torch.nn.Parameter(torch.zeros(n_layer, n_head, d, d)))
        self.register_parameter('allP', torch.nn.Parameter(torch.zeros(n_layer, n_head, 2*d, 2*d)))
        self.allP.requires_grad = False
        with torch.no_grad():
            # Initialize all heads in a single operation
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
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.P_full_cache = {}
        

    def forward(self, Z, mask=None, causal_mask=None, output_mask=None):
        B, N, _ = Z.shape
        ext = Z.shape[2] - 2 * self.d
        d = Z.shape[2] - ext
        
        if hasattr(self, 'Q_tempelate'):
            Q = self.Q_tempelate
        else:
            Q = torch.cat([-self.allC[0,0], self.allC[0,0]], dim=1)
            Q = torch.cat([Q, torch.zeros_like(Q).to(self.device)], dim=0).T
            Q_full = torch.cat([Q, torch.zeros(ext, d).to(self.device)], dim=0)
            Q_full = torch.cat([Q_full, torch.zeros(d+ext, ext).to(self.device)], dim=1)
            self.Q_tempelate = torch.zeros_like(Q_full).to(self.device)
        # Precompute P_full for each layer and head if not already cached
        for i in range(self.n_layer):
            for j in range(self.n_head):
                if (i, j) not in self.P_full_cache:
                    P = self.allP[i, j, :, :]
                    P_up = torch.cat([P, torch.zeros(P.shape[0], ext).to(self.device)], dim=1)
                    P_btm = torch.cat([torch.zeros(ext, P.shape[1]).to(self.device), torch.eye(ext).to(self.device)], dim=1)
                    P_full = torch.cat([P_up, P_btm], dim=0).contiguous()
                    self.P_full_cache[(i, j)] = P_full
                    
        for i in range(self.n_layer):
            Zi = Z
            residues = 0
            for j in range(self.n_head):
                # Pij = self.allP[i,j,:,:]
                P_full = self.P_full_cache[(i, j)]
                Cij = self.allC[i,j,:,:]
                if self.q_weight_norm:
                    gi = self.g[i,j,:,:]
                    Cij = gi * Cij / (torch.norm(Cij, dim=None, keepdim=True) + 1e-6)
                # Qij_C = torch.cat([-Cij,Cij],axis=1)
                # Qij = torch.cat([Qij_C, torch.zeros_like(Qij_C).to(self.device)],axis=0).T
                Q_full = self.Q_tempelate.clone()
                Q_full[:self.d, :self.d] = -Cij
                Q_full[self.d:2*self.d, :self.d] = Cij
                residues = residues + self.attention(P_full, Q_full, Zi, mask=mask, causal_mask=causal_mask, output_mask=output_mask, ext=ext)
            Z = Zi + residues
        return Z

    def attention(self, P_full, Q_full, Z, mask=None, causal_mask=None, output_mask=None, activation=None, ext=0):
        B = Z.shape[0]
        # ext = Z.shape[2] - P.shape[1]
        d = Z.shape[2] - ext
        N = Z.shape[1] - ext
        # P_up =  torch.cat([P, torch.zeros(d, ext).to(self.device)], dim=1)
        # P_btm = torch.cat([torch.zeros(ext, d).to(self.device), torch.eye(ext).to(self.device)], dim=1)
        # P_full = torch.cat([P_up, P_btm], dim=0)
        # Q_full = torch.cat([Q, torch.zeros(ext, d).to(self.device)], dim=0)
        # Q_full = torch.cat([Q_full, torch.zeros(d+ext, ext).to(self.device)], dim=1)
        
        Attn = torch.matmul(torch.matmul(Z, Q_full), Z.transpose(-2, -1))
        if causal_mask is not None:
            Attn = Attn * causal_mask
        if activation is not None:
            Attn = activation(Attn)
        
        # key = torch.matmul(P_full, Z)
        key = torch.matmul(Z, P_full.transpose(-2, -1))
        
        if mask is not None:
            A = torch.eye(mask.shape[1]).to(self.device).repeat(B, 1, 1)
            A = A * mask
            if self.use_softmax:
                Attn = F.softmax(Attn - Attn.max() - (1-mask)*1e8, dim=-1)
            Output = torch.matmul(torch.matmul(Attn, A), key)
        else:
            A = torch.eye(N+1).to(self.device)
            A[N,N] = 0
            if self.use_softmax:
                Attn = F.softmax(Attn - Attn.max(), dim=-1)
            Output = torch.matmul(torch.matmul(Attn, A), key)
        if output_mask is not None:
            output_mask = torch.cat([torch.zeros(output_mask.shape[0], d).to(self.device), output_mask], dim=1)
            Output = Output * output_mask
        return Output / N
    
    
class AccTD0Transformer2(nn.Module):
    def __init__(self, n_layer, n_head, d, var=1, mean=0, use_softmax=False, q_weight_norm=False):
        super(AccTD0Transformer2, self).__init__()
        self.register_parameter('allC', torch.nn.Parameter(torch.zeros(n_layer, n_head, d, d)))
        self.register_parameter('allP', torch.nn.Parameter(torch.zeros(n_layer, n_head, 2*d, 2*d)))
        self.allP.requires_grad = False
        with torch.no_grad():
            # Initialize all heads in a single operation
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
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.P_full_cache = {}
        

    def forward(self, Z, mask=None, causal_mask=None, output_mask=None):
        B, N, _ = Z.shape
        ext = Z.shape[2] - 2 * self.d
        d = Z.shape[2] - ext
        
        if hasattr(self, 'Q_tempelate'):
            Q = self.Q_tempelate
        else:
            Q = torch.cat([-self.allC[0,0], self.allC[0,0]], dim=1)
            Q = torch.cat([Q, torch.zeros_like(Q).to(self.device)], dim=0).T
            Q_full = torch.cat([Q, torch.zeros(ext, d).to(self.device)], dim=0)
            Q_full = torch.cat([Q_full, torch.zeros(d+ext, ext).to(self.device)], dim=1)
            self.Q_tempelate = torch.zeros_like(Q_full).to(self.device)
        # Precompute P_full for each layer and head if not already cached
        for i in range(self.n_layer):
            for j in range(self.n_head):
                if (i, j) not in self.P_full_cache:
                    P = self.allP[i, j, :, :]
                    P_up = torch.cat([P, torch.zeros(P.shape[0], ext).to(self.device)], dim=1)
                    P_btm = torch.cat([torch.zeros(ext, P.shape[1]).to(self.device), torch.eye(ext).to(self.device)], dim=1)
                    P_full = torch.cat([P_up, P_btm], dim=0).contiguous()
                    self.P_full_cache[(i, j)] = P_full
                    
        for i in range(self.n_layer):
            Zi = Z
            residues = 0
            for j in range(self.n_head):
                # Pij = self.allP[i,j,:,:]
                P_full = self.P_full_cache[(i, j)]
                Cij = self.allC[i,j,:,:]
                if self.q_weight_norm:
                    gi = self.g[i,j,:,:]
                    Cij = gi * Cij / (torch.norm(Cij, dim=None, keepdim=True) + 1e-6)
                # Qij_C = torch.cat([-Cij,Cij],axis=1)
                # Qij = torch.cat([Qij_C, torch.zeros_like(Qij_C).to(self.device)],axis=0).T
                Q_full = self.Q_tempelate.clone()
                Q_full[:self.d, :self.d] = -Cij
                Q_full[self.d:2*self.d, :self.d] = Cij
                residues = residues + self.attention(P_full, Q_full, Zi, mask=mask, causal_mask=causal_mask, output_mask=output_mask, ext=ext)
            Z = Zi + residues
        return Z

    def attention(self, P_full, Q_full, Z, mask=None, causal_mask=None, output_mask=None, activation=None, ext=0):
        B = Z.shape[0]
        # ext = Z.shape[2] - P.shape[1]
        d = Z.shape[2] - ext
        N = Z.shape[1] - ext
        # P_up =  torch.cat([P, torch.zeros(d, ext).to(self.device)], dim=1)
        # P_btm = torch.cat([torch.zeros(ext, d).to(self.device), torch.eye(ext).to(self.device)], dim=1)
        # P_full = torch.cat([P_up, P_btm], dim=0)
        # Q_full = torch.cat([Q, torch.zeros(ext, d).to(self.device)], dim=0)
        # Q_full = torch.cat([Q_full, torch.zeros(d+ext, ext).to(self.device)], dim=1)
        
        Attn = torch.matmul(torch.matmul(Z, Q_full), Z.transpose(-2, -1))
        if causal_mask is not None:
            Attn = Attn * causal_mask
        if activation is not None:
            Attn = activation(Attn)
        
        # key = torch.matmul(P_full, Z)
        key = torch.matmul(Z, P_full.transpose(-2, -1))
        
        if mask is not None:
            A = torch.eye(mask.shape[1]).to(self.device).repeat(B, 1, 1)
            A = A * mask
            if self.use_softmax:
                Attn = F.softmax(Attn - Attn.max() - (1-mask)*1e8, dim=-1)
            Output = torch.matmul(torch.matmul(Attn, A), key)
        else:
            # A = torch.eye(N+1).to(self.device)
            # A[N,N] = 0
            if self.use_softmax:
                Attn = F.softmax(Attn - Attn.max(), dim=-1)
            Attn[:, :, -1] = 0
            Output = torch.matmul(Attn, key)
        if output_mask is not None:
            output_mask = torch.cat([torch.zeros(output_mask.shape[0], d).to(self.device), output_mask], dim=1)
            Output = Output * output_mask
        return Output / N
    
class NewerTransformer(nn.Module):
    def __init__(self, n_layer, n_head=1, d=64, context_len=20, var=1, mean=0, use_softmax=False, q_weight_norm=False):
        super(NewerTransformer, self).__init__()
        self.register_parameter('allC', torch.nn.Parameter(torch.zeros(n_layer, d, d)))
        # self.allC = [nn.Parameter(torch.zeros(d, d)) for _ in range(n_layer)]
        # for i in range(n_layer):
        #     self.register_parameter(f'allC_{i}', self.allC[i])
        self.register_parameter('allP', torch.nn.Parameter(torch.zeros(n_layer, n_head, 2*d, 2*d)))
        self.allP.requires_grad = False
        with torch.no_grad():
            # Initialize all heads in a single operation
            # for i in range(n_layer):
            #     torch.nn.init.xavier_normal_(self.allC[i], gain=0.1)
            torch.nn.init.uniform_(self.allC, -0.001, 0.001)
        print(f"Register C with shape: {self.allC.shape}, mean: {self.allC.mean()}, std: {self.allC.std()}")
        self.n_layer = n_layer
        self.d = d
        self.qd = 2*d
        self.use_softmax = use_softmax
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.P_full_cache = {}
        self.context_len = context_len
        self.Q_tempelate = torch.zeros(2*d, d).to(self.device)
        self.normalizer = torch.sqrt(torch.tensor(2*d, dtype=torch.float32)).to(self.device)

    def forward(self, Z, mask=None, causal_mask=None, output_mask=None):
        B, N, _ = Z.shape
        # ext = Z.shape[2] - 2 * self.d
        # d = 2 * self.d  # Z.shape[2] - ext
        # self.output_placeholder = torch.zeros_like(Z).to(self.device)
        query = Z[:,:,:self.qd]
        key = Z[:,:,:self.d].transpose(-2, -1)
        value = Z[:, :, -1:]
                            
        for i in range(self.n_layer):
            Cij = self.allC[i]
            
            Q_full = torch.cat([-Cij,Cij],dim=0)
            
            Attn = torch.matmul(torch.matmul(query, Q_full), key) / self.normalizer
            Attn[:, :, -1] = 0
            residues = torch.matmul(Attn, value) / (N-1)
                        
            value = value + residues
            
        return value

class NewestTransformer(nn.Module):
    def __init__(self, n_layer, n_head=1, d=64, context_len=20, var=1, mean=0, use_softmax=False, q_weight_norm=False):
        super(NewestTransformer, self).__init__()
        self.register_parameter('allC', torch.nn.Parameter(torch.zeros(n_layer, d, d)))
        # self.allC = [nn.Parameter(torch.zeros(d, d)) for _ in range(n_layer)]
        # for i in range(n_layer):
        #     self.register_parameter(f'allC_{i}', self.allC[i])
        self.register_parameter('allP', torch.nn.Parameter(torch.zeros(n_layer, n_head, 2*d, 2*d)))
        self.allP.requires_grad = False
        with torch.no_grad():
            # Initialize all heads in a single operation
            # for i in range(n_layer):
            #     torch.nn.init.xavier_normal_(self.allC[i], gain=0.1)
            torch.nn.init.uniform_(self.allC, -0.001, 0.001)
        print(f"Register C with shape: {self.allC.shape}, mean: {self.allC.mean()}, std: {self.allC.std()}")
        self.n_layer = n_layer
        self.d = d
        self.qd = 2*d
        self.use_softmax = use_softmax
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.P_full_cache = {}
        self.context_len = context_len
        # self.Q_tempelate = torch.zeros(2*d, d).to(self.device)
        self.normalizer = torch.sqrt(torch.tensor(2*d, dtype=torch.float32)).to(self.device)
        
        
    def forward(self, Z, mask=None, causal_mask=None, output_mask=None):
        B, N, _ = Z.shape
        
        l = self.n_layer
        d = self.d
        allQ = torch.cat([-self.allC, self.allC], dim=1)
        blockQ = torch.zeros((2 * l * d, l * d), device=self.device)

        for i in range(l):
            blockQ[i * 2 * d: (i + 1) * 2 * d, i * d: (i + 1) * d] = allQ[i]
        value = Z[:, :, -1:]
        query = Z[:,:,:2*d].repeat(1, 1, l)
        key = Z[:,:,:d].transpose(-2, -1)
        block_key = torch.zeros((B, d * l, N * l), device=self.device)
        for i in range(l):
            block_key[:, i * d:(i + 1) * d, i * N:(i + 1) * N] = key
        Attn = torch.matmul(torch.matmul(query, blockQ), block_key) / self.normalizer
        for i in range(l):
            atn = Attn[:, :, i * N:(i + 1) * N]
            # atn[:, :, -1] = 0
            mask = torch.ones_like(atn)
            mask[:, :, -1] = 0  # 最后一列不保留
            atn = atn * mask
            residues = torch.matmul(atn, value) / (N-1)
            value = value + residues
            
        return value