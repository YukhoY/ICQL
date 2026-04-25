import torch
from torch.utils.data import Dataset, IterableDataset, DataLoader
import numpy as np
import random
from pathlib import Path
import pickle
from tqdm import tqdm
# from sklearn.cluster import KMeans
import faiss


def discount_cumsum(x, gamma):
    discount_cumsum = np.zeros_like(x)
    discount_cumsum[-1] = x[-1]
    for t in reversed(range(x.shape[0]-1)):
        discount_cumsum[t] = x[t] + gamma * discount_cumsum[t+1]
    return discount_cumsum

def mean_future_reward(x):
    future_rewards = discount_cumsum(x, gamma=1.0)
    future_avg_reward = future_rewards / np.arange(len(future_rewards), 0, -1)
    return future_avg_reward

class TransitionRetriDataset(IterableDataset):
    def __init__(self, data, ctx_len, nK, state_dim, act_dim, state_mean, state_std, scale, retriever, 
                 retri_data_path=None, no_retri=False, weight_reward=False, retri_mode='state', **kwargs):
        self._data = data
        self.ctx_len = ctx_len
        self.nK = nK
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.state_mean = state_mean
        self.state_std = state_std
        self.scale = scale
        self.retriever: Retriever = retriever
        self.no_retri = no_retri
        self.weight_reward = weight_reward
        self.retri_mode = retri_mode
        if not no_retri:
            self.retri_data_path = Path(retri_data_path)
            if self.retri_data_path is None or not self.retri_data_path.exists():
                self.prefetch_index()
                print(f"Retrieval index saved to {self.retri_data_path}")
            else:
                self.load_retrieval_data()
                print(f"Retrieval index loaded from {self.retri_data_path}")
        self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.tensorize(self._data)

    def prefetch_index(self):
        self._data['topk'] = np.empty((self._data['observations'].shape[0], self.ctx_len))
        self._data['topk_dist'] = np.empty((self._data['observations'].shape[0], self.ctx_len))
        
        # for i, traj in tqdm(enumerate(self._data), total=len(self._data), desc='Caching retrieval index', dynamic_ncols=True):
        norm_obs = (self._data['observations'] - self.state_mean) / self.state_std
        topk_indices, topk_distances = self.retriever.retrieve_index(norm_obs, self._data['actions'], K=self.ctx_len, return_distances=True, exclude_first=True)
        self._data['topk'] = topk_indices
        self._data['topk_dist'] = topk_distances
        
        self._data['next_topk'] = np.empty((self._data['observations'].shape[0], self.ctx_len))
        self._data['next_topk_dist'] = np.empty((self._data['observations'].shape[0], self.ctx_len))
        norm_next_obs = (self._data['next_observations'] - self.state_mean) / self.state_std
        next_topk_indices, next_topk_distances = self.retriever.retrieve_index(norm_next_obs, self._data['next_actions'], K=self.ctx_len, return_distances=True, exclude_first=True)
        self._data['next_topk'] = next_topk_indices
        self._data['next_topk_dist'] = next_topk_distances
        
        if self.retri_data_path is not None:
            self.save_retrieval_data()

    def save_retrieval_data(self): 
        with open(self.retri_data_path, 'wb') as f:
            pickle.dump(self._data, f)
        print( f"Retrieval index saved to {self.retri_data_path}")
        
    def load_retrieval_data(self):
        with open(self.retri_data_path, 'rb') as f:
            self._data = pickle.load(f)

    def _to_tensor(self, data: np.ndarray) -> torch.Tensor:
        return torch.tensor(data, dtype=torch.float32, device=self._device)
    
    # def tensorize(self, data):        
    #     n_transitions = data["observations"].shape[0]
    #     self._states = self._to_tensor(data["observations"])
    #     self._actions = self._to_tensor(data["actions"])
    #     self._rewards = self._to_tensor(data["rewards"][..., None])
    #     self._next_states = self._to_tensor(data["next_observations"])
    #     self._dones = self._to_tensor(data["terminals"][..., None])
    #     self._topk = self._to_tensor(data["topk"])
    #     self._topk_dist = self._to_tensor(data["topk_dist"])
    #     self._next_topk = self._to_tensor(data["next_topk"])
    #     self._next_topk_dist = self._to_tensor(data["next_topk_dist"])
    #     self._size = n_transitions
        # return self._states, self._actions, self._rewards, self._next_states, self._dones
        
    def tensorize(self, data):        
        n_transitions = data["observations"].shape[0]
        self._states = data["observations"]
        self._actions = data["actions"]
        self._rewards = data["rewards"][..., None]
        self._next_states = data["next_observations"]
        self._next_actions = data["next_actions"]
        self._dones = data["terminals"][..., None]
        if not self.no_retri:
            self._topk = data["topk"]
            self._topk_dist = data["topk_dist"]
            self._next_topk = data["next_topk"]
            self._next_topk_dist = data["next_topk_dist"]
        self._size = n_transitions
    
    def __len__(self):
        return self._size
    
    # def __getitem__(self, idx):
    def __iter__(self):
        while True:
            idx = np.random.randint(0, self._size)
            state = (self._states[idx] - self.state_mean) / self.state_std
            action = self._actions[idx]
            reward = self._rewards[idx]
            next_state = (self._next_states[idx] - self.state_mean) / self.state_std
            next_action = self._next_actions[idx]
            done = self._dones[idx].astype(np.int32)
            if not self.no_retri:
                retri_topk = self._topk[idx]
                retri_next_topk = self._next_topk[idx]
                retri_topk_dist = self._topk_dist[idx]
                retri_next_topk_dist = self._next_topk_dist[idx]
                retri_s, retri_a, retri_r, retri_s1, retri_a1 = self.retriever.retrieve_by_index(retri_topk)
                retri_next_s, retri_next_a, retri_next_r, retri_next_s1, retri_next_a1 = self.retriever.retrieve_by_index(retri_next_topk)
                if self.weight_reward:
                    retri_r = retri_r * retri_topk_dist.reshape(-1, 1)
                    retri_next_r = retri_next_r * retri_next_topk_dist.reshape(-1, 1)
                yield state, action, reward, done, next_state, next_action, retri_s, retri_a, retri_r, retri_s1, retri_a1, retri_next_s, retri_next_a, retri_next_r, retri_next_s1, retri_next_a1
            else:
                yield state, action, reward, done, next_state, next_action
     
class Retriever:
    def __init__(self, data, max_len, state_mean, state_std, scale, nK, rtg_gamma=1.0, embedder=None, index_path=None, retri_mode='state'):
        self._data = data
        self.max_len = max_len
        self.state_mean = state_mean
        self.state_std = state_std
        self.scale = scale
        self.nK = nK
        self.rtg_gamma = rtg_gamma
        self.embedder = embedder
        self.index_path = index_path
        self.retri_mode = retri_mode  # top_rtg, diver_action, top_reward, top_mean (future mean reward)
        self.preprocess_trajectories()  # assuming preprocess_trajectories is consistent with the index computation
        if self.index_path is not None and Path(self.index_path).exists():
            self.load_index()
            print(f"Index loaded from {self.index_path}")
        else:
            self.compute_index()
            print(f"Index cached to {self.index_path}")
            
    def load_index(self):
        res = faiss.StandardGpuResources()
        res.setTempMemory(0)
        cpu_indexer = faiss.read_index(self.index_path)
        self.indexer = faiss.index_cpu_to_gpu(res, 0, cpu_indexer)
        
    def preprocess_trajectories(self):
        self.r = self._data['rewards']
        self.s = (self._data['observations'] - self.state_mean) / self.state_std
        self.a = self._data['actions']
        self.s1 = (self._data['next_observations'] - self.state_mean) / self.state_std
        self.a1 = self._data['next_actions']
        if self.embedder is not None:
            self.s_embed = self.embedder(torch.from_numpy(self.s).to('cuda')).cpu().numpy()
        else:
            self.s_embed = self.s
        self.s_embed = self.s_embed / (np.linalg.norm(self.s_embed, axis=1, keepdims=True) + 1e-6)

        
    def compute_index(self):
        index_flat = faiss.IndexFlatIP(self.s_embed.shape[1])
        res = faiss.StandardGpuResources()
        res.setTempMemory(0)
        gpu_index = faiss.index_cpu_to_gpu(res, 0, index_flat)
        gpu_index.add(self.s_embed)
        self.indexer = gpu_index
        # self.s_jax = jnp.array(self.s)
        if self.index_path is not None:
            cpu_index = faiss.index_gpu_to_cpu(self.indexer)
            faiss.write_index(cpu_index, self.index_path)
            
    def __call__(self, state, action, K=None, nK=None, exclude_first=False):
        # Input states should have been normalized
        return self.retrieve(state, action, K=K, nK=nK, exclude_first=exclude_first)
    
    def retrieve_index(self, state, action=None, K=None, nK=None, exclude_first=True, return_distances=False):        
        # Input states should have been normalized
        if K is None:
            K = self.max_len
        
        if nK is None:
            nK = self.nK
        
        if state.ndim == 1: 
            state = state.reshape(1, -1)
        
        if self.embedder is not None:
            state_embed = self.embedder(torch.from_numpy(state).to('cuda')).cpu().numpy()
        else:
            state_embed = state
            
        state_embed = state_embed / (np.linalg.norm(state_embed, axis=1, keepdims=True) + 1e-6)
        
        if self.retri_mode == 'random':
            top_k_indices = np.random.randint(0, len(self.s), (state.shape[0], K))
            top_k_distances = np.ones_like(top_k_indices)
            
        else:
            D, I = self.indexer.search(state_embed, nK+1)
            
            if exclude_first:
                top_nk_indices = I[:, 1:nK+1]
                top_nk_distances = D[:, 1:nK+1]
            else:
                top_nk_indices = I[:, :nK]
                top_nk_distances = D[:, :nK]
            
            if self.retri_mode == 'diver_action':
                raise NotImplementedError("Diver action retrieval is not implemented yet")
                
            elif self.retri_mode == 'top_reward':
                rewards = self.r[top_nk_indices]
                top_reward_index = np.argsort(rewards, axis=1)[:, -K:]
                top_k_indices = np.take_along_axis(top_nk_indices, top_reward_index, axis=1).astype(int)
                top_k_distances = np.take_along_axis(top_nk_distances, top_reward_index, axis=1)
                
            elif self.retri_mode == 'state' or self.retri_mode == 'no':
                top_k_indices = top_nk_indices[:, :K]
                top_k_distances = top_nk_distances[:, :K]
                            
            else:
                raise NotImplementedError(f"Retrieval mode {self.retri_mode} is not implemented yet")
        
        if return_distances:
            return top_k_indices, top_k_distances
        else:
            return top_k_indices
    
    def retrieve_by_index(self, top_k_indices):        
        top_k_indices = top_k_indices.astype(int)
        all_retri_s = self.s[top_k_indices]
        all_retri_a = self.a[top_k_indices]
        # all_retri_rtg = self.rtg[top_k_indices].reshape(-1, 1)
        # all_retri_t = self.t[top_k_indices].reshape(-1, 1)
        all_retri_r = self.r[top_k_indices].reshape(-1, 1)
        all_retri_s1 = self.s1[top_k_indices]
        all_retri_a1 = self.a1[top_k_indices]
        # all_retri_fmr = self.fmr[top_k_indices].reshape(-1, 1)

        all_retri_s = torch.from_numpy(all_retri_s).float()
        all_retri_a = torch.from_numpy(all_retri_a).float()
        # all_retri_rtg = torch.from_numpy(all_retri_rtg).float()
        # all_retri_t = torch.from_numpy(all_retri_t).long()
        all_retri_r = torch.from_numpy(all_retri_r).float()
        all_retri_s1 = torch.from_numpy(all_retri_s1).float()
        all_retri_a1 = torch.from_numpy(all_retri_a1).float()
        # all_retri_fmr = torch.from_numpy(all_retri_fmr).float() 
        
        # The states to be returned are already normalized
        return all_retri_s, all_retri_a, all_retri_r, all_retri_s1, all_retri_a1
    
    def retrieve(self, state, action, K=None, nK=None, exclude_first=False, return_distances=False):
        if return_distances:
            top_k_indices, top_k_distances = self.retrieve_index(state, action, K=K, nK=nK, exclude_first=exclude_first, return_distances=return_distances)
            return self.retrieve_by_index(top_k_indices), top_k_distances
        else:
            top_k_indices = self.retrieve_index(state, action, K=K, nK=nK, exclude_first=exclude_first)
            return self.retrieve_by_index(top_k_indices)
    