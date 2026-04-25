import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
import time
import copy
from tqdm import tqdm, trange
from torch.optim.lr_scheduler import CosineAnnealingLR
from decision_transformer.models.prob_mlp_actor import Actor
from decision_transformer.models.simple_critic import Critic
import wandb
from einops import rearrange
import os

def move_to_device(batch, device):
    return tuple(tensor.to(device) for tensor in batch)

class EMA():
    '''
        empirical moving average
    '''
    def __init__(self, beta):
        super().__init__()
        self.beta = beta

    def update_model_average(self, ma_model, current_model):
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new
    
class Trainer:

    def __init__(self, 
                actor: Actor, 
                critic: Critic, 
                value: Critic,
                batch_size, 
                tau,
                discount,
                get_batch, 
                loss_fn, 
                max_len=None,
                ctx_len=None,
                min_ctx_len=1,
                eval_fns=None,
                max_q_backup=False,
                eta=1.0,
                eta2=1.0,
                beta=0,
                ema_decay=0.995,
                step_start_ema=1000,
                update_ema_every=5,
                lr=3e-4,
                critic_lr=3e-4,
                weight_decay=1e-4,
                lr_decay=False,
                lr_maxt=100000,
                lr_min=0.,
                grad_norm=1.0,
                scale=1.0,
                r_scale=1.0,
                k_rewards=True,
                use_discount=True,
                use_target=False,
                target_update_every=1,
                use_state_loss=False,
                policy_noise=0.2,
                noise_clip=0.5,
                min_action=-1,
                max_action=1,
                policy_freq=2,
                no_retri=False,
                **kwargs
            ):
        
        self.actor = actor
        self.critic = critic
        self.value = value
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(),
                                                lr=lr, weight_decay=weight_decay)

        self.actor_target = copy.deepcopy(self.actor)
        
        self.step_start_ema = step_start_ema
        self.ema = EMA(ema_decay)
        self.ema_model = copy.deepcopy(self.actor)
        self.update_ema_every = update_ema_every
        
        self.target_update_every = target_update_every
        
        self.critic_target = copy.deepcopy(self.critic)  # now we can try it
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(),
                                                 lr=critic_lr, weight_decay=weight_decay)

        if lr_decay:
            self.actor_lr_scheduler = CosineAnnealingLR(self.actor_optimizer, T_max=lr_maxt, eta_min=lr_min)
            self.critic_lr_scheduler = CosineAnnealingLR(self.critic_optimizer, T_max=lr_maxt, eta_min=lr_min)

        self.batch_size = batch_size
        self.get_batch = get_batch
        self.loss_fn = loss_fn
        self.max_len = max_len
        self.ctx_len = ctx_len
        self.min_ctx_len = min_ctx_len
        self.eval_fns = [] if eval_fns is None else eval_fns
        self.diagnostics = dict()
        self.tau = tau
        self.max_q_backup = max_q_backup
        self.discount = discount
        self.grad_norm = grad_norm
        if self.grad_norm < 0:
            self.grad_norm = torch.inf
        self.eta = eta
        self.eta2 = eta2
        self.beta = beta
        self.policy_freq = policy_freq
        self.lr_decay = lr_decay
        self.scale = scale
        self.r_scale = r_scale
        self.k_rewards = k_rewards
        self.use_discount = use_discount
        self.use_target = use_target
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.start_time = time.time()
        self.step = 0
        self.use_state_loss = use_state_loss
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.min_action = min_action
        self.max_action = max_action
        self.no_retri = no_retri    
        
    def train_iteration(self, num_steps, logger, iter_num=0, log_writer=None):

        logs = dict()

        train_start = time.time()

        self.actor.train()
        loss_metric = {
            'bc_loss': [],
            'ql_loss': [],
            'actor_loss': [],
            'critic_loss': [],
            'target_q_mean': [],
            'current_q_mean': [],
            'actor_q_mean': [],
            'random_error': [],
            'action_error': []
        }
        pbar = trange(num_steps, ncols=100, disable="DISABLE_TQDM" in os.environ)
        for _ in pbar:
            loss_metric = self.train_step(log_writer, loss_metric)
            pbar.set_postfix({'al': f"{np.mean(loss_metric['actor_loss']):.4g}",
                              'cl': f"{np.mean(loss_metric['critic_loss']):.4g}",
                              'q': f"{np.mean(loss_metric['current_q_mean']):.4g}",
                              'ae': f"{np.mean(loss_metric['action_error']):.4g}",
                              're': f"{np.mean(loss_metric['random_error']):.4g}"})
        
        if self.lr_decay: 
            self.actor_lr_scheduler.step()
            self.critic_lr_scheduler.step()

        logger.record_tabular('BC Loss', np.mean(loss_metric['bc_loss']))
        logger.record_tabular('QL Loss', np.mean(loss_metric['ql_loss']))
        logger.record_tabular('Actor Loss', np.mean(loss_metric['actor_loss']))
        logger.record_tabular('Critic Loss', np.mean(loss_metric['critic_loss']))
        logger.record_tabular('Target Q Mean', np.mean(loss_metric['target_q_mean']))
        logger.record_tabular('Current Q Mean', np.mean(loss_metric['current_q_mean']))
        logger.dump_tabular()

        logs['time/training'] = time.time() - train_start

        eval_start = time.time()


        self.actor.eval()
        for eval_fn in self.eval_fns:
            outputs = eval_fn(self.actor, self.critic)
            # outputs = eval_fn(self.actor, self.critic)
            for k, v in outputs.items():
                logs[f'evaluation/{k}'] = v

        logs['time/total'] = time.time() - self.start_time
        logs['time/evaluation'] = time.time() - eval_start

        for k in self.diagnostics:
            logs[k] = self.diagnostics[k]

        logger.log('=' * 80)
        logger.log(f'Iteration {iter_num}')
        best_ret = -10000
        best_nor_ret = -10000
        for k, v in logs.items():
            if 'return_mean' in k:
                best_ret = max(best_ret, float(v))
            if 'normalized_score' in k:
                best_nor_ret = max(best_nor_ret, float(v))
            logger.record_tabular(k, float(v))
        logger.record_tabular('Current actor learning rate', self.actor_optimizer.param_groups[0]['lr'])
        logger.record_tabular('Current critic learning rate', self.critic_optimizer.param_groups[0]['lr'])
        logger.dump_tabular()

        logs['Best_return_mean'] = best_ret
        logs['Best_normalized_score'] = best_nor_ret
        wandb.log(logs,step=self.step)
        return logs
    
    def scale_up_eta(self, lambda_):
        self.eta2 = self.eta2 / lambda_

    def train_step(self, log_writer=None, loss_metric={}):
        '''
            Train the model for one step
            states: (batch_size, max_len, state_dim)
        '''
        start_time = time.time()
        device = self.device
        if self.no_retri:
            states, actions, rewards, dones, next_states, next_actions = move_to_device(self.get_batch(), self.device)
        else:
            states, actions, rewards, dones, next_states, next_actions, retri_s, retri_a, retri_r, retri_s1, retri_a1, retri_next_s, retri_next_a, retri_next_r, retri_next_s1, retri_next_a1 = move_to_device(self.get_batch(), self.device)
        # action_target = torch.clone(actions)
        # B, T, ds = states.shape
        # _, _, da = actions.shape
        
        with torch.no_grad():
            target_action = self.actor(states)
            noise = (torch.randn_like(target_action) * self.policy_noise).clamp(
                -self.noise_clip, self.noise_clip
            )
            
            target_action = target_action + noise
            target_action = target_action.clamp(self.min_action, self.max_action)
            if self.no_retri:
                next_q = self.critic_target.q_min(next_states, target_action).detach()
            else:
                next_q = self.critic_target.q_min(next_states, target_action, 
                                        retri_next_s, retri_next_a, 
                                        retri_next_s1, retri_next_a1, 
                                        retri_next_r/self.r_scale) * self.r_scale
            
            bc_penalty = self.beta * torch.square(next_actions - target_action).mean(-1, keepdim=True)
            next_q = next_q - bc_penalty
            target_q = rewards + self.discount * next_q * (1 - dones)
        
        if self.no_retri:
            current_q1, current_q2 = self.critic(states, actions)
        else:
            current_q1, current_q2 = self.critic(states, actions, 
                                    retri_s, retri_a, 
                                    retri_s1, retri_a1, 
                                    retri_r/self.r_scale) 
            current_q1, current_q2 = current_q1 * self.r_scale, current_q2 * self.r_scale
            
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)
        
        current_q = (current_q1 + current_q2).mean() / 2
        # critic_loss = F.mse_loss(current_q1[:, :-1][attention_mask[:, C:-1]>0], target_q[:, :-1][attention_mask[:, C:-1]>0]) \
        #     + F.mse_loss(current_q2[:, :-1][attention_mask[:, C:-1]>0], target_q[:, :-1][attention_mask[:, C:-1]>0]) 
        # TD loss
        # critic_loss = F.mse_loss(current_q[attention_mask[:, -]>0], target_q[attention_mask[:, -2]>0])  # .detach()) 

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        if self.grad_norm > 0:
            critic_grad_norms = nn.utils.clip_grad_norm_(self.critic.parameters(),
                                                         max_norm=self.grad_norm, norm_type=2)
        self.critic_optimizer.step()

        if self.step % self.policy_freq == 0:
        
            action_preds = self.actor(states)
            if self.no_retri:
                actor_q = self.critic.q1(states, action_preds)
            else:
                actor_q = self.critic.q1(states, action_preds, 
                                        retri_s, retri_a, 
                                        retri_s1, retri_a1, 
                                        retri_r/self.r_scale) * self.r_scale
            lmbda = self.eta / (actor_q.abs().mean() + 1e-6)
            q_loss = - actor_q.mean() * lmbda
            bc_loss = F.mse_loss(action_preds, actions)
            actor_loss = bc_loss + q_loss
            

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            if self.grad_norm > 0: 
                actor_grad_norms = nn.utils.clip_grad_norm_(self.actor.parameters(), 
                                                            max_norm=self.grad_norm, norm_type=2)
            self.actor_optimizer.step()
            
            # with torch.no_grad():
            #     self.diagnostics['training/action_error'] = bc_loss.detach().cpu().item()

            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
                
            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        # self.critic_target = copy.deepcopy(self.critic)
        
            random_action = torch.rand_like(actions) * (self.max_action - self.min_action) + self.min_action
            random_error = F.mse_loss(random_action, actions)
            

            if log_writer is not None:
                if self.grad_norm > 0:
                    log_writer.add_scalar('Actor Grad Norm', actor_grad_norms.max().item(), self.step)
                    log_writer.add_scalar('Critic Grad Norm', critic_grad_norms.max().item(), self.step)
                log_writer.add_scalar('BC Loss', bc_loss.item(), self.step)
                log_writer.add_scalar('QL Loss', q_loss.item(), self.step)
                log_writer.add_scalar('Critic Loss', critic_loss.item(), self.step)
                log_writer.add_scalar('Target_Q Mean', target_q.mean().item(), self.step)
                log_writer.add_scalar('Current_Q Mean', current_q.mean().item(), self.step)
                log_writer.add_scalar('Actor Q Mean', actor_q.mean().item(), self.step)
                log_writer.add_scalar('Action Error', bc_loss.detach().mean().item(), self.step)
                log_writer.add_scalar('Random Error', random_error.mean().item(), self.step)
                
            loss_metric['bc_loss'].append(bc_loss.item())
            loss_metric['ql_loss'].append(q_loss.item())
            loss_metric['critic_loss'].append(critic_loss.item())
            loss_metric['actor_loss'].append(actor_loss.item())
            loss_metric['target_q_mean'].append(target_q.mean().item())
            loss_metric['current_q_mean'].append(current_q.mean().item())
            loss_metric['actor_q_mean'].append(actor_q.mean().item())
            loss_metric['action_error'].append(bc_loss.detach().mean().item())
            loss_metric['random_error'].append(random_error.mean().item())
            
            wandb_log_dict = {"Critic Loss": critic_loss.item(),
                        "BC Loss": bc_loss.item(),
                        "QL Loss": q_loss.item(),
                        "Actor Loss": actor_loss.item(),
                        "Target Q Mean": target_q.mean().item(),
                        "Current Q Mean": current_q.mean().item(),
                        "Current Q Max": current_q.max().item(),
                        "Current Q Min": current_q.min().item(),
                        "Action Error": bc_loss.detach().mean().item(),
                        "Random Error": random_error.mean().item()}
            
            if self.grad_norm > 0:
                wandb_log_dict['Actor Grad Norm'] = actor_grad_norms.max().item()
                wandb_log_dict['Critic Grad Norm'] = critic_grad_norms.max().item()
        
            if self.step % 50 == 0:
                wandb.log(wandb_log_dict, step=self.step)

        self.step += 1
        
        return loss_metric
