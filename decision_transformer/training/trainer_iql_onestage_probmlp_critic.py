import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
import time
import copy
from tqdm import tqdm, trange
from torch.optim.lr_scheduler import CosineAnnealingLR
from decision_transformer.models.prob_mlp_actor import Actor
from decision_transformer.models.linear_twin_critic_transformer_ln import Critic
from decision_transformer.models.linear_value_transformer import Value
import wandb
from einops import rearrange
import os

def move_to_device(batch, device):
    return tuple(tensor.to(device) for tensor in batch)

class ExpectileLoss(nn.Module):
    def __init__(self, expectile=0.9):
        super().__init__()
        self.expectile = expectile

    def forward(self, diff):
        weight = torch.where(diff > 0, self.expectile, 1 - self.expectile).float()
        return torch.mean(torch.square(diff) * weight)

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
                value: Value,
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
                actor_lr=3e-4,
                critic_lr=3e-4,
                value_lr=3e-4,
                weight_decay=1e-4,
                lr_decay=False,
                lr_maxt=100000,
                lr_min=0.,
                grad_norm=1.0,
                grad_clip=1.0,
                scale=1.0,
                r_scale=1.0,
                k_rewards=True,
                use_discount=True,
                use_target=False,
                target_update_every=1,
                actor_use_retrieve=False,
                actor_mix_retrieve=False,
                use_state_loss=False,
                expectile=0.7,
                temperature=1.0,
                no_retri=False,
                **kwargs
            ):
        
        self.actor = actor
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(),
                                                lr=actor_lr, weight_decay=weight_decay)

        self.step_start_ema = step_start_ema
        self.ema = EMA(ema_decay)
        self.ema_model = torch.compile(copy.deepcopy(self.actor))
        self.update_ema_every = update_ema_every
        
        self.target_update_every = target_update_every
        
        self.critic = critic
        self.critic_target = torch.compile(copy.deepcopy(self.critic))  # now we can try it
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(),
                                                 lr=critic_lr, weight_decay=weight_decay)

        self.value = value
        self.expectile_loss = ExpectileLoss(expectile=expectile)
        self.value_optimizer = torch.optim.Adam(self.value.parameters(),
                                                lr=value_lr, weight_decay=weight_decay)
        if lr_decay:
            self.actor_lr_scheduler = CosineAnnealingLR(self.actor_optimizer, T_max=lr_maxt, eta_min=lr_min)
            self.critic_lr_scheduler = CosineAnnealingLR(self.critic_optimizer, T_max=lr_maxt, eta_min=lr_min)
            self.value_lr_scheduler = CosineAnnealingLR(self.value_optimizer, T_max=lr_maxt, eta_min=lr_min)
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
        self.grad_clip = grad_clip
        if self.grad_norm < 0:
            self.grad_norm = torch.inf
        self.eta = eta
        self.eta2 = eta2
        self.lr_decay = lr_decay
        self.scale = scale
        self.r_scale = r_scale
        self.k_rewards = k_rewards
        self.use_discount = use_discount
        self.use_target = use_target
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.start_time = time.time()
        self.step = 0
        self.actor_use_retrieve = actor_use_retrieve
        self.actor_mix_retrieve = actor_mix_retrieve
        self.use_state_loss = use_state_loss
        self.temperature = temperature
        self.no_retri = no_retri    
        
    def train_iteration(self, num_steps, logger, iter_num=0, log_writer=None):

        logs = dict()

        train_start = time.time()

        self.actor.train()
        self.critic.train()
        loss_metric = {
            'actor_loss': [],
            'critic_loss': [],
            'value_loss': [],
            'target_q_mean': [],
            'value_mean': [],
        }
        pbar = trange(num_steps, dynamic_ncols=True, disable='DISABLE_TQDM' in os.environ)
        for _ in pbar:
            loss_metric = self.train_step(log_writer, loss_metric)
            pbar.set_postfix({'actor_loss': f"{np.mean(loss_metric['actor_loss']):.4g}",
                              'critic_loss': f"{np.mean(loss_metric['critic_loss']):.4g}",
                              'value_loss': f"{np.mean(loss_metric['value_loss']):.4g}",
                              'target_q_mean': f"{np.mean(loss_metric['target_q_mean']):.4g}",
                              'value_mean': f"{np.mean(loss_metric['value_mean']):.4g}",
                              })
        
        if self.lr_decay: 
            self.actor_lr_scheduler.step()
            self.critic_lr_scheduler.step()
            self.value_lr_scheduler.step()

        logger.record_tabular('Actor Loss', np.mean(loss_metric['actor_loss']))
        logger.record_tabular('Critic Loss', np.mean(loss_metric['critic_loss']))
        logger.record_tabular('Value Loss', np.mean(loss_metric['value_loss']))
        logger.record_tabular('Target Q Mean', np.mean(loss_metric['target_q_mean']))
        logger.record_tabular('Value Mean', np.mean(loss_metric['value_mean']))
        logger.dump_tabular()

        logs['time/training'] = time.time() - train_start

        eval_start = time.time()


        self.actor.eval()
        self.critic.eval()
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
        logger.record_tabular('Current value learning rate', self.value_optimizer.param_groups[0]['lr'])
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
        if self.no_retri:
            states, actions, rewards, dones, next_states, next_actions = move_to_device(self.get_batch(), self.device)
        else:
            states, actions, rewards, dones, next_states, next_actions, retri_s, retri_a, retri_r, retri_s1, retri_a1, retri_next_s, retri_next_a, retri_next_r, retri_next_s1, retri_next_a1 = move_to_device(self.get_batch(), self.device)

        if self.no_retri:
            target_q = self.critic_target.q_min(states, actions).detach()
            value = self.value(states)
        else:
            target_q = self.critic_target.q_min(states, actions, 
                                    retri_s, retri_a, 
                                    retri_s1, retri_a1, 
                                    retri_r/self.r_scale).detach() * self.r_scale
            value = self.value(states, retri_s, retri_s1, 
                                 retri_r/self.r_scale) * self.r_scale
        
        value_loss = self.expectile_loss(target_q - value)
        
        self.value_optimizer.zero_grad()
        value_loss.backward()
        if self.grad_clip > 0:
            nn.utils.clip_grad_value_(self.value.parameters(),
                                        clip_value=self.grad_clip)
        elif self.grad_norm > 0:
            value_grad_norms = nn.utils.clip_grad_norm_(self.value.parameters(),
                                        max_norm=self.grad_norm, norm_type=2)
        self.value_optimizer.step()
        
        
        # Update Actor  with iql actor loss
        if self.no_retri:
            new_value = self.value(states).detach()
        else:
            new_value = self.value(states, retri_s, retri_s1, 
                                 retri_r/self.r_scale).detach() * self.r_scale
        exp_a = torch.exp((target_q - new_value) * self.temperature)
        exp_a = torch.clamp(exp_a, max=100)
        
        action_dist = self.actor(states)
        action_preds = action_dist.mean
        action_log_prob = action_dist.log_prob(actions)
        actor_loss = - (exp_a * action_log_prob).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        if self.grad_norm > 0:
            actor_grad_norms = nn.utils.clip_grad_norm_(self.actor.parameters(),
                                                         max_norm=self.grad_norm, norm_type=2)
        self.actor_optimizer.step()
        
        # Update Critic
        if self.no_retri:
            current_q1, current_q2 = self.critic(states, actions)
            next_value = self.value(next_states).detach()
        else:
            current_q1, current_q2 = self.critic(states, actions, 
                                    retri_s, retri_a, 
                                    retri_s1, retri_a1, 
                                    retri_r/self.r_scale)
            current_q1 = current_q1 * self.r_scale
            current_q2 = current_q2 * self.r_scale
            next_value = self.value(next_states, retri_next_s, retri_next_s1, 
                                 retri_next_r/self.r_scale).detach() * self.r_scale
        
        q_target = rewards + self.discount * next_value * (1 - dones)
        
        critic_loss = (F.mse_loss(current_q1, q_target) + F.mse_loss(current_q2, q_target)) / 2

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        if self.grad_clip > 0:
            nn.utils.clip_grad_value_(self.critic.parameters(),
                                        clip_value=self.grad_clip)
        elif self.grad_norm > 0:
            critic_grad_norms = nn.utils.clip_grad_norm_(self.critic.parameters(),
                                                            max_norm=self.grad_norm, norm_type=2)
        self.critic_optimizer.step()
        
        if self.step % self.target_update_every == 0:
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        # self.critic_target = copy.deepcopy(self.critic)
        
        self.step += 1

        with torch.no_grad():
            action_error = torch.mean((action_preds-actions)**2).detach().cpu().item()
            self.diagnostics['training/action_error'] = action_error
            
        if log_writer is not None:
            if self.grad_norm > 0:
                log_writer.add_scalar('Actor Grad Norm', actor_grad_norms.max().item(), self.step)
                if not self.grad_clip > 0:
                    log_writer.add_scalar('Critic Grad Norm', critic_grad_norms.max().item(), self.step)
                    log_writer.add_scalar('Value Grad Norm', value_grad_norms.max().item(), self.step)
            log_writer.add_scalar('Value Loss', value_loss.item(), self.step)
            log_writer.add_scalar('Critic Loss', critic_loss.item(), self.step)
            log_writer.add_scalar('Target_Q Mean', target_q.mean().item(), self.step)
            log_writer.add_scalar('Value Mean', value.mean().item(), self.step)

        loss_metric['critic_loss'].append(critic_loss.item())
        loss_metric['value_loss'].append(value_loss.item())
        loss_metric['actor_loss'].append(actor_loss.item())
        loss_metric['target_q_mean'].append(target_q.mean().item())
        loss_metric['value_mean'].append(value.mean().item())
        
        wandb_log_dict = {"Critic Loss": critic_loss.item(),
                    "Value Loss": value_loss.item(),
                    "Actor Loss": actor_loss.item(),
                    "Target Q Mean": target_q.mean().item(),
                    "Action Error": action_error,
                    "Value Mean": value.mean().item()}
        
        if self.grad_norm > 0:
            wandb_log_dict['Actor Grad Norm'] = actor_grad_norms.max().item()
            if not self.grad_clip > 0:
                wandb_log_dict['Critic Grad Norm'] = critic_grad_norms.max().item()
                wandb_log_dict['Value Grad Norm'] = value_grad_norms.max().item()
        if self.step % 20 == 0:
            wandb.log(wandb_log_dict, step=self.step)

        return loss_metric
