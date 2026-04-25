# import robohive
import d4rl
from mjrl.utils.gym_env import GymEnv
import gym
import numpy as np
import torch

import argparse
import pickle
import random
import sys
import os
import pathlib
import time
import csv

from decision_transformer.evaluation.evaluate_episodes import evaluate_episode_trans
from decision_transformer.models.linear_twin_critic_transformer_ln import Critic
from decision_transformer.models.simple_value import Value
from logger import logger, setup_logger
from torch.utils.data import Dataset, DataLoader
from exp_utils.args_parser import get_args
from d4rl_ql_retriever import TransitionRetriDataset, Retriever
import wandb
from itertools import cycle

torch.set_float32_matmul_precision('high')

class TrainerConfig:
    # optimization parameters
    max_epochs = 10
    batch_size = 64
    learning_rate = 3e-4
    betas = (0.9, 0.95)
    grad_norm_clip = 1.0
    weight_decay = 0.1 # only applied on matmul weights
    # learning rate decay params: linear warmup followed by cosine decay to 10% of original
    lr_decay = False
    warmup_tokens = 375e6 # these two numbers come from the GPT-3 paper, but may not be good defaults elsewhere
    final_tokens = 260e9 # (at what point we reach 10% of original LR)
    # checkpoint settings
    ckpt_path = None
    num_workers = 8 # for DataLoader

    def __init__(self, **kwargs):
        for k,v in kwargs.items():
            setattr(self, k, v)

def save_checkpoint(state,name):
  filename =name
  torch.save(state, filename)


def discount_cumsum(x, gamma):
    discount_cumsum = np.zeros_like(x)
    discount_cumsum[-1] = x[-1]
    for t in reversed(range(x.shape[0]-1)):
        discount_cumsum[t] = x[t] + gamma * discount_cumsum[t+1]
    return discount_cumsum

def set_seed(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED']=str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def experiment(
        exp_prefix,
        variant,
):
    device = variant.get('device', 'cuda')

    env_name, dataset = variant['env'], variant['dataset']
    seed = variant['seed']
    group_name = f'{exp_prefix}-{env_name}-{dataset}-clr{variant["critic_lr"]}'
    # timestr = time.strftime("%y%m%d-%H%M%S")
    # exp_prefix = f'{group_name}-{seed}'
    if variant['actor_use_retrieve']:
        exp_prefix = f'{group_name}-{variant["nK"]}-{variant["retri_mode"]}-retriact-{seed}'
    else:
        exp_prefix = f'{group_name}-{variant["nK"]}-{variant["retri_mode"]}-{seed}'

    if env_name == 'hopper':
        dversion = 2
        gym_name = f'{env_name}-{dataset}-v{dversion}'
        env = gym.make(gym_name)
        max_ep_len = 1000
        env_targets = [3600, 1800]  # evaluation conditioning targets
        scale = 1000.  # normalization for rewards/returns
    elif env_name == 'halfcheetah':
        dversion = 2
        gym_name = f'{env_name}-{dataset}-v{dversion}'
        env = gym.make(gym_name)
        max_ep_len = 1000
        env_targets = [12000, 9000, 6000]
        scale = 1000.
    elif env_name == 'walker2d':
        dversion = 2
        gym_name = f'{env_name}-{dataset}-v{dversion}'
        env = gym.make(gym_name)
        max_ep_len = 1000
        env_targets = [5000, 4000, 2500]
        scale = 1000.
    elif env_name == 'reacher2d':
        # from decision_transformer.envs.reacher_2d import Reacher2dEnv
        # env = Reacher2dEnv()
        env = gym.make('Reacher-v4')
        max_ep_len = 100
        env_targets = [76, 40]
        scale = 10.
        dversion = 2
    elif env_name == 'pen':
        dversion = 1
        gym_name = f'{env_name}-{dataset}-v{dversion}'
        env = gym.make(gym_name)
        max_ep_len = 1000
        env_targets = [12000, 6000]
        scale = 1000.
    elif env_name == 'hammer':
        dversion = 1
        gym_name = f'{env_name}-{dataset}-v{dversion}'
        env = gym.make(gym_name)
        max_ep_len = 1000
        env_targets = [12000, 6000, 3000]
        scale = 1000.
    elif env_name == 'door':
        dversion = 1
        gym_name = f'{env_name}-{dataset}-v{dversion}'
        env = gym.make(gym_name)
        max_ep_len = 1000
        env_targets = [2000, 1000, 500]
        scale = 100.
    elif env_name == 'relocate':
        dversion = 1
        gym_name = f'{env_name}-{dataset}-v{dversion}'
        env = gym.make(gym_name)
        max_ep_len = 1000
        env_targets = [3000, 1000]
        scale = 1000.
        dversion = 1
    elif env_name == 'kitchen':
        dversion = 0
        gym_name = f'{env_name}-{dataset}-v{dversion}'
        env = gym.make(gym_name)
        max_ep_len = 1000
        env_targets = [500, 250]
        scale = 100.
    elif env_name == 'maze2d':
        if 'open' in dataset:
            dversion = 0
        else:
            dversion = 1
        gym_name = f'{env_name}-{dataset}-v{dversion}'
        env = gym.make(gym_name)
        max_ep_len = 1000
        env_targets = [300, 200, 150,  100, 50, 20]
        scale = 10.
    elif env_name == 'antmaze':
        dversion = 0
        gym_name = f'{env_name}-{dataset}-v{dversion}'
        env = gym.make(gym_name)
        max_ep_len = 1000
        env_targets = [1., 0.9, 0.8, 0.7, 0.6, 0.5, 0.3]
        scale = 1.
    else:
        raise NotImplementedError
    
    if variant['scale'] is not None:
        scale = variant['scale']
    
    variant['max_ep_len'] = max_ep_len
    variant['env_targets'] = env_targets
    variant['scale'] = scale
    variant['phi_dim'] = variant['q_dim']
    if variant['test_scale'] is None:
        variant['test_scale'] = scale

    retri_mode = variant['retri_mode']
    if not os.path.exists(os.path.join(variant['save_path'], exp_prefix)):
        pathlib.Path(args.save_path + exp_prefix).mkdir(parents=True,exist_ok=True)
        try_resume = False
        timestr = time.strftime("%y%m%d-%H%M%S")
        # exp_prefix = f'{group_name}-{seed}'
        run_id = f'{env_name}-{dataset}-{variant["K"]}-{variant["nK"]}-{variant["retri_mode"]}-{variant["eta"]}-{variant["grad_norm"]}-{timestr}'
    else:
        print(f'Experiment {exp_prefix} already exists')
        try_resume = True
        id_path = os.path.join(variant['save_path'], exp_prefix, 'wandb_run_id.txt')
        if os.path.exists(id_path):
            with open(id_path, 'r') as f:
                resume_id = f.read().strip()
        else:
            resume_id = None
        run_id = resume_id
        try:
            last_ckpt_path = os.path.join(variant['save_path'], exp_prefix, 'last.pth')
            load_data = torch.load(last_ckpt_path)
            if load_data['epoch'] >= 100:
                print("The experiment has already finished.")
                return
        except:
            print(f'Failed to resume model from {os.path.join(variant["save_path"], exp_prefix, "last.pth")}')
            
    setup_logger(exp_prefix, variant=variant, log_dir=os.path.join(variant['save_path'], exp_prefix))
    
    wandb.init(project="in-context-ac", name=exp_prefix, config=variant, 
               mode='online' if not variant['debug'] else 'disabled', 
               resume=try_resume, id=resume_id if try_resume else run_id)
    
    # Log wandb run id
    run_id = wandb.run.id
    logger.log(f'Wandb run id: {run_id}')
    run_id_path = os.path.join(variant['save_path'], exp_prefix, 'wandb_run_id.txt')
    if not os.path.exists(run_id_path):
        with open(run_id_path, 'w') as f:
            f.write(run_id)
    # writer = SummaryWriter(os.path.join(variant['save_path'], exp_prefix))
    writer = None
    itr_num = 0


    env.seed(variant['seed'])
    set_seed(variant['seed'])

    state_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    # load dataset

    # dataset_path = f'./D4RL/{env_name}-{dataset}-v{dversion}.pkl'
    dataset_path = f'/mnt/storage/d4rl_ql_data/{env_name}-{dataset}-v{dversion}.pkl'
    with open(dataset_path, 'rb') as f:
        offline_data = pickle.load(f)

    # save all path information into separate lists
    mode = variant.get('mode', 'normal')
    # states, traj_lens, returns = [], [], []
    # rewards = []
    # for path in trajectories:
    #     if mode == 'delayed':  # delayed: all rewards moved to end of trajectory
    #         path['rewards'][-1] = path['rewards'].sum()
    #         path['rewards'][:-1] = 0.
    #     states.append(path['observations'])
    #     traj_lens.append(len(path['observations']))
    #     returns.append(path['rewards'].sum())
    #     rewards.append(path['rewards'])
    # traj_lens, returns = np.array(traj_lens), np.array(returns)
    # rewards = np.concatenate(rewards, axis=0)
    
    states = offline_data['observations']
    rewards = offline_data['rewards']
    returns = offline_data['episode_returns']
    traj_lens = offline_data['episode_lengths']
    # used for input normalization
    # states = np.concatenate(states, axis=0)
    # state_mean = np.array([0], dtype=np.float32)
    # state_std = np.array([1], dtype=np.float32)
    # state_mean, state_std = np.mean(states, axis=0), np.std(states, axis=0) + 1e-6
    reward_mean, reward_std = np.mean(rewards), np.std(rewards)
    r_scale = variant['r_scale']  # 0 # reward_std
    num_timesteps = sum(traj_lens)

    logger.log('=' * 50)
    logger.log(f'Starting new experiment: {env_name} {dataset}')
    logger.log(f'{len(traj_lens)} trajectories, {num_timesteps} timesteps found')
    logger.log(f'Average return: {np.mean(returns):.2f}, std: {np.std(returns):.2f}')
    logger.log(f'Max return: {np.max(returns):.2f}, min: {np.min(returns):.2f}')
    logger.log('=' * 50)

    K = variant['K']
    rK = variant['ctx_len']
    if rK is None:
        rK = K
    nK = variant['nK']
    assert nK >= rK
    batch_size = variant['batch_size']
    num_eval_episodes = variant['num_eval_episodes']
    pct_traj = variant.get('pct_traj', 1.)

    # # only train on top pct_traj trajectories (for %BC experiment)
    # num_timesteps = max(int(pct_traj*num_timesteps), 1)
    # sorted_inds = np.argsort(returns)  # lowest to highest
    # num_trajectories = 1
    # timesteps = traj_lens[sorted_inds[-1]]
    # ind = len(trajectories) - 2
    # while ind >= 0 and timesteps + traj_lens[sorted_inds[ind]] <= num_timesteps:
    #     timesteps += traj_lens[sorted_inds[ind]]
    #     num_trajectories += 1
    #     ind -= 1
    # sorted_inds = sorted_inds[-num_trajectories:]

    if variant['norm_states']:
        state_mean, state_std = np.mean(states, axis=0), np.std(states, axis=0) + 1e-6
        retri_data_path = f'/mnt/storage/d4rl_ql_data/{env_name}-{dataset}-v{dversion}-normtrans-top{rK}from{nK}state-cosine-{retri_mode}-pct{pct_traj}.pkl'
        index_path = f'/mnt/storage/d4rl_ql_data/{env_name}-{dataset}-v{dversion}-normtrans-top{rK}from{nK}state-cosine-{retri_mode}-pct{pct_traj}.faiss'
    else:
        state_mean = np.array([0], dtype=np.float32)
        state_std = np.array([1], dtype=np.float32)
        retri_data_path = f'/mnt/storage/d4rl_ql_data/{env_name}-{dataset}-v{dversion}-trans-top{rK}from{nK}state-cosine-{retri_mode}-pct{pct_traj}.pkl'
        index_path = f'/mnt/storage/d4rl_ql_data/{env_name}-{dataset}-v{dversion}-trans-top{rK}from{nK}state-cosine-{retri_mode}-pct{pct_traj}.faiss'
    # used to reweight sampling so we sample according to timesteps instead of trajectories
    # p_sample = traj_lens[sorted_inds] / sum(traj_lens[sorted_inds])
    # index_path = f'/mnt/storage/d4rl_ql_data/{env_name}-{dataset}-v{dversion}-trans-top{rK}from{nK}state-cosine-{retri_mode}-pct{pct_traj}.faiss'
    if env_name == 'antmaze':
        offline_data['rewards'] = offline_data['rewards'] - 1.0
    
    embedder = None
    # embedder = get_embedder(variant['embedder'])
    
    retriever = Retriever(
        data=offline_data,
        max_len=rK,
        state_mean=state_mean,
        state_std=state_std,
        scale=scale,
        nK=nK,
        embedder=embedder,
        index_path=index_path,
        retri_mode=variant['retri_mode']
        )
    
    dataset = TransitionRetriDataset(
        data=offline_data,
        ctx_len=rK,
        nK=nK,
        state_dim=state_dim,
        act_dim=act_dim,
        state_mean=state_mean,
        state_std=state_std,
        scale=scale,
        retriever=retriever,
        retri_data_path=retri_data_path,
        retri_mode=variant['retri_mode'],
        weight_reward=variant['weight_reward']
    )
    
    dataloader = DataLoader(dataset, batch_size=batch_size, num_workers=variant['num_workers'], pin_memory=True, persistent_workers=True)
    data_iter = iter(dataloader)
    def get_batch():
        return next(data_iter)
    
    def eval_episodes(target_rew):
        def fn(model, critic):
            returns, lengths = [], []
            for seed in range(num_eval_episodes):
                env.seed(seed + num_eval_episodes)
                with torch.no_grad():
                    ret, length = evaluate_episode_trans(
                        env,
                        state_dim,
                        act_dim,
                        model,
                        critic,
                        max_ep_len=max_ep_len,
                        scale=variant['test_scale'],
                        target_return=np.linspace(max(target_rew)/variant['test_scale'], min(target_rew)/variant['test_scale'], num=50) if variant['prob_q_max'] else [t/variant['test_scale'] for t in target_rew],
                        mode=mode,
                        state_mean=state_mean,
                        state_std=state_std,
                        device=device,
                    )
                returns.append(ret)
                lengths.append(length)
            print(returns)
            print(lengths)
            return {
                f'target_{target_rew}_return_mean': np.mean(returns),
                f'target_{target_rew}_return_std': np.std(returns),
                f'target_{target_rew}_length_mean': np.mean(lengths),
                f'target_{target_rew}_length_std': np.std(lengths),
                f'target_{target_rew}_normalized_score': env.get_normalized_score(np.mean(returns)),
            }
        return fn

    actor = Actor(
        state_dim=state_dim,
        act_dim=act_dim,
        max_length=K,
        ctx_len=rK,
        max_ep_len=max_ep_len,
        hidden_size=variant['embed_dim'],
        n_layer=variant['n_layer'],
        n_head=variant['n_head'],
        n_inner=4*variant['embed_dim'],
        activation_function=variant['activation_function'],
        n_positions=1024,
        dropout=variant['dropout'],
        resid_pdrop=variant['dropout'],
        attn_pdrop=variant['dropout'],
        scale=scale,
        r_scale=r_scale,
        sar=variant['sar'],
        rtg_no_q=variant['rtg_no_q'],
        infer_no_q=variant['infer_no_q'],
        q_dim=variant['q_dim'],
        q_layer=variant['q_layer'],
        q_head=variant['q_head'],
        normr=variant['critic_norm_r'],
        critic_extra_emb=variant['critic_extra_emb'],
        use_softmax=variant['use_softmax'],
        max_len=K,
        min_ctx_len=variant['min_ctx_len'],
        q_weight_norm=variant['q_weight_norm'],
        actor_use_retrieve=variant['actor_use_retrieve'],
        actor_mix_retrieve=variant['actor_mix_retrieve'],
        random_act=variant['random_act'],
        autoreg=variant['autoreg_q'],
        prob_q_max=variant['prob_q_max'],
        temperature=variant['temperature'],
    )

    actor = actor.to(device=device)
    actor.net.compile()
    if variant['trainer'] == 'iql':
        actor.action_mean.compile()

    critic = Critic(
        state_dim=state_dim,
        act_dim=act_dim,
        max_length=K,
        max_ep_len=max_ep_len,
        hidden_size=variant['embed_dim'],
        scale=scale,
        r_scale=r_scale,
        gamma=variant['critic_gamma'],
        sar=variant['sar'],
        q_dim=variant['q_dim'],
        q_layer=variant['q_layer'],
        q_head=variant['q_head'],
        normr=variant['critic_norm_r'],
        use_softmax=variant['use_softmax'],
        min_ctx_len=variant['min_ctx_len'],
        q_weight_norm=variant['q_weight_norm'],
        autoreg=variant['autoreg_q'],
        dropout=variant['dropout'],
    )
    critic = critic.to(device=device)
    critic.q1_embed.compile()
    critic.q2_embed.compile()
    critic.q1_model.compile()
    critic.q2_model.compile()
    
    if variant['trainer'] == 'iql':
        value = Value(
            state_dim=state_dim,
            hidden_size=variant['embed_dim'],
            q_dim=variant['q_dim'],
            q_layer=variant['q_layer'],
            q_head=variant['q_head'],
            gamma=variant['critic_gamma']
        )
        value = value.to(device=device)
        # value.v_embed_state.compile()
        # value.linear_transformer.compile()
    else:
        value = None

    trainer = Trainer(
        actor=actor,
        critic=critic,
        value=value,
        batch_size=batch_size,
        tau=variant['tau'],
        discount=variant['discount'],
        get_batch=get_batch,
        loss_fn=lambda s_hat, a_hat, r_hat, s, a, r: torch.mean((a_hat - a)**2),
        eval_fns=[eval_episodes(env_targets)],
        max_q_backup=variant['max_q_backup'],
        eta=variant['eta'],
        eta2=variant['eta2'],
        beta=variant['beta'],
        # ema_decay=0.995,
        step_start_ema=1000,
        update_ema_every=5,
        actor_lr=variant['learning_rate'],
        critic_lr=variant['critic_lr'],
        value_lr=variant['value_lr'],
        weight_decay=variant['weight_decay'],
        lr_decay=variant['lr_decay'],
        lr_maxt=variant['max_iters'],
        lr_min=variant['lr_min'],
        grad_norm=variant['grad_norm'],
        grad_clip=variant['grad_clip'],
        scale=scale,
        r_scale=r_scale,
        k_rewards=variant['k_rewards'],
        use_discount=variant['use_discount'],
        ctx_len=rK,
        min_ctx_len=variant['min_ctx_len'],
        target_update_every=variant['target_update_every'],
        actor_use_retrieve=variant['actor_use_retrieve'],
        actor_mix_retrieve=variant['actor_mix_retrieve'],
        use_state_loss=variant['use_state_loss'],
        expectile=variant['expectile'],
        temperature=variant['temperature'],
        policy_noise=variant['policy_noise'],
        min_action=variant['min_action'],
        max_action=variant['max_action'],
        noise_clip=variant['noise_clip'],
        policy_freq=variant['policy_freq'],
    )

    trainer.actor.register_retriever(retriever)
    
    best_ret = -10000
    best_nor_ret = -1000
    best_iter = -1
    if try_resume:
        try:
            last_ckpt_path = os.path.join(variant['save_path'], exp_prefix, 'last.pth')
            load_data = torch.load(last_ckpt_path)
            trainer.actor.load_state_dict(load_data['actor'])
            # trainer.ema_model.load_state_dict(load_data['actor_ema'])
            trainer.critic.load_state_dict(load_data['critic'])
            trainer.value.load_state_dict(load_data['value']) if load_data['value'] is not None else None
            trainer.critic_target.load_state_dict(load_data['critic_target'])
            trainer.actor_optimizer.load_state_dict(load_data['actor_optimizer'])
            trainer.critic_optimizer.load_state_dict(load_data['critic_optimizer'])
            trainer.value_optimizer.load_state_dict(load_data['value_optimizer']) if load_data['value_optimizer'] is not None else None
            trainer.actor_lr_scheduler.load_state_dict(load_data['actor_lr_scheduler'])
            trainer.critic_lr_scheduler.load_state_dict(load_data['critic_lr_scheduler'])
            trainer.value_lr_scheduler.load_state_dict(load_data['value_lr_scheduler']) if load_data['value_lr_scheduler'] is not None else None
            random.setstate(load_data['random_state'])
            np.random.set_state(load_data['numpy_state'])
            torch.random.set_rng_state(load_data['torch_state'])
            if torch.cuda.is_available():
                torch.cuda.set_rng_state(load_data['cuda_state'])   
            itr_num = load_data['epoch']
            trainer.step = load_data['step']
            best_ret = load_data['best_ret']
            best_nor_ret = load_data['best_nor_ret']
            best_iter = load_data['best_iter']
            print(f"Successfully resumed model from {os.path.join(variant['save_path'], exp_prefix, 'last.pth')}, starting from epoch {itr_num}")
            
        except:
            print(f'Failed to resume model from {os.path.join(variant["save_path"], exp_prefix, "last.pth")}')

    for it in range(itr_num, variant['max_iters']):
        outputs = trainer.train_iteration(num_steps=variant['num_steps_per_iter'], logger=logger, 
                    iter_num=it+1, log_writer=writer)
        trainer.scale_up_eta(variant['lambda'])
        ret = outputs['Best_return_mean']
        nor_ret = outputs['Best_normalized_score']
        state = {
            'epoch': it+1,
            'actor': trainer.actor.state_dict(),
            'critic': trainer.critic.state_dict(),
            'value': trainer.value.state_dict() if trainer.value is not None else None,
            'critic_target': trainer.critic_target.state_dict(),
            'best_ret': ret,
            'best_nor_ret': nor_ret,
            'best_iter': it + 1,
        }
        save_checkpoint(state, os.path.join(variant['save_path'], exp_prefix, f'epoch_{it+1}.pth'))
        if ret > best_ret:
            save_checkpoint(state, os.path.join(variant['save_path'], exp_prefix, 'best.pth'))
            best_ret = ret
            best_nor_ret = nor_ret
            best_iter = it + 1
        state = {
            'epoch': it+1,
            'step': trainer.step,
            'actor': trainer.actor.state_dict(),
            'critic': trainer.critic.state_dict(),
            'value': trainer.value.state_dict() if trainer.value is not None else None,
            'critic_target': trainer.critic_target.state_dict(),
            'actor_optimizer': trainer.actor_optimizer.state_dict(),
            'critic_optimizer': trainer.critic_optimizer.state_dict(),
            'value_optimizer': trainer.value_optimizer.state_dict() if trainer.value is not None else None,
            'actor_lr_scheduler': trainer.actor_lr_scheduler.state_dict(),
            'critic_lr_scheduler': trainer.critic_lr_scheduler.state_dict(),
            'value_lr_scheduler': trainer.value_lr_scheduler.state_dict() if trainer.value is not None else None,
            'random_state': random.getstate(),
            'numpy_state': np.random.get_state(),
            'torch_state': torch.random.get_rng_state(),
            'cuda_state': torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
            'best_ret': best_ret,
            'best_nor_ret': best_nor_ret,
            'best_iter': best_iter,
        }
        save_checkpoint(state, os.path.join(variant['save_path'], exp_prefix, 'last.pth'))
        logger.log(f'Current best return mean is {best_ret}, normalized score is {best_nor_ret*100}, Iteration {best_iter}')
        wandb.log({'Alltime_best_normalized_score': best_nor_ret}, step=trainer.step)
        
        # if variant['early_stop'] and (it - best_iter > variant['early_epoch'] or it >= variant['max_iters']):
        if variant['early_stop'] and it >= variant['early_epoch']:
            break
    logger.log(f'The final best return mean is {best_ret}')
    logger.log(f'The final best normalized return is {best_nor_ret * 100}')

    best_checkpoint_path = os.path.join(variant['save_path'], exp_prefix, f'epoch_{best_iter}.pth')
    checkpoint = torch.load(best_checkpoint_path)
    trainer.actor.load_state_dict(checkpoint['actor'])
    trainer.critic.load_state_dict(checkpoint['critic'])
    logger.log(f"Loaded best checkpoint from iteration {best_iter}")

    def test_episodes(target_rew, test_model, test_critic):
        returns, lengths = [], []
        test_critic.eval()
        test_model.eval()
        for seed in range(num_eval_episodes):
            env.seed(seed)
            set_seed(seed)
            with torch.no_grad():
                ret, length = evaluate_episode_trans(
                    env,
                    state_dim,
                    act_dim,
                    test_model,
                    test_critic,
                    max_ep_len=max_ep_len,
                    scale=variant['test_scale'],
                    target_return=np.linspace(max(target_rew)/variant['test_scale'], min(target_rew)/variant['test_scale'], num=50) if variant['prob_q_max'] else [t/variant['test_scale'] for t in target_rew],
                    mode=mode,
                    state_mean=state_mean,
                    state_std=state_std,
                    device=device,
                )
            returns.append(ret)
            lengths.append(length)
        print(returns)
        print(lengths)

        # Save returns and lengths into a CSV file
        results_csv_file_path = os.path.join(variant['save_path'], exp_prefix, f'all_test_results.csv')
        with open(results_csv_file_path, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['Return', 'Length'])
            for ret, length in zip(returns, lengths):
                writer.writerow([ret, length])

        # Log the mean returns into a separate CSV file
        mean_csv_file_path = os.path.join(variant['save_path'], exp_prefix, f'mean_test_results.csv')
        with open(mean_csv_file_path, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['Mean Return', 'Std Return', 'Normalized Score'])
            writer.writerow([np.mean(returns), np.std(returns), env.get_normalized_score(np.mean(returns))])
        # Log the normalized score with wandb
        wandb.log({"test_normalized_score": env.get_normalized_score(np.mean(returns))})
        return {
            f'test_target_{target_rew}_return_mean': np.mean(returns),
            f'test_target_{target_rew}_return_std': np.std(returns),
            f'test_target_{target_rew}_length_mean': np.mean(lengths),
            f'test_target_{target_rew}_length_std': np.std(lengths),
            f'test_target_{target_rew}_normalized_score': env.get_normalized_score(np.mean(returns)),
        }
    test_actor = trainer.actor.cuda()
    test_critic = trainer.critic.cuda()
    results = test_episodes(env_targets, test_actor, test_critic)
    print(results)

if __name__ == '__main__':
    
    args = get_args()
    
    if args.trainer == 'iql':
        from decision_transformer.training.trainer_iql_onestage_probmlp_critic import Trainer
        from decision_transformer.models.prob_mlp_actor import Actor
    elif args.trainer == 'td3bc':
        from decision_transformer.training.trainer_td3bc_onestage import Trainer
        from decision_transformer.models.deter_mlp_actor import Actor
    
    
    experiment(args.exp_name, variant=vars(args))
