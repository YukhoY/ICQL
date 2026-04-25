from decision_transformer.models.model import DecisionTransformer
from decision_transformer.training.trainer import SequenceTrainer
from decision_transformer.data.traj_dataset import TrajectoryDataset
import torch

def init_dataset_and_model(args):
    """完全复刻原始数据加载和模型初始化流程"""
    # 原始数据集初始化
    dataset = TrajectoryDataset(
        env_name=args.env,
        dataset_path=args.dataset,
        context_len=args.ctx_len,
        rtg_scale=args.rtg_scale,
        device=args.device
    )
    
    # 原始模型配置
    model_config = {
        'state_dim': dataset.state_dim,
        'act_dim': dataset.act_dim,
        'hidden_size': args.embed_dim,
        'max_length': args.ctx_len,
        'n_layer': args.n_layer,
        'n_head': args.n_head,
        'activation_function': args.activation_fn,
        'dropout': args.dropout,
        'add_state_encoder': args.add_state_enc
    }
    model = DecisionTransformer(**model_config).to(args.device)
    
    return dataset, model

def initialize_components(args):
    """严格遵循原始experiment_qt.py的初始化方式"""
    # 数据集初始化（保持原始参数）
    dataset = TrajectoryDataset(
        env_name=args.env,
        dataset_path=args.dataset,
        context_len=args.ctx_len,
        rtg_scale=args.rtg_scale,
        device=args.device
    )
    
    # 模型初始化（保持原始参数结构）
    model = DecisionTransformer(
        state_dim=dataset.state_dim,
        act_dim=dataset.act_dim,
        hidden_size=args.embed_dim,
        max_length=args.ctx_len,
        n_layer=args.n_layer,
        n_head=args.n_head,
        activation_function=args.activation_fn,
        dropout=args.dropout,
        add_state_encoder=args.add_state_enc
    ).to(args.device)
    
    # 优化器配置（保持原始参数）
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # 学习率调度器（保持原始实现）
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda steps: min((steps+1)/args.warmup_steps, 1)
    )
    
    # 训练器初始化（保持原始参数顺序）
    trainer = SequenceTrainer(
        model=model,
        optimizer=optimizer,
        batch_size=args.batch_size,
        get_batch=dataset.get_batch,
        scheduler=scheduler,
        loss_fn=lambda s_hat, a_hat, r_hat, s, a, r: torch.mean((a_hat - a)**2),
        eval_fns=[eval_episodes(args.env, args.dataset)],
        device=args.device
    )
    
    return model, dataset, trainer 