import torch
import numpy as np
from decision_transformer.training.trainer import SequenceTrainer

def run_training_loop(args, model, dataset):
    """严格遵循原始训练循环逻辑"""
    # 原始优化器配置
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    # 原始训练器初始化
    trainer = SequenceTrainer(
        model=model,
        optimizer=optimizer,
        dataset=dataset,
        batch_size=args.batch_size,
        loss_fn=torch.nn.MSELoss(),
        eval_fns=[eval_episodes(args.env, args.dataset)],
        device=args.device
    )
    
    # 原始训练流程
    best_avg_ret = -np.inf
    for epoch in range(args.max_epochs):
        trainer.train_one_epoch()
        
        if epoch % args.eval_interval == 0:
            eval_results = trainer.evaluate(args.num_eval_episodes)
            if eval_results['mean'] > best_avg_ret:
                best_avg_ret = eval_results['mean']
                torch.save(model.state_dict(), f"{args.save_dir}/best_model.pt")
    
    return best_avg_ret 