#!/usr/bin/env python3
"""
使用 LMI (Latent Mutual Information) 方法计算 Z_p^(subtask) 和 Z_e^(subtask) 之间的点互信息 (pMI)

流程:
1. 从 collect_plan_ground_states.py 生成的状态中加载 Z_p^(subtask) 和 Z_e^(subtask)
2. 使用配对自编码器 (AECross) 将高维状态映射到低维潜在空间
3. 在潜在空间上使用 KSG 估计器计算每个样本的 pMI

参考: 仿照 latent-mutual-information 中造血干细胞分析的方法
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import numpy as np
import sys

from lmi import lmi, ksg


def load_states(states_dir: str) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """
    加载 planner 和 executor 的隐藏层状态
    
    Returns:
        planner_states: (N, 3*hidden_size)
        executor_states: (N, 4*hidden_size)
        planner_hidden_size: int
        executor_hidden_size: int
    """
    states_path = Path(states_dir)
    
    planner_states = torch.load(states_path / "planner_states.pt")
    executor_states = torch.load(states_path / "executor_states.pt")
    
    # 推断 hidden_size
    # planner_states: (N, 3*hidden_size)
    # executor_states: (N, 4*hidden_size)
    N_planner, planner_dim = planner_states.shape
    N_executor, executor_dim = executor_states.shape
    
    planner_hidden_size = planner_dim // 3
    executor_hidden_size = executor_dim // 4
    
    print(f"Loaded planner states: {planner_states.shape}")
    print(f"Loaded executor states: {executor_states.shape}")
    print(f"Planner hidden size: {planner_hidden_size}")
    print(f"Executor hidden size: {executor_hidden_size}")
    
    assert N_planner == N_executor, "Planner and executor must have same number of examples"
    
    return planner_states, executor_states, planner_hidden_size, executor_hidden_size


def extract_z_subtask(states: torch.Tensor, hidden_size: int, role: str) -> np.ndarray:
    """
    从拼接的状态中提取 z^(subtask)
    
    Args:
        states: 拼接的状态张量
        hidden_size: 隐藏层维度
        role: 'planner' 或 'executor'
    
    Returns:
        z_subtask: (N, hidden_size) numpy array
    """
    if role == 'planner':
        # planner: [z_p_role, z_p_query, z_p_subtask]
        # z_p_subtask 在最后 hidden_size 个维度
        z = states[:, 2 * hidden_size: 3 * hidden_size]
    elif role == 'executor':
        # executor: [z_e_role, z_e_query, z_e_subtask, z_e_action]
        # z_e_subtask 在第 2*hidden_size 到 3*hidden_size 个维度
        z = states[:, 2 * hidden_size: 3 * hidden_size]
    else:
        raise ValueError(f"Unknown role: {role}")
    
    return z.cpu().numpy()


def calculate_pmi_with_lmi(
    z_p_subtask: np.ndarray,
    z_e_subtask: np.ndarray,
    regularizer: str = 'models.AECross',
    alpha: float = 1.0,
    lam: float = 1.0,
    N_dims: int = 8,
    validation_split: float = 0.5,
    batch_size: int = 512,
    lr: float = 0.0001,
    epochs: int = 300,
    patience: int = 30,
    quiet: bool = False,
    model_path: str = None,
    mode: str = 'train'
) -> Dict:
    """
    使用 LMI 方法计算 Z_p^(subtask) 和 Z_e^(subtask) 之间的点互信息
    
    Args:
        z_p_subtask: Planner subtask states, shape (N, hidden_size)
        z_e_subtask: Executor subtask states, shape (N, hidden_size)
        regularizer: 自编码器正则化类型
        alpha: 自重构损失权重
        lam: 交叉重构损失权重
        N_dims: 潜在空间维度
        validation_split: 验证集比例
        batch_size: 批次大小
        lr: 学习率
        epochs: 训练轮数
        patience: 早停耐心值
        quiet: 是否静默训练
        model_path: 模型权重保存/加载路径
        mode: 'train' 或 'inference' 模式
    
    Returns:
        results: 包含 pMI 和相关信息的字典
    """
    print(f"\n{'='*60}")
    print(f"Calculating pMI using LMI method (mode={mode})...")
    print(f"{'='*60}")
    print(f"Input shapes: Z_p={z_p_subtask.shape}, Z_e={z_e_subtask.shape}")
    print(f"Regularizer: {regularizer}")
    print(f"Latent dim: {N_dims}")
    print(f"Validation split: {validation_split}")
    
    if mode == 'train':
        # 训练模式：训练模型并保存权重
        # lmi.lmi 返回: (pMI estimates, (Zx, Zy), model)
        pmi_estimates, (Zx, Zy), model = lmi.lmi(
            z_p_subtask,
            z_e_subtask,
            regularizer=regularizer,
            alpha=alpha,
            lam=lam,
            N_dims=N_dims,
            validation_split=validation_split,
            estimate_on_val=True,
            batch_size=batch_size,
            lr=lr,
            epochs=epochs,
            patience=patience,
            quiet=quiet
        )
        
        # 保存模型权重
        if model_path is not None:
            lmi.save_model(model, model_path, regularizer, N_dims, alpha, lam)
    
    elif mode == 'inference':
        # 推理模式：加载预训练权重
        if model_path is None:
            raise ValueError("model_path must be provided in inference mode")
        
        # 加载模型
        model = lmi.load_model(model_path)
        
        # 标准化输入数据（与训练时一致）
        Xs = torch.from_numpy(np.nan_to_num((z_p_subtask - z_p_subtask.mean(axis=0)) / z_p_subtask.std(axis=0))).float()
        Ys = torch.from_numpy(np.nan_to_num((z_e_subtask - z_e_subtask.mean(axis=0)) / z_e_subtask.std(axis=0))).float()
        Xs = torch.clip(Xs, min=-10, max=10)
        Ys = torch.clip(Ys, min=-10, max=10)
        
        # 编码到潜在空间
        Zx, Zy = lmi.encode_with_model(model, Xs, Ys)
        
        # 计算所有样本的 pMI
        Zx_np = Zx.cpu().numpy() if torch.is_tensor(Zx) else Zx
        Zy_np = Zy.cpu().numpy() if torch.is_tensor(Zy) else Zy
        pmi_estimates = ksg.mi(Zx_np, Zy_np)
    
    else:
        raise ValueError(f"Unknown mode: {mode}. Must be 'train' or 'inference'")
    
    print(f"\n{'='*60}")
    print("LMI Processing Completed!")
    print(f"{'='*60}")
    print(f"Latent space shapes: Zx={Zx.shape}, Zy={Zy.shape}")
    
    # 计算整体 MI
    valid_pmi = pmi_estimates[~np.isnan(pmi_estimates)]
    mean_pmi = np.mean(valid_pmi) if len(valid_pmi) > 0 else 0.0
    
    Zx_np = Zx.cpu().numpy() if torch.is_tensor(Zx) else Zx
    Zy_np = Zy.cpu().numpy() if torch.is_tensor(Zy) else Zy
    overall_mi = ksg.mi(Zx_np, Zy_np)
    
    if isinstance(overall_mi, np.ndarray):
        overall_mi = float(np.mean(overall_mi))
    
    print(f"Mean pMI: {mean_pmi:.6f}")
    print(f"Overall MI (all samples): {overall_mi:.6f}")
    
    results = {
        'pmi_estimates': pmi_estimates,
        'mean_pmi': mean_pmi,
        'overall_mi': overall_mi,
        'latent_Zx': Zx_np,
        'latent_Zy': Zy_np,
        'n_samples': len(z_p_subtask),
        'n_validation': len(valid_pmi),
        'N_dims': N_dims,
        'regularizer': regularizer,
        'alpha': alpha,
        'lam': lam,
        'mode': mode,
    }
    
    return results


def calculate_single_sample_pmi(
    model,
    z_p_single: np.ndarray,
    z_e_single: np.ndarray,
    z_p_all: np.ndarray,
    z_e_all: np.ndarray,
    k: int = 3
) -> float:
    """
    使用训练好的模型计算单条样本的 pMI
    
    使用 out-of-sample pMI 计算方法，基于 KSG 估计器
    
    Args:
        model: 训练好的自编码器模型
        z_p_single: 单条 planner subtask state, shape (hidden_size,)
        z_e_single: 单条 executor subtask state, shape (hidden_size,)
        z_p_all: 所有 planner subtask states, shape (N, hidden_size)
        z_e_all: 所有 executor subtask states, shape (N, hidden_size)
        k: KSG 估计器的 k 值
    
    Returns:
        pmi: 单条样本的点互信息值
    """
    # 将输入转换为 torch tensor
    device = next(model.parameters()).device
    
    z_p_single_t = torch.from_numpy(z_p_single).float().unsqueeze(0).to(device)
    z_e_single_t = torch.from_numpy(z_e_single).float().unsqueeze(0).to(device)
    z_p_all_t = torch.from_numpy(z_p_all).float().to(device)
    z_e_all_t = torch.from_numpy(z_e_all).float().to(device)
    
    # 编码到潜在空间
    model.eval()
    with torch.no_grad():
        Zx_single, Zy_single = model.encode(z_p_single_t, z_e_single_t)
        Zx_all, Zy_all = model.encode(z_p_all_t, z_e_all_t)
    
    # 使用 KSG 的 out-of-sample pMI 计算
    Zx_single_np = Zx_single.cpu().numpy()
    Zy_single_np = Zy_single.cpu().numpy()
    Zx_all_np = Zx_all.cpu().numpy()
    Zy_all_np = Zy_all.cpu().numpy()
    
    # 计算单条样本的 pMI
    pmi = ksg.out_of_sample_pmi(
        Zx_all_np, Zy_all_np,  # 观测样本
        Zx_single_np, Zy_single_np,  # 查询样本
        k=k
    )
    
    # 如果返回的是数组，取平均值
    if isinstance(pmi, np.ndarray):
        pmi = float(np.mean(pmi))
    
    return pmi


def main():
    parser = argparse.ArgumentParser(
        description="Calculate pMI between Z_p^(subtask) and Z_e^(subtask) using LMI"
    )
    parser.add_argument(
        "--states_dir",
        required=True,
        help="Directory containing planner_states.pt and executor_states.pt"
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Output directory for pMI results"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default='train',
        choices=['train', 'inference'],
        help="Mode: 'train' to train and save model, 'inference' to load and evaluate"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path to save/load model weights (required for inference mode)"
    )
    parser.add_argument(
        "--regularizer",
        type=str,
        default='models.AECross',
        help="Autoencoder regularizer type"
    )
    parser.add_argument(
        "--N_dims",
        type=int,
        default=8,
        help="Latent space dimension"
    )
    parser.add_argument(
        "--validation_split",
        type=float,
        default=0.5,
        help="Validation set split ratio"
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Autoencoder reconstruction loss weight"
    )
    parser.add_argument(
        "--lam",
        type=float,
        default=1.0,
        help="Cross reconstruction loss weight"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=512,
        help="Training batch size"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.0001,
        help="Learning rate"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=300,
        help="Max training epochs"
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=30,
        help="Early stopping patience"
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress training progress"
    )
    parser.add_argument(
        "--sample_idx",
        type=int,
        default=None,
        help="Calculate pMI for a specific sample index (if None, calculate for all)"
    )
    args = parser.parse_args()
    
    # 验证参数
    if args.mode == 'inference' and args.model_path is None:
        parser.error("--model_path is required when mode is 'inference'")
    
    # 创建输出目录
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载状态
    print("=" * 60)
    print("Loading states...")
    print("=" * 60)
    planner_states, executor_states, planner_hid, executor_hid = load_states(args.states_dir)
    
    # 提取 Z_p^(subtask) 和 Z_e^(subtask)
    z_p_subtask = extract_z_subtask(planner_states, planner_hid, 'planner')
    z_e_subtask = extract_z_subtask(executor_states, executor_hid, 'executor')
    
    print(f"\nExtracted Z_p^(subtask) shape: {z_p_subtask.shape}")
    print(f"Extracted Z_e^(subtask) shape: {z_e_subtask.shape}")
    
    # 计算 pMI
    results = calculate_pmi_with_lmi(
        z_p_subtask,
        z_e_subtask,
        regularizer=args.regularizer,
        alpha=args.alpha,
        lam=args.lam,
        N_dims=args.N_dims,
        validation_split=args.validation_split,
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        patience=args.patience,
        quiet=args.quiet,
        model_path=args.model_path,
        mode=args.mode
    )
    
    # 如果指定了特定样本，计算该样本的 pMI
    if args.sample_idx is not None:
        print(f"\n{'='*60}")
        print(f"Calculating pMI for sample {args.sample_idx}...")
        print(f"{'='*60}")
        
        if args.mode == 'train':
            # 训练模式：重新运行 lmi 获取模型
            _, _, model = lmi.lmi(
                z_p_subtask,
                z_e_subtask,
                regularizer=args.regularizer,
                alpha=args.alpha,
                lam=args.lam,
                N_dims=args.N_dims,
                validation_split=args.validation_split,
                batch_size=args.batch_size,
                lr=args.lr,
                epochs=args.epochs,
                patience=args.patience,
                quiet=args.quiet
            )
        else:
            # 推理模式：加载预训练模型
            model = lmi.load_model(args.model_path)
        
        single_pmi = calculate_single_sample_pmi(
            model,
            z_p_subtask[args.sample_idx],
            z_e_subtask[args.sample_idx],
            z_p_subtask,
            z_e_subtask,
            k=3
        )
        
        print(f"Sample {args.sample_idx} pMI: {single_pmi:.6f}")
        results['single_sample_pmi'] = single_pmi
        results['single_sample_idx'] = args.sample_idx
    
    # 保存结果
    print(f"\n{'='*60}")
    print("Saving results...")
    print(f"{'='*60}")
    
    # 保存为 PyTorch 格式
    torch_results = {
        'pmi_estimates': torch.from_numpy(results['pmi_estimates']),
        'mean_pmi': results['mean_pmi'],
        'overall_mi': results['overall_mi'],
        'latent_Zx': torch.from_numpy(results['latent_Zx']),
        'latent_Zy': torch.from_numpy(results['latent_Zy']),
        'n_samples': results['n_samples'],
        'N_dims': results['N_dims'],
        'regularizer': results['regularizer'],
    }
    
    if args.sample_idx is not None:
        torch_results['single_sample_pmi'] = results['single_sample_pmi']
        torch_results['single_sample_idx'] = results['single_sample_idx']
    
    torch_path = out_dir / "pmi_results.pt"
    torch.save(torch_results, torch_path)
    print(f"PyTorch results saved to: {torch_path}")
    
    # 保存为 JSON 格式（可序列化的部分）
    json_results = {
        'mean_pmi': float(results['mean_pmi']),
        'overall_mi': float(results['overall_mi']),
        'n_samples': int(results['n_samples']),
        'n_validation': int(results['n_validation']),
        'N_dims': int(results['N_dims']),
        'regularizer': str(results['regularizer']),
        'alpha': float(results['alpha']),
        'lam': float(results['lam']),
        'mode': str(results['mode']),
    }
    
    if args.model_path is not None:
        json_results['model_path'] = str(args.model_path)
    
    if args.sample_idx is not None:
        json_results['single_sample_pmi'] = float(results['single_sample_pmi'])
        json_results['single_sample_idx'] = int(results['single_sample_idx'])
    
    json_path = out_dir / "pmi_results.json"
    with open(json_path, 'w') as f:
        json.dump(json_results, f, indent=2)
    print(f"JSON results saved to: {json_path}")
    
    # 保存每个样本的 pMI 估计
    pmi_df_path = out_dir / "pmi_estimates.npy"
    np.save(pmi_df_path, results['pmi_estimates'])
    print(f"pMI estimates saved to: {pmi_df_path}")
    
    print(f"\n{'='*60}")
    print("All done!")
    print(f"{'='*60}")
    print(f"Mean pMI: {results['mean_pmi']:.6f}")
    print(f"Overall MI: {results['overall_mi']:.6f}")


if __name__ == "__main__":
    main()
