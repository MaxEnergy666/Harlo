#!/usr/bin/env python3
"""
使用 LMI (Latent Mutual Information) 方法计算 z_p_plan 和 z_e_after_plan / z_e_before_plan 之间的点互信息 (pMI)

流程:
1. 从 collect_training_states.py 生成的状态中加载 planner_plan_states 和 executor_before/after_plan_states
2. 训练时混合使用两组数据 (z_p_plan vs z_e_after_plan 和 z_p_plan vs z_e_before_plan)
3. 使用配对自编码器 (AECross) 将高维状态映射到低维潜在空间
4. 在潜在空间上使用 KSG 估计器计算每个样本的 pMI
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Tuple

import torch
import numpy as np

from lmi import lmi, ksg


# ==================== 配置参数（请填写）====================
# 状态目录（包含 planner_plan_states.pt 和 executor_before/after_plan_states.pt）
STATES_DIR = "/root/EXPERIMENT.TA.Webshop/thought_align/training_states"

# 输出目录
OUTPUT_DIR = "/root/EXPERIMENT.TA.Webshop/thought_align/pmi_results"

# 模式: 'train' 或 'inference'
MODE = "train"

# 模型权重保存/加载路径（inference 模式必需）
MODEL_PATH = "/root/EXPERIMENT.TA.Webshop/thought_align/pmi_model.pt"

# 自编码器正则化类型
REGULARIZER = "models.AECross"

# 潜在空间维度
N_DIMS = 32

# 验证集比例
VALIDATION_SPLIT = 0.5

# 自重构损失权重
ALPHA = 1.0

# 交叉重构损失权重
LAM = 1.0

# 批次大小
BATCH_SIZE = 512

# 学习率
LR = 0.0001

# 最大训练轮数
EPOCHS = 300

# 早停耐心值
PATIENCE = 100

# 是否静默训练
QUIET = False

# 特定样本索引（None 表示计算所有样本）
SAMPLE_IDX = None
# =========================================================


def load_all_states(states_dir: str) -> Dict[str, np.ndarray]:
    """
    加载所有状态: planner_plan_states, executor_before_plan_states, executor_after_plan_states
    
    Returns:
        {
            'z_p_plan': (N, hidden_size),
            'z_e_before_plan': (N, hidden_size),
            'z_e_after_plan': (N, hidden_size)
        }
    """
    states_path = Path(states_dir)
    
    planner_states = torch.load(states_path / "planner_plan_states.pt")
    executor_before_states = torch.load(states_path / "executor_before_plan_states.pt")
    executor_after_states = torch.load(states_path / "executor_after_plan_states.pt")
    
    print(f"Loaded planner_plan_states: {planner_states.shape}")
    print(f"Loaded executor_before_plan_states: {executor_before_states.shape}")
    print(f"Loaded executor_after_plan_states: {executor_after_states.shape}")
    
    n_samples = planner_states.shape[0]
    assert executor_before_states.shape[0] == n_samples, "Before states must have same number of examples"
    assert executor_after_states.shape[0] == n_samples, "After states must have same number of examples"
    
    return {
        'z_p_plan': planner_states.cpu().numpy(),
        'z_e_before_plan': executor_before_states.cpu().numpy(),
        'z_e_after_plan': executor_after_states.cpu().numpy()
    }


def mix_states_for_training(states: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """
    混合两组数据用于训练:
    - z_p_plan vs z_e_after_plan
    - z_p_plan vs z_e_before_plan
    
    Returns:
        X_mixed: (2N, hidden_size) - 重复的 planner states
        Y_mixed: (2N, hidden_size) - 混合的 before 和 after states
    """
    z_p = states['z_p_plan']
    z_e_before = states['z_e_before_plan']
    z_e_after = states['z_e_after_plan']
    
    n = z_p.shape[0]
    
    # 重复 z_p: [z_p, z_p]
    X_mixed = np.concatenate([z_p, z_p], axis=0)
    
    # 混合 z_e: [z_e_after, z_e_before]
    Y_mixed = np.concatenate([z_e_after, z_e_before], axis=0)
    
    print(f"\nMixed training data:")
    print(f"  X (planner): {X_mixed.shape}")
    print(f"  Y (executor mixed): {Y_mixed.shape}")
    print(f"  First {n} samples: z_p_plan vs z_e_after_plan")
    print(f"  Last {n} samples: z_p_plan vs z_e_before_plan")
    
    return X_mixed, Y_mixed


def split_mixed_results(
    pmi_estimates: np.ndarray,
    latent_Zx: np.ndarray,
    latent_Zy: np.ndarray,
    n_original: int
) -> Dict[str, Dict]:
    """
    将混合数据的结果拆分为两组
    
    Args:
        pmi_estimates: (2N,) 混合的 pMI 估计
        latent_Zx: (2N, N_dims) 混合的潜在空间表示
        latent_Zy: (2N, N_dims) 混合的潜在空间表示
        n_original: 原始样本数 N
    
    Returns:
        {
            'after': {'pmi': (N,), 'Zx': (N, N_dims), 'Zy': (N, N_dims)},
            'before': {'pmi': (N,), 'Zx': (N, N_dims), 'Zy': (N, N_dims)}
        }
    """
    return {
        'after': {
            'pmi': pmi_estimates[:n_original],
            'Zx': latent_Zx[:n_original],
            'Zy': latent_Zy[:n_original]
        },
        'before': {
            'pmi': pmi_estimates[n_original:],
            'Zx': latent_Zx[n_original:],
            'Zy': latent_Zy[n_original:]
        }
    }


def calculate_pmi_with_lmi_mixed(
    states: Dict[str, np.ndarray],
    mode: str = 'train'
) -> Dict:
    """
    使用 LMI 方法计算 pMI，训练时混合使用两组数据
    
    Args:
        states: 包含 z_p_plan, z_e_before_plan, z_e_after_plan 的字典
        mode: 'train' 或 'inference'
    
    Returns:
        results: 包含两组 pMI 结果的字典
    """
    z_p_plan = states['z_p_plan']
    z_e_before_plan = states['z_e_before_plan']
    z_e_after_plan = states['z_e_after_plan']
    n_samples = z_p_plan.shape[0]
    
    print(f"\n{'='*60}")
    print(f"Calculating pMI using LMI method (mode={mode})...")
    print(f"{'='*60}")
    print(f"Original data shapes:")
    print(f"  Z_p_plan: {z_p_plan.shape}")
    print(f"  Z_e_before_plan: {z_e_before_plan.shape}")
    print(f"  Z_e_after_plan: {z_e_after_plan.shape}")
    print(f"Regularizer: {REGULARIZER}")
    print(f"Latent dim: {N_DIMS}")
    
    if mode == 'train':
        # 训练模式：混合两组数据
        X_mixed, Y_mixed = mix_states_for_training(states)
        
        print(f"\nTraining on mixed data...")
        pmi_estimates, (Zx, Zy), model = lmi.lmi(
            X_mixed,
            Y_mixed,
            regularizer=REGULARIZER,
            alpha=ALPHA,
            lam=LAM,
            N_dims=N_DIMS,
            validation_split=VALIDATION_SPLIT,
            estimate_on_val=True,
            batch_size=BATCH_SIZE,
            lr=LR,
            epochs=EPOCHS,
            patience=PATIENCE,
            quiet=QUIET
        )
        
        # 保存模型
        if MODEL_PATH is not None:
            lmi.save_model(model, MODEL_PATH, REGULARIZER, N_DIMS, ALPHA, LAM)
        
        # 拆分结果
        Zx_np = Zx.cpu().numpy() if torch.is_tensor(Zx) else Zx
        Zy_np = Zy.cpu().numpy() if torch.is_tensor(Zy) else Zy
        split_results = split_mixed_results(pmi_estimates, Zx_np, Zy_np, n_samples)
        
        # 计算整体统计
        valid_pmi_after = split_results['after']['pmi'][~np.isnan(split_results['after']['pmi'])]
        valid_pmi_before = split_results['before']['pmi'][~np.isnan(split_results['before']['pmi'])]
        
        mean_pmi_after = np.mean(valid_pmi_after) if len(valid_pmi_after) > 0 else 0.0
        mean_pmi_before = np.mean(valid_pmi_before) if len(valid_pmi_before) > 0 else 0.0
        
        overall_mi_after = ksg.mi(split_results['after']['Zx'], split_results['after']['Zy'])
        overall_mi_before = ksg.mi(split_results['before']['Zx'], split_results['before']['Zy'])
        
        if isinstance(overall_mi_after, np.ndarray):
            overall_mi_after = float(np.mean(overall_mi_after))
        if isinstance(overall_mi_before, np.ndarray):
            overall_mi_before = float(np.mean(overall_mi_before))
        
        print(f"\n{'='*60}")
        print("Training Completed!")
        print(f"{'='*60}")
        print(f"After-plan results:")
        print(f"  Mean pMI: {mean_pmi_after:.6f}")
        print(f"  Overall MI: {overall_mi_after:.6f}")
        print(f"Before-plan results:")
        print(f"  Mean pMI: {mean_pmi_before:.6f}")
        print(f"  Overall MI: {overall_mi_before:.6f}")
        
        return {
            'after': {
                'pmi_estimates': split_results['after']['pmi'],
                'mean_pmi': mean_pmi_after,
                'overall_mi': overall_mi_after,
                'latent_Zx': split_results['after']['Zx'],
                'latent_Zy': split_results['after']['Zy'],
            },
            'before': {
                'pmi_estimates': split_results['before']['pmi'],
                'mean_pmi': mean_pmi_before,
                'overall_mi': overall_mi_before,
                'latent_Zx': split_results['before']['Zx'],
                'latent_Zy': split_results['before']['Zy'],
            },
            'n_samples': n_samples,
            'model': model
        }
    
    elif mode == 'inference':
        # 推理模式：分别计算两组 pMI
        if MODEL_PATH is None:
            raise ValueError("MODEL_PATH must be provided in inference mode")
        
        model = lmi.load_model(MODEL_PATH)
        
        results = {}
        for name, z_e in [('after', z_e_after_plan), ('before', z_e_before_plan)]:
            print(f"\nInferencing {name}-plan pMI...")
            
            # 标准化
            Xs = torch.from_numpy(np.nan_to_num((z_p_plan - z_p_plan.mean(axis=0)) / z_p_plan.std(axis=0))).float()
            Ys = torch.from_numpy(np.nan_to_num((z_e - z_e.mean(axis=0)) / z_e.std(axis=0))).float()
            Xs = torch.clip(Xs, min=-10, max=10)
            Ys = torch.clip(Ys, min=-10, max=10)
            
            # 编码
            Zx, Zy = lmi.encode_with_model(model, Xs, Ys)
            Zx_np = Zx.cpu().numpy() if torch.is_tensor(Zx) else Zx
            Zy_np = Zy.cpu().numpy() if torch.is_tensor(Zy) else Zy
            
            # 计算 pMI
            pmi_estimates = ksg.mi(Zx_np, Zy_np)
            valid_pmi = pmi_estimates[~np.isnan(pmi_estimates)]
            mean_pmi = np.mean(valid_pmi) if len(valid_pmi) > 0 else 0.0
            overall_mi = ksg.mi(Zx_np, Zy_np)
            
            if isinstance(overall_mi, np.ndarray):
                overall_mi = float(np.mean(overall_mi))
            
            results[name] = {
                'pmi_estimates': pmi_estimates,
                'mean_pmi': mean_pmi,
                'overall_mi': overall_mi,
                'latent_Zx': Zx_np,
                'latent_Zy': Zy_np,
            }
            
            print(f"  Mean pMI: {mean_pmi:.6f}")
            print(f"  Overall MI: {overall_mi:.6f}")
        
        return {
            'after': results['after'],
            'before': results['before'],
            'n_samples': n_samples,
            'model': model
        }
    
    else:
        raise ValueError(f"Unknown mode: {mode}. Must be 'train' or 'inference'")


def calculate_single_sample_pmi(
    model,
    z_p_single: np.ndarray,
    z_e_single: np.ndarray,
    z_p_all: np.ndarray,
    z_e_all: np.ndarray,
    k: int = 3
) -> float:
    """使用训练好的模型计算单条样本的 pMI"""
    device = next(model.parameters()).device
    
    z_p_single_t = torch.from_numpy(z_p_single).float().unsqueeze(0).to(device)
    z_e_single_t = torch.from_numpy(z_e_single).float().unsqueeze(0).to(device)
    z_p_all_t = torch.from_numpy(z_p_all).float().to(device)
    z_e_all_t = torch.from_numpy(z_e_all).float().to(device)
    
    model.eval()
    with torch.no_grad():
        Zx_single, Zy_single = model.encode(z_p_single_t, z_e_single_t)
        Zx_all, Zy_all = model.encode(z_p_all_t, z_e_all_t)
    
    Zx_single_np = Zx_single.cpu().numpy()
    Zy_single_np = Zy_single.cpu().numpy()
    Zx_all_np = Zx_all.cpu().numpy()
    Zy_all_np = Zy_all.cpu().numpy()
    
    pmi = ksg.out_of_sample_pmi(Zx_all_np, Zy_all_np, Zx_single_np, Zy_single_np, k=k)
    
    if isinstance(pmi, np.ndarray):
        pmi = float(np.mean(pmi))
    
    return pmi


def main():
    # 验证配置参数
    if not STATES_DIR:
        raise ValueError("请填写 STATES_DIR 配置参数")
    if not OUTPUT_DIR:
        raise ValueError("请填写 OUTPUT_DIR 配置参数")
    if MODE == 'inference' and MODEL_PATH is None:
        raise ValueError("MODEL_PATH 必须在 inference 模式下提供")
    
    # 创建输出目录
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载所有状态
    print("=" * 60)
    print("Loading states...")
    print("=" * 60)
    states = load_all_states(STATES_DIR)
    
    # 计算 pMI
    results = calculate_pmi_with_lmi_mixed(states, mode=MODE)
    
    # 如果指定了特定样本，计算该样本的两组 pMI
    if SAMPLE_IDX is not None:
        print(f"\n{'='*60}")
        print(f"Calculating pMI for sample {SAMPLE_IDX}...")
        print(f"{'='*60}")
        
        z_p_plan = states['z_p_plan']
        z_e_before_plan = states['z_e_before_plan']
        z_e_after_plan = states['z_e_after_plan']
        
        model = results['model']
        
        # 计算 after-plan pMI
        single_pmi_after = calculate_single_sample_pmi(
            model,
            z_p_plan[SAMPLE_IDX],
            z_e_after_plan[SAMPLE_IDX],
            z_p_plan,
            z_e_after_plan,
            k=3
        )
        
        # 计算 before-plan pMI
        single_pmi_before = calculate_single_sample_pmi(
            model,
            z_p_plan[SAMPLE_IDX],
            z_e_before_plan[SAMPLE_IDX],
            z_p_plan,
            z_e_before_plan,
            k=3
        )
        
        pmi_diff = single_pmi_after - single_pmi_before
        
        print(f"Sample {SAMPLE_IDX} results:")
        print(f"  pMI (z_p_plan, z_e_after_plan): {single_pmi_after:.6f}")
        print(f"  pMI (z_p_plan, z_e_before_plan): {single_pmi_before:.6f}")
        print(f"  pMI difference (after - before): {pmi_diff:.6f}")
        
        results['single_sample'] = {
            'idx': SAMPLE_IDX,
            'pmi_after': single_pmi_after,
            'pmi_before': single_pmi_before,
            'pmi_diff': pmi_diff
        }
    
    # 保存结果
    print(f"\n{'='*60}")
    print("Saving results...")
    print(f"{'='*60}")
    
    json_results = {
        'after': {
            'mean_pmi': float(results['after']['mean_pmi']),
            'overall_mi': float(results['after']['overall_mi']),
        },
        'before': {
            'mean_pmi': float(results['before']['mean_pmi']),
            'overall_mi': float(results['before']['overall_mi']),
        },
        'n_samples': int(results['n_samples']),
        'N_dims': int(N_DIMS),
        'regularizer': str(REGULARIZER),
        'alpha': float(ALPHA),
        'lam': float(LAM),
        'mode': str(MODE),
    }
    
    if MODEL_PATH is not None:
        json_results['model_path'] = str(MODEL_PATH)
    
    if SAMPLE_IDX is not None:
        json_results['single_sample'] = {
            'idx': int(results['single_sample']['idx']),
            'pmi_after': float(results['single_sample']['pmi_after']),
            'pmi_before': float(results['single_sample']['pmi_before']),
            'pmi_diff': float(results['single_sample']['pmi_diff'])
        }
    
    json_path = out_dir / "pmi_results.json"
    with open(json_path, 'w') as f:
        json.dump(json_results, f, indent=2)
    print(f"JSON results saved to: {json_path}")
    
    print(f"\n{'='*60}")
    print("All done!")
    print(f"{'='*60}")
    print(f"After-plan Mean pMI: {results['after']['mean_pmi']:.6f}")
    print(f"Before-plan Mean pMI: {results['before']['mean_pmi']:.6f}")


if __name__ == "__main__":
    main()
