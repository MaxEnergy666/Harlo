#!/usr/bin/env python3
"""
使用 LMI (Latent Mutual Information) 方法计算 z_p_plan 和 z_e_after_plan 之间的点互信息 (pMI)

流程:
1. 从 collect_training_states.py 生成的状态中加载 planner_plan_states 和 executor_after_plan_states
2. 使用配对自编码器 (AECross) 将高维状态映射到低维潜在空间
3. 在潜在空间上使用 KSG 估计器计算每个样本的 pMI
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Tuple

import torch
import numpy as np

from lmi import lmi, ksg


# ==================== 配置参数（请填写）====================
# 状态目录（包含 planner_plan_states.pt 和 executor_after_plan_states.pt）
STATES_DIR = "/root/EXPERIMENT.TA.Webshop/thought_align/training_states"  # 例如: "thought_align/training_states"

# 输出目录
OUTPUT_DIR = "/root/EXPERIMENT.TA.Webshop/thought_align/pmi_results"

# 模式: 'train' 或 'inference'
MODE = "inference"

# 模型权重保存/加载路径（inference 模式必需）
MODEL_PATH = "/root/EXPERIMENT.TA.Webshop/thought_align/pmi_model.pt"  # 例如: "thought_align/plan_pmi_model.pt"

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
PATIENCE = 30

# 是否静默训练
QUIET = False

# 特定样本索引（None 表示计算所有样本）
SAMPLE_IDX = None
# =========================================================


def load_states(states_dir: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """加载 planner_plan_states 和 executor_after_plan_states"""
    states_path = Path(states_dir)
    
    planner_states = torch.load(states_path / "planner_plan_states.pt")
    executor_states = torch.load(states_path / "executor_after_plan_states.pt")
    
    print(f"Loaded planner_plan_states: {planner_states.shape}")
    print(f"Loaded executor_after_plan_states: {executor_states.shape}")
    
    assert planner_states.shape[0] == executor_states.shape[0], "Planner and executor must have same number of examples"
    assert planner_states.shape[1] == executor_states.shape[1], "Planner and executor must have same hidden size"
    
    return planner_states, executor_states


def calculate_pmi_with_lmi(
    z_p_plan: np.ndarray,
    z_e_after_plan: np.ndarray,
    mode: str = 'train'
) -> Dict:
    """使用 LMI 方法计算 z_p_plan 和 z_e_after_plan 之间的点互信息"""
    print(f"\n{'='*60}")
    print(f"Calculating pMI using LMI method (mode={mode})...")
    print(f"{'='*60}")
    print(f"Input shapes: Z_p_plan={z_p_plan.shape}, Z_e_after_plan={z_e_after_plan.shape}")
    print(f"Regularizer: {REGULARIZER}")
    print(f"Latent dim: {N_DIMS}")
    print(f"Validation split: {VALIDATION_SPLIT}")
    
    if mode == 'train':
        pmi_estimates, (Zx, Zy), model = lmi.lmi(
            z_p_plan,
            z_e_after_plan,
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
        
        if MODEL_PATH is not None:
            lmi.save_model(model, MODEL_PATH, REGULARIZER, N_DIMS, ALPHA, LAM)
    
    elif mode == 'inference':
        if MODEL_PATH is None:
            raise ValueError("MODEL_PATH must be provided in inference mode")
        
        model = lmi.load_model(MODEL_PATH)
        
        Xs = torch.from_numpy(np.nan_to_num((z_p_plan - z_p_plan.mean(axis=0)) / z_p_plan.std(axis=0))).float()
        Ys = torch.from_numpy(np.nan_to_num((z_e_after_plan - z_e_after_plan.mean(axis=0)) / z_e_after_plan.std(axis=0))).float()
        Xs = torch.clip(Xs, min=-10, max=10)
        Ys = torch.clip(Ys, min=-10, max=10)
        
        Zx, Zy = lmi.encode_with_model(model, Xs, Ys)
        
        Zx_np = Zx.cpu().numpy() if torch.is_tensor(Zx) else Zx
        Zy_np = Zy.cpu().numpy() if torch.is_tensor(Zy) else Zy
        pmi_estimates = ksg.mi(Zx_np, Zy_np)
    
    else:
        raise ValueError(f"Unknown mode: {mode}. Must be 'train' or 'inference'")
    
    print(f"\n{'='*60}")
    print("LMI Processing Completed!")
    print(f"{'='*60}")
    print(f"Latent space shapes: Zx={Zx.shape}, Zy={Zy.shape}")
    
    valid_pmi = pmi_estimates[~np.isnan(pmi_estimates)]
    mean_pmi = np.mean(valid_pmi) if len(valid_pmi) > 0 else 0.0
    
    Zx_np = Zx.cpu().numpy() if torch.is_tensor(Zx) else Zx
    Zy_np = Zy.cpu().numpy() if torch.is_tensor(Zy) else Zy
    overall_mi = ksg.mi(Zx_np, Zy_np)
    
    if isinstance(overall_mi, np.ndarray):
        overall_mi = float(np.mean(overall_mi))
    
    print(f"Mean pMI: {mean_pmi:.6f}")
    print(f"Overall MI (all samples): {overall_mi:.6f}")
    
    return {
        'pmi_estimates': pmi_estimates,
        'mean_pmi': mean_pmi,
        'overall_mi': overall_mi,
        'latent_Zx': Zx_np,
        'latent_Zy': Zy_np,
        'n_samples': len(z_p_plan),
        'n_validation': len(valid_pmi),
    }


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
    
    # 加载状态
    print("=" * 60)
    print("Loading states...")
    print("=" * 60)
    planner_states, executor_states = load_states(STATES_DIR)
    
    z_p_plan = planner_states.cpu().numpy()
    z_e_after_plan = executor_states.cpu().numpy()
    
    print(f"\nZ_p_plan shape: {z_p_plan.shape}")
    print(f"Z_e_after_plan shape: {z_e_after_plan.shape}")
    
    # 计算 pMI
    results = calculate_pmi_with_lmi(z_p_plan, z_e_after_plan, mode=MODE)
    
    # 如果指定了特定样本，计算该样本的 pMI
    if SAMPLE_IDX is not None:
        print(f"\n{'='*60}")
        print(f"Calculating pMI for sample {SAMPLE_IDX}...")
        print(f"{'='*60}")
        
        if MODE == 'train':
            _, _, model = lmi.lmi(
                z_p_plan,
                z_e_after_plan,
                regularizer=REGULARIZER,
                alpha=ALPHA,
                lam=LAM,
                N_dims=N_DIMS,
                validation_split=VALIDATION_SPLIT,
                batch_size=BATCH_SIZE,
                lr=LR,
                epochs=EPOCHS,
                patience=PATIENCE,
                quiet=QUIET
            )
        else:
            model = lmi.load_model(MODEL_PATH)
        
        single_pmi = calculate_single_sample_pmi(
            model,
            z_p_plan[SAMPLE_IDX],
            z_e_after_plan[SAMPLE_IDX],
            z_p_plan,
            z_e_after_plan,
            k=3
        )
        
        print(f"Sample {SAMPLE_IDX} pMI: {single_pmi:.6f}")
        results['single_sample_pmi'] = single_pmi
        results['single_sample_idx'] = SAMPLE_IDX
    
    # 保存结果
    print(f"\n{'='*60}")
    print("Saving results...")
    print(f"{'='*60}")
    
    json_results = {
        'mean_pmi': float(results['mean_pmi']),
        'overall_mi': float(results['overall_mi']),
        'n_samples': int(results['n_samples']),
        'n_validation': int(results['n_validation']),
        'N_dims': int(N_DIMS),
        'regularizer': str(REGULARIZER),
        'alpha': float(ALPHA),
        'lam': float(LAM),
        'mode': str(MODE),
    }
    
    if MODEL_PATH is not None:
        json_results['model_path'] = str(MODEL_PATH)
    
    if SAMPLE_IDX is not None:
        json_results['single_sample_pmi'] = float(results['single_sample_pmi'])
        json_results['single_sample_idx'] = int(SAMPLE_IDX)
    
    json_path = out_dir / "pmi_results.json"
    with open(json_path, 'w') as f:
        json.dump(json_results, f, indent=2)
    print(f"JSON results saved to: {json_path}")
    
    print(f"\n{'='*60}")
    print("All done!")
    print(f"{'='*60}")
    print(f"Mean pMI: {results['mean_pmi']:.6f}")
    print(f"Overall MI: {results['overall_mi']:.6f}")


if __name__ == "__main__":
    main()
