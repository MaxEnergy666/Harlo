#!/usr/bin/env python3
"""
计算 Z_p^(subtask) 和 Z_e^(subtask) 之间的互信息

模仿 MI-Peaks 的 HSIC 方法计算互信息
输入: collect_plan_ground_states.py 生成的 planner_states.pt 和 executor_states.pt
输出: 互信息值及可视化结果
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import numpy as np
from tqdm import tqdm


def distmat(X):
    """计算距离矩阵"""
    if len(X.shape) == 1:
        X = X.view(-1, 1)
    r = torch.sum(X * X, 1)
    r = r.view([-1, 1])
    a = torch.mm(X, torch.transpose(X, 0, 1))
    D = r.expand_as(a) - 2 * a + torch.transpose(r, 0, 1).expand_as(a)
    D = torch.abs(D)
    return D


def sigma_estimation(X, Y):
    """基于中位数距离估计 sigma"""
    D = distmat(torch.cat([X, Y]))
    D = D.detach().cpu().numpy()
    Itri = np.tril_indices(D.shape[0], -1)
    Tri = D[Itri]
    med = np.median(Tri)
    if med <= 0:
        med = np.mean(Tri)
    if med < 1E-2:
        med = 1E-2
    return med


def kernelmat(X, sigma, ktype='gaussian'):
    """计算核矩阵"""
    if len(X.shape) == 1:
        X = X.view(-1, 1)
    
    m = int(X.size()[0])
    H = torch.eye(m) - (1. / m) * torch.ones([m, m])

    if ktype == "gaussian":
        Dxx = distmat(X)
        if sigma:
            # 注意：这里不使用 X.size()[1]，与 MI-Peaks 保持一致
            variance = 2. * sigma * sigma
            Kx = torch.exp(-Dxx / variance).type(torch.FloatTensor)
        else:
            try:
                sx = sigma_estimation(X, X)
                Kx = torch.exp(-Dxx / (2. * sx * sx)).type(torch.FloatTensor)
            except RuntimeError as e:
                raise RuntimeError("Unstable sigma {} with maximum/minimum input ({},{})".format(
                    sx, torch.max(X), torch.min(X)))

    elif ktype == "linear":
        Kx = torch.mm(X, X.T).type(torch.FloatTensor)

    elif ktype == 'IMQ':
        Dxx = distmat(X)
        Kx = 1 * torch.rsqrt(Dxx + 1)

    Kxc = torch.mm(Kx, H)
    return Kxc


def hsic_normalized_cca(x, y, sigma=50., ktype='gaussian'):
    """
    使用 HSIC (Hilbert-Schmidt Independence Criterion) 计算归一化互信息
    
    Args:
        x: 第一个变量的样本，形状 (n_samples, dim_x)
        y: 第二个变量的样本，形状 (n_samples, dim_y)
        sigma: 高斯核带宽参数
        ktype: 核函数类型
    
    Returns:
        Pxy: 互信息估计值
    """
    if len(x.shape) == 1:
        x = x.reshape(-1, 1)
    if len(y.shape) == 1:
        y = y.reshape(-1, 1)
    
    m = int(x.size()[0])
    Kxc = kernelmat(x, sigma=sigma, ktype=ktype)
    Kyc = kernelmat(y, sigma=sigma, ktype=ktype)

    epsilon = 1E-5
    K_I = torch.eye(m)
    Kxc_i = torch.inverse(Kxc + epsilon * m * K_I)
    Kyc_i = torch.inverse(Kyc + epsilon * m * K_I)
    Rx = (Kxc.mm(Kxc_i))
    Ry = (Kyc.mm(Kyc_i))
    Pxy = torch.sum(torch.mul(Rx, Ry.t()))

    return Pxy


def estimate_mi_hsic(x, y, ktype='gaussian', sigma=50.):
    """估计互信息的主函数"""
    estimate_IXY = hsic_normalized_cca(x, y, ktype=ktype, sigma=sigma)
    return estimate_IXY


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


def extract_z_subtask(states: torch.Tensor, hidden_size: int, role: str) -> torch.Tensor:
    """
    从拼接的状态中提取 z^(subtask)
    
    Args:
        states: 拼接的状态张量
        hidden_size: 隐藏层维度
        role: 'planner' 或 'executor'
    
    Returns:
        z_subtask: (N, hidden_size)
    """
    if role == 'planner':
        # planner: [z_p_role, z_p_query, z_p_subtask]
        # z_p_subtask 在最后 hidden_size 个维度
        return states[:, 2 * hidden_size: 3 * hidden_size]
    elif role == 'executor':
        # executor: [z_e_role, z_e_query, z_e_subtask, z_e_action]
        # z_e_subtask 在第 2*hidden_size 到 3*hidden_size 个维度
        return states[:, 2 * hidden_size: 3 * hidden_size]
    else:
        raise ValueError(f"Unknown role: {role}")


def calculate_mi_between_subtasks(
    planner_states: torch.Tensor,
    executor_states: torch.Tensor,
    planner_hidden_size: int,
    executor_hidden_size: int,
    sigma: float = 50.,
    ktype: str = 'gaussian'
) -> Dict:
    """
    计算 Z_p^(subtask) 和 Z_e^(subtask) 之间的互信息
    
    Returns:
        results: 包含MI值和相关信息的字典
    """
    # 提取 z_p_subtask 和 z_e_subtask
    z_p_subtask = extract_z_subtask(planner_states, planner_hidden_size, 'planner')
    z_e_subtask = extract_z_subtask(executor_states, executor_hidden_size, 'executor')
    
    print(f"\nZ_p^(subtask) shape: {z_p_subtask.shape}")
    print(f"Z_e^(subtask) shape: {z_e_subtask.shape}")
    
    # 计算整体互信息（使用所有样本）
    print(f"\nCalculating MI with sigma={sigma}, ktype={ktype}...")
    mi_value = estimate_mi_hsic(z_p_subtask, z_e_subtask, ktype=ktype, sigma=sigma)
    
    # 计算逐样本的MI（使用留一法或滑动窗口）
    # 这里我们计算每个样本与其余样本的MI
    n_samples = z_p_subtask.shape[0]
    
    results = {
        'overall_mi': mi_value.item(),
        'n_samples': n_samples,
        'planner_hidden_size': planner_hidden_size,
        'executor_hidden_size': executor_hidden_size,
        'sigma': sigma,
        'ktype': ktype,
        'per_sample_mi': []
    }
    
    return results


def calculate_mi_with_auto_sigma(
    planner_states: torch.Tensor,
    executor_states: torch.Tensor,
    planner_hidden_size: int,
    executor_hidden_size: int,
    ktype: str = 'gaussian'
) -> Dict:
    """
    使用自动估计的 sigma 计算互信息
    """
    z_p_subtask = extract_z_subtask(planner_states, planner_hidden_size, 'planner')
    z_e_subtask = extract_z_subtask(executor_states, executor_hidden_size, 'executor')
    
    # 自动估计 sigma
    combined = torch.cat([z_p_subtask, z_e_subtask], dim=0)
    sigma = sigma_estimation(combined, combined)
    print(f"Auto-estimated sigma: {sigma}")
    
    return calculate_mi_between_subtasks(
        planner_states, executor_states,
        planner_hidden_size, executor_hidden_size,
        sigma=sigma, ktype=ktype
    )


def main():
    parser = argparse.ArgumentParser(
        description="Calculate MI between Z_p^(subtask) and Z_e^(subtask)"
    )
    parser.add_argument(
        "--states_dir",
        required=True,
        help="Directory containing planner_states.pt and executor_states.pt"
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Output directory for MI results"
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=None,
        help="Gaussian kernel bandwidth (default: auto-estimate)"
    )
    parser.add_argument(
        "--ktype",
        type=str,
        default='gaussian',
        choices=['gaussian', 'linear', 'IMQ'],
        help="Kernel type"
    )
    args = parser.parse_args()
    
    # 创建输出目录
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载状态
    print("=" * 60)
    print("Loading states...")
    print("=" * 60)
    planner_states, executor_states, planner_hid, executor_hid = load_states(args.states_dir)
    
    # 计算互信息
    print("\n" + "=" * 60)
    print("Calculating Mutual Information...")
    print("=" * 60)
    
    if args.sigma is None:
        results = calculate_mi_with_auto_sigma(
            planner_states, executor_states,
            planner_hid, executor_hid,
            ktype=args.ktype
        )
    else:
        results = calculate_mi_between_subtasks(
            planner_states, executor_states,
            planner_hid, executor_hid,
            sigma=args.sigma, ktype=args.ktype
        )
    
    # 打印结果
    print("\n" + "=" * 60)
    print("Results:")
    print("=" * 60)
    print(f"Overall MI between Z_p^(subtask) and Z_e^(subtask): {results['overall_mi']:.6f}")
    print(f"Number of samples: {results['n_samples']}")
    print(f"Sigma used: {results['sigma']}")
    print(f"Kernel type: {results['ktype']}")
    
    # 保存结果
    results_path = out_dir / "mi_results.json"
    
    # 准备可序列化的结果字典
    json_results = {
        'overall_mi': float(results['overall_mi']),
        'n_samples': int(results['n_samples']),
        'planner_hidden_size': int(results['planner_hidden_size']),
        'executor_hidden_size': int(results['executor_hidden_size']),
        'sigma': float(results['sigma']),
        'ktype': str(results['ktype']),
        'per_sample_mi': [
            {
                'sample_idx': int(item['sample_idx']),
                'mi_leave_one_out': float(item['mi_leave_one_out']),
                'mi_contribution': float(item['mi_contribution'])
            }
            for item in results['per_sample_mi']
        ]
    }
    
    with open(results_path, 'w') as f:
        json.dump(json_results, f, indent=2)
    print(f"\nResults saved to: {results_path}")
    
    # 保存为 PyTorch 格式
    torch_results = {
        'overall_mi': results['overall_mi'],
        'n_samples': results['n_samples'],
        'sigma': results['sigma'],
        'ktype': results['ktype'],
        'z_p_subtask': extract_z_subtask(planner_states, planner_hid, 'planner'),
        'z_e_subtask': extract_z_subtask(executor_states, executor_hid, 'executor'),
    }
    torch_path = out_dir / "mi_results.pt"
    torch.save(torch_results, torch_path)
    print(f"Overall MI: {results['overall_mi']}")
    print(f"PyTorch results saved to: {torch_path}")
    
    print("\nAll done!")


if __name__ == "__main__":
    main()
