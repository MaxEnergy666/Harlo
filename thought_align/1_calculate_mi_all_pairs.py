#!/usr/bin/env python3
"""
计算7个隐藏层提取点之间的两两互信息

7个提取点:
Planner: Z_p^(role), Z_p^(query), Z_p^(subtask)
Executor: Z_e^(role), Z_e^(query), Z_e^(subtask), Z_e^(action)

输出: 7x7 互信息矩阵
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import numpy as np
from tqdm import tqdm
import pandas as pd
from sklearn.decomposition import PCA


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


def apply_pca_to_state(state: torch.Tensor, n_components: int = 128, state_name: str = "") -> torch.Tensor:
    """
    对状态向量应用 PCA 降维，并在降维后进行标准化（减去均值，除以标准差）
    
    Args:
        state: 输入状态向量 (N, D)
        n_components: 降维后的维度
        state_name: 状态名称（用于打印信息）
    
    Returns:
        降维并标准化后的状态向量 (N, n_components)
    """
    original_dim = state.shape[1]
    if original_dim <= n_components:
        print(f"  {state_name}: dim={original_dim} <= {n_components}, skipping PCA")
        state_reduced_np = state.cpu().numpy()
    else:
        # 转换为 numpy 进行 PCA
        state_np = state.cpu().numpy()
        
        # 检查是否为常量向量（所有值相同）
        state_std = np.std(state_np)
        if state_std < 1e-6:
            print(f"  {state_name}: {original_dim} -> {n_components} dims, "
              f"WARNING: constant vector (std={state_std:.2e}), adding small noise")
            # 添加小的随机噪声以启用 PCA
            np.random.seed(42)
            noise = np.random.normal(0, 1e-6, state_np.shape)
            state_np = state_np + noise
        
        # 应用 PCA
        pca = PCA(n_components=n_components)
        state_reduced_np = pca.fit_transform(state_np)
        
        # 打印可解释性方差
        explained_variance_ratio = pca.explained_variance_ratio_
        cumulative_variance = np.sum(explained_variance_ratio)
        print(f"  {state_name}: {original_dim} -> {n_components} dims, "
              f"explained variance: {cumulative_variance:.4f} ({cumulative_variance*100:.2f}%)")
    
    # 标准化：减去均值，除以标准差
    mean = np.mean(state_reduced_np, axis=0)
    std = np.std(state_reduced_np, axis=0)
    # 避免除以零
    std = np.where(std < 1e-8, 1.0, std)
    state_reduced_np = (state_reduced_np - mean) / std
    
    # 转换回 torch.Tensor
    return torch.from_numpy(state_reduced_np).float()


def extract_all_states(
    planner_states: torch.Tensor,
    executor_states: torch.Tensor,
    planner_hidden_size: int,
    executor_hidden_size: int,
    pca_dim: int = 128
) -> Dict[str, torch.Tensor]:
    """
    提取7个隐藏层状态，并应用 PCA 降维
    
    Returns:
        dict with keys: z_p_role, z_p_query, z_p_subtask, 
                        z_e_role, z_e_query, z_e_subtask, z_e_action
    """
    states = {}
    
    print(f"\nExtracting 7 hidden states with PCA to {pca_dim} dimensions...")
    print("-" * 60)
    
    # Planner states: [z_p_role, z_p_query, z_p_subtask]
    raw_z_p_role = planner_states[:, 0:planner_hidden_size]
    raw_z_p_query = planner_states[:, planner_hidden_size:2*planner_hidden_size]
    raw_z_p_subtask = planner_states[:, 2*planner_hidden_size:3*planner_hidden_size]
    
    # Executor states: [z_e_role, z_e_query, z_e_subtask, z_e_action]
    raw_z_e_role = executor_states[:, 0:executor_hidden_size]
    raw_z_e_query = executor_states[:, executor_hidden_size:2*executor_hidden_size]
    raw_z_e_subtask = executor_states[:, 2*executor_hidden_size:3*executor_hidden_size]
    raw_z_e_action = executor_states[:, 3*executor_hidden_size:4*executor_hidden_size]
    
    # 应用 PCA 降维
    states['z_p_role'] = apply_pca_to_state(raw_z_p_role, pca_dim, 'z_p_role')
    states['z_p_query'] = apply_pca_to_state(raw_z_p_query, pca_dim, 'z_p_query')
    states['z_p_subtask'] = apply_pca_to_state(raw_z_p_subtask, pca_dim, 'z_p_subtask')
    states['z_e_role'] = apply_pca_to_state(raw_z_e_role, pca_dim, 'z_e_role')
    states['z_e_query'] = apply_pca_to_state(raw_z_e_query, pca_dim, 'z_e_query')
    states['z_e_subtask'] = apply_pca_to_state(raw_z_e_subtask, pca_dim, 'z_e_subtask')
    states['z_e_action'] = apply_pca_to_state(raw_z_e_action, pca_dim, 'z_e_action')
    
    print("-" * 60)
    
    return states


def calculate_nmi_matrix(
    states: Dict[str, torch.Tensor],
    state_names: List[str],
    sigma: float = 50.,
    ktype: str = 'gaussian'
) -> pd.DataFrame:
    """
    计算两两归一化互信息矩阵 (Normalized Mutual Information)
    
    NMI(X, Y) = 2 * I(X;Y) / (H(X) + H(Y))
    其中 I(X;Y) 使用 HSIC 计算，H(X) 和 H(Y) 通过自互信息近似
    
    Args:
        states: 状态字典
        state_names: 状态名称列表
        sigma: 高斯核带宽
        ktype: 核函数类型
    
    Returns:
        nmi_df: 7x7 DataFrame，包含归一化互信息值 (范围 [0, 1])
    """
    n = len(state_names)
    mi_matrix = np.zeros((n, n))
    
    print(f"\nCalculating NMI matrix with sigma={sigma}, ktype={ktype}...")
    
    # 首先计算所有自互信息（熵的近似）
    self_mi = {}
    for name in state_names:
        x = states[name]
        self_mi[name] = hsic_normalized_cca(x, x, ktype=ktype, sigma=sigma).item()
    
    # 计算两两互信息和归一化
    for i, name_i in enumerate(tqdm(state_names, desc="NMI Matrix Rows")):
        for j, name_j in enumerate(state_names):
            if i <= j:
                # 计算互信息
                x = states[name_i]
                y = states[name_j]
                mi_value = hsic_normalized_cca(x, y, ktype=ktype, sigma=sigma).item()
                mi_matrix[i, j] = mi_value
                mi_matrix[j, i] = mi_value  # 对称矩阵
    
    # 归一化: NMI(X, Y) = 2 * I(X;Y) / (H(X) + H(Y))
    nmi_matrix = np.zeros((n, n))
    for i, name_i in enumerate(state_names):
        for j, name_j in enumerate(state_names):
            mi = mi_matrix[i, j]
            h_x = self_mi[name_i]
            h_y = self_mi[name_j]
            # 避免除以零
            if h_x + h_y > 1e-10:
                nmi_matrix[i, j] = 2.0 * mi / (h_x + h_y)
            else:
                nmi_matrix[i, j] = 0.0
    
    nmi_df = pd.DataFrame(nmi_matrix, index=state_names, columns=state_names)
    return nmi_df


def calculate_mi_matrix(
    states: Dict[str, torch.Tensor],
    state_names: List[str],
    sigma: float = 50.,
    ktype: str = 'gaussian',
    normalize: bool = True
) -> pd.DataFrame:
    """
    计算两两互信息矩阵
    
    Args:
        states: 状态字典
        state_names: 状态名称列表
        sigma: 高斯核带宽
        ktype: 核函数类型
        normalize: 是否归一化互信息 (默认 True)
    
    Returns:
        mi_df: 7x7 DataFrame，包含互信息值或归一化互信息值
    """
    if normalize:
        return calculate_nmi_matrix(states, state_names, sigma=sigma, ktype=ktype)
    
    n = len(state_names)
    mi_matrix = np.zeros((n, n))
    
    print(f"\nCalculating MI matrix with sigma={sigma}, ktype={ktype}...")
    
    for i, name_i in enumerate(tqdm(state_names, desc="MI Matrix Rows")):
        for j, name_j in enumerate(state_names):
            if i <= j:
                # 计算互信息
                x = states[name_i]
                y = states[name_j]
                mi_value = hsic_normalized_cca(x, y, ktype=ktype, sigma=sigma)
                mi_matrix[i, j] = mi_value.item()
                mi_matrix[j, i] = mi_value.item()  # 对称矩阵
    
    mi_df = pd.DataFrame(mi_matrix, index=state_names, columns=state_names)
    return mi_df


def calculate_mi_with_auto_sigma(
    states: Dict[str, torch.Tensor],
    state_names: List[str],
    ktype: str = 'gaussian',
    normalize: bool = True
) -> pd.DataFrame:
    """
    使用自动估计的 sigma 计算互信息矩阵
    
    Args:
        states: 状态字典
        state_names: 状态名称列表
        ktype: 核函数类型
        normalize: 是否归一化互信息 (默认 True)
    """
    # 自动估计 sigma（使用所有状态的组合）
    all_states = torch.cat([states[name] for name in state_names], dim=0)
    sigma = sigma_estimation(all_states, all_states)
    print(f"Auto-estimated sigma: {sigma}")
    
    return calculate_mi_matrix(states, state_names, sigma=sigma, ktype=ktype, normalize=normalize)


def main():
    parser = argparse.ArgumentParser(
        description="Calculate MI matrix for 7 hidden state extraction points"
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
    parser.add_argument(
        "--randomize_z_p_query",
        action='store_true',
        help="Replace z_p_query with random Gaussian noise (mean=0, std matches original)"
    )
    parser.add_argument(
        "--pca_dim",
        type=int,
        default=128,
        help="PCA dimensionality reduction target (default: 128)"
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
    
    # 提取7个状态（包含PCA降维）
    states = extract_all_states(planner_states, executor_states, planner_hid, executor_hid, pca_dim=args.pca_dim)
    
    state_names = [
        'z_p_query', 'z_p_subtask',
        'z_e_query', 'z_e_subtask', 'z_e_action'
    ]
    
    for name in state_names:
        print(f"  {name}: {states[name].shape}, mean={states[name].mean():.4f}, std={states[name].std():.4f}")
    
    if args.randomize_z_p_query:
        print("\n" + "=" * 60)
        print("Randomizing z_p_query for control experiment...")
        print("=" * 60)
        original_std = states['z_p_query'].std()
        original_shape = states['z_p_query'].shape
        states['z_p_query'] = torch.randn(original_shape) * original_std
        print(f"  Original z_p_query: mean=..., std={original_std:.4f}")
        print(f"  Randomized z_p_query: mean={states['z_p_query'].mean():.4f}, std={states['z_p_query'].std():.4f}")
    
    # 计算归一化互信息矩阵
    print("\n" + "=" * 60)
    print("Calculating Normalized Mutual Information Matrix...")
    print("=" * 60)
    
    if args.sigma is None:
        mi_df = calculate_mi_with_auto_sigma(states, state_names, ktype=args.ktype, normalize=True)
    else:
        mi_df = calculate_mi_matrix(states, state_names, sigma=args.sigma, ktype=args.ktype, normalize=True)
    
    # 打印结果
    print("\n" + "=" * 60)
    print("NMI Matrix (Normalized Mutual Information, range [0, 1]):")
    print("=" * 60)
    print(mi_df.round(6))
    
    # 保存为 CSV
    csv_path = out_dir / "mi_matrix_7x7.csv"
    mi_df.to_csv(csv_path)
    print(f"\nCSV saved to: {csv_path}")
    
    # 保存为 JSON
    json_results = {
        'mi_matrix': mi_df.to_dict(),
        'state_names': state_names,
        'n_samples': planner_states.shape[0],
        'planner_hidden_size': planner_hid,
        'executor_hidden_size': executor_hid,
        'sigma': args.sigma if args.sigma else 'auto',
        'ktype': args.ktype
    }
    json_path = out_dir / "mi_matrix_7x7.json"
    with open(json_path, 'w') as f:
        json.dump(json_results, f, indent=2, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else x)
    print(f"JSON saved to: {json_path}")
    
    # 保存为 PyTorch 格式
    torch_results = {
        'mi_matrix': torch.tensor(mi_df.values),
        'state_names': state_names,
        'states': states,
        'n_samples': planner_states.shape[0],
        'sigma': args.sigma if args.sigma else 'auto',
        'ktype': args.ktype
    }
    torch_path = out_dir / "mi_matrix_7x7.pt"
    torch.save(torch_results, torch_path)
    print(f"PyTorch results saved to: {torch_path}")
    
    # 打印一些统计信息
    print("\n" + "=" * 60)
    print("Statistics:")
    print("=" * 60)
    
    # 计算 Planner 内部、Executor 内部、跨组的平均MI
    planner_names = ['z_p_query', 'z_p_subtask']
    executor_names = ['z_e_query', 'z_e_subtask', 'z_e_action']
    
    # Planner 内部MI
    planner_mi = []
    for i in range(len(planner_names)):
        for j in range(i+1, len(planner_names)):
            planner_mi.append(mi_df.loc[planner_names[i], planner_names[j]])
    
    # Executor 内部MI
    executor_mi = []
    for i in range(len(executor_names)):
        for j in range(i+1, len(executor_names)):
            executor_mi.append(mi_df.loc[executor_names[i], executor_names[j]])
    
    # 跨组MI
    cross_mi = []
    for p_name in planner_names:
        for e_name in executor_names:
            cross_mi.append(mi_df.loc[p_name, e_name])
    
    print(f"Planner internal MI (avg): {np.mean(planner_mi):.6f}")
    print(f"Executor internal MI (avg): {np.mean(executor_mi):.6f}")
    print(f"Cross-group MI (avg): {np.mean(cross_mi):.6f}")
    
    print("\nAll done!")


if __name__ == "__main__":
    main()
