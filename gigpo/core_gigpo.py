# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
import torch
from collections import defaultdict, Counter
from verl import DataProto
import uuid
import json

from difflib import SequenceMatcher
from typing import Sequence, List, Dict, Any


"""
Core functions to implement the GiGPO algorithm (https://arxiv.org/abs/2505.10978).
The function implemented in this file should be used by trainer with different distributed strategies to implement GiGPO.
"""

# ---------------------------------------------------------- #
# --------------- General Functions of GiGPO --------------- #
# ---------------------------------------------------------- #
def to_hashable(x):
    """Convert an object into a hashable type (used for clustering/grouping)."""
    if isinstance(x, (int, float, str, bool)):
        return x
    elif isinstance(x, (np.integer, np.floating)):
        return x.item()
    elif isinstance(x, np.ndarray):
        return tuple(x.flatten())
    elif isinstance(x, (list, tuple)):
        return tuple(to_hashable(e) for e in x)
    elif isinstance(x, dict):
        return tuple(sorted((k, to_hashable(v)) for k, v in x.items()))
    else:
        raise TypeError(f"Unsupported type: {type(x)}")

def summarize_group_size(group_size: list):
    """
    Summarize the dynamics of step-level group.
    Args:
        group_size : List[int]
    """
    counts = Counter(group_size)
    total = sum(counts.values())
    max_size = max(counts)

    summary = {}
    for size in range(1, max_size + 1):
        cnt = counts.get(size, 0)
        prop = cnt / total if total > 0 else 0
        summary[size] = (cnt, prop)

    print("Summary of step-level group sizes:")
    print("Size | Count | Proportion")
    print("-------------------------")
    for size, (cnt, prop) in summary.items():
        if prop:
            print(f"{size:>4} | {cnt:>5} | {prop:>9.2%}")
            
def are_similar(a: str, b: str, threshold: float = 0.95) -> bool:
    """
    Check whether two text observations are similar enough.
    
    Args:
        a, b (str): Input strings to compare.
        threshold (float): Minimum similarity ratio.
    
    Returns:
        bool: True if similarity >= threshold.
    """
    if not isinstance(a, str) or not isinstance(b, str):
        raise ValueError("Only text-based observations are supported for similarity-based GiGPO in this version.")
    return SequenceMatcher(None, a, b).ratio() >= threshold

def compute_step_discounted_returns(batch: DataProto, gamma: float):
    """
    Compute discounted returns for each trajectory. (Eq. 5 in the paper)
    
    Args:
        batch (DataProto): Input batch.
        gamma (float): Discount factor.
    
    Returns:
        torch.Tensor: Discounted returns.
    """
    rewards = batch.non_tensor_batch['rewards'].astype(np.float32)
    traj_uids = batch.non_tensor_batch['traj_uid']
    active_masks = batch.non_tensor_batch['active_masks'].astype(np.float32)
    returns_by_traj = {}
    unique_traj_uids = np.unique(traj_uids)
    for uid in unique_traj_uids:
        # Get indices for this trajectory
        traj_indices = np.where(traj_uids == uid)[0]
        
        # Extract rewards and masks for this trajectory
        traj_rewards = rewards[traj_indices]
        traj_active_masks = active_masks[traj_indices]
        assert traj_active_masks.all(), "active_masks should be all 1s for the same trajectory"
        
        # Calculate returns
        traj_returns = np.zeros_like(traj_rewards)
        running_return = 0
        
        # Calculate returns from the end to the start
        for t in reversed(range(len(traj_rewards))):
            running_return = traj_rewards[t] + gamma * running_return
            traj_returns[t] = running_return
        
        # Store the results
        returns_by_traj[uid] = traj_returns
    
    # Recombine the returns into the original batch order
    all_returns = np.zeros_like(rewards)
    for i, uid in enumerate(traj_uids):
        traj_indices = np.where(traj_uids == uid)[0]
        idx_in_traj = np.where(traj_indices == i)[0][0]  # Find position of i in its trajectory
        all_returns[i] = returns_by_traj[uid][idx_in_traj]
    
    all_returns = torch.tensor(all_returns, dtype=torch.float32, device=batch.batch['input_ids'].device)
    return all_returns

# ---------------------------------------------------------- #
# ---------------- Core Functions of GiGPO ----------------- #
# ---------------------------------------------------------- #

def compute_gigpo_outcome_advantage(token_level_rewards: torch.Tensor,
                                   step_rewards: torch.Tensor,
                                   response_mask: torch.Tensor,
                                   anchor_obs: np.array,
                                   index: np.array,
                                   traj_index: np.array,
                                   epsilon: float = 1e-6,
                                   step_advantage_w: float = 1.0,
                                   mode: str = "mean_norm",
                                   enable_similarity: bool = False,
                                   similarity_thresh: float = 0.95,
                                   format_reward_flags: np.array = None,
                                   prediction_rewards: np.array = None,
                                   task_progress_rewards: np.array = None,
                                   curent_state_anchor: np.array = None,
                                   additional_reward_w: float = 0.1,
                                   format_reward_weight: float = 0.1,
                                   prediction_reward_weight: float = 0.2,
                                   ):
    """
    Compute the advantages for GiGPO (https://arxiv.org/abs/2505.10978).
    
    Args:
        format_reward_flags: np.array, optional
            格式奖励标记（是否成功提取changed_fields）
        prediction_rewards: np.array, optional
            预测状态一致性奖励（已在rollout时计算好）
        task_progress_rewards: np.array, optional
            任务进度奖励（已在rollout时计算好）
        additional_reward_w: float
            额外奖励的权重（默认1.0）
        format_reward_weight: float
            格式奖励的权重（默认0.1）
        prediction_reward_weight: float
            预测奖励的权重（默认0.2）
    """
    if mode == "mean_std_norm":
        remove_std = False
    elif mode == "mean_norm":
        remove_std = True
    else:
        raise ValueError(f"Unknown mode: {mode}")
    
    # Compute episode relative advantages (Eq. 3 in the paper).
    # episode_advantages = episode_norm_reward(token_level_rewards, response_mask, index, traj_index, epsilon, remove_std)
    
    # Anchor state grouping (Eq. 6 in the paper).
    step_group_uids = build_step_group(curent_state_anchor, index, enable_similarity, similarity_thresh)
    step_advantages = step_norm_reward(step_rewards, response_mask, step_group_uids, epsilon, remove_std)

    # 1. 格式奖励：直接使用format_reward_flags
    format_rewards = torch.tensor(format_reward_flags.astype(np.float32), dtype=torch.float32)
    
    # 2. 预测s'奖励：直接使用prediction_rewards（已在rollout时计算好）
    print(f">>>>>[compute_gigpo_outcome_advantage] 格式奖励系数：format_reward_weight={format_reward_weight}, 预测奖励系数：prediction_reward_weight={prediction_reward_weight}")
    
    prediction_rewards_tensor = torch.tensor(prediction_rewards.astype(np.float32), dtype=torch.float32)
    prediction_rewards_advantages = step_norm_reward(prediction_rewards_tensor, response_mask, step_group_uids, epsilon, remove_std)

    # all_rewards=step_rewards + format_reward_weight*format_rewards + prediction_reward_weight*prediction_rewards_tensor

    
    # Compute step relative advantages (Eq. 7 in the paper).
    # step_advantages = step_norm_reward(all_rewards, response_mask, step_group_uids, epsilon, remove_std)

    # Compute joint advantages (Eq. 8 in the paper).
    # #忽略原生的gigpo优势，只使用额外的奖励优势
    # step_advantage_w=0
    # scores = episode_advantages + step_advantage_w * step_advantages

    scores = step_advantages+ prediction_reward_weight*prediction_rewards_advantages
    
    # 计算额外的奖励优势（格式奖励、预测s'奖励、任务进度奖励）
    # if (format_reward_flags is not None and 
    #     prediction_rewards is not None and 
    #     task_progress_rewards is not None):
    #     step_group_uids_state = build_step_group(curent_state_anchor, index, enable_similarity, similarity_thresh)
        
    #     additional_advantages = compute_additional_rewards(
    #         format_reward_flags=format_reward_flags,
    #         prediction_rewards=prediction_rewards,
    #         task_progress_rewards=task_progress_rewards,
    #         response_mask=response_mask,
    #         index=step_group_uids_state,
    #         epsilon=epsilon,
    #         remove_std=remove_std,
    #     )
    #     # 将额外优势与其他优势相加
    #     print(f">>>>> additional_reward_w={additional_reward_w}")
    #     scores = scores + additional_reward_w * additional_advantages
    
    return scores, scores, prediction_rewards_advantages, step_group_uids, step_advantages


def episode_norm_reward(token_level_rewards: torch.Tensor,
                        response_mask: torch.Tensor,
                        index: np.array,
                        traj_index: np.array,
                        epsilon: float = 1e-6,
                        remove_std: bool = True,
                        compute_mean_std_cross_steps: bool = True,
                        ):
    """
    Compute episode-level advantage using mean-std normalization for GiGPO.
    (with only one scalar reward for each episode).
    Args:
        token_level_rewards: `(torch.Tensor)`
            shape: (bs, response_length)
        response_mask: `(torch.Tensor)`
            shape: (bs, response_length)
        index: `(np.array)`
            shape: (bs,)
        traj_index: `(np.array)`
            shape: (bs,)
        epsilon: float
            A small value to avoid division by zero.
        remove_std: bool
            If True, the standard deviation is removed from the normalization.
        compute_mean_std_cross_steps: bool
            If True (more stable), the mean and std are computed across steps within one group. 
            If False (i.e., standard episode-level adv), the mean and std are computed across trajectories within one group.
    
    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        Returns: `(torch.Tensor)`
            shape: (bs, response_length)
    """
    response_length = token_level_rewards.shape[-1]
    scores = token_level_rewards.sum(dim=-1)

    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}
    seen_pairs = set()
    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            if (index[i], traj_index[i]) in seen_pairs:
                continue
            id2score[index[i]].append(scores[i])
            if not compute_mean_std_cross_steps:
                seen_pairs.add((index[i], traj_index[i]))

        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.tensor(0.0)
                id2std[idx] = torch.tensor(1.0)
            elif len(id2score[idx]) > 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                id2std[idx] = torch.std(torch.tensor([id2score[idx]]))
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            if remove_std:
                scores[i] = scores[i] - id2mean[index[i]]
            else:
                scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
        episode_advantages = scores.unsqueeze(-1).tile([1, response_length]) * response_mask

    return episode_advantages


def build_step_group(anchor_obs: np.array, index: np.array, enable_similarity: bool = False, similarity_thresh: float = 0.95, summarize: bool = False):
    """
    Group observations by index and then cluster identical observations within each index group.
    Assigns a unique step_group_uid (UUID) to each cluster.
    
    Parameters:
    -----------
    anchor_obs : np.array
        Array of observation strings
    index : np.array
        Array of episode_group_uid
    summarize : bool
        Whether to summarize the group sizes (default: True)
    enable_similarity : bool
        Whether to enable similarity-based step-level grouping (default: False)
    similarity_thresh : float
        Threshold for similarity to consider two observations as identical (default: 1.0, meaning exact match)
    
    Returns:
    --------
    np.array
        Array of step_group_uid values corresponding to the original anchor_obs array
    """
    if enable_similarity:
        assert similarity_thresh > 0.0 and similarity_thresh < 1.0, "When enabling similarity-based step-level group, similarity_thresh should be in (0, 1)"

    # Initialize the result array with placeholder values
    step_group_uids = np.empty(len(anchor_obs), dtype=object)
    
    # Get unique indices
    unique_indices = np.unique(index)

    group_size: List[int] = []
    index_stats = []  # 存储每个index的统计信息
    
    # Process each unique index
    for idx in unique_indices:
        if not enable_similarity:
            # Get all observations for this index using np.where
            indices = np.where(index == idx)[0]
            obs_group = anchor_obs[indices]
            
            # Create clusters for identical observations
            clusters = defaultdict(list)
            for i, obs in enumerate(obs_group):
                clusters[to_hashable(obs)].append(indices[i])  # Store the original index position
            
            num_clusters = len(clusters)
            cluster_sizes = [len(indices_list) for indices_list in clusters.values()]
            
            # Assign unique step_group_uid to each cluster
            for obs, original_indices in clusters.items():
                # Generate a UUID for this cluster
                uid = str(uuid.uuid4())
                
                # Assign the same step_group_uid to all elements in this cluster
                group_size.append(len(original_indices))
                for original_idx in original_indices:
                    step_group_uids[original_idx] = uid
            
            index_stats.append({
                'index': idx,
                'num_samples': len(indices),
                'num_clusters': num_clusters,
                'cluster_sizes': cluster_sizes
            })
        else:
            locs = np.where(index == idx)[0]
            obs_group = anchor_obs[locs]

            # Dynamically maintain clusters: [{rep: str, locs: List[int]} ...]
            clusters: List[Dict[str, Any]] = []

            for obs, loc in zip(obs_group, locs):
                 # Try to place into an existing cluster
                placed = False
                for cluster in clusters:
                    if are_similar(obs, cluster["rep"], similarity_thresh):
                        cluster["locs"].append(loc)
                        placed = True
                        break
                # If no matching cluster, create a new one
                if not placed:
                    clusters.append({"rep": obs, "locs": [loc]})

            num_clusters = len(clusters)
            cluster_sizes = [len(cluster["locs"]) for cluster in clusters]

            # Assign a UUID to each cluster
            for cluster in clusters:
                uid = str(uuid.uuid4())
                group_size.append(len(cluster["locs"]))
                for loc in cluster["locs"]:
                    step_group_uids[loc] = uid
            
            index_stats.append({
                'index': idx,
                'num_samples': len(locs),
                'num_clusters': num_clusters,
                'cluster_sizes': cluster_sizes
            })

    # Validate that all elements have been assigned a uid
    if None in step_group_uids or np.any(step_group_uids == None):
        missing_indices = np.where(step_group_uids == None)[0]
        raise ValueError(f"Failed to assign UIDs to all observations. Missing at indices: {missing_indices}")

    # 打印详细信息
    total_samples = len(anchor_obs)
    total_clusters = len(group_size)
    group_size_array = np.array(group_size)
    
    print(f"[build_step_group] ========== Step-level Grouping Statistics ==========")
    print(f"[build_step_group] Total samples: {total_samples}")
    print(f"[build_step_group] group 数目: {len(unique_indices)}")
    print(f"[build_step_group] Total clusters: {total_clusters}")
    print(f"[build_step_group] Similarity mode: {enable_similarity}")
    if enable_similarity:
        print(f"[build_step_group] Similarity threshold: {similarity_thresh}")
    
    if len(group_size_array) > 0:
        print(f"[build_step_group] Group size statistics:")
        print(f"[build_step_group]   - Mean: {np.mean(group_size_array):.2f}")
        print(f"[build_step_group]   - Median: {np.median(group_size_array):.2f}")
        print(f"[build_step_group]   - Min: {np.min(group_size_array)}")
        print(f"[build_step_group]   - Max: {np.max(group_size_array)}")
        print(f"[build_step_group]   - Std: {np.std(group_size_array):.2f}")
    
    # 打印每个index的详细信息（最多显示前10个）
    print(f"[build_step_group] Index-level details (showing first {min(20, len(index_stats))} indices):")
    for i, stat in enumerate(index_stats[:20]):
        cluster_sizes_str = f"{stat['cluster_sizes'][:5]}" + ("..." if len(stat['cluster_sizes']) > 5 else "")
        print(f"[build_step_group]   Index:{stat['index']}: {stat['num_samples']}samples, {stat['num_clusters']} clusters, sizes: {cluster_sizes_str}")
    
    if len(index_stats) > 20:
        print(f"[build_step_group]   ... (and {len(index_stats) - 10} more indices)")
    
    print(f"[build_step_group] ======================================================")
    
    if summarize:
        summarize_group_size(group_size)
    
    return step_group_uids


def step_norm_reward(step_rewards: torch.Tensor,
                      response_mask: torch.Tensor,
                      index: np.array,
                      epsilon: float = 1e-6,
                      remove_std: bool = True,
                      ):
    """
    Compute step-level advantage using mean-std normalization for GiGPO.
    Args:
        step_rewards: `(torch.Tensor)`
            shape: (bs,)
        response_mask: `(torch.Tensor)`
            shape: (bs, response_length)
    
    Returns:
        advantages: `(torch.Tensor)`
            shape: (bs, response_length)
        Returns: `(torch.Tensor)`
            shape: (bs, response_length)
    """
    response_length = response_mask.shape[-1]
    scores = step_rewards.clone()

    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}

    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            id2score[index[i]].append(scores[i])

        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                id2std[idx] = torch.tensor(1.0)
            elif len(id2score[idx]) > 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                id2std[idx] = torch.std(torch.tensor([id2score[idx]]))
            else:
                print(f"id2score: {id2score}")
                print(f"len(id2score[idx]): {len(id2score[idx])}")
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            if remove_std:
                scores[i] = scores[i] - id2mean[index[i]]
            else:
                scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
        step_advantages = scores.unsqueeze(-1).tile([1, response_length]) * response_mask
    
    return step_advantages


def compute_additional_rewards(format_reward_flags: np.array,
                               prediction_rewards: np.array,
                               task_progress_rewards: np.array,
                               response_mask: torch.Tensor,
                               index: np.array,
                               epsilon: float = 1e-6,
                               remove_std: bool = True,
                               ):
    """
    计算三个额外的奖励：格式奖励、预测s'奖励、任务进度奖励
    
    Args:
        format_reward_flags: np.array, shape (bs,)
            格式奖励标记，1.0表示成功提取changed_fields，-1.0表示失败
        prediction_rewards: np.array, shape (bs,)
            预测状态一致性奖励（已经在rollout时计算好，比较next_state_gt和predicted_next_state_list）
        task_progress_rewards: np.array, shape (bs,)
            任务进度奖励（已经在rollout时计算好）
        response_mask: torch.Tensor, shape (bs, response_length)
            响应掩码
        index: np.array, shape (bs,)
            索引数组
        epsilon: float
            避免除零的小值
        remove_std: bool
            是否移除标准差（归一化方式）
    
    Returns:
        additional_advantages: torch.Tensor, shape (bs, response_length)
            归一化后的额外优势
    """
    response_length = response_mask.shape[-1]
    bsz = len(format_reward_flags)
    
    # 1. 格式奖励：直接使用format_reward_flags
    format_rewards = torch.tensor(format_reward_flags.astype(np.float32), dtype=torch.float32)
    
    # 2. 预测s'奖励：直接使用prediction_rewards（已在rollout时计算好）
    prediction_rewards_tensor = torch.tensor(prediction_rewards.astype(np.float32), dtype=torch.float32)
    
    # 3. 任务进度奖励：直接使用task_progress_rewards
    task_rewards = torch.tensor(task_progress_rewards.astype(np.float32), dtype=torch.float32)
    
    # 将三个奖励相加得到总奖励
    total_additional_rewards = format_rewards + prediction_rewards_tensor + task_rewards
    
    # 归一化奖励（使用与step_norm_reward相同的方式）
    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}
    
    with torch.no_grad():
        for i in range(bsz):
            id2score[index[i]].append(total_additional_rewards[i])
        
        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                id2std[idx] = torch.tensor(1.0)
            elif len(id2score[idx]) > 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                id2std[idx] = torch.std(torch.tensor([id2score[idx]]))
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        
        for i in range(bsz):
            if remove_std:
                total_additional_rewards[i] = total_additional_rewards[i] - id2mean[index[i]]
            else:
                total_additional_rewards[i] = (total_additional_rewards[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
        
        # 扩展到response_length维度
        additional_advantages = total_additional_rewards.unsqueeze(-1).tile([1, response_length]) * response_mask
    
    return additional_advantages

