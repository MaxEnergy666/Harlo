import numpy as np
import torch
from collections import defaultdict, Counter
from verl import DataProto
import re

def compute_rlvmr_outcome_advantage(
    token_level_rewards: torch.Tensor,
    rlvmr_rewards: torch.Tensor,
    eos_mask: torch.Tensor,
    index: np.array,
    epsilon: float = 1e-6,
    step_advantage_w: float = 1.0,
    mode: str = "mean_norm",
    tag_types: np.array = None,
    traj_id: np.array = None
):
    if mode == "mean_std_norm":
        remove_std = False
    elif mode == "mean_norm":
        remove_std = True
    else:
        raise ValueError(f"Unknown mode: {mode}")
    if tag_types is None:
        tag_types = np.array(['none'] * len(index))
    step_advantages = step_norm_reward_by_tag(
        step_rewards=rlvmr_rewards,
        eos_mask=eos_mask,
        index=index,
        tag_types=tag_types,
        epsilon=epsilon,
        remove_std=remove_std,
        traj_id=traj_id
    )
    scores = step_advantage_w * step_advantages
    return scores, scores, {
        "episode_advantages": None,
        "step_advantages": step_advantages,
    }

def episode_norm_reward(
    token_level_rewards: torch.Tensor,
    eos_mask: torch.Tensor,
    index: np.array,
    epsilon: float = 1e-6,
    remove_std: bool = True,
):
    response_length = token_level_rewards.shape[-1]
    scores = token_level_rewards.sum(dim=-1)
    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}
    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            id2score[index[i]].append(scores[i])
        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.tensor(0.0)
                id2std[idx] = torch.tensor(1.0)
            elif len(id2score[idx]) > 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                id2std[idx] = torch.std(torch.tensor(id2score[idx]))
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            if remove_std:
                scores[i] = scores[i] - id2mean[index[i]]
            else:
                scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
        episode_advantages = scores.unsqueeze(-1).tile([1, response_length]) * eos_mask
    return episode_advantages

def process_trajectory_rlvmr_rewards(
    trajectory_list,
    config,
    episode_rewards,
    contribution_coeffs=None
):
    """
    处理轨迹的RLVMR奖励

    Args:
        trajectory_list: 轨迹列表
        config: 配置对象
        episode_rewards: 每个轨迹的episode奖励
        contribution_coeffs: 每个轨迹的贡献系数，用于信用分配
            当启用信用分配时，planning_reward = coef * contribution_coeff * outcome_reward
            monitor_reward = coef * (1 - contribution_coeff) * outcome_reward
    """
    planning_reward_values = []
    monitor_reward_values = []

    # 检查是否启用信用分配
    use_credit_assignment = getattr(config.algorithm.rlvmr, 'use_credit_assignment', False)
    credit_assignment_coef = getattr(config.algorithm.rlvmr, 'credit_assignment_coef', 1.0)

    for traj_idx, trajectory in enumerate(trajectory_list):
        is_success = episode_rewards[traj_idx] > 0
        outcome_reward = episode_rewards[traj_idx]  # 结果奖励值

        # 获取该轨迹的贡献系数
        contribution_coeff = 0.5  # 默认值为0.5（平均分配）
        if contribution_coeffs is not None and traj_idx < len(contribution_coeffs):
            contribution_coeff = contribution_coeffs[traj_idx]

        planning_count = 0
        monitor_count = 0
        total_step = 0
        for step_idx, step_data in enumerate(trajectory):
            if not step_data['active_masks']:
                continue
            full_output = step_data["full_output"]
            is_valid = step_data["is_action_valid"]
            step_data['rlvmr_tag_type'] = "none"
            step_data['rlvmr_step_reward'] = torch.tensor(0.0)
            
            has_planning = '<planning>' in full_output and '</planning>' in full_output
            has_monitor = '<monitor>' in full_output and '</monitor>' in full_output
            has_explore = '<explore>' in full_output and '</explore>' in full_output
            has_reflection = '<reflection>' in full_output and '</reflection>' in full_output
            has_action = '<action>' in full_output and '</action>' in full_output
            
            # 检查格式是否正确（无论action是否valid）
            is_format_valid = False
            if step_idx == 0:
                # 第一步：必须有 planning 和 action，且不能有其他 reasoning 标签
                if has_planning and has_action and not has_monitor and not has_explore and not has_reflection:
                    is_format_valid = True
            else:
                # 后续步骤：必须有 action，不能有 planning/explore/reflection
                if has_action and not has_planning and not has_explore and not has_reflection:
                    is_format_valid = True
            
            # 如果格式不正确，设置 format_reward（负值惩罚）
            if not is_format_valid:
                step_data['rlvmr_step_reward'] = torch.tensor(config.algorithm.rlvmr.format_reward)
            
            # 如果action无效，跳过后续奖励设置（格式惩罚已在上面设置）
            if not is_valid:
                continue
            
            # 格式已验证正确，设置相应的tag和reward
            if step_idx == 0:
                step_data["rlvmr_tag_type"] = "<planning>"
                planning_count += 1
                if use_credit_assignment:
                    # 信用分配：根据outcome_reward的值设置planning_reward
                    # outcome_reward为0时，planning_reward = -10；outcome_reward为10时，planning_reward = 10
                    planning_reward_value = 10.0 if outcome_reward > 0 else -10.0
                    planning_reward = credit_assignment_coef * contribution_coeff * planning_reward_value
                else:
                    planning_reward = config.algorithm.rlvmr.planning_reward
                step_data['rlvmr_step_reward'] = torch.tensor(planning_reward)
                planning_reward_values.append(planning_reward)
            else:
                # 后续步骤：不强制要求 monitor 标签，只要没有 planning/explore/reflection 即可
                # 这些步骤被视为 executor 步骤（直接输出 action）
                if has_monitor:
                    step_data["rlvmr_tag_type"] = "<monitor>"
                else:
                    step_data["rlvmr_tag_type"] = "executor"  # 直接输出 action，无 reasoning 标签
                monitor_count += 1
                if is_success:
                    if use_credit_assignment:
                        # executor/monitor 步骤获得完整结果奖励
                        monitor_reward = credit_assignment_coef * outcome_reward
                    else:
                        monitor_reward = config.algorithm.rlvmr.monitor_reward if hasattr(config.algorithm.rlvmr, 'monitor_reward') else config.algorithm.rlvmr.planning_reward
                    step_data['rlvmr_step_reward'] = torch.tensor(monitor_reward)
                    monitor_reward_values.append(monitor_reward)
                else:
                    step_data['rlvmr_step_reward'] = torch.tensor(0.0)
                    monitor_reward_values.append(0)
            total_step += 1
    return trajectory_list

def extract_rlvmr_rewards_from_batch(batch_data, device=None):
    if device is None:
        device = torch.device('cpu')
    step_rewards_tensor = batch_data.batch["rlvmr_rewards"]
    tag_types = batch_data.non_tensor_batch['rlvmr_tag_types']
    return step_rewards_tensor, tag_types

def step_norm_reward_by_tag(
    step_rewards: torch.Tensor,
    eos_mask: torch.Tensor,
    index: np.array,
    tag_types: np.array,
    epsilon: float = 1e-6,
    remove_std: bool = True,
    traj_id: np.array = None
):
    response_length = eos_mask.shape[-1]
    scores = step_rewards.clone()
    group_keys = []
    for i in range(len(index)):
        group_key = (index[i], tag_types[i])
        group_keys.append(group_key)
    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}
    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            group_key = group_keys[i]
            id2score[group_key].append(scores[i])
        for group_key in id2score:
            if len(id2score[group_key]) == 1:
                id2mean[group_key] = torch.tensor(0.0)
                id2std[group_key] = torch.tensor(1.0)
            elif len(id2score[group_key]) > 1:
                id2mean[group_key] = torch.mean(torch.tensor(id2score[group_key]))
                id2std[group_key] = torch.std(torch.tensor(id2score[group_key]))
            else:
                print(f"id2score: {id2score}")
                print(f"len(id2score[group_key]): {len(id2score[group_key])}")
                raise ValueError(f"no score in group: {group_key}")
        for i in range(bsz):
            group_key = group_keys[i]
            if remove_std:
                scores[i] = scores[i] - id2mean[group_key]
            else: 
                scores[i] = (scores[i] - id2mean[group_key]) / (id2std[group_key] + epsilon)
        step_advantages = scores.unsqueeze(-1).tile([1, response_length]) * eos_mask
    return step_advantages 
