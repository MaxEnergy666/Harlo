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
    # 计算episode级别的advantages（基于token_level_rewards）
    episode_advantages = episode_norm_reward(token_level_rewards, eos_mask, index, epsilon, remove_std)
    # 计算step级别的advantages（基于rlvmr_rewards）
    step_advantages = step_norm_reward_by_tag(
        step_rewards=rlvmr_rewards,
        eos_mask=eos_mask,
        index=index,
        tag_types=tag_types,
        epsilon=epsilon,
        remove_std=remove_std,
        traj_id=traj_id
    )
    # 最终优势值 = episode_advantages + step_advantage_w * step_advantages
    scores = episode_advantages + step_advantage_w * step_advantages
    return scores, scores, {
        "episode_advantages": episode_advantages,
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

def executor_step_reward(
    outcome_reward: float,
    contribution_coeff: float,
    credit_assignment_coef: float
) -> float:
    """
    Executor步骤奖励函数
    
    设计理念：
    - 成功场景：贡献大 → executor获得bonus（鼓励遵循优秀plan）
    - 成功场景：贡献小 → executor获得纯环境奖励（自主决策价值）
    - 失败场景：贡献大 → executor获得较小惩罚（plan主导失败，executor责任小）
    - 失败场景：贡献小 → executor获得更大惩罚（executor自主决策错误）
    
    Args:
        outcome_reward: 结果奖励（成功=10, 失败=0）
        contribution_coeff: 步骤级贡献系数 [0, 1]
        credit_assignment_coef: 信用分配系数
    
    Returns:
        executor_reward: executor步骤奖励
    """
    if outcome_reward > 0:  # 成功场景
        executor_reward = 10 * (1 + contribution_coeff)
    else:  # 失败场景
        executor_reward = -10 * (1 - contribution_coeff)
    
    return credit_assignment_coef * executor_reward


def process_trajectory_rlvmr_rewards(
    trajectory_list,
    config,
    episode_rewards,
    contribution_coeffs=None,
    step_contribution_coeffs=None
):
    """
    处理轨迹的RLVMR奖励

    Args:
        trajectory_list: 轨迹列表
        config: 配置对象
        episode_rewards: 每个轨迹的episode奖励
        contribution_coeffs: 每个轨迹的贡献系数，用于信用分配（planning）
        step_contribution_coeffs: 每个步骤的贡献系数，用于executor奖励分配
    """
    planning_reward_values = []
    action_reward_values = []

    # 检查是否启用信用分配
    use_credit_assignment = getattr(config.algorithm.rlvmr, 'use_credit_assignment', False)
    credit_assignment_coef = getattr(config.algorithm.rlvmr, 'credit_assignment_coef', 1.0)

    for traj_idx, trajectory in enumerate(trajectory_list):
        is_success = episode_rewards[traj_idx] > 0
        outcome_reward = episode_rewards[traj_idx]  # 结果奖励值

        # 获取该轨迹的贡献系数（用于planning）
        contribution_coeff = 0.5  # 默认值为0.5（平均分配）
        if contribution_coeffs is not None and traj_idx < len(contribution_coeffs):
            contribution_coeff = contribution_coeffs[traj_idx]

        # 获取该轨迹的步骤级贡献系数（用于executor）
        step_coeffs = step_contribution_coeffs[traj_idx] if step_contribution_coeffs is not None else None

        planning_count = 0
        action_count = 0
        total_step = 0
        for step_idx, step_data in enumerate(trajectory):
            if not step_data['active_masks']:
                continue
            full_output = step_data["full_output"]
            is_valid = step_data["is_action_valid"]
            step_data['rlvmr_tag_type'] = "none"
            step_data['rlvmr_step_reward'] = torch.tensor(0.0)

            has_planning = '<planning>' in full_output and '</planning>' in full_output
            has_action = '<action>' in full_output and '</action>' in full_output

            # 检查</planning>之后是否有其他内容
            planning_end_pos = full_output.find('</planning>')
            has_content_after_planning = False
            if planning_end_pos != -1:
                content_after = full_output[planning_end_pos + len('</planning>'):].strip()
                if content_after:
                    has_content_after_planning = True

            # 检查</action>之后是否有其他内容
            action_end_pos = full_output.find('</action>')
            has_content_after_action = False
            if action_end_pos != -1:
                content_after = full_output[action_end_pos + len('</action>'):].strip()
                if content_after:
                    has_content_after_action = True

            # 检查格式是否正确（无论action是否valid）
            is_format_valid = False
            if step_idx == 0:
                # 第一步：必须有 planning，不能有 action，</planning>后不能有其他内容
                if has_planning and not has_action and not has_content_after_planning:
                    is_format_valid = True
            else:
                # 后续步骤：必须有 action，不能有 planning，</action>后不能有其他内容
                if has_action and not has_planning and not has_content_after_action:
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
                step_data["rlvmr_tag_type"] = "executor"
                action_count += 1
                
                # 获取该步骤的贡献系数
                step_coeff = 0.5  # 默认值
                if step_coeffs is not None and step_idx < len(step_coeffs) and step_coeffs[step_idx] is not None:
                    step_coeff = step_coeffs[step_idx]
                
                if use_credit_assignment:
                    # 使用新的executor奖励函数
                    action_reward = executor_step_reward(
                        outcome_reward=outcome_reward,
                        contribution_coeff=step_coeff,
                        credit_assignment_coef=credit_assignment_coef
                    )
                else:
                    # 旧版本奖励逻辑（不推荐）
                    if is_success:
                        action_reward = config.algorithm.rlvmr.planning_reward
                    else:
                        action_reward = 0.0
                
                step_data['rlvmr_step_reward'] = torch.tensor(action_reward)
                action_reward_values.append(action_reward)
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
