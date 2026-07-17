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
    traj_id: np.array = None,
    step_contribution_coeffs=None,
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

    # 在step_advantage层面施加贡献系数（信用分配）
    # episode_advantages保持不变，信用分配全部体现在step_advantages中
    # step_contribution_coeffs: 每步的缩放系数（planner步=α，executor步=1-β），已存入non_tensor_batch
    if step_contribution_coeffs is not None:
        if isinstance(step_contribution_coeffs, np.ndarray):
            coeff_tensor = torch.tensor(step_contribution_coeffs.astype(np.float32), dtype=torch.float32, device=step_advantages.device)
        else:
            coeff_tensor = torch.tensor(list(step_contribution_coeffs), dtype=torch.float32, device=step_advantages.device)
        step_advantages = step_advantages * coeff_tensor.unsqueeze(-1)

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
    credit_assignment_coef: float
) -> float:
    """
    Executor步骤奖励函数

    Args:
        outcome_reward: 结果奖励（成功=10, 失败=0）
        credit_assignment_coef: 信用分配系数

    Returns:
        executor_reward: executor步骤奖励
    """
    if outcome_reward > 0:  # 成功场景
        executor_reward = 10.0
    else:  # 失败场景
        executor_reward = -10.0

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
            step_data['step_contribution_coeff'] = 1.0  # 默认不缩放，格式错误的步骤保留原始advantage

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
                    planning_reward_value = 10.0 if outcome_reward > 0 else -10.0
                    planning_reward = credit_assignment_coef * planning_reward_value
                else:
                    planning_reward = config.algorithm.rlvmr.planning_reward
                step_data['rlvmr_step_reward'] = torch.tensor(planning_reward)
                planning_reward_values.append(planning_reward)
                # planner步的贡献系数 = α（轨迹级）
                if contribution_coeffs is not None and traj_idx < len(contribution_coeffs):
                    step_data['step_contribution_coeff'] = contribution_coeffs[traj_idx]
                else:
                    step_data['step_contribution_coeff'] = 0.5
            else:
                step_data["rlvmr_tag_type"] = "executor"
                action_count += 1

                if use_credit_assignment:
                    action_reward = executor_step_reward(
                        outcome_reward=outcome_reward,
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
                # executor步的贡献系数 = 1 - β（步骤级）
                # 失败轨迹不应用贡献系数，保持为1.0（不缩放）
                if is_success:
                    sc = step_coeffs[step_idx] if step_coeffs is not None and step_idx < len(step_coeffs) and step_coeffs[step_idx] is not None else 0.0
                    step_data['step_contribution_coeff'] = 1 - sc
                else:
                    step_data['step_contribution_coeff'] = 1.0
            total_step += 1

    # 预计算step_advantage（用于日志记录）
    # 按(uid, tag_type)分组，组内均值标准化后乘以贡献系数
    from collections import defaultdict
    group_rewards = defaultdict(list)
    group_steps = defaultdict(list)
    for traj_idx, trajectory in enumerate(trajectory_list):
        uid = trajectory[0].get('uid', traj_idx) if trajectory else traj_idx
        for step_data in trajectory:
            if not step_data.get('active_masks', False):
                continue
            tag = step_data.get('rlvmr_tag_type', 'none')
            reward_val = step_data.get('rlvmr_step_reward', torch.tensor(0.0))
            if isinstance(reward_val, torch.Tensor):
                reward_val = float(reward_val.item())
            else:
                reward_val = float(reward_val)
            group_key = (uid, tag)
            group_rewards[group_key].append(reward_val)
            group_steps[group_key].append(step_data)
    for group_key, rewards in group_rewards.items():
        mean_r = np.mean(rewards) if rewards else 0.0
        for step_data in group_steps[group_key]:
            reward_val = step_data.get('rlvmr_step_reward', torch.tensor(0.0))
            if isinstance(reward_val, torch.Tensor):
                reward_val = float(reward_val.item())
            else:
                reward_val = float(reward_val)
            raw_adv = reward_val - mean_r
            coeff = step_data.get('step_contribution_coeff', 1.0)
            step_data['step_advantage'] = raw_adv * coeff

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
