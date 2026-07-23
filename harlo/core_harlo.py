import numpy as np
import torch
from collections import defaultdict


def compute_harlo_outcome_advantage(
    token_level_rewards: torch.Tensor,
    harlo_rewards: torch.Tensor,
    eos_mask: torch.Tensor,
    index: np.array,
    epsilon: float = 1e-6,
    step_advantage_w: float = 1.0,
    mode: str = "mean_norm",
    tag_types: np.array = None,
    traj_id: np.array = None,
    step_contribution_coeffs=None,
):
    """
    Compute Harlo advantages: A_final = A_episode + w * A_step.
    Agent-level (planner) and step-level (executor) credit coefficients
    are applied on A_step, matching the paper's two-level credit assignment.
    """
    if mode == "mean_std_norm":
        remove_std = False
    elif mode == "mean_norm":
        remove_std = True
    else:
        raise ValueError(f"Unknown mode: {mode}")
    if tag_types is None:
        tag_types = np.array(['none'] * len(index))

    episode_advantages = episode_norm_reward(token_level_rewards, eos_mask, index, epsilon, remove_std)
    step_advantages = step_norm_reward_by_tag(
        step_rewards=harlo_rewards,
        eos_mask=eos_mask,
        index=index,
        tag_types=tag_types,
        epsilon=epsilon,
        remove_std=remove_std,
        traj_id=traj_id,
    )

    # Apply contribution coefficients on step advantages:
    # planner steps use alpha, executor steps use gamma_t = 1 - beta_t
    if step_contribution_coeffs is not None:
        if isinstance(step_contribution_coeffs, np.ndarray):
            coeff_tensor = torch.tensor(
                step_contribution_coeffs.astype(np.float32),
                dtype=torch.float32,
                device=step_advantages.device,
            )
        else:
            coeff_tensor = torch.tensor(
                list(step_contribution_coeffs),
                dtype=torch.float32,
                device=step_advantages.device,
            )
        step_advantages = step_advantages * coeff_tensor.unsqueeze(-1)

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
    """Group-relative episode-level advantage (GRPO-style)."""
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
    credit_assignment_coef: float,
) -> float:
    """
    Outcome-conditioned step reward for executor decisions.
    Positive outcome -> +10, otherwise -> -10, scaled by credit_assignment_coef.
    """
    if outcome_reward > 0:
        executor_reward = 10.0
    else:
        executor_reward = -10.0
    return credit_assignment_coef * executor_reward


def process_trajectory_harlo_rewards(
    trajectory_list,
    config,
    episode_rewards,
    contribution_coeffs=None,
    step_contribution_coeffs=None,
):
    """
    Assign planner / executor step rewards and contribution coefficients.

    contribution_coeffs: per-trajectory planner coefficient alpha = sigmoid(G_tilde)
    step_contribution_coeffs: per-step beta_t = sigmoid(IG_t); executor uses gamma_t = 1 - beta_t
    """
    use_credit_assignment = getattr(config.algorithm.harlo, 'use_credit_assignment', False)
    credit_assignment_coef = getattr(config.algorithm.harlo, 'credit_assignment_coef', 1.0)

    for traj_idx, trajectory in enumerate(trajectory_list):
        outcome_reward = episode_rewards[traj_idx]

        for step_idx, step_data in enumerate(trajectory):
            if not step_data['active_masks']:
                continue
            full_output = step_data["full_output"]
            is_valid = step_data["is_action_valid"]
            step_data['harlo_tag_type'] = "none"
            step_data['harlo_step_reward'] = torch.tensor(0.0)
            # Default: no scaling for malformed steps
            step_data['step_contribution_coeff'] = 1.0

            has_planning = '<planning>' in full_output and '</planning>' in full_output
            has_action = '<action>' in full_output and '</action>' in full_output

            planning_end_pos = full_output.find('</planning>')
            has_content_after_planning = False
            if planning_end_pos != -1:
                content_after = full_output[planning_end_pos + len('</planning>'):].strip()
                if content_after:
                    has_content_after_planning = True

            action_end_pos = full_output.find('</action>')
            has_content_after_action = False
            if action_end_pos != -1:
                content_after = full_output[action_end_pos + len('</action>'):].strip()
                if content_after:
                    has_content_after_action = True

            is_format_valid = False
            if step_idx == 0:
                # First step: planning only
                if has_planning and not has_action and not has_content_after_planning:
                    is_format_valid = True
            else:
                # Later steps: action only
                if has_action and not has_planning and not has_content_after_action:
                    is_format_valid = True

            if not is_format_valid:
                step_data['harlo_step_reward'] = torch.tensor(config.algorithm.harlo.format_reward)

            if not is_valid:
                continue

            if step_idx == 0:
                step_data["harlo_tag_type"] = "<planning>"
                if use_credit_assignment:
                    planning_reward_value = 10.0 if outcome_reward > 0 else -10.0
                    planning_reward = credit_assignment_coef * planning_reward_value
                else:
                    planning_reward = config.algorithm.harlo.planning_reward
                step_data['harlo_step_reward'] = torch.tensor(planning_reward)
                # Planner coefficient alpha (trajectory-level)
                if contribution_coeffs is not None and traj_idx < len(contribution_coeffs):
                    step_data['step_contribution_coeff'] = contribution_coeffs[traj_idx]
                else:
                    step_data['step_contribution_coeff'] = 0.5
            else:
                step_data["harlo_tag_type"] = "executor"
                is_success = outcome_reward > 0
                step_coeffs = step_contribution_coeffs[traj_idx] if step_contribution_coeffs is not None else None

                if use_credit_assignment:
                    action_reward = executor_step_reward(
                        outcome_reward=outcome_reward,
                        credit_assignment_coef=credit_assignment_coef,
                    )
                else:
                    if is_success:
                        action_reward = config.algorithm.harlo.planning_reward
                    else:
                        action_reward = 0.0

                step_data['harlo_step_reward'] = torch.tensor(action_reward)
                beta_t = step_coeffs[step_idx] if step_coeffs is not None and step_idx < len(step_coeffs) and step_coeffs[step_idx] is not None else 0.0
                step_data['step_contribution_coeff'] = 1.0 - beta_t


    # Precompute step advantages for logging: group by (uid, tag_type)
    group_rewards = defaultdict(list)
    group_steps = defaultdict(list)
    for traj_idx, trajectory in enumerate(trajectory_list):
        uid = trajectory[0].get('uid', traj_idx) if trajectory else traj_idx
        for step_data in trajectory:
            if not step_data.get('active_masks', False):
                continue
            tag = step_data.get('harlo_tag_type', 'none')
            reward_val = step_data.get('harlo_step_reward', torch.tensor(0.0))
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
            reward_val = step_data.get('harlo_step_reward', torch.tensor(0.0))
            if isinstance(reward_val, torch.Tensor):
                reward_val = float(reward_val.item())
            else:
                reward_val = float(reward_val)
            raw_adv = reward_val - mean_r
            coeff = step_data.get('step_contribution_coeff', 1.0)
            step_data['step_advantage'] = raw_adv * coeff

    return trajectory_list


def step_norm_reward_by_tag(
    step_rewards: torch.Tensor,
    eos_mask: torch.Tensor,
    index: np.array,
    tag_types: np.array,
    epsilon: float = 1e-6,
    remove_std: bool = True,
    traj_id: np.array = None,
):
    """Normalize step rewards within (uid, tag_type) groups."""
    response_length = eos_mask.shape[-1]
    scores = step_rewards.clone()
    group_keys = []
    for i in range(len(index)):
        group_keys.append((index[i], tag_types[i]))
    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}
    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            id2score[group_keys[i]].append(scores[i])
        for group_key in id2score:
            if len(id2score[group_key]) == 1:
                id2mean[group_key] = torch.tensor(0.0)
                id2std[group_key] = torch.tensor(1.0)
            elif len(id2score[group_key]) > 1:
                id2mean[group_key] = torch.mean(torch.tensor(id2score[group_key]))
                id2std[group_key] = torch.std(torch.tensor(id2score[group_key]))
            else:
                raise ValueError(f"no score in group: {group_key}")
        for i in range(bsz):
            group_key = group_keys[i]
            if remove_std:
                scores[i] = scores[i] - id2mean[group_key]
            else:
                scores[i] = (scores[i] - id2mean[group_key]) / (id2std[group_key] + epsilon)
        step_advantages = scores.unsqueeze(-1).tile([1, response_length]) * eos_mask
    return step_advantages
