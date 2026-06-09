import os
import re
import json
import csv
import time
import uuid
import torch
import numpy as np
from collections import defaultdict


def extract_planning_length(step):
    """
    从步骤中提取 <planning> 标签内的内容长度

    Args:
        step: 轨迹步骤数据

    Returns:
        planning_length: planning 内容的长度（字符数），如果没有 planning 则返回 1.0 避免除零
    """
    full_output = step.get('full_output', '')
    if not full_output:
        return 1.0

    # 查找 <planning> 标签内容
    match = re.search(r'<planning>(.*?)</planning>', full_output, re.DOTALL)
    if match:
        planning_content = match.group(1).strip()
        return max(len(planning_content), 1.0)  # 至少为 1.0 避免除零
    return 1.0  # 如果没有 planning 标签，返回 1.0 避免除零


def compute_contribution_coeffs(total_batch_list):
    """
    计算每个轨迹的贡献系数（contribution_coeff）
    使用单位长度的 G（G 除以 planning 长度）进行标准化和归一化

    Args:
        total_batch_list: 轨迹列表

    Returns:
        traj_G: 每个轨迹的平均信息增益（原始 G）
        traj_G_normalized: 标准化后的单位长度 G
        traj_contribution_coeff: 贡献系数（sigmoid 标准化后的单位长度 G）
        traj_G_per_length: 单位长度的 G（G / planning_length）
    """
    # 首先收集所有轨迹的 logprob_diff 以计算组内统计量
    traj_logprob_diffs = []
    traj_planning_lengths = []

    for i in range(len(total_batch_list)):
        steps = total_batch_list[i]
        if not steps:
            traj_logprob_diffs.append([])
            traj_planning_lengths.append(1.0)
            continue
        active_steps = [s for s in steps if s.get('active_masks', False)]
        if not active_steps:
            traj_logprob_diffs.append([])
            traj_planning_lengths.append(1.0)
            continue

        # 提取 planning 长度（从第一步提取，通常是 planning 步骤）
        planning_length = extract_planning_length(active_steps[0])
        traj_planning_lengths.append(planning_length)

        logprob_diffs = []
        for step_idx, step in enumerate(active_steps):
            logprob_diff = float(step.get('monitor_logprob_diff', 0.0))
            # 非第一步都计入信息增益计算（不再强制要求 monitor 标签）
            if step_idx > 0:
                logprob_diffs.append(logprob_diff)
        traj_logprob_diffs.append(logprob_diffs)

    # 计算所有轨迹的总信息增益 G（使用求和而非平均）
    traj_G = []
    for diffs in traj_logprob_diffs:
        if diffs:
            G = np.sum(diffs)  # 改为求和，而非平均
        else:
            G = 0.0
        traj_G.append(G)

    # 计算单位长度的 G
    traj_G_per_length = []
    for G, planning_length in zip(traj_G, traj_planning_lengths):
        traj_G_per_length.append(G / planning_length)

    # 计算组内标准化参数（基于单位长度的 G）
    all_G_per_length_values = [g for g in traj_G_per_length if g != 0.0]
    if all_G_per_length_values:
        G_mean = np.mean(all_G_per_length_values)
        G_std = np.std(all_G_per_length_values)
    else:
        G_mean = 0.0
        G_std = 1.0

    # 计算标准化 G 和贡献系数（sigmoid）基于单位长度的 G
    traj_G_normalized = []
    traj_contribution_coeff = []
    for G_per_length in traj_G_per_length:
        if G_std > 0:
            G_normalized = (G_per_length - G_mean) / G_std
        else:
            G_normalized = 0.0
        contribution_coeff = 1 / (1 + np.exp(-G_normalized))
        traj_G_normalized.append(G_normalized)
        traj_contribution_coeff.append(contribution_coeff)

    return traj_G, traj_G_normalized, traj_contribution_coeff, traj_G_per_length


class TrajectoryLogger:
    def __init__(self, log_dir, config):
        timestamp = time.strftime('%Y%m%d%H%M')
        self.log_dir = os.path.join(log_dir, timestamp)
        self.config = config
        self.metadata_path = os.path.join(self.log_dir, 'run_metadata.json')
        os.makedirs(self.log_dir, exist_ok=True)
        self._write_metadata = False
        self._episode_counter = 0

    def log_episodes(self, total_batch_list, tasks, episode_rewards, success, episode_lengths, buffers, global_step=0, contribution_coeffs=None):
        if not self._write_metadata:
            self._save_run_metadata()
            self._write_metadata = True

        batch_dir = os.path.join(self.log_dir, f'batch_{global_step:04d}')
        episode_dir = os.path.join(batch_dir, 'episodes')
        summary_path = os.path.join(batch_dir, 'summary.csv')
        os.makedirs(episode_dir, exist_ok=True)

        success_rates = success.get('success_rate', np.zeros(len(total_batch_list)))

        # 计算贡献系数（如果未提供）
        if contribution_coeffs is None:
            traj_G, traj_G_normalized, traj_contribution_coeff, traj_G_per_length = compute_contribution_coeffs(total_batch_list)
        else:
            # 如果提供了 contribution_coeffs，需要重新计算 G 和 G_normalized
            traj_G, traj_G_normalized, _, traj_G_per_length = compute_contribution_coeffs(total_batch_list)
            traj_contribution_coeff = contribution_coeffs

        for i in range(len(total_batch_list)):
            self._episode_counter += 1
            steps = total_batch_list[i]
            if not steps:
                continue

            active_steps = [s for s in steps if s.get('active_masks', False)]
            if not active_steps:
                continue

            traj_steps = [s for s in steps if s.get('active_masks', False)]
            valid_count = sum(1 for s in traj_steps if s.get('is_action_valid', False))
            invalid_count = len(traj_steps) - valid_count
            valid_ratio = valid_count / len(traj_steps) if traj_steps else 0.0

            buffer = buffers[i] if i < len(buffers) else []

            rlvmr_config = {}
            if hasattr(self.config, 'algorithm') and hasattr(self.config.algorithm, 'rlvmr'):
                rlvmr_config = {
                    'planning_reward': getattr(self.config.algorithm.rlvmr, 'planning_reward', None),
                    'monitor_reward': getattr(self.config.algorithm.rlvmr, 'monitor_reward', None),
                    'format_reward': getattr(self.config.algorithm.rlvmr, 'format_reward', None),
                    'step_advantage_w': self.config.algorithm.rlvmr.step_advantage_w,
                }

            episode_log = {
                'episode_id': str(uuid.uuid4()),
                'episode_number': self._episode_counter,
                'traj_uid': str(traj_steps[0].get('traj_uid', '')),
                'uid': str(traj_steps[0].get('uid', '')),
                'task': {
                    'description': tasks[i] if i < len(tasks) else '',
                },
                'rlvmr_config': rlvmr_config,
                'outcome': {
                    'success': bool(success_rates[i]) if i < len(success_rates) else False,
                    'episode_reward': float(episode_rewards[i]),
                    'total_steps': len(traj_steps),
                    'valid_steps': valid_count,
                    'invalid_steps': invalid_count,
                    'valid_action_ratio': round(valid_ratio, 4),
                },
                'info_gain': {
                    'G': round(traj_G[i], 6),
                    'G_normalized': round(traj_G_normalized[i], 6),
                    'contribution_coeff': round(traj_contribution_coeff[i], 6),
                    'G_per_length': round(traj_G_per_length[i], 6) if traj_G_per_length is not None and i < len(traj_G_per_length) else 0.0,
                },
                'steps': [],
            }

            for t, step in enumerate(traj_steps):
                full_output = step.get('full_output', '')
                model_output = self._extract_model_output(full_output)

                is_valid = bool(step.get('is_action_valid', False))
                is_available = bool(step.get('action_available', False))

                obs_before = ''
                if t == 0 and buffer and len(buffer) > 0:
                    obs_before = buffer[0].get('text_obs', '')
                elif t > 0:
                    prev_active = [s for s in steps if s.get('active_masks', False)]
                    if t < len(prev_active):
                        obs_before = prev_active[t - 1].get('anchor_obs', '')

                obs_after = step.get('anchor_obs', '')
                reward = float(step.get('rewards', 0.0))

                tag_type = step.get('rlvmr_tag_type', 'none')
                step_reward_val = step.get('rlvmr_step_reward', torch.tensor(0.0))
                if isinstance(step_reward_val, torch.Tensor):
                    step_reward_val = float(step_reward_val.item())
                else:
                    step_reward_val = float(step_reward_val)

                is_success = episode_log['outcome']['success']
                is_repeated = self._check_repeated_action(traj_steps, t)
                prev_valid = False
                prev_action = ''
                if t > 0:
                    prev_step = traj_steps[t - 1]
                    prev_valid = bool(prev_step.get('is_action_valid', False) and prev_step.get('action_available', False))
                    prev_output = prev_step.get('full_output', '')
                    prev_actions = re.findall(r'<action>(.*?)</action>', prev_output, re.DOTALL)
                    prev_action = prev_actions[0].strip() if prev_actions else ''

                reward_reason = self._get_reward_reason(
                    tag_type, step_reward_val, is_success, is_repeated,
                    prev_valid, prev_action, model_output['action']
                )

                # 获取 monitor log_prob 信息
                logprob_with = float(step.get('monitor_logprob_with', 0.0))
                logprob_without = float(step.get('monitor_logprob_without', 0.0))
                logprob_diff = float(step.get('monitor_logprob_diff', 0.0))

                step_log = {
                    'step_index': t,
                    'model_output': model_output,
                    'action_eval': {
                        'is_valid': is_valid,
                        'is_available': is_available,
                    },
                    'environment': {
                        'observation_before': obs_before,
                        'observation_after': obs_after,
                        'reward': reward,
                    },
                    'rlvmr': {
                        'tag_type': tag_type,
                        'step_reward': step_reward_val,
                        'reward_reason': reward_reason,
                        'conditions': {
                            'is_success': is_success,
                            'is_repeated': is_repeated,
                            'prev_valid': prev_valid,
                            'prev_action': prev_action,
                            'curr_action': model_output['action'],
                        },
                    },
                    'monitor_logprob': {
                        'with_planning': logprob_with,
                        'without_planning': logprob_without,
                        'diff': logprob_diff,
                    },
                }
                episode_log['steps'].append(step_log)

            episode_file = os.path.join(episode_dir, f'episode_{i+1:04d}.json')
            with open(episode_file, 'w', encoding='utf-8') as f:
                json.dump(episode_log, f, indent=2, ensure_ascii=False)

            self._append_summary_row(episode_log, summary_path)

    def _extract_model_output(self, full_output):
        tags = ['<planning>', '<explore>', '<reflection>', '<monitor>']
        found_tag = 'none'
        for tag in tags:
            if tag in full_output:
                found_tag = tag
                break

        reasoning_content = ''
        if found_tag != 'none':
            end_tag = found_tag.replace('<', '</')
            match = re.search(re.escape(found_tag) + r'(.*?)' + re.escape(end_tag), full_output, re.DOTALL)
            if match:
                reasoning_content = match.group(1).strip()

        action_match = re.findall(r'<action>(.*?)</action>', full_output, re.DOTALL)
        action = action_match[0].strip() if action_match else ''

        return {
            'full_text': full_output,
            'reasoning_tag': found_tag,
            'reasoning_content': reasoning_content,
            'action': action,
        }

    def _check_repeated_action(self, traj_steps, current_idx):
        current_output = traj_steps[current_idx].get('full_output', '')
        current_actions = re.findall(r'<action>(.*?)</action>', current_output, re.DOTALL)
        if not current_actions:
            return False
        current_action = current_actions[0].strip()

        for prev_idx in range(current_idx):
            prev_step = traj_steps[prev_idx]
            if not prev_step.get('is_action_valid', False):
                continue
            prev_output = prev_step.get('full_output', '')
            prev_actions = re.findall(r'<action>(.*?)</action>', prev_output, re.DOTALL)
            if prev_actions and prev_actions[0].strip() == current_action:
                return True
        return False

    def _get_reward_reason(self, tag_type, step_reward, is_success, is_repeated, prev_valid, prev_action, curr_action):
        if tag_type == '<planning>':
            return 'planning_in_success' if is_success else 'planning_in_failure'
        elif tag_type == '<monitor>':
            return 'monitor_in_success' if is_success else 'monitor_in_failure'
        elif tag_type == '<explore>':
            return 'explore_in_success' if is_success else 'explore_in_failure'
        elif tag_type == '<reflection>':
            return 'reflection_in_success' if is_success else 'reflection_in_failure'
        elif tag_type == 'none':
            # 没有使用 reasoning 标签，直接输出 action
            return 'direct_action'
        return 'none'

    def _append_summary_row(self, episode_log, summary_path):
        file_exists = os.path.exists(summary_path)
        fieldnames = [
            'episode_number', 'traj_uid', 'task_description',
            'success', 'episode_reward', 'total_steps',
            'valid_steps', 'invalid_steps', 'valid_action_ratio',
            'planning_count', 'explore_count', 'reflection_count', 'monitor_count',
            'monitor_logprob_with_mean', 'monitor_logprob_without_mean', 'monitor_logprob_diff_mean',
            'info_gain_G', 'info_gain_G_normalized', 'info_gain_contribution_coeff', 'info_gain_G_per_length',
        ]
        with open(summary_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()

            tag_counts = defaultdict(int)
            monitor_logprob_with_list = []
            monitor_logprob_without_list = []
            monitor_logprob_diff_list = []

            for step in episode_log['steps']:
                tag = step['rlvmr']['tag_type']
                if tag != 'none':
                    tag_counts[tag] += 1
                # 收集 monitor 的 log_prob 信息
                if tag == '<monitor>':
                    monitor_logprob = step.get('monitor_logprob', {})
                    monitor_logprob_with_list.append(monitor_logprob.get('with_planning', 0.0))
                    monitor_logprob_without_list.append(monitor_logprob.get('without_planning', 0.0))
                    monitor_logprob_diff_list.append(monitor_logprob.get('diff', 0.0))

            # 计算 monitor log_prob 的平均值
            monitor_logprob_with_mean = np.mean(monitor_logprob_with_list) if monitor_logprob_with_list else 0.0
            monitor_logprob_without_mean = np.mean(monitor_logprob_without_list) if monitor_logprob_without_list else 0.0
            monitor_logprob_diff_mean = np.mean(monitor_logprob_diff_list) if monitor_logprob_diff_list else 0.0

            writer.writerow({
                'episode_number': episode_log['episode_number'],
                'traj_uid': episode_log['traj_uid'],
                'task_description': episode_log['task']['description'],
                'success': int(episode_log['outcome']['success']),
                'episode_reward': episode_log['outcome']['episode_reward'],
                'total_steps': episode_log['outcome']['total_steps'],
                'valid_steps': episode_log['outcome']['valid_steps'],
                'invalid_steps': episode_log['outcome']['invalid_steps'],
                'valid_action_ratio': episode_log['outcome']['valid_action_ratio'],
                'planning_count': tag_counts.get('<planning>', 0),
                'explore_count': tag_counts.get('<explore>', 0),
                'reflection_count': tag_counts.get('<reflection>', 0),
                'monitor_count': tag_counts.get('<monitor>', 0),
                'monitor_logprob_with_mean': round(monitor_logprob_with_mean, 6),
                'monitor_logprob_without_mean': round(monitor_logprob_without_mean, 6),
                'monitor_logprob_diff_mean': round(monitor_logprob_diff_mean, 6),
                'info_gain_G': episode_log['info_gain']['G'],
                'info_gain_G_normalized': episode_log['info_gain']['G_normalized'],
                'info_gain_contribution_coeff': episode_log['info_gain']['contribution_coeff'],
                'info_gain_G_per_length': episode_log['info_gain']['G_per_length'],
            })

    def _save_run_metadata(self):
        metadata = {
            'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'config': {
                'env_name': self.config.env.env_name,
                'max_steps': self.config.env.max_steps,
                'rollout_n': self.config.env.rollout.n,
                'meta_think': self.config.env.sciworld.meta_think if hasattr(self.config.env, 'sciworld') else None,
                'generalization_level': self.config.env.sciworld.generalization_level if hasattr(self.config.env, 'sciworld') else None,
                'train_batch_size': self.config.data.train_batch_size,
                'val_batch_size': self.config.data.val_batch_size,
                'model_path': self.config.actor_rollout_ref.model.path,
                'rlvmr_step_advantage_w': self.config.algorithm.rlvmr.step_advantage_w if hasattr(self.config.algorithm, 'rlvmr') else None,
                'invalid_action_penalty_coef': self.config.actor_rollout_ref.actor.get('invalid_action_penalty_coef', None),
                'kl_loss_coef': self.config.actor_rollout_ref.actor.get('kl_loss_coef', None),
            },
        }
        with open(self.metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
