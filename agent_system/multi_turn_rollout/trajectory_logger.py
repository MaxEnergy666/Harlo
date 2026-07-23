import os
import re
import json
import csv
import time
import uuid
import torch
import numpy as np
from collections import defaultdict


def compute_contribution_coeffs(total_batch_list):
    """
    Compute information-gain-based contribution coefficients.

    Returns:
        traj_G: trajectory-average information gain G_bar
        traj_G_normalized: batch-standardized G_tilde
        traj_contribution_coeff: planner coefficient alpha = sigmoid(G_tilde)
        step_contribution_coeffs: per-step beta_t = sigmoid(IG_t) for executor credit
    """
    traj_logprob_diffs = []
    for i in range(len(total_batch_list)):
        steps = total_batch_list[i]
        if not steps:
            traj_logprob_diffs.append([])
            continue
        active_steps = [s for s in steps if s.get('active_masks', False)]
        if not active_steps:
            traj_logprob_diffs.append([])
            continue
        logprob_diffs = []
        for step_idx, step in enumerate(active_steps):
            logprob_diff = float(step.get('info_gain_logprob_diff', 0.0))
            # All non-first (executor) steps contribute to IG
            if step_idx > 0:
                logprob_diffs.append(logprob_diff)
        traj_logprob_diffs.append(logprob_diffs)

    traj_G = []
    for diffs in traj_logprob_diffs:
        if diffs:
            G = np.sum(diffs) / len(diffs)
        else:
            G = 0.0
        traj_G.append(G)

    all_G_values = [g for g in traj_G if g != 0.0]
    if all_G_values:
        G_mean = np.mean(all_G_values)
        G_std = np.std(all_G_values)
    else:
        G_mean = 0.0
        G_std = 1.0

    traj_G_normalized = []
    traj_contribution_coeff = []
    for G in traj_G:
        if G_std > 0:
            G_normalized = (G - G_mean) / G_std
        else:
            G_normalized = 0.0
        contribution_coeff = 1 / (1 + np.exp(-G_normalized))
        traj_G_normalized.append(G_normalized)
        traj_contribution_coeff.append(contribution_coeff)

    step_contribution_coeffs = []
    for traj_idx, trajectory in enumerate(total_batch_list):
        step_coeffs = []
        active_steps = [s for s in trajectory if s.get('active_masks', False)]

        for step_idx, step in enumerate(active_steps):
            if step_idx == 0:
                step_coeffs.append(None)
            else:
                logprob_diff = float(step.get('info_gain_logprob_diff', 0.0))
                step_coeff = 1 / (1 + np.exp(-logprob_diff))
                step_coeffs.append(step_coeff)

        step_contribution_coeffs.append(step_coeffs)

    return traj_G, traj_G_normalized, traj_contribution_coeff, step_contribution_coeffs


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

        if contribution_coeffs is None:
            traj_G, traj_G_normalized, traj_contribution_coeff, step_contribution_coeffs = compute_contribution_coeffs(total_batch_list)
        else:
            traj_G, traj_G_normalized, _, step_contribution_coeffs = compute_contribution_coeffs(total_batch_list)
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

            harlo_config = {}
            if hasattr(self.config, 'algorithm') and hasattr(self.config.algorithm, 'harlo'):
                harlo_config = {
                    'format_reward': getattr(self.config.algorithm.harlo, 'format_reward', None),
                    'step_advantage_w': self.config.algorithm.harlo.step_advantage_w,
                    'use_credit_assignment': getattr(self.config.algorithm.harlo, 'use_credit_assignment', None),
                    'credit_assignment_coef': getattr(self.config.algorithm.harlo, 'credit_assignment_coef', None),
                }

            episode_log = {
                'episode_id': str(uuid.uuid4()),
                'episode_number': self._episode_counter,
                'traj_uid': str(traj_steps[0].get('traj_uid', '')),
                'uid': str(traj_steps[0].get('uid', '')),
                'task': {
                    'description': tasks[i] if i < len(tasks) else '',
                },
                'harlo_config': harlo_config,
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

                tag_type = step.get('harlo_tag_type', 'none')
                step_reward_val = step.get('harlo_step_reward', torch.tensor(0.0))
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

                reward_reason = self._get_reward_reason(tag_type, is_success)

                logprob_with = float(step.get('info_gain_logprob_with', 0.0))
                logprob_without = float(step.get('info_gain_logprob_without', 0.0))
                logprob_diff = float(step.get('info_gain_logprob_diff', 0.0))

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
                    'harlo': {
                        'tag_type': tag_type,
                        'step_reward': step_reward_val,
                        'step_advantage': float(step.get('step_advantage', 0.0)),
                        'step_contribution_coeff': float(step.get('step_contribution_coeff', 1.0)),
                        'reward_reason': reward_reason,
                        'conditions': {
                            'is_success': is_success,
                            'is_repeated': is_repeated,
                            'prev_valid': prev_valid,
                            'prev_action': prev_action,
                            'curr_action': model_output['action'],
                        },
                    },
                    'info_gain_logprob': {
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
        # Planner-Executor uses only <planning> and <action>
        found_tag = 'none'
        reasoning_content = ''
        if '<planning>' in full_output and '</planning>' in full_output:
            found_tag = '<planning>'
            match = re.search(r'<planning>(.*?)</planning>', full_output, re.DOTALL)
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

    def _get_reward_reason(self, tag_type, is_success):
        if tag_type == '<planning>':
            return 'planning_in_success' if is_success else 'planning_in_failure'
        elif tag_type == 'executor':
            return 'executor_in_success' if is_success else 'executor_in_failure'
        elif tag_type == 'none':
            return 'direct_action'
        return 'none'

    def _append_summary_row(self, episode_log, summary_path):
        file_exists = os.path.exists(summary_path)
        fieldnames = [
            'episode_number', 'traj_uid', 'task_description',
            'success', 'episode_reward', 'total_steps',
            'valid_steps', 'invalid_steps', 'valid_action_ratio',
            'planning_count', 'executor_count',
            'info_gain_logprob_with_mean', 'info_gain_logprob_without_mean', 'info_gain_logprob_diff_mean',
            'info_gain_G', 'info_gain_G_normalized', 'info_gain_contribution_coeff',
        ]
        with open(summary_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()

            tag_counts = defaultdict(int)
            ig_with_list = []
            ig_without_list = []
            ig_diff_list = []

            for step in episode_log['steps']:
                tag = step['harlo']['tag_type']
                if tag != 'none':
                    tag_counts[tag] += 1
                ig = step.get('info_gain_logprob', {})
                if step['step_index'] > 0:
                    ig_with_list.append(ig.get('with_planning', 0.0))
                    ig_without_list.append(ig.get('without_planning', 0.0))
                    ig_diff_list.append(ig.get('diff', 0.0))

            ig_with_mean = np.mean(ig_with_list) if ig_with_list else 0.0
            ig_without_mean = np.mean(ig_without_list) if ig_without_list else 0.0
            ig_diff_mean = np.mean(ig_diff_list) if ig_diff_list else 0.0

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
                'executor_count': tag_counts.get('executor', 0),
                'info_gain_logprob_with_mean': round(ig_with_mean, 6),
                'info_gain_logprob_without_mean': round(ig_without_mean, 6),
                'info_gain_logprob_diff_mean': round(ig_diff_mean, 6),
                'info_gain_G': episode_log['info_gain']['G'],
                'info_gain_G_normalized': episode_log['info_gain']['G_normalized'],
                'info_gain_contribution_coeff': episode_log['info_gain']['contribution_coeff'],
            })

    def _save_run_metadata(self):
        plan_exec = None
        generalization_level = None
        if hasattr(self.config.env, 'sciworld'):
            plan_exec = getattr(self.config.env.sciworld, 'plan_exec', None)
            generalization_level = getattr(self.config.env.sciworld, 'generalization_level', None)
        elif hasattr(self.config.env, 'alfworld'):
            plan_exec = getattr(self.config.env.alfworld, 'plan_exec', None)
            generalization_level = getattr(self.config.env.alfworld, 'generalization_level', None)
        elif hasattr(self.config.env, 'webshop'):
            plan_exec = getattr(self.config.env.webshop, 'plan_exec', None)

        metadata = {
            'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'config': {
                'env_name': self.config.env.env_name,
                'max_steps': self.config.env.max_steps,
                'rollout_n': self.config.env.rollout.n,
                'plan_exec': plan_exec,
                'generalization_level': generalization_level,
                'train_batch_size': self.config.data.train_batch_size,
                'val_batch_size': self.config.data.val_batch_size,
                'model_path': self.config.actor_rollout_ref.model.path,
                'harlo_step_advantage_w': self.config.algorithm.harlo.step_advantage_w if hasattr(self.config.algorithm, 'harlo') else None,
                'invalid_action_penalty_coef': self.config.actor_rollout_ref.actor.get('invalid_action_penalty_coef', None),
                'kl_loss_coef': self.config.actor_rollout_ref.actor.get('kl_loss_coef', None),
            },
        }
        with open(self.metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
