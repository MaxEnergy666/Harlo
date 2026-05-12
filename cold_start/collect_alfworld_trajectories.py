#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
收集 ALF World 轨迹数据的脚本
用于冷启动阶段：收集 (s, a, s') 三元组用于训练逆动力学模型

集成增量状态管理器：将观察文本转换为结构化JSON格式的状态

轨迹数据格式（每个步骤）：
- goal: 任务目标描述
- current_state_json: 当前状态的 current_state JSON，包含：
  * current_position: 当前位置信息
  * visible_item_in_current_location: 当前位置可见的物品
  * item_in_hand: 手中物品信息
- next_state_json: 下一状态的 current_state JSON（格式同上）
- admissible_actions: 可用动作列表
- action: 执行的动作（用于SFT训练的真值标签）
"""

import os
import sys
import json
import copy
import numpy as np
from typing import List, Dict, Any, Optional
from omegaconf import OmegaConf
import logging
from tqdm import tqdm
from pathlib import Path

# 导入增量状态管理器
# 如果两个文件在同一目录下，可以直接导入
try:
    from incremental_state_manager import IncrementalStateManager
except ImportError:
    # 如果直接导入失败，尝试从 cold_start 包导入
    from cold_start.incremental_state_manager import IncrementalStateManager

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def collect_alfworld_trajectories(
    n_episodes: int = 10,
    max_steps_per_episode: int = 50,
    batch_size: int = 1,
    output_path: str = "alfworld_trajectories.json",
    policy_type: str = "random",  # "random" or "admissible_random"
    seed: int = 42,
):
    """
    收集 ALF World 轨迹数据
    
    Args:
        n_episodes: 要收集的episode数量
        max_steps_per_episode: 每个episode的最大步数
        batch_size: 批次大小（并行环境数量）
        output_path: 输出文件路径
        policy_type: 策略类型 ("random" 或 "admissible_random")
        seed: 随机种子
    """
    logger.info("=" * 80)
    logger.info("开始收集 ALF World 轨迹数据")
    logger.info(f"Episodes: {n_episodes}, Max Steps: {max_steps_per_episode}, Batch Size: {batch_size}")
    logger.info("=" * 80)
    
    # 设置配置文件路径和Python路径
    from pathlib import Path
    
    project_root = Path(__file__).resolve().parent.parent  # cold_start 的上一级
    # 将项目根目录添加到 Python 路径，以便可以导入 agent_system 模块
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
        logger.info(f"已添加项目根目录到 Python 路径: {project_root}")
    
    # 导入必要的模块
    from agent_system.environments.env_package.alfworld import build_alfworld_envs, alfworld_projection
    from agent_system.environments.env_manager import AlfWorldEnvironmentManager
    from functools import partial
    alf_config_path = project_root / 'agent_system/environments/env_package/alfworld/configs/config_tw.yaml'
    if not alf_config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {alf_config_path}")
    
    # 创建环境配置（使用 OmegaConf）
    from omegaconf import OmegaConf
    
    config_dict = {
        'env': {
            'env_name': 'alfworld/AlfredTWEnv',
            'seed': seed,
            'max_steps': max_steps_per_episode,
            'history_length': 0,
            'rollout': {
                'n': 1
            },
            'resources_per_worker': {
                'num_cpus': 0.05,
                'num_gpus': 0.0
            },
            'alfworld': {
                'eval_dataset': 'eval_in_distribution'
            }
        },
        'data': {
            'train_batch_size': batch_size,
        }
    }
    
    config = OmegaConf.create(config_dict)
    
    # 构建环境
    logger.info("初始化 ALF World 环境...")
    env_kwargs = {
        'eval_dataset': 'eval_in_distribution',
    }
    resources_per_worker = OmegaConf.to_container(config.env.resources_per_worker, resolve=True)
    
    _envs = build_alfworld_envs(
        alf_config_path,
        seed=seed,
        env_num=batch_size,
        group_n=1,
        is_train=True,
        env_kwargs=env_kwargs,
        resources_per_worker=resources_per_worker
    )
    
    projection_f = partial(alfworld_projection)
    env_manager = AlfWorldEnvironmentManager(_envs, projection_f, config)
    env_num = env_manager.envs.num_processes  # 固定并行环境数
    
    logger.info("环境初始化完成")
    
    # 存储所有轨迹数据
    all_trajectories = []
    
    # 计算需要多少个批次
    n_batches = (n_episodes + env_num - 1) // env_num
    
    logger.info(f"开始收集轨迹，共 {n_batches} 个批次...")
    
    for batch_idx in range(n_batches):
        # 计算当前批次需要收集的episodes
        current_episodes = min(env_num, n_episodes - batch_idx * env_num)
        if current_episodes <= 0:
            break
        
        logger.info(f"批次 {batch_idx + 1}/{n_batches}，收集 {current_episodes} 个episodes")
        
        # 重置环境
        obs, infos = env_manager.reset({})
        
        # 初始化episode状态
        is_done = np.ones(env_num, dtype=bool)
        is_done[:current_episodes] = False  # 未使用的并行槽位标记为完成，避免参与采样
        episode_trajectories = [[] for _ in range(env_num)]
        
        # 初始化增量状态管理器（为每个并行环境创建一个）
        state_managers = []
        current_states = []  # 保存当前状态的字典对象（不是字符串）
        for i in range(env_num):
            sm = IncrementalStateManager()
            if i < current_episodes:
                # 提取初始观察文本用于初始化状态
                initial_obs_text = extract_anchor(obs, i)
                # 初始化状态管理器
                initial_state = sm.initialize_from_observation(initial_obs_text)
                current_states.append(initial_state)  # 存储字典对象
            else:
                current_states.append({})
            state_managers.append(sm)
        
        # 轨迹收集循环
        for step in range(max_steps_per_episode):
            active_masks = np.logical_not(is_done)
            
            if not active_masks.any():
                break
            
            # 根据策略类型采样动作
            if policy_type == "random":
                text_actions = sample_random_actions(obs, infos, active_masks, env_num)
            elif policy_type == "admissible_random":
                text_actions = sample_admissible_random_actions(obs, infos, active_masks, env_num, env_manager)
            else:
                raise ValueError(f"不支持的策略类型: {policy_type}")
            
            # 执行动作
            next_obs, rewards, dones, next_infos = env_manager.step(text_actions)
            
            # 存储轨迹数据
            for i in range(current_episodes):
                if not is_done[i]:
                    # 提取anchor（纯观察文本，用于状态管理器更新）
                    next_state_anchor = extract_anchor(next_obs, i)
                    
                    # 获取当前状态（current_state JSON格式）
                    state_dict = copy.deepcopy(current_states[i])
                    
                    # 获取任务目标（goal）
                    state_manager = state_managers[i]
                    task_goal = state_manager.get_task_goal()
                    
                    # 格式化action（添加 > 前缀用于状态管理器解析）
                    action_a = text_actions[i]
                    action_for_update = format_action_for_state_manager(action_a)
                    
                    # 使用action和next observation更新状态管理器
                    next_state_dict = state_managers[i].update_from_interaction(
                        action_for_update, 
                        next_state_anchor
                    )
                    
                    # 更新当前状态（存储为字典对象）
                    current_states[i] = next_state_dict
                    
                    # 提取admissible_actions（从当前状态的infos中获取）
                    admissible_actions = extract_admissible_actions(infos, i, env_manager)
                    
                    # 添加到轨迹（只保留必要字段）
                    episode_trajectories[i].append({
                        'goal': task_goal,  # 任务目标
                        'current_state_json': state_dict,  # 当前状态的 current_state JSON
                        'next_state_json': copy.deepcopy(next_state_dict),  # 下一状态的 current_state JSON
                        'admissible_actions': admissible_actions,  # 可用动作列表
                        'action': action_a,  # 执行的动作（用于SFT训练的真值标签）
                    })
            
            # 更新状态
            obs = next_obs
            infos = next_infos
            is_done = np.logical_or(is_done, dones)
        
        # 保存当前批次的轨迹
        for i, traj in enumerate(episode_trajectories):
            if len(traj) > 0:
                episode_id = batch_idx * batch_size + i
                trajectory_data = {
                    'episode_id': episode_id,
                    'episode_length': len(traj),
                    'trajectory': traj,
                }
                all_trajectories.append(trajectory_data)
        
        logger.info(f"批次 {batch_idx + 1} 完成，已收集 {len(all_trajectories)} 个episodes")
    
    # 保存轨迹数据
    logger.info(f"保存轨迹数据到 {output_path}...")
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_trajectories, f, ensure_ascii=False, indent=2)
    
    logger.info(f"轨迹收集完成！共收集 {len(all_trajectories)} 个episodes，{sum(len(t['trajectory']) for t in all_trajectories)} 个 (s, a, s') 三元组")
    logger.info(f"数据已保存到: {output_path}")
    
    # 打印统计信息
    if len(all_trajectories) > 0:
        avg_length = np.mean([len(t['trajectory']) for t in all_trajectories])
        logger.info(f"平均episode长度: {avg_length:.2f}")
    
    return all_trajectories


def format_action_for_state_manager(action: str) -> str:
    """
    格式化action，确保符合状态管理器的要求
    
    状态管理器要求action以 "> " 开头
    
    Args:
        action: 原始动作字符串
    
    Returns:
        格式化后的动作字符串
    """
    # 移除可能的前导/尾随空白
    action = action.strip()
    
    # 如果已经以 "> " 开头，直接返回
    if action.startswith("> "):
        return action
    
    # 如果以 ">" 开头但没有空格，添加空格
    if action.startswith(">"):
        return "> " + action[1:].strip()
    
    # 否则添加 "> " 前缀
    return "> " + action


def extract_state_text(obs: Dict, idx: int) -> str:
    """提取单个状态文本表示（保留用于兼容性）"""
    if 'text' in obs and idx < len(obs['text']):
        return obs['text'][idx]
    elif 'anchor' in obs and idx < len(obs['anchor']):
        return obs['anchor'][idx]
    return ""


def extract_anchor(obs: Dict, idx: int) -> str:
    """提取anchor（纯观察文本，不包含prompt包装）"""
    if 'anchor' in obs and idx < len(obs['anchor']):
        return obs['anchor'][idx]
    # 如果没有anchor，尝试从text中提取（但这不是理想情况）
    elif 'text' in obs and idx < len(obs['text']):
        # 尝试提取观察部分（这需要根据实际格式调整）
        text = obs['text'][idx]
        # 如果text包含"Your current observation is:"，提取后面的部分
        if "Your current observation is:" in text:
            start_idx = text.find("Your current observation is:") + len("Your current observation is:")
            # 找到下一个主要部分（如"Your admissible actions"）
            end_idx = text.find("\nYour admissible actions", start_idx)
            if end_idx == -1:
                end_idx = text.find("\nYour task is to:", start_idx)
            if end_idx == -1:
                end_idx = len(text)
            return text[start_idx:end_idx].strip()
        return text
    return ""


def extract_admissible_actions(infos: List[Dict], idx: int, env_manager) -> List[str]:
    """提取可用动作列表"""
    # 方法1: 从infos中获取
    if idx < len(infos) and 'admissible_commands' in infos[idx]:
        admissible_commands = infos[idx]['admissible_commands']
        if isinstance(admissible_commands, list):
            # 过滤掉'help'动作
            return [cmd for cmd in admissible_commands if cmd != 'help']
        return []
    
    # 方法2: 从env_manager获取
    if hasattr(env_manager, 'envs') and hasattr(env_manager.envs, 'get_admissible_commands'):
        try:
            admissible_commands = env_manager.envs.get_admissible_commands()
            if isinstance(admissible_commands, list) and idx < len(admissible_commands):
                if isinstance(admissible_commands[idx], list):
                    return [cmd for cmd in admissible_commands[idx] if cmd != 'help']
        except Exception as e:
            logger.warning(f"无法从env_manager获取admissible_commands: {e}")
    
    return []


def sample_random_actions(
    obs: Dict,
    infos: List[Dict],
    active_masks: np.ndarray,
    batch_size: int,
) -> List[str]:
    """随机采样动作（简单策略）"""
    text_actions = []
    
    for i in range(batch_size):
        if not active_masks[i]:
            text_actions.append("pass")
            continue
        
        # 简单的随机动作列表
        random_actions = ["pass", "goto", "pick", "put", "open", "close", "toggle", "inventory", "examine", "look"]
        text_actions.append(np.random.choice(random_actions))
    
    return text_actions


def sample_admissible_random_actions(
    obs: Dict,
    infos: List[Dict],
    active_masks: np.ndarray,
    batch_size: int,
    env_manager: Any,
) -> List[str]:
    """从有效动作中随机采样"""
    text_actions = []
    
    for i in range(batch_size):
        if not active_masks[i]:
            text_actions.append("pass")
            continue
        
        # 尝试从infos中获取有效动作
        if i < len(infos) and 'admissible_commands' in infos[i]:
            admissible_commands = infos[i]['admissible_commands']
            if isinstance(admissible_commands, list) and len(admissible_commands) > 0:
                # 从有效动作中随机选择
                text_actions.append(np.random.choice(admissible_commands))
            else:
                text_actions.append("pass")
        else:
            # 如果没有有效动作信息，使用默认动作
            text_actions.append("pass")
    
    return text_actions


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="收集 ALF World 轨迹数据")
    parser.add_argument("--n_episodes", type=int, default=200, help="要收集的episode数量")
    parser.add_argument("--max_steps", type=int, default=50, help="每个episode的最大步数")
    parser.add_argument("--batch_size", type=int, default=16, help="批次大小（并行环境数量）")
    parser.add_argument("--output_path", type=str, default="alfworld_trajectories.json", help="输出文件路径")
    parser.add_argument("--policy_type", type=str, default="admissible_random", choices=["random", "admissible_random"], help="策略类型")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    
    args = parser.parse_args()
    
    collect_alfworld_trajectories(
        n_episodes=args.n_episodes,
        max_steps_per_episode=args.max_steps,
        batch_size=args.batch_size,
        output_path=args.output_path,
        policy_type=args.policy_type,
        seed=args.seed,
    )

