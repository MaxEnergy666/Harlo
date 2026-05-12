#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
收集 BabyAI 轨迹数据的脚本
用于冷启动阶段：收集 (s, a, s') 三元组用于训练逆动力学模型

轨迹数据格式（每个步骤）：
- goal: 任务目标描述（mission）
- current_state_json: 当前状态的 JSON，包含：
  * agent_state: 智能体状态（位置、朝向、携带物品）
  * front_cell: 前方格子信息
  * visible_objects: 可见对象列表
- next_state_json: 下一状态的 JSON（格式同上）
- admissible_actions: 可用动作列表
- action: 执行的动作（用于SFT训练的真值标签）
"""

import os
import sys
import json
import copy
import numpy as np
from typing import List, Dict, Any, Optional
import logging
from tqdm import tqdm
from pathlib import Path

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def collect_babyai_trajectories(
    n_episodes: int = 10,
    max_steps_per_episode: int = 64,
    batch_size: int = 1,
    output_path: str = "babyai_trajectories.json",
    policy_type: str = "admissible_random",  # "random" or "admissible_random"
    seed: int = 42,
    env_name: str = "BabyAI-GoToRedBallGrey-v0",
    auto_select_env: bool = False,
    random_env_per_episode: bool = False,
):
    """
    收集 BabyAI 轨迹数据
    
    Args:
        n_episodes: 要收集的episode数量
        max_steps_per_episode: 每个episode的最大步数
        batch_size: 批次大小（并行环境数量）
        output_path: 输出文件路径
        policy_type: 策略类型 ("random" 或 "admissible_random")
        seed: 随机种子
        env_name: BabyAI 环境名称，如果为 "babyai" 且 auto_select_env=True，则自动选择环境
        auto_select_env: 是否自动选择环境（当 env_name="babyai" 时）
        random_env_per_episode: 是否每条轨迹随机选择不同环境
    """
    logger.info("=" * 80)
    logger.info("开始收集 BabyAI 轨迹数据")
    logger.info(f"Episodes: {n_episodes}, Max Steps: {max_steps_per_episode}, Batch Size: {batch_size}")
    logger.info(f"Environment: {env_name}, Auto-select: {auto_select_env}, Random env per episode: {random_env_per_episode}")
    logger.info("=" * 80)
    
    # 设置项目根目录路径
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
        logger.info(f"已添加项目根目录到 Python 路径: {project_root}")
    
    # 导入必要的模块
    from agent_system.environments.env_package.babyai import build_babyai_envs, BABYAI_ENV_LIST
    
    # 如果启用随机环境选择，获取环境列表
    if random_env_per_episode:
        env_list = BABYAI_ENV_LIST
        logger.info(f"已启用随机环境选择，共有 {len(env_list)} 个可用环境")
        # 创建随机数生成器
        rng = np.random.RandomState(seed)
    
    # 构建环境
    logger.info("初始化 BabyAI 环境...")
    resources_per_worker = {
        'num_cpus': 0.05,
        'num_gpus': 0.0
    }
    
    # 存储所有轨迹数据
    all_trajectories = []
    
    # 计算需要多少个批次
    n_batches = (n_episodes + batch_size - 1) // batch_size
    
    logger.info(f"开始收集轨迹，共 {n_batches} 个批次...")
    
    for batch_idx in range(n_batches):
        # 计算当前批次需要收集的episodes
        current_episodes = min(batch_size, n_episodes - batch_idx * batch_size)
        if current_episodes <= 0:
            break
        
        logger.info(f"批次 {batch_idx + 1}/{n_batches}，收集 {current_episodes} 个episodes")
        
        # 如果启用随机环境选择，为每个episode随机选择环境
        if random_env_per_episode:
            # 为当前批次的每个episode随机选择环境
            selected_envs = [rng.choice(env_list) for _ in range(current_episodes)]
            logger.info(f"批次 {batch_idx + 1} 选择的环境: {selected_envs}")
            
            # 为每个环境创建单独的环境实例
            # 注意：这里我们需要为每个环境创建单独的环境，但由于build_babyai_envs是批量创建的
            # 我们需要使用auto_select_env=False，然后手动为每个worker指定环境
            # 或者，我们可以为每个环境单独创建
            
            # 简化方案：使用auto_select_env，但通过修改worker的env_name来实现
            # 实际上，我们需要重新创建环境，每个环境使用不同的env_name
            # 但build_babyai_envs不支持为每个worker指定不同的env_name
            
            # 更好的方案：为每个episode单独创建环境
            batch_obs_list = []
            batch_infos = []
            batch_envs = []
            
            for ep_idx in range(current_episodes):
                selected_env = selected_envs[ep_idx]
                # 为每个episode创建单独的环境
                _env = build_babyai_envs(
                    env_name=selected_env,
                    seed=seed + batch_idx * batch_size + ep_idx,
                    env_num=1,
                    group_n=1,
                    is_train=True,
                    render_mode='text',
                    max_steps=max_steps_per_episode,
                    auto_select_env=False,
                    resources_per_worker=resources_per_worker
                )
                batch_envs.append(_env)
                
                # 重置环境
                obs, info = _env.reset()
                batch_obs_list.append(obs[0])
                batch_infos.append(info[0])
            
            # 使用单独的环境进行轨迹收集
            env_num = current_episodes
            obs_list = batch_obs_list
            infos = batch_infos
            _envs = batch_envs
        else:
            # 原有逻辑：使用固定环境
            if batch_idx == 0:
                # 只在第一个批次创建环境
                _envs = build_babyai_envs(
                    env_name=env_name,
                    seed=seed,
                    env_num=batch_size,
                    group_n=1,
                    is_train=True,
                    render_mode='text',
                    max_steps=max_steps_per_episode,
                    auto_select_env=auto_select_env,
                    resources_per_worker=resources_per_worker
                )
            
            env_num = _envs.num_processes
            # 重置环境
            obs_list, infos = _envs.reset()
        
        # 初始化episode状态
        is_done = np.ones(env_num, dtype=bool)
        is_done[:current_episodes] = False  # 未使用的并行槽位标记为完成，避免参与采样
        episode_trajectories = [[] for _ in range(env_num)]
        
        # 保存当前状态（JSON格式）
        current_states = []
        for i in range(env_num):
            if i < current_episodes:
                # 从 infos 中获取当前状态的 JSON
                current_state_json = infos[i].get('current_state', {})
                current_states.append(copy.deepcopy(current_state_json))
            else:
                current_states.append({})
        
        # 轨迹收集循环
        for step in range(max_steps_per_episode):
            active_masks = np.logical_not(is_done)
            
            if not active_masks.any():
                break
            
            # 根据策略类型采样动作
            if policy_type == "random":
                actions = sample_random_actions(obs_list, infos, active_masks, env_num)
            elif policy_type == "admissible_random":
                actions = sample_admissible_random_actions(obs_list, infos, active_masks, env_num)
            else:
                raise ValueError(f"不支持的策略类型: {policy_type}")
            
            # 执行动作（BabyAI 使用整数动作索引）
            if random_env_per_episode:
                # 为每个环境单独执行动作
                next_obs_list = []
                rewards = []
                dones = []
                next_infos = []
                for i, env in enumerate(_envs):
                    if i < current_episodes and not is_done[i]:
                        next_obs, reward, done, next_info = env.step([actions[i]])
                        next_obs_list.append(next_obs[0])
                        rewards.append(reward[0])
                        dones.append(done[0])
                        next_infos.append(next_info[0])
                    else:
                        next_obs_list.append("")
                        rewards.append(0.0)
                        dones.append(True)
                        next_infos.append({})
            else:
                # 批量执行动作
                next_obs_list, rewards, dones, next_infos = _envs.step(actions)
            
            # 存储轨迹数据
            for i in range(current_episodes):
                if not is_done[i]:
                    # 获取当前状态（current_state JSON格式）
                    state_dict = copy.deepcopy(current_states[i])
                    
                    # 获取任务目标（mission）
                    goal = infos[i].get('mission', 'Complete the task.')
                    
                    # 获取下一状态（从 next_infos 中获取）
                    next_state_dict = copy.deepcopy(next_infos[i].get('current_state', {}))
                    
                    # 更新当前状态（存储为字典对象）
                    current_states[i] = next_state_dict
                    
                    # 提取admissible_actions（从当前状态的infos中获取）
                    admissible_actions = infos[i].get('admissible_actions', [])
                    
                    # 将动作索引转换为动作名称
                    action_idx = actions[i]
                    action_names = ['left', 'right', 'forward', 'pickup', 'drop', 'toggle', 'done']
                    if 0 <= action_idx < len(action_names):
                        action_name = action_names[action_idx]
                    else:
                        action_name = f"action_{action_idx}"
                    
                    # 添加到轨迹（只保留必要字段）
                    episode_trajectories[i].append({
                        'goal': goal,  # 任务目标
                        'current_state_json': state_dict,  # 当前状态的 JSON
                        'next_state_json': copy.deepcopy(next_state_dict),  # 下一状态的 JSON
                        'admissible_actions': admissible_actions,  # 可用动作列表
                        'action': action_name,  # 执行的动作（用于SFT训练的真值标签）
                    })
            
            # 更新状态
            obs_list = next_obs_list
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
                if random_env_per_episode:
                    trajectory_data['env_name'] = selected_envs[i]
                all_trajectories.append(trajectory_data)
        
        logger.info(f"批次 {batch_idx + 1} 完成，已收集 {len(all_trajectories)} 个episodes")
        
        # 如果使用随机环境，关闭当前批次的环境
        if random_env_per_episode:
            for env in _envs:
                env.close()
    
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
        
        # 如果使用随机环境，打印环境分布统计
        if random_env_per_episode:
            env_counts = {}
            for traj in all_trajectories:
                env_name = traj.get('env_name', 'unknown')
                env_counts[env_name] = env_counts.get(env_name, 0) + 1
            logger.info(f"环境分布统计: {env_counts}")
    
    # 关闭环境（如果不是随机环境，这里关闭；随机环境已经在批次循环中关闭）
    if not random_env_per_episode:
        _envs.close()
    
    return all_trajectories


def sample_random_actions(
    obs_list: List[str],
    infos: List[Dict],
    active_masks: np.ndarray,
    batch_size: int,
) -> List[int]:
    """随机采样动作（简单策略，不包含done动作）"""
    actions = []
    
    # BabyAI 动作：0=left, 1=right, 2=forward, 3=pickup, 4=drop, 5=toggle
    # 注意：不包含 6=done，因为收集数据时不需要完成动作
    action_space = [0, 1, 2, 3, 4, 5]
    
    for i in range(batch_size):
        if not active_masks[i]:
            actions.append(0)  # 默认动作
            continue
        
        # 随机选择动作
        actions.append(np.random.choice(action_space))
    
    return actions


def sample_admissible_random_actions(
    obs_list: List[str],
    infos: List[Dict],
    active_masks: np.ndarray,
    batch_size: int,
) -> List[int]:
    """从有效动作中随机采样（不包含done动作）"""
    actions = []
    
    # BabyAI 动作名称到索引的映射
    action_name_to_idx = {
        'left': 0,
        'right': 1,
        'forward': 2,
        'pickup': 3,
        'drop': 4,
        'toggle': 5,
    }
    
    for i in range(batch_size):
        if not active_masks[i]:
            actions.append(0)  # 默认动作
            continue
        
        # 尝试从infos中获取有效动作
        if i < len(infos) and 'admissible_actions' in infos[i]:
            admissible_actions = infos[i]['admissible_actions']
            if isinstance(admissible_actions, list) and len(admissible_actions) > 0:
                # 过滤掉 "done" 动作
                filtered_actions = [action for action in admissible_actions if action != 'done']
                
                if len(filtered_actions) > 0:
                    # 从过滤后的有效动作中随机选择
                    selected_action_name = np.random.choice(filtered_actions)
                    # 转换为动作索引
                    action_idx = action_name_to_idx.get(selected_action_name, 2)  # 默认为 forward
                    actions.append(action_idx)
                else:
                    # 如果过滤后没有有效动作（只有done），使用默认动作 forward
                    actions.append(2)
            else:
                # 如果没有有效动作信息，使用默认动作 forward
                actions.append(2)
        else:
            # 如果没有有效动作信息，使用默认动作 forward
            actions.append(2)
    
    return actions


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="收集 BabyAI 轨迹数据")
    parser.add_argument("--n_episodes", type=int, default=5, help="要收集的episode数量")
    parser.add_argument("--max_steps", type=int, default=30, help="每个episode的最大步数")
    parser.add_argument("--batch_size", type=int, default=16, help="批次大小（并行环境数量）")
    parser.add_argument("--output_path", type=str, default="babyai_trajectories2.json", help="输出文件路径")
    parser.add_argument("--policy_type", type=str, default="admissible_random", 
                       choices=["random", "admissible_random"], help="策略类型")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--env_name", type=str, default="babyai", 
                       help="BabyAI 环境名称，如果为 'babyai' 且 --auto_select_env，则自动选择环境")
    parser.add_argument("--auto_select_env", action="store_true", 
                       help="是否自动选择环境（当 env_name='babyai' 时）")
    parser.add_argument("--random_env_per_episode", action="store_true",
                       help="是否每条轨迹随机选择不同环境")
    
    args = parser.parse_args()
    
    collect_babyai_trajectories(
        n_episodes=args.n_episodes,
        max_steps_per_episode=args.max_steps,
        batch_size=args.batch_size,
        output_path=args.output_path,
        policy_type=args.policy_type,
        seed=args.seed,
        env_name=args.env_name,
        auto_select_env=args.auto_select_env,
        random_env_per_episode=args.random_env_per_episode,
    )
