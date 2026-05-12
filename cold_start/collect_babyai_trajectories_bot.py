#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用 BabyAIBot 策略收集 BabyAI 轨迹数据的脚本

参考 test_baby_ai_bot.py 的简单直接方式，使用 BabyAIBot 专家策略收集高质量轨迹数据。

轨迹数据格式（每个步骤）：
- goal: 任务目标描述（mission）
- current_state_json: 当前状态的 JSON，包含：
  * agent_state: 智能体状态（位置、朝向、携带物品）
  * front_cell: 前方格子信息
  * visible_objects: 可见对象列表
- next_state_json: 下一状态的 JSON（格式同上）
- admissible_actions: 可用动作列表
- action: 执行的动作（BabyAIBot 建议的动作）
"""

import os
import sys
import json
import copy
import numpy as np
import time
import signal
from typing import List, Dict, Any, Optional
import logging
from tqdm import tqdm
from pathlib import Path


class TimeoutError(Exception):
    """超时异常"""
    pass


def timeout_handler(signum, frame):
    """超时信号处理函数"""
    raise TimeoutError("操作超时")

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def collect_babyai_trajectories_with_bot(
    n_episodes: int = 10,
    max_steps_per_episode: int = 240,
    output_path: str = "babyai_trajectories_bot.json",
    seed: int = 42,
    env_name: str = "BabyAI-GoToRedBallGrey-v0",
    auto_select_env: bool = False,
    random_env_per_episode: bool = False,
):
    """
    使用 BabyAIBot 策略收集 BabyAI 轨迹数据
    
    参考 test_baby_ai_bot.py 的实现方式，简单直接地使用 bot 收集轨迹。
    
    Args:
        n_episodes: 要收集的episode数量
        max_steps_per_episode: 每个episode的最大步数
        output_path: 输出文件路径
        seed: 随机种子
        env_name: BabyAI 环境名称，如果为 "babyai" 且 auto_select_env=True，则自动选择环境
        auto_select_env: 是否自动选择环境（当 env_name="babyai" 时）
        random_env_per_episode: 是否每条轨迹随机选择不同环境
    """
    logger.info("=" * 80)
    logger.info("开始使用 BabyAIBot 策略收集 BabyAI 轨迹数据")
    logger.info(f"Episodes: {n_episodes}, Max Steps: {max_steps_per_episode}")
    logger.info(f"Environment: {env_name}, Auto-select: {auto_select_env}, Random env per episode: {random_env_per_episode}")
    logger.info("=" * 80)
    
    # 设置项目根目录路径
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    
    # 导入必要的模块
    try:
        import gymnasium as gym
        
    except ImportError:
        logger.error("请先安装 babyai 和 gymnasium: pip install babyai gymnasium")
        raise
    
    # 导入 BabyAIBot（参考测试文件的方式）
    sys.path.insert(0, str(project_root / "agent_system" / "environments" / "env_package" / "babyai" / "Minigrid"))
    from minigrid.utils.baby_ai_bot import BabyAIBot, DisappearedBoxError
    
    # 导入 BabyAIWorker 用于获取 JSON 状态
    from agent_system.environments.env_package.babyai.envs import BabyAIWorker
    
    # 获取环境列表（总是需要，用于验证和选择）
    from agent_system.environments.env_package.babyai import BABYAI_ENV_LIST
    env_list = BABYAI_ENV_LIST
    
    # 如果 env_name 是 "babyai"，需要启用自动选择或使用默认环境
    if env_name.lower() == "babyai":
        if not auto_select_env and not random_env_per_episode:
            # 如果没有启用自动选择，使用默认环境
            env_name = "BabyAI-GoToRedBallGrey-v0"
            logger.info(f"env_name 为 'babyai' 但未启用自动选择，使用默认环境: {env_name}")
        else:
            # 启用自动选择
            auto_select_env = True
            logger.info(f"env_name 为 'babyai'，启用自动选择环境，共有 {len(env_list)} 个可用环境")
    
    # 如果启用随机环境选择，创建随机数生成器
    if random_env_per_episode or auto_select_env:
        rng = np.random.RandomState(seed)
        logger.info(f"已启用环境选择，共有 {len(env_list)} 个可用环境")
    
    # 动作对象到名称的映射
    def get_action_name(action, actions):
        """将动作对象转换为动作名称"""
        if action == actions.left:
            return 'left'
        elif action == actions.right:
            return 'right'
        elif action == actions.forward:
            return 'forward'
        elif action == actions.pickup:
            return 'pickup'
        elif action == actions.drop:
            return 'drop'
        elif action == actions.toggle:
            return 'toggle'
        elif action == actions.done:
            return 'done'
        else:
            return 'unknown'
    
    # 存储所有轨迹数据
    all_trajectories = []
    success_count = 0
    error_count = 0
    timeout_count = 0
    timeout_seconds = 20  # 每条轨迹最大收集时间（秒）
    
    logger.info(f"开始收集轨迹，共 {n_episodes} 个episodes...")
    logger.info(f"超时设置: 每条轨迹超过 {timeout_seconds} 秒将跳过")
    
    for episode_idx in tqdm(range(n_episodes), desc="收集轨迹"):
        # 记录轨迹开始时间
        episode_start_time = time.time()
        env = None
        try:
            # 选择环境
            if random_env_per_episode:
                selected_env = rng.choice(env_list)
            elif auto_select_env:
                env_idx = (seed + episode_idx) % len(env_list)
                selected_env = env_list[env_idx]
            else:
                selected_env = env_name
                # 验证环境名称是否有效
                if selected_env not in env_list:
                    logger.warning(f"环境名称 '{selected_env}' 不在已知列表中，尝试直接创建...")
            
            # 创建环境（参考测试文件的方式）
            env = gym.make(selected_env)
            
            # 创建 BabyAIWorker 用于获取 JSON 状态
            worker = BabyAIWorker(
                env_name=selected_env,
                seed=seed + episode_idx,
                render_mode='text',
                max_steps=max_steps_per_episode
            )
            worker.env = env  # 使用我们创建的环境
            
            # 重置环境
            obs, info = env.reset(seed=seed + episode_idx)
            worker._decode_observation(obs)
            worker.mission = obs.get('mission', '')
            
            # 创建专家 bot（参考测试文件的方式）
            expert = BabyAIBot(env)
            
            # 初始化轨迹
            trajectory = []
            last_action = None
            terminated = False
            
            # 获取初始状态
            current_state_json_all = worker._get_json_observation()
            """
                        "agent_state": {
                "pos": [x, y],
                "facing": "north" | "south" | "west" | "east",
                "item_carry": null | "color type"
            },
            "front_cell": {
                "type": null | "wall" | "object_name"
            },
            """
            current_state_json = {
                "agent_state": current_state_json_all.get("agent_state",{}), 
                "front_cell": current_state_json_all.get("front_cell",{})
            }

            goal = obs.get('mission', 'Complete the task.')
            admissible_actions = ['left', 'right', 'forward', 'pickup', 'drop', 'toggle', 'done']
            
            # 轨迹收集循环（参考测试文件的方式）
            for step in range(max_steps_per_episode):
                # 检查是否超时（在循环开始时检查）
                elapsed_time = time.time() - episode_start_time
                if elapsed_time > timeout_seconds:
                    timeout_count += 1
                    logger.warning(f"Episode {episode_idx}: 收集时间超过 {timeout_seconds} 秒 ({elapsed_time:.2f}秒)，跳过此轨迹")
                    trajectory = []  # 清空轨迹，不保存
                    break
                
                if terminated:
                    break
                
                # 使用 bot 获取建议的动作（参考测试文件的方式）
                try:
                    # 在执行 replan 前再次检查超时
                    elapsed_time = time.time() - episode_start_time
                    if elapsed_time > timeout_seconds:
                        timeout_count += 1
                        logger.warning(f"Episode {episode_idx}: 在 replan 前检测到超时 ({elapsed_time:.2f}秒)，跳过此轨迹")
                        trajectory = []
                        break
                    
                    # 设置单步超时（使用信号量，但只在 Unix 系统上有效）
                    if hasattr(signal, 'SIGALRM'):
                        signal.signal(signal.SIGALRM, timeout_handler)
                        remaining_time = int(timeout_seconds - elapsed_time)
                        if remaining_time > 0:
                            signal.alarm(min(remaining_time, 5))  # 最多5秒
                    
                    try:
                        action = expert.replan(last_action)
                    finally:
                        if hasattr(signal, 'SIGALRM'):
                            signal.alarm(0)  # 取消警报
                    
                    # 在执行 step 前再次检查超时
                    elapsed_time = time.time() - episode_start_time
                    if elapsed_time > timeout_seconds:
                        timeout_count += 1
                        logger.warning(f"Episode {episode_idx}: 在 step 前检测到超时 ({elapsed_time:.2f}秒)，跳过此轨迹")
                        trajectory = []
                        break
                except TimeoutError:
                    timeout_count += 1
                    logger.warning(f"Episode {episode_idx}, Step {step}: replan 操作超时，跳过此轨迹")
                    trajectory = []
                    break
                except DisappearedBoxError as e:
                    logger.debug(f"Episode {episode_idx}, Step {step}: 盒子被打开，任务无法完成")
                    break
                except Exception as e:
                    logger.debug(f"Episode {episode_idx}, Step {step}: Bot replan 出错: {e}")
                    break
                
                # 获取动作名称
                actions = env.unwrapped.actions
                action_name = get_action_name(action, actions)
                
                # 执行动作（参考测试文件的方式：直接传入 action 对象）
                try:
                    # 再次检查超时
                    elapsed_time = time.time() - episode_start_time
                    if elapsed_time > timeout_seconds:
                        timeout_count += 1
                        logger.warning(f"Episode {episode_idx}: 在 step 执行前检测到超时 ({elapsed_time:.2f}秒)，跳过此轨迹")
                        trajectory = []
                        break
                    
                    # 设置 step 超时
                    if hasattr(signal, 'SIGALRM'):
                        signal.signal(signal.SIGALRM, timeout_handler)
                        remaining_time = int(timeout_seconds - elapsed_time)
                        if remaining_time > 0:
                            signal.alarm(min(remaining_time, 5))  # 最多5秒
                    
                    try:
                        obs, reward, terminated, truncated, info = env.step(action)
                        done = terminated or truncated
                    finally:
                        if hasattr(signal, 'SIGALRM'):
                            signal.alarm(0)  # 取消警报
                except TimeoutError:
                    timeout_count += 1
                    logger.warning(f"Episode {episode_idx}, Step {step}: env.step 操作超时，跳过此轨迹")
                    trajectory = []
                    break
                except Exception as e:
                    logger.warning(f"Episode {episode_idx}, Step {step}: env.step 出错: {e}")
                    break
                
                # 更新 worker 状态
                worker._decode_observation(obs)
                
                # 获取下一状态
                next_state_json_all = worker._get_json_observation()
                next_state_json = {
                    "agent_state": next_state_json_all.get("agent_state",{}), 
                    "front_cell": next_state_json_all.get("front_cell",{})
                }

                
                # 添加到轨迹
                trajectory.append({
                    'goal': goal,
                    'current_state_json': copy.deepcopy(current_state_json),
                    'next_state_json': copy.deepcopy(next_state_json),
                    'admissible_actions': admissible_actions,
                    'action': action_name,
                })
                
                # 更新状态
                current_state_json = next_state_json
                last_action = action
                
                # 如果任务完成，记录成功
                if terminated and reward > 0:
                    success_count += 1
            
            # 保存轨迹
            if len(trajectory) > 0:
                trajectory_data = {
                    'episode_id': episode_idx,
                    'episode_length': len(trajectory),
                    'success': terminated and reward > 0 if terminated else False,
                    'trajectory': trajectory,
                }
                if random_env_per_episode or auto_select_env:
                    trajectory_data['env_name'] = selected_env
                all_trajectories.append(trajectory_data)
            
            # 关闭环境
            if env is not None:
                try:
                    env.close()
                except:
                    pass
            
        except TimeoutError:
            timeout_count += 1
            logger.warning(f"Episode {episode_idx}: 整体超时，跳过此轨迹")
            if env is not None:
                try:
                    env.close()
                except:
                    pass
            continue
        except Exception as e:
            error_count += 1
            logger.error(f"Episode {episode_idx} 收集失败: {e}", exc_info=True)
            if env is not None:
                try:
                    env.close()
                except:
                    pass
            continue
    
    # 保存轨迹数据
    logger.info(f"保存轨迹数据到 {output_path}...")
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_trajectories, f, ensure_ascii=False, indent=2)
    
    logger.info("=" * 80)
    logger.info(f"轨迹收集完成！")
    logger.info(f"共收集 {len(all_trajectories)} 个episodes")
    logger.info(f"成功完成: {success_count} 个episodes")
    logger.info(f"失败: {error_count} 个episodes")
    logger.info(f"超时跳过: {timeout_count} 个episodes")
    logger.info(f"总步数: {sum(len(t['trajectory']) for t in all_trajectories)} 个 (s, a, s') 三元组")
    logger.info(f"数据已保存到: {output_path}")
    
    # 打印统计信息
    if len(all_trajectories) > 0:
        avg_length = np.mean([len(t['trajectory']) for t in all_trajectories])
        logger.info(f"平均episode长度: {avg_length:.2f}")
        
        # 如果使用随机环境，打印环境分布统计
        if random_env_per_episode or auto_select_env:
            env_counts = {}
            for traj in all_trajectories:
                env_name = traj.get('env_name', 'unknown')
                env_counts[env_name] = env_counts.get(env_name, 0) + 1
            logger.info(f"环境分布统计: {env_counts}")
    
    return all_trajectories


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="使用 BabyAIBot 策略收集 BabyAI 轨迹数据")
    parser.add_argument("--n_episodes", type=int, default=1000, help="要收集的episode数量")
    parser.add_argument("--max_steps", type=int, default=240, help="每个episode的最大步数")
    parser.add_argument("--output_path", type=str, default="babyai_trajectories_bot_without.json", help="输出文件路径")
    parser.add_argument("--seed", type=int, default=5, help="随机种子")
    parser.add_argument("--env_name", type=str, default="babyai", 
                       help="BabyAI 环境名称，如果为 'babyai' 且 --auto_select_env，则自动选择环境")
    parser.add_argument("--auto_select_env", action="store_true", 
                       help="是否自动选择环境（当 env_name='babyai' 时）")
    parser.add_argument("--random_env_per_episode", action="store_true",
                       help="是否每条轨迹随机选择不同环境")
    
    args = parser.parse_args()
    
    collect_babyai_trajectories_with_bot(
        n_episodes=args.n_episodes,
        max_steps_per_episode=args.max_steps,
        output_path=args.output_path,
        seed=args.seed,
        env_name=args.env_name,
        auto_select_env=args.auto_select_env,
        random_env_per_episode=args.random_env_per_episode,
    )
