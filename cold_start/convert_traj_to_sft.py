#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将JSON轨迹数据转换为SFT训练格式（parquet文件）

根据算法1，将收集到的 (s, a, s') 三元组转换为逆动力学模型的训练格式：
- 输入（prompt）：任务目标、当前状态 s 和下一状态 s' 的拼接
- 输出（response）：动作 a

新的数据格式支持：
- goal: 任务目标
- current_state_json: 当前状态的 current_state JSON（字典格式）
- next_state_json: 下一状态的 current_state JSON（字典格式）
- admissible_actions: 可用动作列表
"""

import json
import os
import argparse
import pandas as pd
from typing import List, Dict, Any
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_trajectories_from_json(json_path: str) -> List[Dict[str, Any]]:
    """
    从JSON文件加载轨迹数据
    
    Args:
        json_path: JSON文件路径
        
    Returns:
        List[Dict]: 轨迹数据列表，每个元素包含任务信息和轨迹数据
    """
    logger.info(f"从 {json_path} 加载轨迹数据...")
    
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    all_trajectories = []
    
    # 支持多种格式：
    # 1. 直接是轨迹列表
    # 2. 包含trajectory字段的episode列表（新格式：包含 goal, current_state_json, next_state_json, admissible_actions）
    # 3. 包含steps字段的episode列表（alfworld_random_trajectories格式）
    if isinstance(data, list):
        if len(data) > 0 and 'steps' in data[0]:
            # 格式3：包含steps字段的episode列表（alfworld格式）
            for episode in data:
                # 提取任务描述（去掉后面的admissible actions说明）
                raw_task = episode.get('task', '')
                task = raw_task.split('\n')[0].strip() if raw_task else ''
                
                for step in episode['steps']:
                    # 字段名映射：anchor -> state_anchor, next_anchor -> next_state_anchor
                    step['task'] = task
                    step['state_anchor'] = step.get('anchor', '')
                    step['next_state_anchor'] = step.get('next_anchor', '')
                    step['admissible_actions'] = step.get('admissible_commands', [])
                    # action 字段保持不变，会在 convert_to_sft_format() 中作为 response
                    all_trajectories.append(step)
        elif len(data) > 0 and 'trajectory' in data[0]:
            # 格式2：包含trajectory字段的episode列表
            for episode in data:
                task = episode.get('task', '')
                if 'trajectory' in episode:
                    for traj_step in episode['trajectory']:
                        # 为每个轨迹步骤添加任务信息
                        traj_step['task'] = task
                        traj_step['episode_id'] = episode.get('episode_id', 0)
                        all_trajectories.append(traj_step)
        else:
            # 格式1：直接是轨迹列表
            all_trajectories = data
    
    logger.info(f"加载了 {len(all_trajectories)} 条轨迹数据")
    return all_trajectories


def convert_to_sft_format(
    trajectories: List[Dict[str, Any]],
    prompt_template: str = None,
    task: str = None,
) -> List[Dict[str, Any]]:
    """
    将轨迹数据转换为SFT训练格式
    
    Args:
        trajectories: 轨迹数据列表，每个元素包含：
            - goal: 任务目标
            - current_state_json: 当前状态的 current_state JSON（字典）
            - next_state_json: 下一状态的 current_state JSON（字典）
            - admissible_actions: 可用动作列表
        prompt_template: 可选的prompt模板，如果为None则使用默认模板
        task: 任务描述（如果为None，会尝试从轨迹数据中提取）
        
    Returns:
        List[Dict]: SFT格式的数据集，包含 'prompt' 和 'response' 字段
    """
    if prompt_template is None:
        # 默认模板：ALF World逆动力学模型格式
        prompt_template = """The current task goal is: {goal}

Current state (JSON):
{current_state}

Next state (JSON):
{next_state}

Admissible actions:
{available_actions}

Choose an admissible action that explains this transition. Output only the action:"""
    
    sft_dataset = []
    
    for idx, traj in enumerate(trajectories):
        # 优先使用新格式：current_state_json 和 next_state_json（字典格式）
        current_state_json = traj.get('current_state_json')
        next_state_json = traj.get('next_state_json')
        
        # 兼容旧格式：如果没有新格式，尝试使用旧格式
        if current_state_json is None:
            # 尝试从 state_anchor 或 state 字段获取（旧格式）
            state_anchor = traj.get('state_anchor', '')
            if not state_anchor:
                state_anchor = traj.get('state', '')
            # 将字符串转换为字典（如果可能）
            if state_anchor:
                try:
                    current_state_json = json.loads(state_anchor) if isinstance(state_anchor, str) else state_anchor
                except:
                    # 如果无法解析，使用空字典
                    current_state_json = {}
        
        if next_state_json is None:
            # 尝试从 next_state_anchor 或 next_state 字段获取（旧格式）
            next_state_anchor = traj.get('next_state_anchor', '')
            if not next_state_anchor:
                next_state_anchor = traj.get('next_state', '')
            # 将字符串转换为字典（如果可能）
            if next_state_anchor:
                try:
                    next_state_json = json.loads(next_state_anchor) if isinstance(next_state_anchor, str) else next_state_anchor
                except:
                    # 如果无法解析，使用空字典
                    next_state_json = {}
        
        # 提取任务目标（优先使用 goal 字段）
        goal = traj.get('goal', '')
        if not goal:
            # 兼容旧格式：使用 task 字段
            goal = task or traj.get('task', '')
        
        # 提取admissible_actions
        admissible_actions = traj.get('admissible_actions', [])
        if not admissible_actions:
            admissible_actions = []
        
        # 提取动作
        # 注意：新格式可能不包含 action 字段，需要检查
        action = traj.get('action', '')
        
        # 跳过无效数据
        if current_state_json is None or next_state_json is None:
            logger.warning(f"跳过无效轨迹 {idx}: current_state_json={current_state_json is not None}, next_state_json={next_state_json is not None}")
            continue
        
        # 如果没有 action 字段，尝试从 admissible_actions 中推断（使用第一个动作作为占位符）
        # 注意：这只是一个临时解决方案，实际应该从数据中获取真实的动作
        if not action:
            if isinstance(admissible_actions, list) and len(admissible_actions) > 0:
                # 使用第一个可用动作作为占位符（实际应该保存真实的动作）
                action = admissible_actions[0]
                logger.warning(f"轨迹 {idx} 缺少 action 字段，使用第一个 admissible_action 作为占位符: {action}")
            else:
                logger.warning(f"跳过无效轨迹 {idx}: 缺少 action 字段且没有 admissible_actions")
                continue
        
        # 将 JSON 字典格式化为字符串（缩进2个空格）
        if isinstance(current_state_json, dict):
            current_state_str = json.dumps(current_state_json, indent=2, ensure_ascii=False)
        else:
            current_state_str = str(current_state_json)
        
        if isinstance(next_state_json, dict):
            next_state_str = json.dumps(next_state_json, indent=2, ensure_ascii=False)
        else:
            next_state_str = str(next_state_json)
        
        # 格式化可用动作列表
        if isinstance(admissible_actions, list) and len(admissible_actions) > 0:
            # 格式化为列表形式：每行一个动作，前面加 "  - "
            formatted_actions = '\n'.join([f'  - {act}' for act in admissible_actions])
        elif isinstance(admissible_actions, str):
            # 如果是字符串，直接使用
            formatted_actions = admissible_actions
        else:
            formatted_actions = '  (no actions available)'
        
        # 构建prompt和response
        prompt = prompt_template.format(
            goal=goal,
            current_state=current_state_str,
            available_actions=formatted_actions,
            next_state=next_state_str
        )
        response = action
        
        sft_dataset.append({
            'prompt': prompt,
            'response': response,
            'episode_id': traj.get('episode_id', idx),
            'step': traj.get('step', 0),
        })
    
    logger.info(f"转换完成：{len(sft_dataset)} 条有效数据（共 {len(trajectories)} 条原始轨迹）")
    return sft_dataset


def save_to_parquet(
    sft_dataset: List[Dict[str, Any]],
    output_path: str,
    split_train_val: bool = True,
    val_ratio: float = 0.1,
) -> Dict[str, str]:
    """
    将SFT数据集保存为parquet格式
    
    Args:
        sft_dataset: SFT格式的数据集
        output_path: 输出文件路径（可以是目录或文件路径）
        split_train_val: 是否分割训练集和验证集
        val_ratio: 验证集比例
        
    Returns:
        Dict[str, str]: 包含输出文件路径的字典
    """
    df = pd.DataFrame(sft_dataset)
    
    # 确保输出目录存在
    if os.path.isdir(output_path) or output_path.endswith('/'):
        os.makedirs(output_path, exist_ok=True)
        train_path = os.path.join(output_path, 'train.parquet')
        val_path = os.path.join(output_path, 'val.parquet')
    else:
        # 如果是文件路径，根据是否分割来决定
        base_dir = os.path.dirname(output_path)
        if base_dir:
            os.makedirs(base_dir, exist_ok=True)
        
        if split_train_val:
            base_name = os.path.splitext(output_path)[0]
            train_path = f"{base_name}_train.parquet"
            val_path = f"{base_name}_val.parquet"
        else:
            train_path = output_path
            val_path = None
    
    if split_train_val and len(df) > 1:
        # 随机分割训练集和验证集
        df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)
        n_val = int(len(df_shuffled) * val_ratio)
        
        df_train = df_shuffled.iloc[n_val:]
        df_val = df_shuffled.iloc[:n_val]
        
        df_train.to_parquet(train_path, index=False)
        df_val.to_parquet(val_path, index=False)
        
        logger.info(f"训练集已保存到: {train_path} ({len(df_train)} 条)")
        logger.info(f"验证集已保存到: {val_path} ({len(df_val)} 条)")
        
        return {'train': train_path, 'val': val_path}
    else:
        # 只保存训练集
        df.to_parquet(train_path, index=False)
        logger.info(f"数据集已保存到: {train_path} ({len(df)} 条)")
        
        return {'train': train_path}


def main():
    parser = argparse.ArgumentParser(description="将JSON轨迹数据转换为SFT训练格式")
    parser.add_argument(
        "--input_json",
        type=str,
        required=True,
        help="输入的JSON轨迹文件路径"
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="输出parquet文件路径（可以是目录或文件路径）"
    )
    parser.add_argument(
        "--prompt_template",
        type=str,
        default=None,
        help="可选的prompt模板，使用 {goal}, {current_state}, {next_state}, {available_actions} 作为占位符"
    )
    parser.add_argument(
        "--no_split",
        action="store_true",
        help="不分割训练集和验证集"
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.1,
        help="验证集比例（默认0.1）"
    )
    
    args = parser.parse_args()
    
    # 加载轨迹数据
    trajectories = load_trajectories_from_json(args.input_json)
    
    if len(trajectories) == 0:
        logger.error("未加载到任何轨迹数据，请检查JSON文件格式")
        return
    
    # 转换为SFT格式
    # 尝试从第一个轨迹中提取任务描述（新格式使用 goal 字段，旧格式使用 task 字段）
    task = None
    if len(trajectories) > 0:
        task = trajectories[0].get('goal', '') or trajectories[0].get('task', '')
    
    sft_dataset = convert_to_sft_format(trajectories, args.prompt_template, task=task)
    
    if len(sft_dataset) == 0:
        logger.error("转换后没有有效数据，请检查轨迹数据格式")
        return
    
    # 保存为parquet
    output_files = save_to_parquet(
        sft_dataset,
        args.output_path,
        split_train_val=not args.no_split,
        val_ratio=args.val_ratio,
    )
    
    logger.info("=" * 80)
    logger.info("转换完成！")
    logger.info(f"输入文件: {args.input_json}")
    logger.info(f"输出文件: {output_files}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()

