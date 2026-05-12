#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将BabyAI JSON轨迹数据转换为SFT训练格式（parquet文件）

根据逆动力学模型的需求，将收集到的 (s, a, s') 三元组转换为训练格式：
- 输入（prompt）：使用INVERSE_DYNAMICS_PROMPT，包含当前状态s和下一状态s'的JSON
- 输出（response）：动作a
"""

import json
import os
import argparse
import pandas as pd
from typing import List, Dict, Any
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# BabyAI 逆动力学 Prompt 模板
INVERSE_DYNAMICS_PROMPT = """You are an inverse dynamics model for BabyAI environment.

Current state (JSON):

{current_state}

Next state (JSON):

{next_state}

Admissible actions:

- left: Turn 90 degrees counter-clockwise
- right: Turn 90 degrees clockwise
- forward: Move one cell forward
- pickup: Pick up the object in front
- drop: Drop the carried object
- toggle: Interact with object (open/close)

Choose an admissible action that explains this transition. Output only the action:"""


def format_admissible_actions(admissible_actions: List[str]) -> str:
    """
    格式化可用动作列表为字符串
    
    Args:
        admissible_actions: 可用动作列表
        
    Returns:
        格式化后的动作字符串
    """
    if not admissible_actions or len(admissible_actions) == 0:
        return "  (no actions available)"
    
    # 动作描述映射
    action_descriptions = {
        'left': 'Turn 90 degrees counter-clockwise',
        'right': 'Turn 90 degrees clockwise',
        'forward': 'Move one cell forward',
        'pickup': 'Pick up the object in front',
        'drop': 'Drop the carried object',
        'toggle': 'Toggle/interact with the object in front (e.g., open/close door)',
        'done': 'Declare the task as complete',
    }
    
    # 格式化动作列表
    formatted_actions = []
    for action in admissible_actions:
        description = action_descriptions.get(action, '')
        if description:
            formatted_actions.append(f"  - {action}: {description}")
        else:
            formatted_actions.append(f"  - {action}")
    
    return '\n'.join(formatted_actions)


def load_trajectories_from_json(json_path: str) -> List[Dict[str, Any]]:
    """
    从JSON文件加载轨迹数据
    
    Args:
        json_path: JSON文件路径
        
    Returns:
        List[Dict]: 轨迹数据列表，每个元素包含轨迹步骤数据
    """
    logger.info(f"从 {json_path} 加载轨迹数据...")
    
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    all_trajectories = []
    
    # 支持格式：包含trajectory字段的episode列表
    if isinstance(data, list):
        for episode in data:
            if 'trajectory' in episode:
                for traj_step in episode['trajectory']:
                    # 为每个轨迹步骤添加episode信息
                    traj_step['episode_id'] = episode.get('episode_id', 0)
                    all_trajectories.append(traj_step)
            else:
                # 如果没有trajectory字段，直接使用episode作为轨迹步骤
                all_trajectories.append(episode)
    else:
        logger.error(f"不支持的JSON格式: {type(data)}")
        return []
    
    logger.info(f"加载了 {len(all_trajectories)} 条轨迹数据")
    return all_trajectories


def convert_to_sft_format(
    trajectories: List[Dict[str, Any]],
    prompt_template: str = None,
) -> List[Dict[str, Any]]:
    """
    将轨迹数据转换为SFT训练格式
    
    Args:
        trajectories: 轨迹数据列表，每个元素包含：
            - goal: 任务目标
            - current_state_json: 当前状态的JSON（字典）
            - next_state_json: 下一状态的JSON（字典）
            - admissible_actions: 可用动作列表
            - action: 执行的动作
        prompt_template: 可选的prompt模板，如果为None则使用默认模板
        
    Returns:
        List[Dict]: SFT格式的数据集，包含 'prompt' 和 'response' 字段
    """
    if prompt_template is None:
        prompt_template = INVERSE_DYNAMICS_PROMPT
    
    sft_dataset = []
    
    for idx, traj in enumerate(trajectories):
        # 提取状态和动作信息
        current_state_json = traj.get('current_state_json')
        next_state_json = traj.get('next_state_json')
        admissible_actions = traj.get('admissible_actions', [])
        action = traj.get('action', '')
        
        # 跳过无效数据
        if current_state_json is None or next_state_json is None:
            logger.warning(f"跳过无效轨迹 {idx}: current_state_json={current_state_json is not None}, next_state_json={next_state_json is not None}")
            continue
        
        if not action:
            logger.warning(f"跳过无效轨迹 {idx}: 缺少 action 字段")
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
        formatted_actions = format_admissible_actions(admissible_actions)
        
        # 构建prompt和response
        prompt = prompt_template.format(
            current_state=current_state_str,
            next_state=next_state_str,
            admissible_actions=formatted_actions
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
    parser = argparse.ArgumentParser(description="将BabyAI JSON轨迹数据转换为SFT训练格式")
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
        help="可选的prompt模板，使用 {current_state}, {next_state}, {admissible_actions} 作为占位符"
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
    sft_dataset = convert_to_sft_format(trajectories, args.prompt_template)
    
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

