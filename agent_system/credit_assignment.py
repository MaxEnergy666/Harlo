"""
Credit assignment module for trajectory reward shaping.

使用 PMI 客户端 API 与 PMI 服务通信，避免在训练进程中加载模型。
"""
from typing import List, Dict, Tuple
import numpy as np
import sys
import os
from pathlib import Path

# 添加 thought_align 到路径
sys.path.insert(0, str(Path(__file__).parent.parent / "thought_align"))

from pmi_client import PMIClient, get_pmi_client


# 全局 pMI 客户端实例（延迟初始化）
_pmi_client = None


def get_pmi_client_instance():
    """获取或初始化 pMI 客户端"""
    global _pmi_client
    if _pmi_client is None:
        print("[Credit] Initializing PMI client...")
        _pmi_client = get_pmi_client()
        print("[Credit] PMI client initialized!")
    return _pmi_client


def compute_alignment_reward(
    planner_input: str,
    planner_output: str,
    executor_input: str,
    executor_output: str
) -> float:
    """
    对齐奖励模块：计算Planner和Executor之间的对齐奖励。

    使用 pMI diff 值作为对齐奖励，pMI diff 值 * 0.1 作为最终奖励。
    pMI diff = pMI(z_p_plan, z_e_after_plan) - pMI(z_p_plan, z_e_before_plan)
    注意：pmi_before 固定为 0，所以 pMI diff = pMI(z_p_plan, z_e_after_plan)

    Args:
        planner_input: Planner的输入文本
        planner_output: Planner的输出文本
        executor_input: Executor的输入文本
        executor_output: Executor的输出文本

    Returns:
        对齐奖励值（pMI diff * 0.1）
    """
    try:
        client = get_pmi_client_instance()
        
        result = client.calculate_pmi(
            planner_input=planner_input,
            planner_output=planner_output,
            executor_input=executor_input,
            executor_output=executor_output
        )
        
        if result['success']:
            # 使用 pmi_diff 作为奖励，先对 pmi_after 进行 clip，然后 * 0.2
            pmi_after = result['pmi_after']
            pmi_after_clipped = np.clip(pmi_after, -2.0, 2.0)
            reward = pmi_after_clipped * 0.2

            print(f"[Credit] pMI after: {pmi_after:.6f}, clipped: {pmi_after_clipped:.6f}, Reward: {reward:.6f}")
            
            return reward
        else:
            print(f"[Credit] Failed to compute pMI from server")
            return 0.0
        
    except Exception as e:
        print(f"[Credit] Error computing alignment reward: {e}")
        return 0.0


def assign_credit_by_planner_executor_groups(trajectory: List[Dict]) -> Tuple[List[float], List[Dict]]:
    """
    Assign credit based on planner-executor pMI alignment.
    For each planner-executor pair:
    credit = pMI_diff * 0.1
    where pMI_diff = pMI(z_p_plan, z_e_after_plan) - pMI(z_p_plan, z_e_before_plan)
    Note: pmi_before is fixed to 0, so pMI_diff = pMI(z_p_plan, z_e_after_plan)
    
    Args:
        trajectory: List of step data, containing 'agent_type', 'text_actions', 'input_texts' fields
        
    Returns:
        Tuple of (credit_bonuses, credit_details)
        - credit_bonuses: List of credit bonuses for each step
        - credit_details: List of detailed info for logging
    """
    credits = []
    credit_details = []
    
    # Helper function to extract string from various types
    def extract_string(value):
        if value is None:
            return ''
        if isinstance(value, str):
            return value
        if isinstance(value, np.ndarray):
            # If it's a numpy array, extract the string element
            if value.size == 1:
                return str(value.item())
            else:
                return str(value[0]) if len(value) > 0 else ''
        if isinstance(value, (list, tuple)):
            return str(value[0]) if len(value) > 0 else ''
        return str(value)
    
    # First pass: identify groups and collect input/output texts
    groups = []
    current_group = []
    
    for step_idx, step_data in enumerate(trajectory):
        # Extract agent_type (handle numpy array)
        agent_type_raw = step_data.get('agent_type', 'executor')
        agent_type = extract_string(agent_type_raw)
        
        # Get output action text
        text_actions_raw = step_data.get('text_actions', '')
        text_actions = extract_string(text_actions_raw)
        
        # Get input observation text
        input_texts_raw = step_data.get('input_texts', '')
        input_texts = extract_string(input_texts_raw)
        
        step_info = {
            'step': step_idx,
            'agent_type': agent_type,
            'input_text': input_texts,
            'output_text': text_actions,
        }
        
        # When we see a planner, start a new group
        if agent_type == 'planner':
            if current_group:
                groups.append(current_group)
            current_group = [step_info]
        else:
            current_group.append(step_info)
    
    # Add the last group
    if current_group:
        groups.append(current_group)
    
    
    # Second pass: calculate credits using pMI alignment reward module
    # 收集所有需要计算的数据
    batch_items = []
    group_indices = []
    
    for group_idx, group in enumerate(groups):
        planner_input_text = None
        planner_output_text = None
        executor_input_text = None
        executor_output_text = None
        
        for step_info in group:
            if step_info['agent_type'] == 'planner':
                planner_input_text = step_info['input_text']
                planner_output_text = step_info['output_text']
            else:
                executor_input_text = step_info['input_text']
                executor_output_text = step_info['output_text']
        
        if (planner_input_text is not None and planner_output_text is not None and
            executor_input_text is not None and executor_output_text is not None):
            batch_items.append({
                'planner_input': planner_input_text,
                'planner_output': planner_output_text,
                'executor_input': executor_input_text,
                'executor_output': executor_output_text
            })
            group_indices.append(group_idx)
    
    # 批量计算 pMI
    group_credits = {}
    if batch_items:
        try:
            client = get_pmi_client_instance()
            results = client.batch_calculate_pmi(batch_items)
            
            for idx, group_idx in enumerate(group_indices):
                result = results[idx]
                if result.get('success'):
                    pmi_after = result['pmi_after']
                    pmi_before = result['pmi_before']
                    # 对 pmi_after 进行 clip，然后 * 0.2
                    pmi_after_clipped = np.clip(pmi_after, -2.0, 2.0)
                    credit = pmi_after_clipped * 0.2
                    pmi_diff = pmi_after_clipped  # 用于记录
                else:
                    pmi_after = 0.0
                    pmi_before = 0.0
                    pmi_diff = 0.0
                    credit = 0.0

                group_credits[group_idx] = {
                    'credit': credit,
                    'pmi_after': pmi_after,
                    'pmi_before': pmi_before,
                    'pmi_diff': pmi_diff,
                }

                print(f"[Credit Debug] Group {group_idx} credit: {credit:.6f} (pmi_after={pmi_after:.6f}, clipped={pmi_after_clipped:.6f})")
        except Exception as e:
            print(f"[Credit] Error in batch calculation: {e}")
            # 回退到逐个计算
            for group_idx in group_indices:
                group_credits[group_idx] = {
                    'credit': 0.0,
                    'pmi_after': 0.0,
                    'pmi_before': 0.0,
                    'pmi_diff': 0.0,
                }
    
    # Third pass: assign credits to each step
    current_group_idx = -1
    for step_idx, step_data in enumerate(trajectory):
        agent_type_raw = step_data.get('agent_type', 'executor')
        agent_type = extract_string(agent_type_raw)
        
        # Track group index
        if agent_type == 'planner':
            current_group_idx += 1
        
        # Get credit for this group
        group_credit_info = group_credits.get(current_group_idx, {
            'credit': 0, 'pmi_after': 0, 'pmi_before': 0, 'pmi_diff': 0,
        })
        credit = group_credit_info['credit']
        credits.append(credit)
        
        # Record detailed info for logging
        credit_details.append({
            'step': step_idx,
            'agent_type': agent_type,
            'group': current_group_idx,
            'credit_bonus': credit,
            'pmi_after': group_credit_info['pmi_after'],
            'pmi_before': group_credit_info['pmi_before'],
            'pmi_diff': group_credit_info['pmi_diff'],
        })
    
    return credits, credit_details
