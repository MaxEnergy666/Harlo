"""
Credit assignment module for trajectory reward shaping.
"""
from typing import List, Dict, Tuple
import numpy as np


def compute_alignment_reward(
    planner_input: str,
    planner_output: str,
    executor_input: str,
    executor_output: str
) -> float:
    """
    对齐奖励模块：计算Planner和Executor之间的对齐奖励。
    
    输入一对Planner和Executor各自的输入输出文本，输出一个数值作为对齐奖励。
    暂时留空内部实现，返回0。
    
    Args:
        planner_input: Planner的输入文本
        planner_output: Planner的输出文本
        executor_input: Executor的输入文本
        executor_output: Executor的输出文本
        
    Returns:
        对齐奖励值（目前固定返回0）
    """
    # TODO: 实现对齐奖励的计算逻辑
    return 0.0


def assign_credit_by_planner_executor_groups(trajectory: List[Dict]) -> Tuple[List[float], List[Dict]]:
    """
    Assign credit based on planner-executor input and output length differences.
    For each planner-executor pair:
    credit = |len(planner_input) - len(executor_input)| + |len(planner_output) - len(executor_output)|
    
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
            'input_length': len(input_texts),
            'output_length': len(text_actions),
            'input_preview': input_texts[:80] + '...' if len(input_texts) > 80 else input_texts,
            'output_preview': text_actions[:80] + '...' if len(text_actions) > 80 else text_actions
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
    
    # Debug: print groups info
    print(f"[Credit Debug] Total groups: {len(groups)}")
    for g_idx, group in enumerate(groups):
        print(f"[Credit Debug] Group {g_idx}: {len(group)} steps")
        for step_info in group:
            print(f"  - Step {step_info['step']} ({step_info['agent_type']}): input_len={step_info['input_length']}, output_len={step_info['output_length']}")
    
    # Second pass: calculate credits using alignment reward module
    group_credits = {}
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
        
        # Calculate credit using alignment reward module
        if (planner_input_text is not None and planner_output_text is not None and
            executor_input_text is not None and executor_output_text is not None):
            credit = compute_alignment_reward(
                planner_input=planner_input_text,
                planner_output=planner_output_text,
                executor_input=executor_input_text,
                executor_output=executor_output_text
            )
            # 暂时保留原有的长度差异计算用于日志记录
            input_diff = abs(len(planner_input_text) - len(executor_input_text))
            output_diff = abs(len(planner_output_text) - len(executor_output_text))
        else:
            credit = 0.0
            input_diff = 0
            output_diff = 0
        
        group_credits[group_idx] = {
            'credit': credit,
            'input_diff': input_diff,
            'output_diff': output_diff,
            'planner_input_len': len(planner_input_text) if planner_input_text is not None else 0,
            'planner_output_len': len(planner_output_text) if planner_output_text is not None else 0,
            'executor_input_len': len(executor_input_text) if executor_input_text is not None else 0,
            'executor_output_len': len(executor_output_text) if executor_output_text is not None else 0
        }
        
        print(f"[Credit Debug] Group {group_idx} credit: {credit} (input_diff={input_diff}, output_diff={output_diff})")
    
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
            'credit': 0, 'input_diff': 0, 'output_diff': 0,
            'planner_input_len': 0, 'planner_output_len': 0,
            'executor_input_len': 0, 'executor_output_len': 0
        })
        credit = group_credit_info['credit']
        credits.append(credit)
        
        # Get lengths for this step
        input_texts_raw = step_data.get('input_texts', '')
        input_texts = extract_string(input_texts_raw)
        input_length = len(input_texts)
        
        text_actions_raw = step_data.get('text_actions', '')
        text_actions = extract_string(text_actions_raw)
        output_length = len(text_actions)
        
        # Record detailed info for logging
        credit_details.append({
            'step': step_idx,
            'agent_type': agent_type,
            'group': current_group_idx,
            'credit_bonus': credit,
            'input_diff': group_credit_info['input_diff'],
            'output_diff': group_credit_info['output_diff'],
            'input_length': input_length,
            'output_length': output_length,
            'planner_input_len': group_credit_info['planner_input_len'],
            'planner_output_len': group_credit_info['planner_output_len'],
            'executor_input_len': group_credit_info['executor_input_len'],
            'executor_output_len': group_credit_info['executor_output_len']
        })
    
    return credits, credit_details
