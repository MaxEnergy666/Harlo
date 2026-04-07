"""
Credit assignment module for trajectory reward shaping.
"""
from typing import List, Dict, Tuple
import numpy as np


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
    
    # First pass: identify groups and collect input/output lengths
    groups = []
    current_group = []
    
    for step_idx, step_data in enumerate(trajectory):
        # Extract agent_type (handle numpy array)
        agent_type_raw = step_data.get('agent_type', 'executor')
        agent_type = extract_string(agent_type_raw)
        
        # Get output action text
        text_actions_raw = step_data.get('text_actions', '')
        text_actions = extract_string(text_actions_raw)
        output_length = len(text_actions)
        
        # Get input observation text
        input_texts_raw = step_data.get('input_texts', '')
        input_texts = extract_string(input_texts_raw)
        input_length = len(input_texts)
        
        step_info = {
            'step': step_idx,
            'agent_type': agent_type,
            'input_length': input_length,
            'output_length': output_length,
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
    
    # Second pass: calculate credits based on input and output length differences
    group_credits = {}
    for group_idx, group in enumerate(groups):
        planner_input_len = None
        planner_output_len = None
        executor_input_len = None
        executor_output_len = None
        
        for step_info in group:
            if step_info['agent_type'] == 'planner':
                planner_input_len = step_info['input_length']
                planner_output_len = step_info['output_length']
            else:
                executor_input_len = step_info['input_length']
                executor_output_len = step_info['output_length']
        
        # Calculate credit as sum of input and output length differences
        input_diff = abs(planner_input_len - executor_input_len) if planner_input_len is not None and executor_input_len is not None else 0
        output_diff = abs(planner_output_len - executor_output_len) if planner_output_len is not None and executor_output_len is not None else 0
        credit = input_diff + output_diff
        
        group_credits[group_idx] = {
            'credit': credit,
            'input_diff': input_diff,
            'output_diff': output_diff,
            'planner_input_len': planner_input_len if planner_input_len is not None else 0,
            'planner_output_len': planner_output_len if planner_output_len is not None else 0,
            'executor_input_len': executor_input_len if executor_input_len is not None else 0,
            'executor_output_len': executor_output_len if executor_output_len is not None else 0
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
