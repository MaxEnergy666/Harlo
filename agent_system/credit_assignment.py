"""
Credit assignment module for trajectory reward shaping.
"""
from typing import List, Dict, Tuple


def assign_credit_by_planner_executor_groups(trajectory: List[Dict]) -> Tuple[List[float], List[Dict]]:
    """
    Assign credit based on planner-executor groups.
    First group gets +1, second group gets +2, etc.
    
    Args:
        trajectory: List of step data, each containing 'agent_type' field
        
    Returns:
        Tuple of (credit_bonuses, credit_details)
        - credit_bonuses: List of credit bonuses for each step
        - credit_details: List of detailed info for logging
    """
    credits = []
    credit_details = []
    current_group = 0
    prev_agent_type = None
    
    for step_idx, step_data in enumerate(trajectory):
        agent_type = step_data.get('agent_type', 'executor')
        
        # When we see a planner after an executor, start a new group
        if agent_type == 'planner' and prev_agent_type == 'executor':
            current_group += 1
        
        # Assign credit: group 0 -> 1, group 1 -> 2, etc.
        credit = current_group + 1
        credits.append(credit)
        
        # Record detailed info for logging
        credit_details.append({
            'step': step_idx,
            'agent_type': agent_type,
            'group': current_group,
            'credit_bonus': credit,
            'prev_agent_type': prev_agent_type
        })
        
        prev_agent_type = agent_type
    
    return credits, credit_details
