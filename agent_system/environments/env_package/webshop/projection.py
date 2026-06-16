from typing import List
import re

def webshop_projection(actions: List[str], available_actions=None, meta_think=False, step_idx=0, step_indices=None):
    valids = [0] * len(actions)
    action_available = [False] * len(actions)
    processed_actions = []

    for i in range(len(actions)):
        original_str = actions[i]
        # Get step_idx for this specific action
        current_step_idx = step_indices[i] if step_indices is not None else step_idx
        
        start_tag = "<action>"
        end_tag = "</action>"
        start_idx = original_str.find(start_tag)
        end_idx = original_str.find(end_tag)
        try:
            if start_idx == -1 or end_idx == -1:
                processed_actions.append(original_str[-20:])
                continue
            extracted_action = original_str[start_idx + len(start_tag):end_idx].strip()
            processed_actions.append(extracted_action)
            valids[i] = 1
            if available_actions is not None:
                env_available_actions = available_actions[i]
                if extracted_action in env_available_actions:
                    action_available[i] = True
        except:
            processed_actions.append(original_str[-20:])
        if meta_think:
            has_planning = "<planning>" in original_str and "</planning>" in original_str
            has_explore = "<explore>" in original_str and "</explore>" in original_str
            has_reflection = "<reflection>" in original_str and "</reflection>" in original_str
            has_monitor = "<monitor>" in original_str and "</monitor>" in original_str
            if current_step_idx == 0:
                # First step: must have planning, no other reasoning tags
                if not has_planning or has_explore or has_reflection or has_monitor:
                    valids[i] = 0
            else:
                # Subsequent steps: no planning/explore/reflection allowed, monitor is optional
                if has_planning or has_explore or has_reflection:
                    valids[i] = 0
        else:
            think_start_idx = original_str.find("<think>")
            think_end_idx = original_str.find("</think>")
            if think_start_idx == -1 or think_end_idx == -1:
                valids[i] = 0
        if re.search(r'[\u4e00-\u9fff]', original_str):
            valids[i] = 0

    return processed_actions, valids, action_available
