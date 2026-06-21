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
        
        # Extract action if present
        extracted_action = None
        if start_idx != -1 and end_idx != -1:
            try:
                extracted_action = original_str[start_idx + len(start_tag):end_idx].strip()
                if available_actions is not None:
                    env_available_actions = available_actions[i]
                    if extracted_action in env_available_actions:
                        action_available[i] = True
            except:
                pass
        
        # Always append to processed_actions (use extracted action or last 20 chars)
        if extracted_action:
            processed_actions.append(extracted_action)
        else:
            processed_actions.append(original_str[-20:])
        
        # Set initial valid flag
        valids[i] = 1
        
        # Validate based on meta_think mode
        if meta_think:
            has_planning = "<planning>" in original_str and "</planning>" in original_str
            has_action = "<action>" in original_str and "</action>" in original_str

            # Check if there is any content after </action>
            end_tag_pos = original_str.find("</action>")
            has_content_after_action = False
            if end_tag_pos != -1:
                content_after = original_str[end_tag_pos + len("</action>"):].strip()
                if content_after:
                    has_content_after_action = True

            # Check if there is any content after </planning>
            planning_end_pos = original_str.find("</planning>")
            has_content_after_planning = False
            if planning_end_pos != -1:
                content_after = original_str[planning_end_pos + len("</planning>"):].strip()
                if content_after:
                    has_content_after_planning = True

            if current_step_idx == 0:
                # First step: must have planning only, no action tag, no content after </planning>
                if not has_planning or has_action or has_content_after_planning:
                    valids[i] = 0
            else:
                # Subsequent steps: only action tag allowed, no content after </action>
                if has_planning or has_content_after_action:
                    valids[i] = 0
        else:
            think_start_idx = original_str.find("<think>")
            think_end_idx = original_str.find("</think>")
            if think_start_idx == -1 or think_end_idx == -1:
                valids[i] = 0
        if re.search(r'[\u4e00-\u9fff]', original_str):
            valids[i] = 0

    return processed_actions, valids, action_available
