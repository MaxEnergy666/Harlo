import re
from typing import List

def alfworld_projection(actions: List[str], action_pools: List[List[str]]):
    """
    An function to process the actions
    actions: the list of actions to be processeed, it is a list of strings.
    action_pools: the list of action pools, each pool is a list of strings.
    """

    valids = [0] * len(actions)

    for i in range(len(actions)):
        original_str = actions[i]  # keep the original string
        actions[i] = actions[i].lower()

        # Attempt to extract the substring within <action>...</action>
        start_tag = "<action>"
        end_tag = "</action>"
        start_idx = actions[i].find(start_tag)
        end_idx = actions[i].find(end_tag)
        try:
            if start_idx == -1 or end_idx == -1:
                # If we can't find a valid <action>...</action> block, mark as invalid
                actions[i] = actions[i][-30:]  # 0 is invalid action for Sokoban
                continue

            # Extract just the content between the tags
            extracted_action = actions[i][start_idx + len(start_tag):end_idx].strip().lower()
            
            actions[i] = extracted_action
            valids[i] = 1

        except:
            actions[i] = actions[i][-30:]

        # check <think>...</think>
        think_start_idx = original_str.find("<think>")
        think_end_idx = original_str.find("</think>")
        if think_start_idx == -1 or think_end_idx == -1:
            valids[i] = 0

        # check if contains any Chinese characters
        if re.search(r'[\u4e00-\u9fff]', original_str):
            valids[i] = 0

    return actions, valids, [], valids


def alfworld_projection_rlvmr(actions: List[str], action_pools: List[List[str]], step_idx=0, step_indices=None):
    """
    Process actions with meta-thinking validation.

    Args:
        actions: List of action strings to process
        action_pools: List of available action pools for each action
        step_idx: Default step index (used if step_indices is None)
        step_indices: Optional list of step indices for each action

    Returns:
        Tuple of (actions_out, valids, plannings, action_available)
    """
    skill_tags = [
        r"<planning>.*?</planning>",
        r"<reflection>.*?</reflection>",
        r"<explore>.*?</explore>",
        r"<monitor>.*?</monitor>"
    ]

    actions_out = []
    valids = []
    plannings = []
    action_available = [False] * len(actions)
    for i, output in enumerate(actions):
        valid = 1
        act_str = ""

        # Get step_idx for this specific action
        current_step_idx = step_indices[i] if step_indices is not None else step_idx

        planning_content = None
        planning_match = re.search(r"<planning>([\s\S]*?)</planning>", output, re.IGNORECASE)
        if planning_match:
            planning_inner = planning_match.group(1).strip()
            planning_content = planning_inner if planning_inner else None
        plannings.append(planning_content)

        # Check for Chinese
        if re.search(r'[\u4e00-\u9fff]', output):
            valid = 0

        # Check ONLY ONE <action>...</action>
        matches = re.findall(r"<action>([\s\S]*?)</action>", output, re.IGNORECASE)
        if len(matches) != 1:
            valid = 0
        else:
            act_candidate = matches[0].strip()
            act_str = act_candidate
            if act_candidate in action_pools[i]:
                action_available[i] = True

        # Check reasoning tags based on step index
        has_planning = "<planning>" in output.lower() and "</planning>" in output.lower()
        has_explore = "<explore>" in output.lower() and "</explore>" in output.lower()
        has_reflection = "<reflection>" in output.lower() and "</reflection>" in output.lower()
        has_monitor = "<monitor>" in output.lower() and "</monitor>" in output.lower()

        if current_step_idx == 0:
            # First step: must have planning, no other reasoning tags
            if not has_planning or has_explore or has_reflection or has_monitor:
                valid = 0
        else:
            # Subsequent steps: no planning/explore/reflection allowed, monitor is optional
            if has_planning or has_explore or has_reflection:
                valid = 0
            # Note: monitor is allowed in subsequent steps, so we don't check for it

        actions_out.append(act_str)
        valids.append(valid)

    return actions_out, valids, plannings, action_available