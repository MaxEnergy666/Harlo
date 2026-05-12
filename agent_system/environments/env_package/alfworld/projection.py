# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import List
import re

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

    return actions, valids

def alfworld_projection_state_prediction(actions: List[str], action_pools: List[List[str]]):
    """
    A function to process the actions and validate them against action pools.
    
    Args:
        actions: The list of actions to be processed, each is a string that may contain XML tags.
        action_pools: The list of action pools, each pool contains valid action strings for the corresponding action.
    
    Returns:
        A tuple of (processed_actions, valids) where:
        - processed_actions: List of extracted action strings (lowercased, with XML tags removed)
        - valids: List of 0/1 indicating whether each action is valid (exists in corresponding action_pool)
    """
    valids = [0] * len(actions)
    
    # Ensure action_pools has the same length as actions
    if len(action_pools) != len(actions):
        raise ValueError(f"action_pools length ({len(action_pools)}) must match actions length ({len(actions)})")
    
    for i in range(len(actions)):
        original_str = actions[i]  # keep the original string for checking
        action_str = actions[i].lower()
        
        # Attempt to extract the substring within <action>...</action>
        start_tag = "<action>"
        end_tag = "</action>"
        start_idx = action_str.find(start_tag)
        end_idx = action_str.find(end_tag)
        
        extracted_action = None
        try:
            if start_idx == -1 or end_idx == -1:
                # If we can't find a valid <action>...</action> block, use the whole string
                extracted_action = action_str.strip()
            else:
                # Extract just the content between the tags
                extracted_action = action_str[start_idx + len(start_tag):end_idx].strip()
            
            actions[i] = extracted_action
            
            # Check if the extracted action is in the corresponding action pool
            # Convert action_pools[i] to lowercase for case-insensitive comparison
            valid_actions_lower = [a.lower().strip() for a in action_pools[i]]
            if extracted_action in valid_actions_lower:
                valids[i] = 1
            else:
                valids[i] = 0
                
        except Exception as e:
            # If any error occurs during processing, mark as invalid
            actions[i] = action_str[-30:] if len(action_str) > 30 else action_str
            valids[i] = 0
    return actions, valids

