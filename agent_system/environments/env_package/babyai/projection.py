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

"""
BabyAI Action Projection Module

This module handles the conversion from LLM text outputs to BabyAI action indices.

Official BabyAI Action Space (Discrete(7)):
| Num | Name    | Description                              | Usage in GoToRedBallGrey |
|-----|---------|------------------------------------------|--------------------------|
| 0   | left    | Turn 90 degrees counter-clockwise        | Used                     |
| 1   | right   | Turn 90 degrees clockwise                | Used                     |
| 2   | forward | Move forward one cell                    | Used                     |
| 3   | pickup  | Pick up object in front                  | Unused                   |
| 4   | drop    | Drop carried object                      | Unused                   |
| 5   | toggle  | Interact with object (open/close door)   | Unused                   |
| 6   | done    | Declare task complete                    | Unused                   |

Note: In navigation tasks like GoToRedBallGrey, only left (0), right (1), 
and forward (2) are meaningful. The task completes automatically when the 
agent reaches the target object.
"""

from typing import List, Tuple
import re


# Action name to index mapping (official BabyAI/MiniGrid actions)
ACTION_TO_IDX = {
    # Primary action names (official)
    'left': 0,
    'right': 1,
    'forward': 2,
    'pickup': 3,
    'drop': 4,
    'toggle': 5,
    'done': 6,
    
    # Common variations and aliases
    'turn left': 0,
    'turn_left': 0,
    'turnleft': 0,
    'l': 0,
    
    'turn right': 1,
    'turn_right': 1,
    'turnright': 1,
    'r': 1,
    
    'go forward': 2,
    'move forward': 2,
    'move': 2,
    'go': 2,
    'f': 2,
    'fwd': 2,
    
    'pick up': 3,
    'pick': 3,
    'grab': 3,
    'take': 3,
    'p': 3,
    
    'put down': 4,
    'release': 4,
    'd': 4,
    
    'open': 5,
    'close': 5,
    'interact': 5,
    't': 5,
    
    'finish': 6,
    'complete': 6,
    'end': 6,
}

# Index to action name (canonical names)
IDX_TO_ACTION = {
    0: 'left',
    1: 'right',
    2: 'forward',
    3: 'pickup',
    4: 'drop',
    5: 'toggle',
    6: 'done',
}

# Default action when parsing fails
# For navigation tasks, forward (2) is a reasonable default
DEFAULT_ACTION = 2  # forward


def babyai_projection(actions: List[str]) -> Tuple[List[int], List[int]]:
    """
    Process LLM text outputs and extract BabyAI action indices.
    
    Expected LLM output format:
        Direct action strings like: "left", "right", "forward", "pickup", "drop", "toggle", "done"
        Or variations/aliases defined in ACTION_TO_IDX
    
    Args:
        actions: List of raw action strings (no tags, just the action itself)
        
    Returns:
        Tuple of:
            - List of integer action indices (0-6)
            - List of validity flags (1 if valid action found, 0 otherwise)
    """
    action_indices = []
    valids = []
    
    for i, action_str in enumerate(actions):
        original_str = action_str
        action_str_lower = action_str.lower().strip()
        
        valid = 0
        action_idx = DEFAULT_ACTION
        
        try:
            # Clean up the action string (remove quotes and whitespace)
            cleaned_action = action_str_lower.strip().strip('"').strip("'")
            
            # Try exact match first
            if cleaned_action in ACTION_TO_IDX:
                action_idx = ACTION_TO_IDX[cleaned_action]
                valid = 1
            else:
                # Try to find a matching action by checking if action name is contained
                matched = False
                
                # First, try to match primary action names
                for action_name in ['left', 'right', 'forward', 'pickup', 'drop', 'toggle', 'done']:
                    if action_name in cleaned_action:
                        action_idx = ACTION_TO_IDX[action_name]
                        valid = 1
                        matched = True
                        break
                
                # If no match, try aliases
                if not matched:
                    for action_name, idx in ACTION_TO_IDX.items():
                        if action_name in cleaned_action:
                            action_idx = idx
                            valid = 1
                            break
            
            # Check for Chinese characters (usually indicates format issues)
            if re.search(r'[\u4e00-\u9fff]', original_str):
                valid = 0
                
        except Exception:
            # If any error occurs, use default action
            action_idx = DEFAULT_ACTION
            valid = 0
        
        action_indices.append(action_idx)
        valids.append(valid)
    
    return action_indices, valids


def babyai_goto_projection(actions: List[str]) -> Tuple[List[int], List[int]]:
    """
    Process LLM outputs for GoTo-style tasks.
    
    GoTo tasks (like GoToRedBallGrey) only use navigation actions:
    - left (0): Turn left
    - right (1): Turn right
    - forward (2): Move forward
    
    Other actions (pickup, drop, toggle, done) are mapped to forward as fallback.
    
    Args:
        actions: List of raw LLM output strings
        
    Returns:
        Tuple of action indices and validity flags
    """
    action_indices, valids = babyai_projection(actions)
    
    # For GoTo tasks, map non-navigation actions to forward
    for i in range(len(action_indices)):
        if action_indices[i] > 2:  # Actions 3-6 are not used in GoTo
            action_indices[i] = DEFAULT_ACTION  # Default to forward
            # Don't change validity - the format might still be correct
    
    return action_indices, valids


def babyai_projection_with_admissible(
    actions: List[str],
    admissible_actions: List[List[str]]
) -> Tuple[List[int], List[int]]:
    """
    Process LLM outputs with validation against admissible actions.
    
    This variant checks if the extracted action is in the list of currently
    admissible actions for each environment.
    
    Args:
        actions: List of raw LLM output strings
        admissible_actions: List of admissible action lists for each environment
        
    Returns:
        Tuple of action indices and validity flags
    """
    action_indices, valids = babyai_projection(actions)
    
    # Additional validation against admissible actions
    for i, (action_idx, valid) in enumerate(zip(action_indices, valids)):
        if valid and i < len(admissible_actions):
            action_name = IDX_TO_ACTION.get(action_idx, 'forward')
            if action_name not in admissible_actions[i]:
                # Action not admissible, mark as invalid but keep the action
                valids[i] = 0
    
    return action_indices, valids


def get_action_name(action_idx: int) -> str:
    """Convert action index to canonical action name.
    
    Args:
        action_idx: Integer action index (0-6)
        
    Returns:
        Canonical action name string
    """
    return IDX_TO_ACTION.get(action_idx, 'forward')


def get_action_description(action_idx: int) -> str:
    """Get description for an action.
    
    Args:
        action_idx: Integer action index (0-6)
        
    Returns:
        Human-readable action description
    """
    descriptions = {
        0: 'Turn 90 degrees counter-clockwise (left)',
        1: 'Turn 90 degrees clockwise (right)',
        2: 'Move forward one cell',
        3: 'Pick up the object in front',
        4: 'Drop the carried object',
        5: 'Toggle/interact with object (open/close door)',
        6: 'Declare task complete',
    }
    return descriptions.get(action_idx, 'Unknown action')
