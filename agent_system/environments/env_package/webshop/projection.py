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

from typing import List, Set
import re
import json

# Valid state fields for planner output (as defined in webshop_plan_exec.py prompts)
VALID_STATE_FIELDS: Set[str] = {
    'query', 'page_number', 'selected_item', 'page_type',
    'option_color', 'option_size', 'option_material', 'option_style',
    'option_extra_1_value', 'option_extra_2_value'
}

# Valid page_type values
VALID_PAGE_TYPES: Set[str] = {'search', 'results', 'item', 'description', 'features', 'reviews', 'done'}


def validate_planner_output(content: str) -> bool:
    """
    Validate planner output for plan-exec environment.
    Checks:
    1. Content must be valid JSON
    2. Must contain exactly one top-level field
    3. The field must be in VALID_STATE_FIELDS
    4. If page_type, value must be in VALID_PAGE_TYPES
    """
    try:
        # Try to parse as JSON
        data = json.loads(content)

        # Must be a dictionary
        if not isinstance(data, dict):
            return False

        # Must have exactly one top-level field
        if len(data) != 1:
            return False

        # Get the field name
        field_name = list(data.keys())[0]

        # Field must be in valid state fields
        if field_name not in VALID_STATE_FIELDS:
            return False

        # If page_type, validate the value
        if field_name == 'page_type':
            if data[field_name] not in VALID_PAGE_TYPES:
                return False

        return True

    except json.JSONDecodeError:
        return False
    except Exception:
        return False


def webshop_projection(actions: List[str]):
    """
    A function to process the actions.
    actions: the list of actions to be processed, it is a list of strings.
    Expected format:
        <action>action_content</action>
        or
        <plan>action_content</plan>

    For plan-exec environment:
    - <plan> tag content must be valid JSON with exactly one valid state field
    - <action> tag content is treated as executor output (action text)
    """

    valids = [0] * len(actions)

    for i in range(len(actions)):
        original_str = actions[i]  # keep the original string
        actions[i] = actions[i].lower()

        # Try to extract action from either <action> or <plan> tags
        action_found = False
        is_plan = False

        # Check for <action> tags first
        start_tag = "<action>"
        end_tag = "</action>"
        start_idx = actions[i].find(start_tag)
        end_idx = actions[i].find(end_tag)

        # If <action> tags not found, try <plan> tags
        if start_idx == -1 or end_idx == -1:
            start_tag = "<plan>"
            end_tag = "</plan>"
            start_idx = actions[i].find(start_tag)
            end_idx = actions[i].find(end_tag)
            is_plan = True

        try:
            if start_idx == -1 or end_idx == -1:
                # If we can't find a valid action/plan block, mark as invalid
                actions[i] = actions[i][-20:]
                continue

            # Extract just the content between the tags
            extracted_content = actions[i][start_idx + len(start_tag):end_idx].strip()

            # For <plan> tags, validate the content as planner output
            if is_plan:
                if not validate_planner_output(extracted_content):
                    # Invalid planner output
                    actions[i] = actions[i][-20:]
                    action_found = False
                else:
                    actions[i] = extracted_content
                    action_found = True
            else:
                # For <action> tags, just extract the action text
                actions[i] = extracted_content.lower()
                action_found = True

        except:
            # randomly choose an action from the action list if illegal
            actions[i] = actions[i][-20:]
            action_found = False

        # Mark as valid only if action tags were found and no content after closing tag
        if action_found:
            # Check if there's any content after the closing tag
            content_after_end = original_str[end_idx + len(end_tag):].strip()
            if content_after_end:
                # Invalid if there's content after </action> or </plan>
                valids[i] = 0
            else:
                valids[i] = 1
        else:
            valids[i] = 0

        # check if contains any Chinese characters
        if re.search(r'[\u4e00-\u9fff]', original_str):
            valids[i] = 0

    return actions, valids