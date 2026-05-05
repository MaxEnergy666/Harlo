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

def sciworld_projection(actions: List[str], action_pools: List[List[str]]):
    """
    A function to process the actions for ScienceWorld environment.
    actions: the list of actions to be processed, it is a list of strings.
    action_pools: the list of action pools, each pool is a list of valid actions.
    Expected format:
        <action>action_content</action>
        or
        <plan>action_content</plan>
    """

    valids = [0] * len(actions)

    for i in range(len(actions)):
        original_str = actions[i]  # keep the original string
        actions[i] = actions[i].lower()

        # Try to extract action from either <action> or <plan> tags
        action_found = False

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

        try:
            if start_idx == -1 or end_idx == -1:
                # If we can't find a valid action/plan block, mark as invalid
                actions[i] = actions[i][-30:]
                continue

            # Extract just the content between the tags
            extracted_action = actions[i][start_idx + len(start_tag):end_idx].strip().lower()
            
            actions[i] = extracted_action
            action_found = True

        except:
            actions[i] = actions[i][-30:]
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
