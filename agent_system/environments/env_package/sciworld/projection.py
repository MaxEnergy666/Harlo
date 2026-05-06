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

    valids = [0] * len(actions)

    for i in range(len(actions)):
        original_str = actions[i]  # keep the original string
        actions[i] = actions[i].lower()

        # Attempt to extract the substring within <action>...</action>
        action_start_tag = "<action>"
        action_end_tag = "</action>"
        action_start_idx = actions[i].find(action_start_tag)
        action_end_idx = actions[i].find(action_end_tag)

        # Attempt to extract the substring within <plan>...</plan>
        plan_start_tag = "<plan>"
        plan_end_tag = "</plan>"
        plan_start_idx = actions[i].find(plan_start_tag)
        plan_end_idx = actions[i].find(plan_end_tag)

        try:
            # Check if it's a plan (planner output)
            if plan_start_idx != -1 and plan_end_idx != -1:
                # Extract just the content between the plan tags
                extracted_plan = actions[i][plan_start_idx + len(plan_start_tag):plan_end_idx].strip().lower()
                actions[i] = extracted_plan
                valids[i] = 1
            # Check if it's an action (executor output)
            elif action_start_idx != -1 and action_end_idx != -1:
                # Extract just the content between the action tags
                extracted_action = actions[i][action_start_idx + len(action_start_tag):action_end_idx].strip().lower()
                actions[i] = extracted_action
                valids[i] = 1
            else:
                # If we can't find a valid <action>...</action> or <plan>...</plan> block, mark as invalid
                actions[i] = actions[i][-30:]  # 0 is invalid action for Sokoban
                continue

        except:
            actions[i] = actions[i][-30:]

        # check <think>...</think> (only required for action, not for plan)
        if not (plan_start_idx != -1 and plan_end_idx != -1):
            think_start_idx = original_str.find("<think>")
            think_end_idx = original_str.find("</think>")
            if think_start_idx == -1 or think_end_idx == -1:
                valids[i] = 0

        # check if contains any Chinese characters
        if re.search(r'[\u4e00-\u9fff]', original_str):
            valids[i] = 0

    return actions, valids
