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

# --------------------- ALFWorld --------------------- #
ALFWORLD_TEMPLATE_NO_HIS = """
You are an expert agent operating in the ALFRED Embodied Environment.
Your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

ALFWORLD_TEMPLATE = """
You are an expert agent operating in the ALFRED Embodied Environment. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

# predict next state
# --------------------- ALFWorld --------------------- #
ALFWORLD_TEMPLATE_STATE_NO_HIS = """
You are an expert agent in the ALFWorld environment. 
Given the current state: {current_observation} and the task goal: {task_description}, predict the most reasonable Immediate Next State (s').

=============== WORLD RULES ===============

1. Navigation/Search: If an object is needed but its location is unknown, s' should arrive at a new plausible receptacle and find it (avoid repeating recently checked places).

2. Access: If you are at the correct container but it is closed, s' should reflect that the container is now open.

3. Possession: If you are at the location of a needed object but are not holding it, s' should reflect that you are now holding it.

4. Placement: If you are holding an object and the goal requires it somewhere, s' should reflect that the object is now at the target location.

5. State Change: If the goal requires modifying an object (heated, cleaned, cut, etc.), s' should reflect that the object's state is updated.

6. Minimal Progress: s' should reflect the smallest meaningful step toward the goal, not a large jump.

=============== INSTRUCTIONS ===============
You should first reason step-by-step about the gap of current situation and the task goaland apply the rules above to determine the most reasonable next state.. This reasoning process MUST be enclosed within <thinking> </thinking> tags. 
Once you've finished your reasoning, you should predict the next state based on the <next_state> </next_state> tags."""

ALFWORLD_TEMPLATE_STATE = """
You are an expert agent in the ALFWorld environment.  Your task is to: {task_description}.
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}.
You are now at step {current_step} and your current observation is: {current_observation}. Given the current state and the task goal, predict the most reasonable Immediate Next State (s').

=============== WORLD RULES ===============

1. Navigation/Search: If an object is needed but its location is unknown, s' should arrive at a new plausible receptacle and find it (avoid repeating recently checked places).

2. Access: If you are at the correct container but it is closed, s' should reflect that the container is now open.

3. Possession: If you are at the location of a needed object but are not holding it, s' should reflect that you are now holding it.

4. Placement: If you are holding an object and the goal requires it somewhere, s' should reflect that the object is now at the target location.

5. State Change: If the goal requires modifying an object (heated, cleaned, cut, etc.), s' should reflect that the object's state is updated.

6. Minimal Progress: s' should reflect the smallest meaningful step toward the goal, not a large jump.

=============== INSTRUCTIONS ===============
You should first reason step-by-step about the gap of current situation and the task goaland apply the rules above to determine the most reasonable next state.. This reasoning process MUST be enclosed within <thinking> </thinking> tags.
Once you've finished your reasoning, you should predict the next state based on the <next_state> </next_state> tags."""

# 逆动力学prompt    
INVERSE_DYNAMICS_TEMPLATE = """
You are an agent in ALF World environment. Your task is to: {task}
Current state:

{current_state}

Available actions (you can only choose from these):

{available_actions}

Next state:

{next_state}

Based on the current state, available actions, and the next state, what action was taken to transition from the current state to the next state? You must choose one of the available actions.Directly output the chosen action and nothing else"""

############## 第二种版本预测下一状态prompt ###############
# Prompt - 预测期望的下一状态

WORLD_MODEL_PROMPT = """
You are a one-step state-space planner for the ALFWorld environment.

Given the current environment state (JSON), propose ONE plausible next state that could result from executing
a single primitive action, and that moves the agent closer to eventually completing the task.

Hard constraints:

1) One-step reachability: The proposed next state must be reachable from the current state by EXACTLY ONE admissible primitive action.
2) Minimal change:
   In a single step, ONLY ONE of the following JSON fields may change:
   - current_position:
     Update current_position.location_name to move to a reachable location.
   - item_in_hand:
     item_in_hand.item_name may change ONLY to an item that already exists
     in items_in_locations of the current state. 
   - items_in_locations:
     Update items_in_locations for ONLY ONE location to reflect discovery or interaction.

Current state (JSON):
{current_state}

Task:
{task_description}

Output the proposed next state in JSON only.
"""

# 逆动力学Prompt - 根据状态转换选择动作（优化：更简洁）
INVERSE_DYNAMICS_PROMPT = """
You are an inverse dynamics model for ALFWorld.

Current state (JSON):
{current_state}

Next state (JSON):
{next_state}

Admissible actions:
{admissible_actions}

Choose an admissible action that explains this transition. Output only the action:
"""




SYSTEM_PROMPT = """
State field meanings:

- target_item:
  The task target. This field is fixed and MUST NOT be changed.

- reachable_locations:
  Locations the agent can move to. This field is fixed and MUST NOT be changed.

- current_position:
  The receptacle the agent is currently at.
  Change ONLY when performing a move action.

- item_in_hand:
  The object currently held by the agent, if any.
  Change ONLY when picking up or putting down an object.

- items_in_locations:
  Observed contents of locations after examination.
  Update ONLY when examining or opening ONE location.
  Do NOT add items that were not explicitly observed.
"""

# 最新的长prompt

GLOBAL_PROMPT = """
You are a goal-conditioned next-state proposer for the ALFWorld environment.  
Your role is to predict the next environment state that moves the task closer to completion, given the current state and the task goal. The proposed next state must be reachable by exactly one valid action. 

Task guide:

1. Locations may only change to entries in reachable_locations.
2. Closed containers must be opened before interaction.
3. The task target must be found and held in hand before placement or interaction. 
4. Placement or interaction requires being at the target container or required tool. 

"""

PREDICT_STATE_TASK_PROMPT = """

The current task goal is: {task_goal}.
The locations you can reach are: {reachable_locations}.
You are at step {step_id}.
The history of the last two step is: {action_history}.
The discover items in visited locations are: {items_in_locations}.

The current state is: {current_state}.
Prediction the next state. You may propose a next state corresponding to exactly one of the following transition types:
1. Modify `current_position.location_name` to a reachable location.
2. Modify `current_position.status` to "open" or "close" when interacting with a container at the current location.
3. Modify `item_in_hand.item_name` by taking an object at the current location or putting down the currently held object.
4. Modify `item_in_hand.status` when interacting with an object using a required tool. 
   - clean → requires being at a sinkbasin
   - cool  → requires being at a fridge
   - heat  → requires being at a microwave

Output format (STRICT):
1. Include a short reasoning within <thinking></thinking> tags，briefly justify the predicted state based on the task goal and the current state.
2. Within <answer></answer> tags, output ONLY a JSON object containing the single modified field. For example, {{"current_position":{{"location_name":"shelf 6","status":null}}}}
3. Do NOT include unchanged fields. Do NOT output anything outside these tags.
"""

EXAMPLE = """


Here is an example of the next state prediction:

The task goal is Put the vase in the safe. The locations you can currently reach are: drawer 2, shelf 5, drawer 1, a shelf 6, safe 1.

Round 1:

{{
  "current_position": {{ "location_name": null, "status": null }},
  "visible_item_in_current_location": [],
  "item_in_hand": {{ "item_name": null, "status": null }}
}}

<thinking>The goal is to put the vase into the safe. The vase has not been found yet. To locate it, the agent should move to a unvisited reachable location. Shelf 6 is selected as the next location to search.</thinking>
<answer>
 {{"current_position":{{"location_name":"shelf 6","status":null}}}}
</answer>

Round 2:

{{
  "current_position": {{ "location_name": "shelf 6", "status": null }},
  "visible_item_in_current_location": ["vase 2"],
  "item_in_hand": {{ "item_name": null, "status": null }}
}}

<thinking>The goal is to put the vase into the safe. The target vase has been found and is not yet held in hand. My hand is empty, so the vase can be picked up.</thinking>
<answer>
 {{"item_in_hand":{{"item_name":"vase 2","status":null}}}}
</answer>

Round 3：
the current state:
{{
  "current_position": {{ "location_name": "shelf 6", "status": null }},
  "visible_item_in_current_location": [],
  "item_in_hand": {{ "item_name": "vase 2", "status": null }}
}}

<thinking>The goal is to put the vase into the safe. The vase is already held in hand. To place it, the agent must go to the safe..</thinking>
<answer>
{{"current_position":{{"location_name":"safe 1","status":"closed"}}}}
</answer>

Round 4:

the current state is:
{{
  "current_position": {{ "location_name": "safe 1", "status": "closed" }},
  "visible_item_in_current_location": [],
  "item_in_hand": {{ "item_name": "vase 2", "status": null }}
}}

<thinking> The goal is to put the vase into the safe. The vase is held, but the safe is closed. The safe must be opened before placing the vase inside.</thinking>
<answer>
 {{"current_position":{{"location_name":"safe 1","status":"open"}}}}
</answer>

Round 5:
{{
  "current_position": {{ "location_name": "safe 1", "status": "open" }},
  "visible_item_in_current_location": ["keychain 3"],
  "item_in_hand": {{ "item_name": "vase 2", "status": null }}
}}

<thinking> The goal is to put the vase into the safe.  The safe is open and I am holding the vase. Putting it into the safe completes the goal, so my hand should become empty after placement.</thinking>
<answer>
 {{"item_in_hand":{{"item_name":null,"status":null}}}}
</answer>

You win !
"""

LONG_PREDICT_STATE_PROMPT_WITH_EXAMPLE = GLOBAL_PROMPT  + PREDICT_STATE_TASK_PROMPT