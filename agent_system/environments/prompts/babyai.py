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
BabyAI Environment Prompts

BabyAI is a platform for studying language-grounded instruction following.
The agent navigates a gridworld and must complete tasks described in natural language.

Official BabyAI Specifications:
- Action Space: Discrete(7)
- Observation Space: Dict('direction': Discrete(4), 'image': Box(0,255,(7,7,3),uint8), 'mission': str)
- Reward Range: (0, 1) - Success: 1 - 0.9 * (step_count / max_steps), Failure: 0
- Grid Encoding: (OBJECT_IDX, COLOR_IDX, STATE) where STATE: 0=open, 1=closed, 2=locked

Action Space (Discrete(7)):
| Num | Name    | Description                                    |
|-----|---------|------------------------------------------------|
| 0   | left    | Turn 90 degrees counter-clockwise              |
| 1   | right   | Turn 90 degrees clockwise                      |
| 2   | forward | Move one cell forward in facing direction      |
| 3   | pickup  | Pick up the object in the cell ahead           |
| 4   | drop    | Drop carried object in the cell ahead          |
| 5   | toggle  | Interact with object (open/close door, etc.)   |
| 6   | done    | Declare task complete                          |

Direction Encoding:
| Value | Direction | Description        |
|-------|-----------|-------------------|
| 0     | East      | Facing right (+x) |
| 1     | South     | Facing down (+y)  |
| 2     | West      | Facing left (-x)  |
| 3     | North     | Facing up (-y)    |
"""

# =============================================================================
# BabyAI Text Mode Templates
# =============================================================================

BABYAI_TEMPLATE_NO_HIS = """
You are an expert agent operating in a BabyAI gridworld environment.

{current_observation}

Available actions:
- left: Turn 90 degrees counter-clockwise
- right: Turn 90 degrees clockwise
- forward: Move one cell forward in your facing direction
- pickup: Pick up the object directly in front of you
- drop: Drop what you're carrying in front of you
- toggle: Interact with the object in front (open/close door)
- done: Declare the task as complete

Instructions:
1. Reason step-by-step about the current situation within <think> </think> tags.
2. Choose exactly ONE action and present it within <action> </action> tags.

Example:
<think>I need to go to the red ball. It is right in front of me 2 steps away. I should move forward.</think>
<action>forward</action>
"""

BABYAI_TEMPLATE = """
You are an expert agent operating in a BabyAI gridworld environment.

Prior to this step, you have taken {step_count} step(s). Recent history (last {history_length} steps):
{action_history}

Current step: {current_step}
{current_observation}

Available actions:
- left: Turn 90 degrees counter-clockwise
- right: Turn 90 degrees clockwise
- forward: Move one cell forward in your facing direction
- pickup: Pick up the object directly in front of you
- drop: Drop what you're carrying in front of you
- toggle: Interact with the object in front (open/close door)
- done: Declare the task as complete

Instructions:
1. Reason step-by-step about your current situation and previous actions within <think> </think> tags.
2. Choose exactly ONE action and present it within <action> </action> tags.

Example:
<think>Based on my previous actions, I have been navigating towards the target. It is now to my left. I should turn left first.</think>
<action>left</action>
"""

# =============================================================================
# BabyAI Visual Mode Templates
# =============================================================================

BABYAI_VISUAL_TEMPLATE_NO_HIS = """
You are an expert agent operating in a BabyAI gridworld environment.
The image shows your current 7x7 partial view of the gridworld.
Your mission is: {mission}

Visual Guide:
- You (the agent) are at the center-bottom of the view, looking upward
- Objects are color-coded: red, green, blue, purple, yellow, grey
- Doors can be open, closed, or locked

Available actions:
- left: Turn 90 degrees counter-clockwise
- right: Turn 90 degrees clockwise
- forward: Move one cell forward
- pickup: Pick up the object in front
- drop: Drop the carried object
- toggle: Interact with object (open/close)
- done: Declare task complete

Instructions:
1. Analyze the image and reason step-by-step within <think> </think> tags.
2. Choose exactly ONE action and present it within <action> </action> tags.
"""

BABYAI_VISUAL_TEMPLATE = """
You are an expert agent operating in a BabyAI gridworld environment.
The image shows your current 7x7 partial view of the gridworld.
Your mission is: {mission}

Prior steps taken: {step_count}. Recent actions (last {history_length}):
{action_history}

Current step: {current_step}

Visual Guide:
- You (the agent) are at the center-bottom of the view, looking upward
- Objects are color-coded: red, green, blue, purple, yellow, grey

Available actions:
- left: Turn 90 degrees counter-clockwise
- right: Turn 90 degrees clockwise
- forward: Move one cell forward
- pickup: Pick up the object in front
- drop: Drop the carried object
- toggle: Interact with object (open/close)
- done: Declare task complete

Instructions:
1. Analyze the image and your action history within <think> </think> tags.
2. Choose exactly ONE action and present it within <action> </action> tags.
"""

# =============================================================================
# BabyAI GoTo Task Specific Templates
# For navigation-only tasks like GoToRedBallGrey where only left, right, forward are used
# =============================================================================

BABYAI_GOTO_TEMPLATE_NO_HIS = """
You are an expert agent in a BabyAI navigation task.

{current_observation}

Available navigation actions:
- left: Turn 90 degrees counter-clockwise
- right: Turn 90 degrees clockwise
- forward: Move one cell forward in your facing direction

Note: This is a "GoTo" task. You need to navigate to the target object. The task completes automatically when you reach the target.

Instructions:
1. Think about your position relative to the target within <think> </think> tags.
2. Choose ONE action (left, right, or forward) within <action> </action> tags.

Example:
<think>The red ball is 2 steps in front and 1 step to my right. I should turn right first to face it, then move forward.</think>
<action>right</action>
"""

BABYAI_GOTO_TEMPLATE = """
You are an expert agent in a BabyAI navigation task.

Prior steps taken: {step_count}. Recent history (last {history_length} steps):
{action_history}

Current step: {current_step}
{current_observation}

Available navigation actions:
- left: Turn 90 degrees counter-clockwise
- right: Turn 90 degrees clockwise
- forward: Move one cell forward in your facing direction

Note: The task completes automatically when you reach the target object.

Instructions:
1. Think about your position, previous actions, and plan within <think> </think> tags.
2. Choose ONE action (left, right, or forward) within <action> </action> tags.
"""

# =============================================================================
# BabyAI Pickup Task Specific Templates
# =============================================================================

BABYAI_PICKUP_TEMPLATE_NO_HIS = """
You are an expert agent in a BabyAI pickup task.

{current_observation}

Available actions:
- left: Turn 90 degrees counter-clockwise
- right: Turn 90 degrees clockwise
- forward: Move one cell forward in your facing direction
- pickup: Pick up the object directly in front of you

Note: Navigate to the target object and use 'pickup' when you are directly facing it (1 step away).

Instructions:
1. Think about your position and what you need to do within <think> </think> tags.
2. Choose ONE action within <action> </action> tags.
"""

BABYAI_PICKUP_TEMPLATE = """
You are an expert agent in a BabyAI pickup task.

Prior steps taken: {step_count}. Recent history (last {history_length} steps):
{action_history}

Current step: {current_step}
{current_observation}

Available actions:
- left: Turn 90 degrees counter-clockwise
- right: Turn 90 degrees clockwise
- forward: Move one cell forward
- pickup: Pick up the object directly in front of you

Note: Navigate to the target object and use 'pickup' when you are directly facing it (1 step away).

Instructions:
1. Think about your position and previous actions within <think> </think> tags.
2. Choose ONE action within <action> </action> tags.
"""

# =============================================================================
# BabyAI Door/Unlock Task Specific Templates
# =============================================================================

BABYAI_DOOR_TEMPLATE_NO_HIS = """
You are an expert agent in a BabyAI door/unlock task.

{current_observation}

Available actions:
- left: Turn 90 degrees counter-clockwise
- right: Turn 90 degrees clockwise
- forward: Move one cell forward
- pickup: Pick up an object (e.g., key) directly in front
- drop: Drop the carried object
- toggle: Open/close a door, or unlock with matching key

Tips:
- Closed doors need to be toggled (opened) before you can pass through
- Locked doors require a key of the same color
- Pick up the key, navigate to the locked door, then toggle to unlock

Instructions:
1. Think step-by-step within <think> </think> tags.
2. Choose ONE action within <action> </action> tags.
"""

BABYAI_DOOR_TEMPLATE = """
You are an expert agent in a BabyAI door/unlock task.

Prior steps taken: {step_count}. Recent history (last {history_length} steps):
{action_history}

Current step: {current_step}
{current_observation}

Available actions:
- left: Turn 90 degrees counter-clockwise
- right: Turn 90 degrees clockwise
- forward: Move one cell forward
- pickup: Pick up an object (e.g., key) directly in front
- drop: Drop the carried object
- toggle: Open/close a door, or unlock with matching key

Instructions:
1. Think step-by-step within <think> </think> tags.
2. Choose ONE action within <action> </action> tags.
"""

# =============================================================================
# BabyAI Simplified Template
# =============================================================================

BABYAI_SIMPLE_TEMPLATE = """
{current_observation}

Actions: left (turn left), right (turn right), forward (move forward), pickup, drop, toggle, done

Think in <think></think>, then output action in <action></action>.
"""

# =============================================================================
# Direction and Position Guide
# =============================================================================

BABYAI_DIRECTION_GUIDE = """
Direction Guide:
- East (0): Facing right (+x direction)
- South (1): Facing down (+y direction)
- West (2): Facing left (-x direction)
- North (3): Facing up (-y direction)

Turning:
- 'left' rotates counter-clockwise: East→North→West→South→East
- 'right' rotates clockwise: East→South→West→North→East

Position Description:
- "right in front of you X steps away": Object is directly ahead
- "X steps in front and Y steps to your right": Object is ahead and to the right
- "X steps in front and Y steps to your left": Object is ahead and to the left
"""


# =====================================================================
# Prompt 1: Next State Proposer
# =====================================================================
# NEXT_STATE_PROPOSER_PROMPT = """You are a goal-conditioned next-state proposer for the BabyAI environment.
# Your role is to predict the next agent state that moves the task closer to completion, given the current state and the task goal.
# The proposed next state MUST be reachable by exactly ONE valid BabyAI action.

# The current task goal is: {task_goal}.

# You are at step {step_id}. The history of the last two steps is: {action_history}.

# The current state is: {current_state}. Predict the next state. You may propose a next state corresponding to exactly one of the following transition types:

# 1. Modify `agent_state.pos`
#    - The agent may move forward by ONE cell only.
#    - The movement direction MUST match `agent_state.facing`.
#    - Moving forward is allowed ONLY if the front cell is:
#      - empty (null), OR
#      - an OPEN door.
#    - If the agent is not facing the desired direction, it MUST change `agent_state.facing` first.
# 2. Modify `agent_state.facing`
#    - Allowed facing directions are: `up`, `down`, `left`, `right`.
#    - Turning changes the agent's field of view and may reveal previously unseen objects.
#    - Turning does NOT change the agent's position.
# 3. Modify `agent_state.item_carry`
#    - The agent can carry AT MOST ONE object at a time.
#    - A transition from `null` to a non-null value is ONLY valid if:
#        - the agent is not currently carrying any object, AND the target object is located in the front cell.
#    - A transition from a non-null value to `null` is ONLY valid if:
#      - the agent is currently carrying an object.

# ### IMPORTANT CONSTRAINTS

# - You MUST modify ONLY ONE field in the next state.
# - You MUST NOT combine multiple transitions in a single step.
# - You MUST respect the physical constraints of the BabyAI environment.
# - You MUST NOT move forward through a locked or closed door.

# ### Output Format (STRICT)

# 1. Include a short reasoning within `<thinking></thinking>` tags.

# 2. Within `<answer></answer>` tags, output ONLY a JSON object containing the single modified field.

#    for example:

#    <answer>
#    {{"agent_state":{{"item_carry":"grey key 1"}}}}
#    </answer>

# 3. Do NOT include unchanged fields.

# 4. Do NOT output anything outside these tags."""

# =====================================================================
# Prompt 1: Next State Proposer
# =====================================================================
NEXT_STATE_PROPOSER_PROMPT = """You are a goal-conditioned next-state proposer for the BabyAI environment.

Your role is to predict the next environment state that moves the task closer to completion, given the current state and the task goal. The proposed next state must be reachable by exactly one available action. 

Task guide:

1. Coordinate system: origin at top-left.
   north = up, south = down, west = left, east = right.

2. Available atomic actions: forward, left, right, pick up, drop, toggle.

The current task goal is: {task_goal}.
You are at step {step_id}. The history of the last two steps is: {action_history}.
The current state is: {current_state}. 

Predict the next state. You may propose a next state corresponding to exactly one of the following transition types:

1. Modify `agent_state.pos` to current_position
   - The agent may move forward by ONE cell only.
   - The movement direction MUST match `agent_state.facing`.
   - Position update MUST follow the coordinate system.
2. Modify `agent_state.facing`
   - Allowed facing directions are: `north`, `south`, `west`, `east`.
   - Facing changes by exactly a 90-degree rotation.
3. Modify `agent_state.item_carry`
   - The agent can carry AT MOST ONE object at a time.
   - You can change null to a non-null and non-null to null.
4. Modify `front_cell.status`
   - This transition is ONLY valid when `front_cell.type` contains "door".
   - Allowed status values are: "open"

Output format (STRICT):

1. Include a short reasoning within <thinking></thinking> tags，briefly justify the predicted state based on the task goal and the current state.

2. Within <answer></answer> tags, output ONLY a JSON object containing the single modified field. for example:  

   <answer>
   {{"agent_state":{{"item_carry":"grey key"}}}}
   </answer>

3. Do NOT include unchanged fields. Do NOT output anything outside these tags.
   
"""


# =====================================================================
# Prompt 2: Inverse Dynamics Model
# =====================================================================
INVERSE_DYNAMICS_PROMPT = """You are an inverse dynamics model for BabyAI environment.

Current state (JSON):

{current_state}

Next state (JSON):

{next_state}

Admissible actions:

- left: Turn 90 degrees counter-clockwise
- right: Turn 90 degrees clockwise
- forward: Move one cell forward
- pickup: Pick up the object in front
- drop: Drop the carried object
- toggle: Interact with object (open/close)

Choose an admissible action that explains this transition. Output only the action:"""