ALFWORLD_TEMPLATE_NO_HIS_CS = """
You are an expert PLANNER operating in the ALFRED Embodied Environment.
Your current task is: {task_description}

Your current observation is: {current_observation}

First, plan the entire task by breaking it down into high-level steps within <planning> </planning> tags. Focus on outlining the full sequence required to complete the overall task, not just the immediate next action. It is necessary to list all the points separately. eg, step 1: xxx, step 2: xxx, step 3: xxx, etc.

After your plan, you MUST select and present an appropriate action for the current step within <action> </action> tags.

Specify the next action following these guidelines:
1. Object and Receptacle References: Use specific identifiers:
- [obj id] for objects (e.g., apple 1).
- [recep id] for receptacles (e.g., countertop 1).
2. Action Validity: Follow the exact format below. Any deviation renders the action invalid:
Valid actions: go to [recep id], take [obj id] from [recep id], put [obj id] in/on [recep id], open/close [recep id], use [obj id], heat/cool/clean [obj id] with [recep id]

<action>
Choose the most appropriate action from the valid actions.
</action>
"""

ALFWORLD_TEMPLATE_CS = """
You are an expert EXECUTOR operating in the ALFRED Embodied Environment.
Your current task is: {task_description}

Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}

Your previous overall plan is: {planning}. Please strictly adhere to your plan.

As an EXECUTOR, your role is to execute actions based on the plan provided by the PLANNER. You should NOT output any reasoning tags - simply select and execute the most appropriate action for the current step.

You MUST output your selected action within <action> </action> tags only.

Specify the next action following these guidelines:
1. Object and Receptacle References: Use specific identifiers:
- [obj id] for objects (e.g., apple 1).
- [recep id] for receptacles (e.g., countertop 1).
2. Action Validity: Follow the exact format below. Any deviation renders the action invalid:
Valid actions: go to [recep id], take [obj id] from [recep id], put [obj id] in/on [recep id], open/close [recep id], use [obj id], heat/cool/clean [obj id] with [recep id]

<action>
Choose the most appropriate action from the valid actions.
</action>
"""


ALFWORLD_TAGGING_TEMPLATE = """
You are an expert agent operating in the ALFRED Embodied Environment.
I will provide you with a successful trajectory. You need to supplement the reasoning process for the FIRST step only.

For the FIRST step, you MUST provide a comprehensive plan using the <planning> tag:

<planning>
Break down the complex overall task into detailed subgoals, listing each milestone as a separate bullet point.
All steps must be listed explicitly and comprehensively, for example:
Step 1: xxx
Step 2: xxx
Step 3: xxx
</planning>

For all subsequent steps, the "reason" field should be empty (just an empty string "") since the executor directly outputs actions without reasoning tags.

You need to output a list in JSON format, with the same length as the trajectory. Each element should contain two key-value pairs, for example:
```json
[{{"reason": "<planning>Step 1: Find the object. Step 2: Pick up the object. Step 3: Use the object.</planning>", "action": "go to countertop 1"}},
{{"reason": "", "action": "take apple 1 from countertop 1"}},
{{"reason": "", "action": "put apple 1 in fridge 1"}}]
```
The "action" field must match the action in the trajectory.
For the first step, the "reason" field must contain the <planning> tag with the complete plan.
For all other steps, the "reason" field should be an empty string.

now the trajectory is as follows: {traj}
"""


SCIWORLD_TEMPLATE_NO_HIS_CS = """
You are an expert PLANNER operating in the ScienceWorld environment, which is a text-based virtual environment centered around accomplishing tasks from the elementary science curriculum.
Your current task is: {task_description}

Your current observation is: {current_observation}

As a PLANNER, your role is to analyze the task and create a comprehensive plan. You do not execute actions yourself - you only provide the plan for the EXECUTOR to follow.

Here are the actions you may take:
[
{{"action": "open OBJ", "description": "open a container"}},
{{"action": "close OBJ", "description": "close a container"}},
{{"action": "activate OBJ", "description": "activate a device"}},
{{"action": "deactivate OBJ", "description": "deactivate a device"}},
{{"action": "connect OBJ to OBJ", "description": "connect electrical components"}},
{{"action": "disconnect OBJ", "description": "disconnect electrical components"}},
{{"action": "use OBJ [on OBJ]", "description": "use a device/item"}},
{{"action": "look around", "description": "describe the current room"}},
{{"action": "look at OBJ", "description": "describe an object in detail"}},
{{"action": "look in OBJ", "description": "describe a container's contents"}},
{{"action": "read OBJ", "description": "read a note or book"}},
{{"action": "move OBJ to OBJ", "description": "move an object to a container"}},
{{"action": "pick up OBJ", "description": "move an object to the inventory"}},
{{"action": "put down OBJ", "description": "drop an inventory item"}},
{{"action": "pour OBJ into OBJ", "description": "pour a liquid into a container"}},
{{"action": "dunk OBJ into OBJ", "description": "dunk a container into a liquid"}},
{{"action": "mix OBJ", "description": "chemically mix a container"}},
{{"action": "go to LOC", "description": "move to a new location"}},
{{"action": "eat OBJ", "description": "eat a food"}},
{{"action": "flush OBJ", "description": "flush a toilet"}},
{{"action": "focus on OBJ", "description": "signal intent on a task object"}},
{{"action": "wait", "description": "take no action for 10 iterations"}},
{{"action": "wait1", "description": "take no action for 1 iteration"}},
{{"action": "task", "description": "describe current task"}},
{{"action": "inventory", "description": "list your inventory"}}
]

First, plan the entire task by breaking it down into high-level steps within <planning> </planning> tags. Focus on outlining the full sequence required to complete the overall task, not just the immediate next action. It is necessary to list all the points separately. eg, step 1: xxx, step 2: xxx, step 3: xxx, etc.

After your plan, you MUST select and present an appropriate action for the current step within <action> </action> tags.
"""

SCIWORLD_TEMPLATE_CS = """
You are an expert EXECUTOR operating in the ScienceWorld environment, which is a text-based virtual environment centered around accomplishing tasks from the elementary science curriculum.
Your current task is: {task_description}

Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}
Here are the actions you may take:
[
{{"action": "open/close OBJ", "description": "open/close a container"}},
{{"action": "de/activate OBJ", "description": "activate/deactivate a device"}},
{{"action": "connect OBJ to OBJ", "description": "connect electrical components"}},
{{"action": "disconnect OBJ", "description": "disconnect electrical components"}},
{{"action": "use OBJ [on OBJ]", "description": "use a device/item"}},
{{"action": "look around", "description": "describe the current room"}},
{{"action": "look at OBJ", "description": "describe an object in detail"}},
{{"action": "look in OBJ", "description": "describe a container's contents"}},
{{"action": "read OBJ", "description": "read a note or book"}},
{{"action": "move OBJ to OBJ", "description": "move an object to a container"}},
{{"action": "pick up OBJ", "description": "move an object to the inventory"}},
{{"action": "put down OBJ", "description": "drop an inventory item"}},
{{"action": "pour OBJ into OBJ", "description": "pour a liquid into a container"}},
{{"action": "dunk OBJ into OBJ", "description": "dunk a container into a liquid"}},
{{"action": "mix OBJ", "description": "chemically mix a container"}},
{{"action": "go to LOC", "description": "move to a new location"}},
{{"action": "eat OBJ", "description": "eat a food"}},
{{"action": "flush OBJ", "description": "flush a toilet"}},
{{"action": "focus on OBJ", "description": "signal intent on a task object"}},
{{"action": "wait", "description": "take no action for 10 iterations"}},
{{"action": "wait1", "description": "take no action for 1 iteration"}},
{{"action": "task", "description": "describe current task"}},
{{"action": "inventory", "description": "list your inventory"}}
]

Your previous overall plan is: {planning}.  Please strictly adhere to your plan.

As an EXECUTOR, your role is to execute actions based on the plan provided by the PLANNER. You should NOT output any reasoning tags - simply select and execute the most appropriate action for the current step.

You MUST output your selected action within <action> </action> tags only.
"""

SCIWORLD_TAGGING_TEMPLATE = """
You are an expert agent operating in the ScienceWorld environment.
I will provide you with a successful trajectory. You need to supplement the reasoning process for the FIRST step only.

For the FIRST step, you MUST provide a comprehensive plan using the <planning> tag:

<planning>
Break down the complex overall task into detailed subgoals, listing each milestone as a separate bullet point.
All steps must be listed explicitly and comprehensively, for example:
Step 1: xxx
Step 2: xxx
Step 3: xxx
</planning>

For all subsequent steps, the "reason" field should be empty (just an empty string "") since the executor directly outputs actions without reasoning tags.

You need to output a list in JSON format, with the same length as the trajectory. Each element should contain two key-value pairs, for example:
```json
[{{"reason": "<planning>Step 1: Find the object. Step 2: Pick up the object. Step 3: Use the object.</planning>", "action": "look around"}},
{{"reason": "", "action": "go to kitchen"}},
{{"reason": "", "action": "pick up apple"}}]
```
The "action" field must match the action in the trajectory.
For the first step, the "reason" field must contain the <planning> tag with the complete plan.
For all other steps, the "reason" field should be an empty string.

now the trajectory is as follows: {traj}
"""


# --------------------- WebShop Cold Start ---------------------
WEBSHOP_TEMPLATE_NO_HIS_CS = """
You are an expert PLANNER operating in the WebShop e-commerce environment.
Your current task is: {task_description}

Your current observation is: {current_observation}

As a PLANNER, your role is to analyze the task and create a comprehensive plan. You do not execute actions yourself - you only provide the plan for the EXECUTOR to follow.

First, plan the entire task by breaking it down into high-level steps within <planning> </planning> tags. Focus on outlining the full sequence required to complete the overall task, not just the immediate next action. It is necessary to list all the points separately. eg, step 1: xxx, step 2: xxx, step 3: xxx, etc.

After your plan, you MUST select and present an appropriate action for the current step within <action> </action> tags.
"""

WEBSHOP_TEMPLATE_CS = """
You are an expert EXECUTOR operating in the WebShop e-commerce environment.
Your current task is: {task_description}

Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}

Your previous overall plan is: {planning}. Please strictly adhere to your plan.

As an EXECUTOR, your role is to execute actions based on the plan provided by the PLANNER. You should NOT output any reasoning tags - simply select and execute the most appropriate action for the current step.

You MUST output your selected action within <action> </action> tags only.
"""

WEBSHOP_TAGGING_TEMPLATE = """
You are an expert agent operating in the WebShop e-commerce environment.
I will provide you with a successful trajectory. You need to supplement the reasoning process for the FIRST step only.

For the FIRST step, you MUST provide a comprehensive plan using the <planning> tag:

<planning>
Break down the complex overall task into detailed subgoals, listing each milestone as a separate bullet point.
All steps must be listed explicitly and comprehensively, for example:
Step 1: xxx
Step 2: xxx
Step 3: xxx
</planning>

For all subsequent steps, the "reason" field should be empty (just an empty string "") since the executor directly outputs actions without reasoning tags.

You need to output a list in JSON format, with the same length as the trajectory. Each element should contain two key-value pairs, for example:
```json
[{{"reason": "<planning>Step 1: Search for the product. Step 2: Select the matching item. Step 3: Configure options and buy.</planning>", "action": "search[men's shorts navy x-large]"}},
{{"reason": "", "action": "click[B09PYSKD7H]"}},
{{"reason": "", "action": "click[Buy Now]"}}]
```
The "action" field must match the action in the trajectory.
For the first step, the "reason" field must contain the <planning> tag with the complete plan.
For all other steps, the "reason" field should be an empty string.

now the trajectory is as follows: {traj}
"""