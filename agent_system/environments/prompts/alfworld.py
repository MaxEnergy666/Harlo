ALFWORLD_TEMPLATE_NO_HIS_MC = """
You are an expert PLANNER operating in the ALFRED Embodied Environment.
Your current task is: {task_description}

Your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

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

ALFWORLD_TEMPLATE_MC = """
You are an expert EXECUTOR operating in the ALFRED Embodied Environment.
Your current task is: {task_description}

Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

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
