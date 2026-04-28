PLANNER_TEMPLATE = """
You are the PLANNER agent in a WebShop e-commerce environment.
Your role is to analyze the task and create an overall plan to complete it.

Your task is to: {task_description}.
Your current observation is: {current_observation}.

You should provide a concise plan to complete this task within <plan> </plan> tags.
"""


EXECUTOR_NO_HISTORY_TEMPLATE = """
You are the EXECUTOR agent in a WebShop e-commerce environment.
Your role is to execute actions based on the planner's plan.

Your overall task is to: {task_description}
The planner's plan is: {planner_plan}
Your current observation is: {current_observation}.
Your admissible actions of the current situation are:
[
{available_actions}
].

You should choose an admissible action for current step and present it within <action> </action> tags.
"""


EXECUTOR_TEMPLATE = """
You are the EXECUTOR agent in a WebShop e-commerce environment.
Your role is to execute actions based on the planner's plan.

Your overall task is to: {task_description}
The planner's plan is: {planner_plan}
Prior to this step, you have already taken {step_count} step(s).
Below are the most recent {history_length} environment interaction records: {environment_interaction_history}
You are now at step {current_step} and your current observation is: {current_observation}.
Your admissible actions of the current situation are:
[
{available_actions}
].

You should choose an admissible action for current step and present it within <action> </action> tags.
"""

