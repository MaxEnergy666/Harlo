PLANNER_NO_HISTORY_TEMPLATE = """
You are the PLANNER agent in a WebShop e-commerce environment.
Your role is to analyze the current situation and create a single-step plan for the next action.

Your task is to: {task_description}.
Your current observation is: {current_observation}.
You should first reason step-by-step about the current situation, then create a clear single-step plan for the next action. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should provide your next action plan in one concise sentence within <plan> </plan> tags.
"""

PLANNER_TEMPLATE = """
You are the PLANNER agent in a WebShop e-commerce environment.
Your role is to analyze the current situation and create a single-step plan for the next action.

Your task is to: {task_description}.
Prior to this step, you have already taken {step_count} step(s). 
Below are the most recent {history_length} environment interaction records: {environment_interaction_history}
You are now at step {current_step} and your current observation is: {current_observation}.

You should first reason step-by-step about the current situation, then create a clear single-step plan for the next action. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should provide your next action plan in one concise sentence within <plan> </plan> tags.
"""

EXECUTOR_TEMPLATE = """
You are the EXECUTOR agent in a WebShop e-commerce environment.
Your role is to execute the specific action based on the planner's guidance.

Your task is to: {planner_plan}
Your current observation is: {current_observation}.
Your admissible actions of the current situation are: 
[
{available_actions}
].

You should first reason step-by-step about the current situation, then choose the most appropriate action from available options. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

