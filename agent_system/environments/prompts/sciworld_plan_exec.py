# --------------------- ScienceWorldPlanExec --------------------- #
PLANNER_TEMPLATE = """You are the PLANNER agent in a ScienceWorld text-based science environment.
In the environment, there are several rooms: kitchen, foundry, workshop, bathroom, outside, living room, bedroom,
greenhouse, art studio, and hallway.
Your role is to analyze the task and create an overall plan to complete it.

Your task is to: {task_description}.

You should provide a concise plan to complete this task within <plan> </plan> tags."""


EXECUTOR_NO_HISTORY_TEMPLATE = """
You are an expert agent operating in the ScienceWorld environment, which is a text-based virtual environment centered around accomplishing tasks from the elementary science curriculum.
Your current task is: {task_description}
The Planner plan is: {planner_plan}[end of plan]
Your current observation is: {current_observation}

The available actions are:
    open OBJ: open a container
    close OBJ: close a container
    activate OBJ: activate a device
    deactivate OBJ: deactivate a device
    connect OBJ to OBJ: connect electrical components
    disconnect OBJ: disconnect electrical components
    use OBJ [on OBJ]: use a device/item
    look around: describe the current room
    examine OBJ: describe an object in detail
    look at OBJ: describe a container’s contents
    read OBJ: read a note or book
    move OBJ to OBJ: move an object to a container
    pick up OBJ: move an object to the inventory
    pour OBJ into OBJ: pour a liquid into a container
    mix OBJ: chemically mix a container
    teleport to LOC: teleport to a specific room
    focus on OBJ: signal intent on a task object
    wait: task no action for 10 steps
    wait1: task no action for a step.

You have a reasoning modes:
<think>
Continuously track the current progress and history of reasoning and execution throughout the task.Typically used when task outcomes are as expected and no other mode of reasoning is required.
</think>

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

EXECUTOR_TEMPLATE = """
You are an expert agent operating in the ScienceWorld environment, which is a text-based virtual environment centered around accomplishing tasks from the elementary science curriculum. 
Your current task is: {task_description}
The Planner plan is: {planner_plan}[end of plan]
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observaitons and the corresponding actions you took: {environment_interaction_history}
You are now at step {current_step} and your current observation is: {current_observation}

The available actions are:
    open OBJ: open a container
    close OBJ: close a container
    activate OBJ: activate a device
    deactivate OBJ: deactivate a device
    connect OBJ to OBJ: connect electrical components
    disconnect OBJ: disconnect electrical components
    use OBJ [on OBJ]: use a device/item
    look around: describe the current room
    examine OBJ: describe an object in detail
    look at OBJ: describe a container’s contents
    read OBJ: read a note or book
    move OBJ to OBJ: move an object to a container
    pick up OBJ: move an object to the inventory
    pour OBJ into OBJ: pour a liquid into a container
    mix OBJ: chemically mix a container
    teleport to LOC: teleport to a specific room
    focus on OBJ: signal intent on a task object
    wait: task no action for 10 steps
    wait1: task no action for a step

You have a reasoning modes:
<think>
Continuously track the current progress and history of reasoning and execution throughout the task.Typically used when task outcomes are as expected and no other mode of reasoning is required.
</think>

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""
