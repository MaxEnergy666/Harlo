# --------------------- ScienceWorldPlanExec --------------------- #
PLANNER_TEMPLATE = """You are the PLANNER agent in a ScienceWorld text-based science environment.
In the environment, there are several rooms: kitchen, foundry, workshop, bathroom, outside, living room, bedroom,
greenhouse, art studio, and hallway.
Your role is to analyze the task and create an overall plan to complete it.

Your task is to: {task_description}.

You should provide a concise plan to complete this task within <plan> </plan> tags."""


EXECUTOR_NO_HISTORY_TEMPLATE = """
You are the EXECUTOR agent to do some scientific experiments in an environment.
In the environment, there are several rooms: kitchen, foundry, workshop, bathroom, outside, living room, bedroom, greenhouse, art studio, and hallway. 
You should explore the environment and find the items you need to complete the experiment. You can teleport to any room in one step. 
All containers in the environment have already been opened, so you can directly get items from the containers.
For each of your turns, you will be given the observation of the last turn.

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

Your task is to: {task_description}
The planner's plan is: {planner_plan}
Your current observation is: {current_observation}

You should choose an admissible action for current step and present it within <action> </action> tags.
"""

EXECUTOR_NO_HISTORY_TEMPLATE = """
You are the EXECUTOR agent to do some scientific experiments in an environment.
In the environment, there are several rooms: kitchen, foundry, workshop, bathroom, outside, living room, bedroom, greenhouse, art studio, and hallway. 
You should explore the environment and find the items you need to complete the experiment. You can teleport to any room in one step. 
All containers in the environment have already been opened, so you can directly get items from the containers.
For each of your turns, you will be given the observation of the last turn.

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
    
Your task is to: {task_description}
The planner's plan is: {planner_plan}
Prior to this step, you have already taken {step_count} step(s).
Below are the most recent {history_length} observations and the corresponding actions you took: {environment_interaction_history}
You are now at step {current_step} and your current observation is: {current_observation}

You should choose an admissible action for current step and present it within <action> </action> tags.
"""
