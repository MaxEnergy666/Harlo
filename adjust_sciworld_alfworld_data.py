#!/usr/bin/env python3
"""
调整SciWorld和AlfWorld冷启动数据脚本
让第一个step只输出plan，对应的action顺延到第二个step
"""

import json
import re
from pathlib import Path


def extract_planning_from_response(response):
    """从response中提取planning部分"""
    match = re.search(r'<planning>(.*?)</planning>', response, re.DOTALL)
    if match:
        return f"<planning>{match.group(1)}</planning>\n"
    return response


def extract_action_from_response(response):
    """从response中提取action部分"""
    match = re.search(r'<action>(.*?)</action>', response, re.DOTALL)
    if match:
        return f"<action>{match.group(1)}</action>\n"
    return None


def adjust_prompt_for_planner_only(prompt):
    """调整PLANNER的提示词，只要求输出planning，不输出action"""
    # 移除"After your plan, you MUST select and present an appropriate action..."这句话
    prompt = prompt.replace(
        "After your plan, you MUST select and present an appropriate action for the current step within <action> </action> tags.",
        ""
    )
    
    # 移除"Specify the next action following these guidelines:"及其后面的所有内容
    # 找到这个标记的位置
    specify_marker = "Specify the next action following these guidelines:"
    specify_pos = prompt.find(specify_marker)
    if specify_pos != -1:
        # 从这个位置开始截断，只保留前面的内容
        prompt = prompt[:specify_pos]
    
    # 添加新的指令
    prompt = prompt.rstrip() + "\n\nYou MUST output your plan within <planning> </planning> tags only. Do not output any action tags.\n"
    
    return prompt


def build_executor_prompt_for_step2(task_description, observation, planning, admissible_actions):
    """构建step 2的EXECUTOR prompt"""
    # Step 2是第一个action步骤，step_count=1, current_step=2
    # history_length=1, action_history包含step 1的action（空）
    
    executor_prompt = f"""
You are an expert EXECUTOR operating in the ALFRED Embodied Environment.
Your current task is: {task_description}

Prior to this step, you have already taken 1 step(s). Below are the most recent 1 observations and the corresponding actions you took: [Observation 1: '{observation}', Action 1: '']
You are now at step 2 and your current observation is: {observation}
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
    return executor_prompt


def extract_admissible_actions_from_prompt(prompt):
    """从prompt中提取admissible actions"""
    match = re.search(r'Your admissible actions of the current situation are: \[(.*?)\]', prompt)
    if match:
        return match.group(1)
    return ""


def process_task_data(task_data):
    """处理单个任务的数据"""
    if not task_data.get('data'):
        return task_data
    
    original_steps = task_data['data']
    new_steps = []
    
    # 处理step 1
    if len(original_steps) > 0:
        step1 = original_steps[0]
        
        # 提取planning
        step1_planning = extract_planning_from_response(step1['response']).strip()
        # 提取planning内容（不包含标签）
        planning_content_match = re.search(r'<planning>(.*?)</planning>', step1_planning, re.DOTALL)
        planning_content = planning_content_match.group(1).strip() if planning_content_match else ""
        
        # 修改step 1的prompt和response
        new_step1 = {
            "step": 1,
            "obs": step1['obs'],
            "prompt": adjust_prompt_for_planner_only(step1['prompt']),
            "response": step1_planning
        }
        new_steps.append(new_step1)
        
        # 提取step 1的action
        step1_action = extract_action_from_response(step1['response'])
        
        # 创建新的step 2，包含原来step 1的action
        if step1_action:
            # 提取task description和admissible actions
            task_desc_match = re.search(r'Your current task is: (.*?)\n', step1['prompt'])
            task_description = task_desc_match.group(1) if task_desc_match else ""
            admissible_actions = extract_admissible_actions_from_prompt(step1['prompt'])
            
            # 构建EXECUTOR prompt
            executor_prompt = build_executor_prompt_for_step2(
                task_description,
                step1['obs'],
                planning_content,
                admissible_actions
            )
            
            # step 2的observation保持与step 1相同
            new_step2 = {
                "step": 2,
                "obs": step1['obs'],  # 环境不变，observation相同
                "prompt": executor_prompt,  # 使用EXECUTOR prompt
                "response": step1_action
            }
            new_steps.append(new_step2)
    
    # 处理剩余的steps，编号顺延
    for i, step in enumerate(original_steps[1:], start=3):
        new_step = {
            "step": i,
            "obs": step['obs'],
            "prompt": step['prompt'],
            "response": step['response']
        }
        new_steps.append(new_step)
    
    task_data['data'] = new_steps
    return task_data


def process_environment_data(env_name, input_file, output_file):
    """处理特定环境的数据"""
    print(f"\n处理 {env_name} 数据...")
    print(f"读取原始数据: {input_file}")
    
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"处理 {len(data)} 个任务...")
    
    # 处理每个任务
    adjusted_data = []
    for task in data:
        adjusted_task = process_task_data(task.copy())
        adjusted_data.append(adjusted_task)
    
    # 保存调整后的数据
    print(f"保存调整后的数据: {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(adjusted_data, f, indent=4, ensure_ascii=False)
    
    print(f"{env_name} 完成！")
    
    # 打印一个示例
    if adjusted_data:
        print(f"\n{env_name} 示例 - 第一个任务的step 1:")
        print(f"Response: {adjusted_data[0]['data'][0]['response']}")


def main():
    # 处理SciWorld数据
    # sciworld_input = Path("/root/EXPERIMENT.TA.Webshop/data/sciworld_cold-start.json")
    # sciworld_output = Path("/root/EXPERIMENT.TA.Webshop/data/sciworld_cold-start_plan_exec.json")
    # process_environment_data("SciWorld", sciworld_input, sciworld_output)
    
    # 处理AlfWorld数据
    alfworld_input = Path("/root/EXPERIMENT.TA.Webshop/data/alfworld_cold-start.json")
    alfworld_output = Path("/root/EXPERIMENT.TA.Webshop/data/alfworld_cold-start_plan_exec.json")
    process_environment_data("AlfWorld", alfworld_input, alfworld_output)
    
    print("\n所有环境数据处理完成！")


if __name__ == "__main__":
    main()