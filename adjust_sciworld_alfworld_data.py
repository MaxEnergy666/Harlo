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
    # 移除最后关于action的指令
    prompt = prompt.replace(
        "After your plan, you MUST select and present an appropriate action for the current step within <action> </action> tags.",
        "You MUST output your plan within <planning> </planning> tags only. Do not output any action tags."
    )
    return prompt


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
            # step 2的observation保持与step 1相同
            new_step2 = {
                "step": 2,
                "obs": step1['obs'],  # 环境不变，observation相同
                "prompt": step1['prompt'],  # 使用原来的prompt（包含action要求）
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
    sciworld_input = Path("/root/EXPERIMENT.TA.Webshop/data/sciworld_cold-start.json")
    sciworld_output = Path("/root/EXPERIMENT.TA.Webshop/data/sciworld_cold-start_adjusted.json")
    process_environment_data("SciWorld", sciworld_input, sciworld_output)
    
    # 处理AlfWorld数据
    alfworld_input = Path("/root/EXPERIMENT.TA.Webshop/data/alfworld_cold-start.json")
    alfworld_output = Path("/root/EXPERIMENT.TA.Webshop/data/alfworld_cold-start_adjusted.json")
    process_environment_data("AlfWorld", alfworld_input, alfworld_output)
    
    print("\n所有环境数据处理完成！")


if __name__ == "__main__":
    main()