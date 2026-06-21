#!/usr/bin/env python3
"""
调整WebShop冷启动数据脚本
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


def extract_available_actions_from_prompt(prompt):
    """从prompt中提取available_actions"""
    # 尝试匹配 "Your admissible actions of the current situation are: [xxx]"
    match = re.search(r'Your admissible actions of the current situation are: \[\s*(.*?)\s*\]', prompt, re.DOTALL)
    if match:
        actions = match.group(1).strip()
        return actions
    return ""


def extract_available_actions_from_obs(obs):
    """从observation中提取available_actions"""
    # observation格式: "WebShop [SEP] Instruction: [SEP] ... [SEP] Search"
    # 或者: "Instruction: [SEP] ... [SEP] Back to Search [SEP] ... [SEP] Buy Now"
    # 最后的部分可能是available_actions
    
    # 分割observation
    parts = obs.split('[SEP]')
    
    # 查找可能的action关键词
    action_keywords = ['Search', 'Back to Search', 'Buy Now', 'click', 'Description', 'Features', 'Reviews']
    
    # 从最后几个部分中提取可能的actions
    available_actions = []
    for part in parts[-10:]:  # 检查最后10个部分
        part = part.strip()
        if part in action_keywords or part.startswith('click[') or part.startswith('B0'):
            available_actions.append(part)
    
    # 如果没有找到，返回最后几个部分
    if not available_actions:
        # 返回observation的最后部分
        return parts[-1].strip() if parts else ""
    
    return ", ".join(available_actions[-5:])  # 返回最后5个可能的actions


def create_executor_prompt_for_step2(task_description, step1_obs, step1_planning, current_obs, available_actions):
    """为step 2创建EXECUTOR提示词"""
    # step 2的prompt应该包含step 1的planning，但没有action历史
    # 因为step 1只输出了planning，没有执行action
    
    prompt = f"""
You are an expert EXECUTOR agent operating in the WebShop e‑commerce environment.
Your task is to {task_description}.
Prior to this step, you have already taken 1 step(s). The PLANNER has created the following plan: {step1_planning}
You are now at step 2 and your current observation is: {current_obs}.
Your admissible actions of the current situation are: 
[
{available_actions}
].

Your previous overall plan is: {step1_planning}.  Please strictly adhere to your plan.

As an EXECUTOR, your role is to execute actions based on the plan provided by the PLANNER. You should NOT output any reasoning tags - simply select and execute the most appropriate action for the current step.

You MUST output your selected action within <action> </action> tags only.
"""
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
        
        # 提取任务描述
        task_desc_match = re.search(r'Your current task is: (.+?)\n', step1['prompt'])
        task_description = task_desc_match.group(1) if task_desc_match else ""
        
        # 从observation中提取available_actions
        available_actions = extract_available_actions_from_obs(step1['obs'])
        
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
            # step 2的prompt使用EXECUTOR提示词
            step2_prompt = create_executor_prompt_for_step2(
                task_description,
                step1['obs'],
                planning_content,
                step1['obs'],
                available_actions
            )
            
            new_step2 = {
                "step": 2,
                "obs": step1['obs'],  # 环境不变，observation相同
                "prompt": step2_prompt,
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


def main():
    # 读取原始数据
    input_file = Path("/root/EXPERIMENT.TA.Webshop/data/webshop_cold-start.json")
    output_file = Path("/root/EXPERIMENT.TA.Webshop/data/webshop_cold-start_adjusted.json")
    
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
    
    print("完成！")
    
    # 打印一个示例
    if adjusted_data:
        print("\n示例 - 第一个任务的step 1:")
        print(f"Prompt: {adjusted_data[0]['data'][0]['prompt'][:200]}...")
        print(f"Response: {adjusted_data[0]['data'][0]['response']}")


if __name__ == "__main__":
    main()