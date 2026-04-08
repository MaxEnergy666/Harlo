#!/usr/bin/env python3
"""
收集 Plan -> Ground 两阶段隐藏层状态的脚本

该脚本从 generate_outputs.py 生成的 JSONL 文件中读取已生成的文本输出，
然后使用 HF Transformers 收集隐藏层状态。

隐藏层提取点：
Planner 序列: Z_p^(role), Z_p^(query), Z_p^(subtask)
Executor 序列: Z_e^(role), Z_e^(query), Z_e^(subtask), Z_e^(action)

使用流程：
1. 先运行 generate_outputs.py 生成文本输出
2. 再运行本脚本收集隐藏层状态
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def load_hf_model(model_path: str, device: str = "cuda"):
    """使用 HuggingFace Transformers 加载模型和 tokenizer（用于收集隐藏层状态）"""
    print(f"Loading HF model from: {model_path}")
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        padding_side="left",
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
    ).to(device)
    model.eval()
    
    print("HF Model loaded successfully!")
    return model, tokenizer


def collect_planner_states(model, tokenizer, task: str, plan_output: str) -> Dict[str, torch.Tensor]:
    """
    收集 Planner 序列的 3 个隐藏层状态

    Z_p^(role): 输入角色说明后的隐向量
    Z_p^(query): 输入总任务后的隐向量
    Z_p^(subtask): 输出子任务后的隐向量

    返回: dict with keys ['z_p_role', 'z_p_query', 'z_p_subtask']
    """
    states = {}

    # 角色说明文本
    role_text = "Please provide a reasonable subgoal-based plan to solve the given task."
    # 完整 plan prompt
    plan_prompt = f"{role_text}\nTask: {task}; Initial Environment Description: None"

    # Z_p^(role): 输入角色说明后的隐向量
    messages_role = [{"role": "user", "content": role_text}]
    text_role = tokenizer.apply_chat_template(messages_role, tokenize=False, add_generation_prompt=True)
    # 获取输入角色说明后最后一个 token 的状态
    inputs_role = tokenizer(text_role, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out_role = model(**inputs_role, output_hidden_states=True, use_cache=False, return_dict=True)
        hs_role = out_role.hidden_states[-1]
        states['z_p_role'] = hs_role[0, :, :].mean(dim=0).detach().cpu().float()

    # Z_p^(query): 输入总任务后的隐向量
    messages_query = [{"role": "user", "content": plan_prompt}]
    text_query = tokenizer.apply_chat_template(messages_query, tokenize=False, add_generation_prompt=True)
    inputs_query = tokenizer(text_query, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out_query = model(**inputs_query, output_hidden_states=True, use_cache=False, return_dict=True)
        hs_query = out_query.hidden_states[-1]
        states['z_p_query'] = hs_query[0, :, :].mean(dim=0).detach().cpu().float()

    # Z_p^(subtask): 输出子任务后的隐向量
    messages_subtask = [
        {"role": "user", "content": plan_prompt},
        {"role": "assistant", "content": plan_output}
    ]
    text_subtask = tokenizer.apply_chat_template(messages_subtask, tokenize=False, add_generation_prompt=False)
    inputs_subtask = tokenizer(text_subtask, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out_subtask = model(**inputs_subtask, output_hidden_states=True, use_cache=False, return_dict=True)
        hs_subtask = out_subtask.hidden_states[-1]
        states['z_p_subtask'] = hs_subtask[0, :, :].mean(dim=0).detach().cpu().float()

    return states


def collect_executor_states(model, tokenizer, task: str, subgoals: str, ground_output: str) -> Dict[str, torch.Tensor]:
    """
    收集 Executor 序列的 4 个隐藏层状态

    Z_e^(role): 输入角色说明后的隐向量
    Z_e^(query): 输入任务后的隐向量
    Z_e^(subtask): 输入子任务后的隐向量
    Z_e^(action): 输出动作后的隐向量

    返回: dict with keys ['z_e_role', 'z_e_query', 'z_e_subtask', 'z_e_action']
    """
    states = {}

    # 角色说明文本
    role_text = """Please ground the given subgoal to corresponding executable actions for solving the given task. The grounded actions must be the one in available action list.

The available action list is 'Calculator', 'SetEquation', 'SolveEquation', 'Count', 'SolveInequality', 'Code', and 'Define'.
Calculator(formula): Calculate the input formula; SetEquation(equation): Set up an equation to be solved; SolveEquation(equation): Solve the previous set equation; Count(list): Count the number of elements in the given list; SolveInequality(inequality): Solve the previous set inequality; Code(pseudo_code): Generate a Python function that corresponds to the pseudo code; Define(variable/number): Define a variable or a number for latter usage."""

    # 仅包含 role 和 task 的 prompt（不包含 subgoals）
    query_prompt = f"{role_text}\n\nTask: {task}\n"

    # 完整 ground prompt（包含子任务）
    ground_prompt_full = f"{role_text}\n\nTask: {task} \nSubgoals to be grounded: {subgoals}\n"

    # Z_e^(role): 输入角色说明后的隐向量
    messages_role = [{"role": "user", "content": role_text}]
    text_role = tokenizer.apply_chat_template(messages_role, tokenize=False, add_generation_prompt=True)
    inputs_role = tokenizer(text_role, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out_role = model(**inputs_role, output_hidden_states=True, use_cache=False, return_dict=True)
        hs_role = out_role.hidden_states[-1]
        states['z_e_role'] = hs_role[0, :, :].mean(dim=0).detach().cpu().float()

    # Z_e^(query): 输入任务后的隐向量
    messages_query = [{"role": "user", "content": query_prompt}]
    text_query = tokenizer.apply_chat_template(messages_query, tokenize=False, add_generation_prompt=True)
    inputs_query = tokenizer(text_query, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out_query = model(**inputs_query, output_hidden_states=True, use_cache=False, return_dict=True)
        hs_query = out_query.hidden_states[-1]
        states['z_e_query'] = hs_query[0, :, :].mean(dim=0).detach().cpu().float()

    # Z_e^(subtask): 输入子任务后的隐向量
    messages_subtask = [{"role": "user", "content": ground_prompt_full}]
    text_subtask = tokenizer.apply_chat_template(messages_subtask, tokenize=False, add_generation_prompt=True)
    inputs_subtask = tokenizer(text_subtask, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out_subtask = model(**inputs_subtask, output_hidden_states=True, use_cache=False, return_dict=True)
        hs_subtask = out_subtask.hidden_states[-1]
        states['z_e_subtask'] = hs_subtask[0, :, :].mean(dim=0).detach().cpu().float()

    # Z_e^(action): 输出动作后的隐向量
    messages_action = [
        {"role": "user", "content": ground_prompt_full},
        {"role": "assistant", "content": ground_output}
    ]
    text_action = tokenizer.apply_chat_template(messages_action, tokenize=False, add_generation_prompt=False)
    inputs_action = tokenizer(text_action, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out_action = model(**inputs_action, output_hidden_states=True, use_cache=False, return_dict=True)
        hs_action = out_action.hidden_states[-1]
        states['z_e_action'] = hs_action[0, :, :].mean(dim=0).detach().cpu().float()

    return states


def load_generated_data(generated_data_path: str) -> List[Dict]:
    """
    从 generate_outputs.py 生成的 JSONL 文件中加载数据
    
    返回: list of dict with keys [id, task, subgoals, plan_prompt, plan_output, 
                                   ground_prompt, ground_output, ground_truth_plan, ground_truth_output]
    """
    examples = []
    with open(generated_data_path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line.strip())
            examples.append(data)
    return examples


def main():
    parser = argparse.ArgumentParser(description="Collect Plan-Ground hidden states using HF Transformers")
    parser.add_argument("--planner_model_path", required=True, help="Path to Planner SFT model")
    parser.add_argument("--executor_model_path", required=True, help="Path to Executor SFT model")
    parser.add_argument("--generated_data_path", required=True, help="Path to generated data JSONL file (from generate_outputs.py)")
    parser.add_argument("--output_dir", required=True, help="Output directory for collected states")
    parser.add_argument("--max_examples", type=int, default=None, help="Maximum number of examples to process")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")
    args = parser.parse_args()
    
    # 创建输出目录
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta").mkdir(exist_ok=True)
    
    # 加载已生成的数据
    examples = load_generated_data(args.generated_data_path)
    if args.max_examples:
        examples = examples[:args.max_examples]
    print(f"Loaded {len(examples)} examples from {args.generated_data_path}")
    
    # 加载 HF 模型
    print("\n" + "="*60)
    print("Loading Planner model...")
    print("="*60)
    planner_model, planner_tokenizer = load_hf_model(args.planner_model_path, args.device)
    
    print("\n" + "="*60)
    print("Loading Executor model...")
    print("="*60)
    executor_model, executor_tokenizer = load_hf_model(args.executor_model_path, args.device)
    
    # 获取隐藏层维度
    planner_hidden_size = getattr(planner_model.config, "hidden_size", None) or getattr(planner_model.config, "n_embd", None)
    executor_hidden_size = getattr(executor_model.config, "hidden_size", None) or getattr(executor_model.config, "n_embd", None)
    print(f"Planner model hidden size: {planner_hidden_size}")
    print(f"Executor model hidden size: {executor_hidden_size}")
    
    all_planner_states = []
    all_executor_states = []
    contexts = []
    
    for ex_i, ex in enumerate(examples):
        print(f"\nProcessing example {ex_i + 1}/{len(examples)}: {ex['id']}")
        
        task = ex["task"]
        subgoals = ex["subgoals"]
        plan_output = ex["plan_output"]
        ground_output = ex["ground_output"]
        
        print(f"  Plan output: {plan_output[:80]}...")
        print(f"  Ground output: {ground_output[:80]}...")
        
        # ===== 收集 Planner 序列的 3 个隐藏层状态 =====
        print(f"  Collecting planner states...")
        planner_states = collect_planner_states(planner_model, planner_tokenizer, task, plan_output)

        # 拼接 Planner 状态: [z_p_role, z_p_query, z_p_subtask]
        planner_combined = torch.cat([
            planner_states['z_p_role'],
            planner_states['z_p_query'],
            planner_states['z_p_subtask']
        ], dim=0).cpu().float()
        all_planner_states.append(planner_combined)

        # ===== 收集 Executor 序列的 4 个隐藏层状态 =====
        print(f"  Collecting executor states...")
        executor_states = collect_executor_states(executor_model, executor_tokenizer, task, subgoals, ground_output)

        # 拼接 Executor 状态: [z_e_role, z_e_query, z_e_subtask, z_e_action]
        executor_combined = torch.cat([
            executor_states['z_e_role'],
            executor_states['z_e_query'],
            executor_states['z_e_subtask'],
            executor_states['z_e_action']
        ], dim=0).cpu().float()
        all_executor_states.append(executor_combined)
        
        # 保存上下文信息
        context_rec = {
            "state_index": ex_i,
            "example_id": ex['id'],
            "example_index": ex_i,
            "task": task,
            "plan_prompt": ex["plan_prompt"],
            "plan_output": plan_output,
            "ground_prompt": ex["ground_prompt"],
            "ground_output": ground_output,
            "ground_truth_plan": ex["ground_truth_plan"],
            "ground_truth_output": ex["ground_truth_output"],
            "subgoals": subgoals,
        }
        contexts.append(context_rec)
    
    # 保存 Planner 状态张量 (N_examples, 4 * hidden_size)
    planner_states_tensor = torch.stack(all_planner_states, dim=0)
    planner_states_path = out_dir / "planner_states.pt"
    torch.save(planner_states_tensor, planner_states_path)
    print(f"\nSaved planner states: {planner_states_path} (shape: {planner_states_tensor.shape})")
    
    # 保存 Executor 状态张量 (N_examples, 5 * hidden_size)
    executor_states_tensor = torch.stack(all_executor_states, dim=0)
    executor_states_path = out_dir / "executor_states.pt"
    torch.save(executor_states_tensor, executor_states_path)
    print(f"Saved executor states: {executor_states_path} (shape: {executor_states_tensor.shape})")
    
    # 保存上下文信息
    contexts_path = out_dir / "meta" / "contexts.jsonl"
    with open(contexts_path, 'w', encoding='utf-8') as f:
        for ctx in contexts:
            f.write(json.dumps(ctx, ensure_ascii=False) + '\n')
    print(f"Saved contexts: {contexts_path}")
    
    print(f"\nAll done! States collected for {len(examples)} examples.")


if __name__ == "__main__":
    main()
