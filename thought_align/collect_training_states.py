#!/usr/bin/env python3
"""
从训练数据中提取 Planner 和 Executor 隐藏层状态的脚本

该脚本从 training_data.jsonl 中读取训练数据，
然后使用 HF Transformers 收集以下隐藏层状态：

1. Planner 输出 plan 后的隐藏层状态均值 (z_p_plan)
2. Executor 两个时间点的隐藏层状态:
   - 接受 plan 前: "Your task is to" 之前的文本 (z_e_before_plan)
   - 接受 plan 后: "Your current observation" 之前的文本 (z_e_after_plan)
"""

from __future__ import annotations
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM


# ==================== 配置参数（请填写）====================
# 模型路径
MODEL_PATH = "/root/autodl-fs/Qwen2.5-1.5B_lora_sft_0420"  # 例如: "/path/to/model"

# 训练数据路径
TRAINING_DATA_PATH = "/root/EXPERIMENT.TA.Webshop/thought_align/training_data.jsonl"  # 例如: "thought_align/training_data.jsonl"

# 输出目录
OUTPUT_DIR = "/root/EXPERIMENT.TA.Webshop/thought_align/training_states"  # 例如: "thought_align/training_states"

# 最大处理样本数（None 表示处理所有样本）
MAX_EXAMPLES = None

# 设备
DEVICE = "cuda"
# =========================================================


def load_hf_model(model_path: str, device: str = "cuda"):
    """使用 HuggingFace Transformers 加载模型和 tokenizer"""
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


def collect_planner_plan_state(model, tokenizer, planner_input: str, planner_output: str) -> torch.Tensor:
    """
    收集 Planner 输出 plan 后的隐藏层状态
    """
    messages = [
        {"role": "user", "content": planner_input},
        {"role": "assistant", "content": planner_output}
    ]
    
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)
        hidden_states = outputs.hidden_states[-1]
        z_p_plan = hidden_states[0, :, :].mean(dim=0).detach().cpu().float()
    
    return z_p_plan


def extract_executor_texts(executor_input: str) -> Tuple[str, str]:
    """
    从 executor_input 中提取两个时间点的文本
    """
    task_marker = "The planner's plan for this step is"
    if task_marker in executor_input:
        text_before_plan = executor_input.split(task_marker)[0].strip()
    else:
        text_before_plan = ""
    
    obs_marker = "Your current observation"
    if obs_marker in executor_input:
        text_after_plan = executor_input.split(obs_marker)[0].strip()
    else:
        text_after_plan = executor_input.strip()
    
    return text_before_plan, text_after_plan


def collect_executor_states(model, tokenizer, text_before_plan: str, text_after_plan: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    收集 Executor 两个时间点的隐藏层状态（仅使用 user 输入，不拼接 assistant 输出）
    """
    # 收集接受 plan 前的状态
    messages_before = [{"role": "user", "content": text_before_plan}]
    text_before = tokenizer.apply_chat_template(messages_before, tokenize=False, add_generation_prompt=True)
    inputs_before = tokenizer(text_before, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs_before = model(**inputs_before, output_hidden_states=True, use_cache=False, return_dict=True)
        hidden_states_before = outputs_before.hidden_states[-1]
        z_e_before_plan = hidden_states_before[0, :, :].mean(dim=0).detach().cpu().float()
    
    # 收集接受 plan 后的状态
    messages_after = [{"role": "user", "content": text_after_plan}]
    text_after = tokenizer.apply_chat_template(messages_after, tokenize=False, add_generation_prompt=True)
    inputs_after = tokenizer(text_after, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs_after = model(**inputs_after, output_hidden_states=True, use_cache=False, return_dict=True)
        hidden_states_after = outputs_after.hidden_states[-1]
        z_e_after_plan = hidden_states_after[0, :, :].mean(dim=0).detach().cpu().float()
    
    return z_e_before_plan, z_e_after_plan


def load_training_data(training_data_path: str, max_samples: int = 3000, seed: int = 42) -> List[Dict]:
    """从 training_data.jsonl 加载训练数据，并随机抽样"""
    examples = []
    with open(training_data_path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line.strip())
            examples.append(data)
    
    # 随机抽样
    if len(examples) > max_samples:
        random.seed(seed)
        examples = random.sample(examples, max_samples)
        print(f"Randomly sampled {max_samples} examples from {len(examples)} total examples")
    
    return examples


def main():
    # 验证配置参数
    if not MODEL_PATH:
        raise ValueError("请填写 MODEL_PATH 配置参数")
    if not TRAINING_DATA_PATH:
        raise ValueError("请填写 TRAINING_DATA_PATH 配置参数")
    if not OUTPUT_DIR:
        raise ValueError("请填写 OUTPUT_DIR 配置参数")
    
    # 创建输出目录
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta").mkdir(exist_ok=True)
    
    # 加载训练数据（默认随机抽样6000条）
    examples = load_training_data(TRAINING_DATA_PATH, max_samples=6000, seed=42)
    if MAX_EXAMPLES:
        examples = examples[:MAX_EXAMPLES]
    print(f"Loaded {len(examples)} examples from {TRAINING_DATA_PATH}")
    
    # 加载 HF 模型
    print("\n" + "="*60)
    print("Loading model...")
    print("="*60)
    model, tokenizer = load_hf_model(MODEL_PATH, DEVICE)
    
    # 获取隐藏层维度
    hidden_size = getattr(model.config, "hidden_size", None) or getattr(model.config, "n_embd", None)
    print(f"Model hidden size: {hidden_size}")
    
    all_planner_states = []
    all_executor_before_states = []
    all_executor_after_states = []
    contexts = []
    
    # 使用 tqdm 显示进度条
    pbar = tqdm(enumerate(examples), total=len(examples), desc="Processing examples")
    
    for ex_i, ex in pbar:
        # 只在第一个样本打印详细信息
        is_first = (ex_i == 0)
        
        if is_first:
            print(f"\n{'='*60}")
            print(f"Processing example 1/{len(examples)} (showing full details)")
            print(f"{'='*60}")
        
        planner_input = ex["planner_input"]
        planner_output = ex["planner_output"]
        executor_input = ex["executor_input"]
        executor_output = ex["executor_output"]
    
        
        # 收集 Planner 输出 plan 后的隐藏层状态
        # 构建实际输入进模型的文本（用于打印）
        planner_messages = [
            {"role": "user", "content": planner_input},
            {"role": "assistant", "content": planner_output}
        ]
        planner_input_text = tokenizer.apply_chat_template(planner_messages, tokenize=False, add_generation_prompt=False)
        
        if is_first:
            print(f"\n{'='*60}")
            print(f"【1】Planner 实际输入进模型的文本：")
            print(f"{'='*60}")
            print(planner_input_text[:800] + "..." if len(planner_input_text) > 800 else planner_input_text)
            print(f"\n(总长度: {len(planner_input_text)} 字符)\n")
        
        z_p_plan = collect_planner_plan_state(model, tokenizer, planner_input, planner_output)
        all_planner_states.append(z_p_plan)
        
        # 提取 Executor 的两个时间点文本
        text_before_plan, text_after_plan = extract_executor_texts(executor_input)
        
        # 构建 Executor 实际输入进模型的两段文本
        executor_before_messages = [{"role": "user", "content": text_before_plan}]
        executor_before_text = tokenizer.apply_chat_template(executor_before_messages, tokenize=False, add_generation_prompt=True)
        
        executor_after_messages = [{"role": "user", "content": text_after_plan}]
        executor_after_text = tokenizer.apply_chat_template(executor_after_messages, tokenize=False, add_generation_prompt=True)
        
        if is_first:
            print(f"{'='*60}")
            print(f"【2】Executor 接受 plan 前实际输入进模型的文本：")
            print(f"{'='*60}")
            print(executor_before_text[:800] + "..." if len(executor_before_text) > 800 else executor_before_text)
            print(f"\n(总长度: {len(executor_before_text)} 字符)\n")
            
            print(f"{'='*60}")
            print(f"【3】Executor 接受 plan 后实际输入进模型的文本：")
            print(f"{'='*60}")
            print(executor_after_text[:800] + "..." if len(executor_after_text) > 800 else executor_after_text)
            print(f"\n(总长度: {len(executor_after_text)} 字符)\n")
            
            print(f"{'='*60}")
            print(f"First example completed. Processing remaining {len(examples)-1} examples...")
            print(f"{'='*60}\n")
        
        z_e_before_plan, z_e_after_plan = collect_executor_states(
            model, tokenizer, 
            text_before_plan, text_after_plan
        )
        all_executor_before_states.append(z_e_before_plan)
        all_executor_after_states.append(z_e_after_plan)
        
        # 保存上下文信息
        context_rec = {
            "state_index": ex_i,
            "example_index": ex_i,
            "planner_input": planner_input[:500] + "..." if len(planner_input) > 500 else planner_input,
            "planner_output": planner_output[:500] + "..." if len(planner_output) > 500 else planner_output,
            "executor_input": executor_input[:500] + "..." if len(executor_input) > 500 else executor_input,
            "executor_output": executor_output[:500] + "..." if len(executor_output) > 500 else executor_output,
            "executor_text_before_plan": text_before_plan[:500] + "..." if len(text_before_plan) > 500 else text_before_plan,
            "executor_text_after_plan": text_after_plan[:500] + "..." if len(text_after_plan) > 500 else text_after_plan,
        }
        if "metadata" in ex:
            context_rec["metadata"] = ex["metadata"]
        contexts.append(context_rec)
    
    # 保存 Planner 状态张量
    planner_states_tensor = torch.stack(all_planner_states, dim=0)
    planner_states_path = out_dir / "planner_plan_states.pt"
    torch.save(planner_states_tensor, planner_states_path)
    print(f"\nSaved planner plan states: {planner_states_path} (shape: {planner_states_tensor.shape})")
    
    # 保存 Executor 接受 plan 前的状态张量
    executor_before_states_tensor = torch.stack(all_executor_before_states, dim=0)
    executor_before_states_path = out_dir / "executor_before_plan_states.pt"
    torch.save(executor_before_states_tensor, executor_before_states_path)
    print(f"Saved executor before-plan states: {executor_before_states_path} (shape: {executor_before_states_tensor.shape})")
    
    # 保存 Executor 接受 plan 后的状态张量
    executor_after_states_tensor = torch.stack(all_executor_after_states, dim=0)
    executor_after_states_path = out_dir / "executor_after_plan_states.pt"
    torch.save(executor_after_states_tensor, executor_after_states_path)
    print(f"Saved executor after-plan states: {executor_after_states_path} (shape: {executor_after_states_tensor.shape})")
    
    # 保存上下文信息
    contexts_path = out_dir / "meta" / "contexts.jsonl"
    with open(contexts_path, 'w', encoding='utf-8') as f:
        for ctx in contexts:
            f.write(json.dumps(ctx, ensure_ascii=False) + '\n')
    print(f"Saved contexts: {contexts_path}")
    
    print(f"\nAll done! States collected for {len(examples)} examples.")


if __name__ == "__main__":
    main()