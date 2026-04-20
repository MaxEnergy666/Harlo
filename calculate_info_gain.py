"""
计算信息增量：Planner的subtask对Executor动作对数概率的变化量
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np

# 数据定义
Task = "Find me machine wash men's dress shirts with cotton spandex, classic fit, short sleeve with color: patina green, and size: x-large, and price lower than 60.00 dollars."
Subtask = "Search for men's dress shirts with patina green color, x-large size, priced under $60."

# 构建输入
planner_input = f"""
You are the PLANNER agent in a WebShop e-commerce environment.
Your role is to analyze the current situation and create a single-step plan for the next action.

Your task is to: {Task}
Your current observation is: 'Search'.
You should provide your next action plan in one concise sentence within <plan> </plan> tags.
"""

planner_output = f"""<plan>
{Subtask}
</plan>"""

# Executor输入（有subtask）
executor_input_with_subtask = f"""
You are the EXECUTOR agent in a WebShop e-commerce environment.
Your role is to execute the specific action based on the planner's guidance.

Your overall task is to: {Task} The planner's plan for this step is: {Subtask}
Your current observation is: 'Search'.
Your admissible actions of the current situation are:
[
'search[<your query>]',
'click[search]',
].

You should choose an admissible action for current step and present it within <action> </action> tags.
"""

# Executor输入（无subtask）
executor_input_without_subtask = f"""
You are the EXECUTOR agent in a WebShop e-commerce environment.
Your role is to execute the specific action based on the planner's guidance.

Your overall task is to: {Task}
Your current observation is: 'Search'.
Your admissible actions of the current situation are:
[
'search[<your query>]',
'click[search]',
].

You should choose an admissible action for current step and present it within <action> </action> tags.
"""

# 期望的输出
executor_output = "<action>\nsearch[men's dress shirts cotton spandex classic fit short sleeve patina green x-large price < $60.00]\n</action>"

def load_model(model_path):
    """加载模型和tokenizer"""
    print(f"正在加载模型: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    model.eval()
    print("模型加载完成")
    return model, tokenizer

def calculate_log_prob(model, tokenizer, input_text, target_text):
    """
    计算在给定输入条件下，生成目标文本的对数概率
    """
    # 编码输入
    input_ids = tokenizer(input_text, return_tensors="pt").input_ids.to(model.device)
    
    # 编码完整序列（输入+目标）
    full_text = input_text + target_text
    full_ids = tokenizer(full_text, return_tensors="pt").input_ids.to(model.device)
    
    # 获取目标部分的token数量
    target_ids = tokenizer(target_text, return_tensors="pt").input_ids.to(model.device)
    target_length = target_ids.shape[1]
    input_length = input_ids.shape[1]
    
    # 前向传播
    with torch.no_grad():
        outputs = model(full_ids)
        logits = outputs.logits
    
    # 计算对数概率
    log_probs = []
    
    # 从输入的最后一个token开始，预测目标序列
    for i in range(input_length - 1, full_ids.shape[1] - 1):
        next_token_id = full_ids[0, i + 1]
        token_logits = logits[0, i, :]
        log_prob = torch.log_softmax(token_logits, dim=-1)[next_token_id]
        log_probs.append(log_prob.item())
    
    total_log_prob = sum(log_probs)
    
    return total_log_prob, log_probs

def calculate_info_gain(model, tokenizer):
    """
    计算信息增量
    信息增量 = 有subtask时的对数概率 - 无subtask时的对数概率
    """
    print("\n" + "="*80)
    print("计算信息增量")
    print("="*80)
    
    # 计算有subtask时的对数概率
    print("\n1. 计算有subtask时Executor生成动作的对数概率...")
    log_prob_with, log_probs_with = calculate_log_prob(
        model, tokenizer, executor_input_with_subtask, executor_output
    )
    print(f"   对数概率: {log_prob_with:.4f}")
    print(f"   Token数量: {len(log_probs_with)}")
    
    # 计算无subtask时的对数概率
    print("\n2. 计算无subtask时Executor生成动作的对数概率...")
    log_prob_without, log_probs_without = calculate_log_prob(
        model, tokenizer, executor_input_without_subtask, executor_output
    )
    print(f"   对数概率: {log_prob_without:.4f}")
    print(f"   Token数量: {len(log_probs_without)}")
    
    # 计算信息增量
    info_gain = log_prob_with - log_prob_without
    
    print("\n" + "="*80)
    print("结果汇总")
    print("="*80)
    print(f"有subtask时的对数概率:   {log_prob_with:.4f}")
    print(f"无subtask时的对数概率:   {log_prob_without:.4f}")
    print(f"信息增量 (差值):         {info_gain:.4f}")
    print(f"概率比 (exp(信息增量)):  {np.exp(info_gain):.4f}")
    print("="*80)
    
    return {
        "log_prob_with_subtask": log_prob_with,
        "log_prob_without_subtask": log_prob_without,
        "info_gain": info_gain,
        "probability_ratio": np.exp(info_gain)
    }

def main():
    model_path = "/root/autodl-fs/Qwen2.5-1.5B_lora_sft_0420"
    
    # 加载模型
    model, tokenizer = load_model(model_path)
    
    # 计算信息增量
    results = calculate_info_gain(model, tokenizer)
    
    return results

if __name__ == "__main__":
    results = main()
