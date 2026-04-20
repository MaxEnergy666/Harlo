#!/usr/bin/env python3
"""
计算信息增量模块

输入: planner_input, planner_output, executor_input, executor_output
输出: 
  - 有subtask时Executor生成动作的对数概率
  - 无subtask时Executor生成动作的对数概率
  - 信息增量 (有subtask对数概率 - 无subtask对数概率)

信息增量定义: Planner的subtask对Executor动作对数概率的变化量
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict, Tuple

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM


# ==================== 配置参数（请填写）====================
# 模型路径（用于计算对数概率）
MODEL_PATH = "/root/autodl-fs/Qwen2.5-1.5B_lora_sft_0420"

# 设备
DEVICE = "cuda"
# =========================================================


class PMICalculator:
    """信息增量计算器，用于计算Planner的subtask对Executor动作概率的影响"""
    
    def __init__(self, model_path: str = None, lmi_model_path: str = None, device: str = "cuda"):
        """
        初始化信息增量计算器
        
        Args:
            model_path: HF 模型路径，用于计算对数概率
            lmi_model_path: 此参数已废弃，保留是为了兼容旧接口
            device: 计算设备
        """
        self.model_path = model_path or MODEL_PATH
        self.device = device
        
        # 加载 HF 模型和 tokenizer
        self.tokenizer, self.model = self._load_hf_model()
    
    def _load_hf_model(self) -> Tuple[AutoTokenizer, AutoModelForCausalLM]:
        """加载 HuggingFace 模型"""
        print(f"Loading HF model from: {self.model_path}")
        
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            padding_side="left",
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
        ).to(self.device)
        model.eval()
        
        print("HF Model loaded!")
        return tokenizer, model
    
    def build_executor_input_with_subtask(
        self,
        task: str,
        subtask: str,
        observation: str = "Search",
        admissible_actions: list = None
    ) -> str:
        """
        构建带subtask的Executor输入
        与 EXECUTOR_TEMPLATE 格式保持一致
        """
        if admissible_actions is None:
            admissible_actions = ["'search[<your query>]'", "'click[search]'"]
        
        actions_str = ',\n'.join(admissible_actions)
        return f"""You are the EXECUTOR agent in a WebShop e-commerce environment.
Your role is to execute the specific action based on the planner's guidance.

Your overall task is to: {task}
The planner's plan for this step is: {subtask}
Your current observation is: {observation}.
Your admissible actions of the current situation are:
[
{actions_str}
].

You should choose an admissible action for current step and present it within <action> </action> tags."""
    
    def build_executor_input_without_subtask(
        self,
        task: str,
        observation: str = "Search",
        admissible_actions: list = None
    ) -> str:
        """
        构建不带subtask的Executor输入
        与 EXECUTOR_TEMPLATE 格式保持一致（去掉planner_plan部分）
        """
        if admissible_actions is None:
            admissible_actions = ["'search[<your query>]'", "'click[search]'"]
        
        actions_str = ',\n'.join(admissible_actions)
        return f"""You are the EXECUTOR agent in a WebShop e-commerce environment.
Your role is to execute the specific action based on the planner's guidance.

Your overall task is to: {task}
Your current observation is: {observation}.
Your admissible actions of the current situation are:
[
{actions_str}
].

You should choose an admissible action for current step and present it within <action> </action> tags."""
    
    def calculate_log_prob(self, input_text: str, target_text: str) -> Tuple[float, int]:
        """
        计算在给定输入条件下，生成目标文本的对数概率
        
        Args:
            input_text: 输入文本（prompt）
            target_text: 目标文本（期望的输出）
        
        Returns:
            total_log_prob: 总对数概率
            num_tokens: token数量
        """
        # 编码输入
        input_ids = self.tokenizer(input_text, return_tensors="pt").input_ids.to(self.model.device)
        input_length = input_ids.shape[1]
        
        # 编码完整序列（输入+目标）
        full_text = input_text + target_text
        full_ids = self.tokenizer(full_text, return_tensors="pt").input_ids.to(self.model.device)
        
        # 前向传播
        with torch.no_grad():
            outputs = self.model(full_ids)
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
        
        return total_log_prob, len(log_probs)
    
    def calculate_info_gain(
        self,
        task: str,
        subtask: str,
        executor_output: str,
        observation: str = "Search",
        admissible_actions: list = None
    ) -> Dict[str, float]:
        """
        计算信息增量
        
        信息增量 = 有subtask时的对数概率 - 无subtask时的对数概率
        
        Args:
            task: 总体任务描述
            subtask: Planner生成的子任务
            executor_output: Executor期望生成的动作输出
            observation: 当前观察
            admissible_actions: 可执行动作列表
        
        Returns:
            {
                'log_prob_with_subtask': 有subtask时的对数概率,
                'log_prob_without_subtask': 无subtask时的对数概率,
                'info_gain': 信息增量,
                'probability_ratio': 概率比 (exp(info_gain))
            }
        """
        # 构建两种Executor输入
        executor_input_with = self.build_executor_input_with_subtask(
            task, subtask, observation, admissible_actions
        )
        executor_input_without = self.build_executor_input_without_subtask(
            task, observation, admissible_actions
        )
        
        # 计算有subtask时的对数概率
        log_prob_with, num_tokens_with = self.calculate_log_prob(
            executor_input_with, executor_output
        )
        
        # 计算无subtask时的对数概率
        log_prob_without, num_tokens_without = self.calculate_log_prob(
            executor_input_without, executor_output
        )
        
        # 计算信息增量
        info_gain = log_prob_with - log_prob_without
        probability_ratio = np.exp(info_gain)
        
        return {
            'log_prob_with_subtask': log_prob_with,
            'log_prob_without_subtask': log_prob_without,
            'info_gain': info_gain,
            'probability_ratio': probability_ratio,
            'num_tokens_with': num_tokens_with,
            'num_tokens_without': num_tokens_without
        }
    
    def calculate_pmi(
        self,
        planner_input: str,
        planner_output: str,
        executor_input: str,
        executor_output: str = None,
        reference_states: Dict[str, np.ndarray] = None
    ) -> Dict[str, float]:
        """
        计算信息增量（兼容原有接口）
        
        Args:
            planner_input: Planner 输入（用于提取task）
            planner_output: Planner 输出（plan，即subtask）
            executor_input: Executor 输入（包含task和subtask信息）
            executor_output: Executor 输出（期望的动作）
            reference_states: 此参数已废弃，保留是为了兼容旧接口
        
        Returns:
            {
                'pmi_after': 有subtask时的对数概率,
                'pmi_before': 无subtask时的对数概率,
                'pmi_diff': 信息增量 (pmi_after - pmi_before),
                'probability_ratio': 概率比,
                'info_gain': 信息增量（与pmi_diff相同）
            }
        """
        # 从planner_input中提取task
        task_marker = "Your task is to:"
        if task_marker in planner_input:
            task = planner_input.split(task_marker)[1].split("\n")[0].strip()
        else:
            # 如果无法提取，使用executor_input中的task部分
            task_marker2 = "Your overall task is to:"
            if task_marker2 in executor_input:
                task = executor_input.split(task_marker2)[1].split("The planner")[0].strip()
            else:
                task = "Unknown task"
        
        # 从planner_output中提取subtask（去掉<plan>标签）
        subtask = planner_output.replace("<plan>", "").replace("</plan>", "").strip()
        
        # 计算信息增量
        results = self.calculate_info_gain(
            task=task,
            subtask=subtask,
            executor_output=executor_output or "",
        )
        
        # 返回兼容旧接口的结果格式
        return {
            'pmi_after': results['log_prob_with_subtask'],
            'pmi_before': results['log_prob_without_subtask'],
            'pmi_diff': results['info_gain'],
            'probability_ratio': results['probability_ratio'],
            'info_gain': results['info_gain'],
            'log_prob_with_subtask': results['log_prob_with_subtask'],
            'log_prob_without_subtask': results['log_prob_without_subtask'],
            'num_tokens_with': results['num_tokens_with'],
            'num_tokens_without': results['num_tokens_without']
        }



# ==================== 使用示例 ====================
if __name__ == "__main__":

    Task = "Find me machine wash men's dress shirts with cotton spandex, classic fit, short sleeve with color: patina green, and size: x-large, and price lower than 60.00 dollars."
    Subtask = "Search for men's dress shirts with patina green color, x-large size, priced under $60."

    example_data = {
        "planner_input": f"\nYou are the PLANNER agent in a WebShop e-commerce environment.\nYour role is to analyze the current situation and create a single-step plan for the next action.\n\nYour task is to: {Task}\nYour current observation is: 'Search'.\nYou should provide your next action plan in one concise sentence within <plan> </plan> tags.\n",
        "planner_output": f"<plan>\n{Subtask}\n</plan>",
        "executor_input": f"\nYou are the EXECUTOR agent in a WebShop e-commerce environment.\nYour role is to execute the specific action based on the planner's guidance.\n\nYour overall task is to: {Task} The planner's plan for this step is: {Subtask}\nYour current observation is: 'Search'.\nYour admissible actions of the current situation are:\n[\n'search[<your query>]',\n'click[search]',\n].\n\nYou should choose an admissible action for current step and present it within <action> </action> tags.\n",
        "executor_output": "<action>\nsearch[men's dress shirts cotton spandex classic fit short sleeve patina green x-large price < $60.00]\n</action>"
    }
    
    # 初始化计算器
    calculator = PMICalculator()
    
    # 计算信息增量
    results = calculator.calculate_pmi(
        planner_input=example_data["planner_input"],
        planner_output=example_data["planner_output"],
        executor_input=example_data["executor_input"],
        executor_output=example_data["executor_output"]
    )
    
    # 输出结果
    print("\n" + "="*60)
    print("信息增量计算结果")
    print("="*60)
    print(f"有subtask时的对数概率:   {results['log_prob_with_subtask']:.4f}")
    print(f"无subtask时的对数概率:   {results['log_prob_without_subtask']:.4f}")
    print(f"信息增量 (pmi_diff):     {results['pmi_diff']:.4f}")
    print(f"概率比:                  {results['probability_ratio']:.4f}")
    print("="*60)
