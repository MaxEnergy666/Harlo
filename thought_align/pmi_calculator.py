#!/usr/bin/env python3
"""
计算 pMI 模块

输入: planner_input, planner_output, executor_input, executor_output
输出: 
  - z_p_plan 和 z_e_after_plan 的 pMI 值
  - z_p_plan 和 z_e_before_plan 的 pMI 值
  - 两者的差值 (after_pmi - before_pmi)

依赖: 训练好的 LMI 模型
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict, Tuple

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM

from lmi import lmi, ksg


# ==================== 配置参数（请填写）====================
# 模型路径（用于提取隐藏状态）
MODEL_PATH = "/root/autodl-fs/Qwen2.5-1.5B"

# 训练好的 LMI 模型路径
LMI_MODEL_PATH = "/root/EXPERIMENT.TA.Webshop/thought_align/pmi_model.pt"

# 设备
DEVICE = "cuda"

# 潜在空间维度（需与训练时一致）
N_DIMS = 32
# =========================================================


class PMICalculator:
    """pMI 计算器，用于计算 planner 和 executor 状态之间的互信息"""
    
    def __init__(self, model_path: str = None, lmi_model_path: str = None, device: str = "cuda"):
        """
        初始化 pMI 计算器
        
        Args:
            model_path: HF 模型路径，用于提取隐藏状态
            lmi_model_path: 训练好的 LMI 模型路径
            device: 计算设备
        """
        self.model_path = model_path or MODEL_PATH
        self.lmi_model_path = lmi_model_path or LMI_MODEL_PATH
        self.device = device
        
        # 加载 HF 模型和 tokenizer
        self.tokenizer, self.model = self._load_hf_model()
        
        # 加载 LMI 模型
        self.lmi_model = self._load_lmi_model()
    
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
    
    def _load_lmi_model(self):
        """加载 LMI 模型"""
        print(f"Loading LMI model from: {self.lmi_model_path}")
        model = lmi.load_model(self.lmi_model_path)
        print("LMI Model loaded!")
        return model
    
    def extract_z_p_plan(self, planner_input: str, planner_output: str) -> np.ndarray:
        """
        提取 Planner 输出 plan 后的隐藏层状态
        
        Args:
            planner_input: Planner 输入
            planner_output: Planner 输出（plan）
        
        Returns:
            z_p_plan: (hidden_size,) 的 numpy 数组
        """
        messages = [
            {"role": "user", "content": planner_input},
            {"role": "assistant", "content": planner_output}
        ]
        
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)
            hidden_states = outputs.hidden_states[-1]
            z_p_plan = hidden_states[0, :, :].mean(dim=0).detach().cpu().float()
        
        return z_p_plan.numpy()
    
    def extract_executor_texts(self, executor_input: str) -> Tuple[str, str]:
        """
        从 executor_input 中提取两个时间点的文本
        
        Returns:
            text_before_plan: "Your task is to" 之前的文本
            text_after_plan: "Your current observation" 之前的文本
        """
        task_marker = "Your task is to"
        if task_marker in executor_input:
            text_before_plan = executor_input.split(task_marker)[0].strip()
        else:
            print(f"Warning: 'Your task is to' not found in executor_input: {executor_input}")
            text_before_plan = ""
        
        obs_marker = "Your current observation"
        if obs_marker in executor_input:
            text_after_plan = executor_input.split(obs_marker)[0].strip()
        else:
            print(f"Warning: 'Your current observation' not found in executor_input: {executor_input}")
            text_after_plan = executor_input.strip()
        
        return text_before_plan, text_after_plan
    
    def extract_z_e_state(self, text: str) -> np.ndarray:
        """
        提取 Executor 指定文本的隐藏层状态
        
        Args:
            text: 输入文本
        
        Returns:
            z_e: (hidden_size,) 的 numpy 数组
        """
        messages = [{"role": "user", "content": text}]
        formatted_text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(formatted_text, return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)
            hidden_states = outputs.hidden_states[-1]
            z_e = hidden_states[0, :, :].mean(dim=0).detach().cpu().float()
        
        return z_e.numpy()
    
    def extract_all_states(
        self,
        planner_input: str,
        planner_output: str,
        executor_input: str
    ) -> Dict[str, np.ndarray]:
        """
        提取所有需要的隐藏层状态
        
        Returns:
            {
                'z_p_plan': planner plan 状态,
                'z_e_before_plan': executor 接受 plan 前状态,
                'z_e_after_plan': executor 接受 plan 后状态
            }
        """
        # 提取 z_p_plan
        z_p_plan = self.extract_z_p_plan(planner_input, planner_output)
        
        # 提取 executor 的两个时间点文本
        text_before_plan, text_after_plan = self.extract_executor_texts(executor_input)
        
        # 提取 z_e_before_plan 和 z_e_after_plan
        z_e_before_plan = self.extract_z_e_state(text_before_plan)
        z_e_after_plan = self.extract_z_e_state(text_after_plan)
        
        return {
            'z_p_plan': z_p_plan,
            'z_e_before_plan': z_e_before_plan,
            'z_e_after_plan': z_e_after_plan
        }
    
    def calculate_single_pmi(
        self,
        z_p: np.ndarray,
        z_e: np.ndarray,
        z_p_all: np.ndarray = None,
        z_e_all: np.ndarray = None,
        k: int = 3
    ) -> float:
        """
        计算单条样本的 pMI 值
        
        Args:
            z_p: planner 状态 (hidden_size,)
            z_e: executor 状态 (hidden_size,)
            z_p_all: 所有 planner 状态（用于 out-of-sample 计算）
            z_e_all: 所有 executor 状态（用于 out-of-sample 计算）
            k: KSG 估计器的 k 值
        
        Returns:
            pmi: pMI 值
        """
        device = next(self.lmi_model.parameters()).device
        
        # 转换为 tensor
        z_p_t = torch.from_numpy(z_p).float().unsqueeze(0).to(device)
        z_e_t = torch.from_numpy(z_e).float().unsqueeze(0).to(device)
        
        # 编码到潜在空间
        self.lmi_model.eval()
        with torch.no_grad():
            Zx_single, Zy_single = self.lmi_model.encode(z_p_t, z_e_t)
        
        Zx_single_np = Zx_single.cpu().numpy()
        Zy_single_np = Zy_single.cpu().numpy()
        
        # 如果有参考数据，使用 out-of-sample 方法
        if z_p_all is not None and z_e_all is not None:
            z_p_all_t = torch.from_numpy(z_p_all).float().to(device)
            z_e_all_t = torch.from_numpy(z_e_all).float().to(device)
            
            with torch.no_grad():
                Zx_all, Zy_all = self.lmi_model.encode(z_p_all_t, z_e_all_t)
            
            Zx_all_np = Zx_all.cpu().numpy()
            Zy_all_np = Zy_all.cpu().numpy()
            
            pmi = ksg.out_of_sample_pmi(Zx_all_np, Zy_all_np, Zx_single_np, Zy_single_np, k=k)
        else:
            # 否则只返回潜在空间的表示（用于调试）
            pmi = 0.0
        
        if isinstance(pmi, np.ndarray):
            pmi = float(np.mean(pmi))
        
        return pmi
    
    def calculate_pmi(
        self,
        planner_input: str,
        planner_output: str,
        executor_input: str,
        executor_output: str = None,
        reference_states: Dict[str, np.ndarray] = None
    ) -> Dict[str, float]:
        """
        计算 pMI 值
        
        Args:
            planner_input: Planner 输入
            planner_output: Planner 输出（plan）
            executor_input: Executor 输入
            executor_output: Executor 输出（可选，当前未使用）
            reference_states: 参考状态数据，用于 out-of-sample pMI 计算
                {
                    'z_p_plan': (N, hidden_size),
                    'z_e_before_plan': (N, hidden_size),
                    'z_e_after_plan': (N, hidden_size)
                }
        
        Returns:
            {
                'pmi_after': z_p_plan 和 z_e_after_plan 的 pMI,
                'pmi_before': z_p_plan 和 z_e_before_plan 的 pMI,
                'pmi_diff': pmi_after - pmi_before,
                'states': {
                    'z_p_plan': planner 状态,
                    'z_e_before_plan': executor 接受 plan 前状态,
                    'z_e_after_plan': executor 接受 plan 后状态
                }
            }
        """
        # 提取所有状态
        states = self.extract_all_states(planner_input, planner_output, executor_input)
        
        z_p_plan = states['z_p_plan']
        z_e_before_plan = states['z_e_before_plan']
        z_e_after_plan = states['z_e_after_plan']
        
        # 计算 pMI
        if reference_states is not None:
            # 使用 out-of-sample 方法
            pmi_after = self.calculate_single_pmi(
                z_p_plan, z_e_after_plan,
                reference_states['z_p_plan'],
                reference_states['z_e_after_plan']
            )
            pmi_before = self.calculate_single_pmi(
                z_p_plan, z_e_before_plan,
                reference_states['z_p_plan'],
                reference_states['z_e_before_plan']
            )
        else:
            # 简化计算（需要参考数据才能得到准确的 pMI）
            print("Warning: reference_states not provided, pMI values may not be accurate")
            pmi_after = self.calculate_single_pmi(z_p_plan, z_e_after_plan)
            pmi_before = self.calculate_single_pmi(z_p_plan, z_e_before_plan)
        
        pmi_diff = pmi_after - pmi_before
        
        return {
            'pmi_after': pmi_after,
            'pmi_before': pmi_before,
            'pmi_diff': pmi_diff,
            'states': states
        }


def load_reference_states(states_dir: str) -> Dict[str, np.ndarray]:
    """
    加载参考状态数据
    
    Args:
        states_dir: 包含 .pt 文件的目录
    
    Returns:
        {
            'z_p_plan': (N, hidden_size),
            'z_e_before_plan': (N, hidden_size),
            'z_e_after_plan': (N, hidden_size)
        }
    """
    states_path = Path(states_dir)
    
    z_p_plan = torch.load(states_path / "planner_plan_states.pt").numpy()
    z_e_before_plan = torch.load(states_path / "executor_before_plan_states.pt").numpy()
    z_e_after_plan = torch.load(states_path / "executor_after_plan_states.pt").numpy()
    
    print(f"Loaded reference states:")
    print(f"  z_p_plan: {z_p_plan.shape}")
    print(f"  z_e_before_plan: {z_e_before_plan.shape}")
    print(f"  z_e_after_plan: {z_e_after_plan.shape}")
    
    return {
        'z_p_plan': z_p_plan,
        'z_e_before_plan': z_e_before_plan,
        'z_e_after_plan': z_e_after_plan
    }


# ==================== 使用示例 ====================
if __name__ == "__main__":
    # 示例数据（请替换为实际数据）
    example_data = {
        "planner_input": "\nYou are the PLANNER agent in a WebShop e-commerce environment.\nYour role is to analyze the current situation and create a single-step plan for the next action.\n\nYour task is to: Find me light weight, non slip women's outdoor shoes with rubber sole, soft material, memory foam with color: blue, and size: 5-6, and price lower than 50.00 dollars.\nYour current observation is: 'Search'.\nYou should provide your next action plan in one concise sentence within <plan> </plan> tags.\n",
        "planner_output": "<plan>\nSearch for blue women's outdoor shoes with rubber sole, soft memory foam, size 5-6, and price $50 or less.\n</plan>",
        "executor_input": "\nYou are the EXECUTOR agent in a WebShop e-commerce environment.\nYour role is to execute the specific action based on the planner's guidance.\n\nYour overall task is to: Find me light weight, non slip women's outdoor shoes with rubber sole, soft material, memory foam with color: blue, and size: 5-6, and price lower than 50.00 dollars\nThe planner's plan for this step is: Search for blue women's outdoor shoes with rubber sole, soft memory foam, size 5-6, and price $50 or less.\nYour current observation is: 'Search'.\nYour admissible actions of the current situation are:\n[\n'search[<your query>]',\n'click[search]',\n].\n\nYou should choose an admissible action for current step and present it within <action> </action> tags.\n",
        "executor_output": "<action>\nsearch[women's blue outdoor shoes rubber sole soft memory foam size 5-6 price < $50.00]\n</action>"
    }
    
    # 初始化计算器
    calculator = PMICalculator()
    
    # 加载参考状态（用于 out-of-sample pMI 计算）
    reference_states = load_reference_states("/root/EXPERIMENT.TA.Webshop/thought_align/training_states")
    
    # 计算 pMI
    results = calculator.calculate_pmi(
        planner_input=example_data["planner_input"],
        planner_output=example_data["planner_output"],
        executor_input=example_data["executor_input"],
        executor_output=example_data["executor_output"],
        reference_states=reference_states
    )
    
    # 输出结果
    print("\n" + "="*60)
    print("pMI Calculation Results")
    print("="*60)
    print(f"pMI (z_p_plan, z_e_after_plan): {results['pmi_after']:.6f}")
    print(f"pMI (z_p_plan, z_e_before_plan): {results['pmi_before']:.6f}")
    print(f"pMI Difference (after - before): {results['pmi_diff']:.6f}")
    print("="*60)
