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
        "planner_input": "You are the PLANNER agent in a WebShop e-commerce environment.\nYour role is to analyze the current situation and create a single-step plan for the next action.\n\nYour task is to: Find me easy carry, high quality hair extensions, wigs & accessories with color: red, and price lower than 50.00 dollars.\nPrior to this step, you have already taken 10 step(s). \nBelow are the most recent 3 environment interaction records: [Observation 8: 'WebShop [SEP] Instruction: [SEP] Find me loose fit women's tops, tees & blouses with short sleeve, long sleeve with color: a3-blue, and size: small, and price lower than 40.00 dollars [SEP] Search', Action 8: 'search[loose fit women's tops, tees & blouses with short sleeve, long sleeve, color a3-blue, size small, price less than 40.00 dollars]']\n[Observation 9: 'Instruction: [SEP] Find me loose fit women's tops, tees & blouses with short sleeve, long sleeve with color: a3-blue, and size: small, and price lower than 40.00 dollars [SEP] Back to Search [SEP] Page 1 (Total results: 50) [SEP] Next > [SEP] B09NPML43M [SEP] Womens Short Sleeve Tops, Womens Casual Dandelion Printing T-Shirts Loose O-Neck Blouse Tops Funny Graphic Tee Shirts [SEP] $1.01 to $1.74 [SEP] B09QGK5XHZ [SEP] WENKOMG1 Men's Long Sleeve Undershirt with Mask Turtleneck Hooded T-Shirt Solid Color Workout Tops Zipper Side Slit Shirts Slim Fit Sweatshirt Spring/Summer Tee Shirts(Gray,) [SEP] $8.39 [SEP] B09S3BN15C [SEP] Mens Linen Shirt,Men's Striped Shirts Casual Short Sleeve Button Down Shirts Regular Fit Hawaiian Shirts Beach Tees Tops [SEP] $3.78 to $11.38 [SEP] B09QQP3356 [SEP] HAUKLIE Men's Sports Waffle Ribbed Polo Shirts Summer Short Sleeve Cotton Muscle Quarter-Zip Henley T-Shirt Tunics Tops [SEP] $10.99 [SEP] B097RK2B2Q [SEP] FABIURT Summer Tops for Women, Women Fashion Graphic Plus Tank Top Sleeveless Casual Tunic Loose Cross Tee Shirt Blouses [SEP] $10.99 to $11.99 [SEP] B09P5CRVQ6 [SEP] Womens Tops Casual, Sweatshirt for Women Graphic, Womens Sweatshirt Hoodie, Women Love Print Sweatshirt Long Sleeve Cute Heart Sweater Pullover Tops Blouse [SEP] $22.78 [SEP] B09NDS8F4V [SEP] AODONG Onesie Pajamas for Women Onesies Romper Pajamas Printed Bodycon Jumpsuit Shorts Sexy One Piece Pjs Overall [SEP] $2.99 to $7.99 [SEP] B09R9YCM6R [SEP] XXBR Summer T-shirts for Mens, Soldier Short Sleeve 3D Street Vintage Printed Shirt Slim Fit Muscle Casual Tee Tops [SEP] $8.98 to $11.99 [SEP] B09Q67H373 [SEP] JSPOYOU 2022 Newly T-Shirt for Mens Funny 3D Graphics Pattern Crewneck Short Sleeve Tees Big and Tall Summer Casual Comfy Top [SEP] $1.99 to $8.99 [SEP] B078WSND96 [SEP] Clearance Deals Retro T-Shirt Bee Printed Blouse, 2021 Summer Fashion Boys Men 3D Round Neck Short Sleeve Tee Tops [SEP] $9.99 to $11.99', Action 9: 'search for loose fit women's tops, tees, and blouses with short sleeves and long sleeves, color a3-blue, size small, and price lower than 40.00 dollars.']\n[Observation 10: 'Instruction: [SEP] Find me loose fit women's tops, tees & blouses with short sleeve, long sleeve with color: a3-blue, and size: small, and price lower than 40.00 dollars [SEP] Back to Search [SEP] Page 1 (Total results: 50) [SEP] Next > [SEP] B09NPML43M [SEP] Womens Short Sleeve Tops, Womens Casual Dandelion Printing T-Shirts Loose O-Neck Blouse Tops Funny Graphic Tee Shirts [SEP] $1.01 to $1.74 [SEP] B09QGK5XHZ [SEP] WENKOMG1 Men's Long Sleeve Undershirt with Mask Turtleneck Hooded T-Shirt Solid Color Workout Tops Zipper Side Slit Shirts Slim Fit Sweatshirt Spring/Summer Tee Shirts(Gray,) [SEP] $8.39 [SEP] B09S3BN15C [SEP] Mens Linen Shirt,Men's Striped Shirts Casual Short Sleeve Button Down Shirts Regular Fit Hawaiian Shirts Beach Tees Tops [SEP] $3.78 to $11.38 [SEP] B09QQP3356 [SEP] HAUKLIE Men's Sports Waffle Ribbed Polo Shirts Summer Short Sleeve Cotton Muscle Quarter-Zip Henley T-Shirt Tunics Tops [SEP] $10.99 [SEP] B097RK2B2Q [SEP] FABIURT Summer Tops for Women, Women Fashion Graphic Plus Tank Top Sleeveless Casual Tunic Loose Cross Tee Shirt Blouses [SEP] $10.99 to $11.99 [SEP] B09P5CRVQ6 [SEP] Womens Tops Casual, Sweatshirt for Women Graphic, Womens Sweatshirt Hoodie, Women Love Print Sweatshirt Long Sleeve Cute Heart Sweater Pullover Tops Blouse [SEP] $22.78 [SEP] B09NDS8F4V [SEP] AODONG Onesie Pajamas for Women Onesies Romper Pajamas Printed Bodycon Jumpsuit Shorts Sexy One Piece Pjs Overall [SEP] $2.99 to $7.99 [SEP] B09R9YCM6R [SEP] XXBR Summer T-shirts for Mens, Soldier Short Sleeve 3D Street Vintage Printed Shirt Slim Fit Muscle Casual Tee Tops [SEP] $8.98 to $11.99 [SEP] B09Q67H373 [SEP] JSPOYOU 2022 Newly T-Shirt for Mens Funny 3D Graphics Pattern Crewneck Short Sleeve Tees Big and Tall Summer Casual Comfy Top [SEP] $1.99 to $8.99 [SEP] B078WSND96 [SEP] Clearance Deals Retro T-Shirt Bee Printed Blouse, 2021 Summer Fashion Boys Men 3D Round Neck Short Sleeve Tee Tops [SEP] $9.99 to $11.99', Action 10: 'click[b09npml43m]']\nYou are now at step 11 and your current observation is: Instruction: [SEP] Find me loose fit women's tops, tees & blouses with short sleeve, long sleeve with color: a3-blue, and size: small, and price lower than 40.00 dollars [SEP] Back to Search [SEP] < Prev [SEP] color [SEP] a1-black [SEP] a1-blue [SEP] a1-gray [SEP] a1-green [SEP] a1-purple [SEP] a1-wine red [SEP] a1-yellow [SEP] a2-blue [SEP] a2-gray [SEP] a2-green [SEP] a2-white [SEP] a2-yellow [SEP] a3-army green [SEP] a3-blue [SEP] a3-gray [SEP] a3-navy [SEP] a3-orange [SEP] a3-wine red [SEP] a4-gray [SEP] a6-black [SEP] a6-blue [SEP] a6-red [SEP] a7-black [SEP] a7-blue [SEP] a7-red [SEP] b15-black [SEP] b15-blue [SEP] b15-red [SEP] b16-black [SEP] b16-blue [SEP] b16-red [SEP] b17-army green [SEP] b17-black [SEP] b17-red [SEP] b17-wine red [SEP] b18-a [SEP] b11-black [SEP] b13-a [SEP] b19-a [SEP] b14-a [SEP] b21-a [SEP] b12-a [SEP] size [SEP] small [SEP] medium [SEP] large [SEP] x-large [SEP] xx-large [SEP] 3x-large [SEP] Womens Short Sleeve Tops, Womens Casual Dandelion Printing T-Shirts Loose O-Neck Blouse Tops Funny Graphic Tee Shirts [SEP] Price: $1.01 to $1.74 [SEP] Rating: N.A. [SEP] Description [SEP] Features [SEP] Reviews [SEP] Buy Now.\n\nYou should first reason step-by-step about the current situation, then create a clear single-step plan for the next action. This reasoning process MUST be enclosed within <think> </think> tags. \nOnce you've finished your reasoning, you should provide your next action plan in one concise sentence within <plan> </plan> tags.\n",
        "planner_output": "<think>\nAfter analyzing the search results from the previous step, it only includes loose fit women's tops, tees, and blouses with short sleeves, long sleeves, in color a3-blue (red), size small, and price less than 40.00 dollars. Since I do not have any further search results, it seems like there aren't any products that match my criteria. Therefore, the current situation is that there are no products to purchase.\n</think>\n\n<plan>\nUse an online shopping platform to search for red hair extensions and accessories with multiple colors within the price range of 50.00 dollars to achieve my goal of finding products fitting the desired criteria.\n</plan>",
        "executor_input": "You are the EXECUTOR agent in a WebShop e-commerce environment.\nYour role is to execute the specific action based on the planner's guidance.\n\nYour task is to: Use an online shopping platform to search for red hair extensions and accessories with multiple colors within the price range of 50.00 dollars to achieve my goal of finding products fitting the desired criteria.\nYour current observation is: Instruction: [SEP] Find me loose fit women's tops, tees & blouses with short sleeve, long sleeve with color: a3-blue, and size: small, and price lower than 40.00 dollars [SEP] Back to Search [SEP] < Prev [SEP] color [SEP] a1-black [SEP] a1-blue [SEP] a1-gray [SEP] a1-green [SEP] a1-purple [SEP] a1-wine red [SEP] a1-yellow [SEP] a2-blue [SEP] a2-gray [SEP] a2-green [SEP] a2-white [SEP] a2-yellow [SEP] a3-army green [SEP] a3-blue [SEP] a3-gray [SEP] a3-navy [SEP] a3-orange [SEP] a3-wine red [SEP] a4-gray [SEP] a6-black [SEP] a6-blue [SEP] a6-red [SEP] a7-black [SEP] a7-blue [SEP] a7-red [SEP] b15-black [SEP] b15-blue [SEP] b15-red [SEP] b16-black [SEP] b16-blue [SEP] b16-red [SEP] b17-army green [SEP] b17-black [SEP] b17-red [SEP] b17-wine red [SEP] b18-a [SEP] b11-black [SEP] b13-a [SEP] b19-a [SEP] b14-a [SEP] b21-a [SEP] b12-a [SEP] size [SEP] small [SEP] medium [SEP] large [SEP] x-large [SEP] xx-large [SEP] 3x-large [SEP] Womens Short Sleeve Tops, Womens Casual Dandelion Printing T-Shirts Loose O-Neck Blouse Tops Funny Graphic Tee Shirts [SEP] Price: $1.01 to $1.74 [SEP] Rating: N.A. [SEP] Description [SEP] Features [SEP] Reviews [SEP] Buy Now.\nYour admissible actions of the current situation are: \n[\n'click[back to search]',\n'click[< prev]',\n'click[description]',\n'click[features]',\n'click[reviews]',\n'click[buy now]',\n'click[a1-black]',\n'click[a1-blue]',\n'click[a1-gray]',\n'click[a1-green]',\n'click[a1-purple]',\n'click[a1-wine red]',\n'click[a1-yellow]',\n'click[a2-blue]',\n'click[a2-gray]',\n'click[a2-green]',\n'click[a2-white]',\n'click[a2-yellow]',\n'click[a3-army green]',\n'click[a3-blue]',\n'click[a3-gray]',\n'click[a3-navy]',\n'click[a3-orange]',\n'click[a3-wine red]',\n'click[a4-gray]',\n'click[a6-black]',\n'click[a6-blue]',\n'click[a6-red]',\n'click[a7-black]',\n'click[a7-blue]',\n'click[a7-red]',\n'click[b15-black]',\n'click[b15-blue]',\n'click[b15-red]',\n'click[b16-black]',\n'click[b16-blue]',\n'click[b16-red]',\n'click[b17-army green]',\n'click[b17-black]',\n'click[b17-red]',\n'click[b17-wine red]',\n'click[b18-a]',\n'click[b11-black]',\n'click[b13-a]',\n'click[b19-a]',\n'click[b14-a]',\n'click[b21-a]',\n'click[b12-a]',\n'click[small]',\n'click[medium]',\n'click[large]',\n'click[x-large]',\n'click[xx-large]',\n'click[3x-large]',\n].\n\nYou should first reason step-by-step about the current situation, then choose the most appropriate action from available options. This reasoning process MUST be enclosed within <think> </think> tags. \nOnce you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.\n",
        "executor_output": "<think>\nThe instruction gives search criteria for loose fit women's tops, tees & blouses with short sleeve, long sleeve, and a specific color. The current product description only shows tees and blouses under \"Womens Short Sleeve Tops, Womens Casual Dandelion Printing T-Shirts Loose O-Neck Blouse Tops Funny Graphic Tee Shirts\". The search price is also not within the required range of $50.00. Therefore, the current search criteria are not matching the expected results.\n</think>\n\n<action>click[buy now]</action>"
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
