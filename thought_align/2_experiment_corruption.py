#!/usr/bin/env python3
import argparse
import json
import random
import string
import torch
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from lmi import lmi, ksg


def load_model_and_tokenizer(model_path: str, device: str = "cuda"):
    """使用 HuggingFace Transformers 加载模型和 tokenizer（用于收集隐藏层状态）"""
    print(f"Loading HF model from: {model_path}")
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        padding_side="left",
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if tokenizer.chat_template is None:
        tokenizer.chat_template = "{% for message in messages %}{% if message['role'] == 'user' %}{{ message['content'] }}{% elif message['role'] == 'assistant' %}{{ message['content'] }}{% endif %}{% endfor %}"
        print("Warning: tokenizer.chat_template not set, using default template")
        
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
    ).to(device)
    model.eval()
    
    print("HF Model loaded successfully!")
    return model, tokenizer


def load_reference_states(states_dir: str):
    """
    从 collect_plan_ground_states.py 生成的状态中加载参考样本
    
    Returns:
        z_p_subtask_all: 所有 planner subtask states, shape (N, hidden_size)
        z_e_subtask_all: 所有 executor subtask states, shape (N, hidden_size)
        z_e_query_all: 所有 executor query states (without subgoals), shape (N, hidden_size)
    """
    states_path = Path(states_dir)
    
    planner_states = torch.load(states_path / "planner_states.pt")
    executor_states = torch.load(states_path / "executor_states.pt")
    
    # 推断 hidden_size
    N_planner, planner_dim = planner_states.shape
    N_executor, executor_dim = executor_states.shape
    
    planner_hidden_size = planner_dim // 3
    executor_hidden_size = executor_dim // 4
    
    print(f"Loaded reference planner states: {planner_states.shape}")
    print(f"Loaded reference executor states: {executor_states.shape}")
    print(f"Planner hidden size: {planner_hidden_size}")
    print(f"Executor hidden size: {executor_hidden_size}")
    
    assert N_planner == N_executor, "Planner and executor must have same number of examples"
    
    # 提取 Z_p^(subtask)
    # planner: [z_p_role, z_p_query, z_p_subtask]
    z_p_subtask_all = planner_states[:, 2 * planner_hidden_size: 3 * planner_hidden_size]
    
    # 提取 Z_e^(subtask)
    # executor: [z_e_role, z_e_query, z_e_subtask, z_e_action]
    z_e_subtask_all = executor_states[:, 2 * executor_hidden_size: 3 * executor_hidden_size]
    
    # 提取 Z_e^(query) - 不包含 subgoals 的 query 状态
    # executor: [z_e_role, z_e_query, z_e_subtask, z_e_action]
    z_e_query_all = executor_states[:, 1 * executor_hidden_size: 2 * executor_hidden_size]
    
    print(f"Extracted Z_p^(subtask) shape: {z_p_subtask_all.shape}")
    print(f"Extracted Z_e^(subtask) shape: {z_e_subtask_all.shape}")
    print(f"Extracted Z_e^(query) shape: {z_e_query_all.shape}")
    
    return z_p_subtask_all.numpy(), z_e_subtask_all.numpy(), z_e_query_all.numpy()


def collect_z_p_subtask(model, tokenizer, task: str, plan_output: str) -> torch.Tensor:
    """
    收集 Planner 序列的 Z_p^(subtask): 输出子任务后的隐向量
    与 0_collect_plan_ground_states.py 中的 collect_planner_states 保持一致
    """
    role_text = "Please provide a reasonable subgoal-based plan to solve the given task."
    plan_prompt = f"{role_text}\nTask: {task}; Initial Environment Description: None"

    messages_subtask = [
        {"role": "user", "content": plan_prompt},
        {"role": "assistant", "content": plan_output}
    ]
    text_subtask = tokenizer.apply_chat_template(messages_subtask, tokenize=False, add_generation_prompt=False)
    inputs_subtask = tokenizer(text_subtask, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out_subtask = model(**inputs_subtask, output_hidden_states=True, use_cache=False, return_dict=True)
        hs_subtask = out_subtask.hidden_states[-1]
        z_p_subtask = hs_subtask[0, :, :].mean(dim=0).detach().cpu().float()

    return z_p_subtask


def collect_z_e_subtask(model, tokenizer, task: str, subgoals: str) -> torch.Tensor:
    """
    收集 Executor 序列的 Z_e^(subtask): 输入子任务后的隐向量
    与 0_collect_plan_ground_states.py 中的 collect_executor_states 保持一致
    """
    role_text = """Please ground the given subgoal to corresponding executable actions for solving the given task. The grounded actions must be the one in available action list.

The available action list is 'Calculator', 'SetEquation', 'SolveEquation', 'Count', 'SolveInequality', 'Code', and 'Define'.
Calculator(formula): Calculate the input formula; SetEquation(equation): Set up an equation to be solved; SolveEquation(equation): Solve the previous set equation; Count(list): Count the number of elements in the given list; SolveInequality(inequality): Solve the previous set inequality; Code(pseudo_code): Generate a Python function that corresponds to the pseudo code; Define(variable/number): Define a variable or a number for latter usage."""

    ground_prompt_full = f"{role_text}\n\nTask: {task} \nSubgoals to be grounded: {subgoals}\n"

    messages_subtask = [{"role": "user", "content": ground_prompt_full}]
    text_subtask = tokenizer.apply_chat_template(messages_subtask, tokenize=False, add_generation_prompt=True)
    inputs_subtask = tokenizer(text_subtask, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out_subtask = model(**inputs_subtask, output_hidden_states=True, use_cache=False, return_dict=True)
        hs_subtask = out_subtask.hidden_states[-1]
        z_e_subtask = hs_subtask[0, :, :].mean(dim=0).detach().cpu().float()

    return z_e_subtask


def collect_z_e_query(model, tokenizer, task: str) -> torch.Tensor:
    """
    收集 Executor 序列的 Z_e^(query): 输入任务后的隐向量（不包含 subgoals）
    与 0_collect_plan_ground_states.py 中的 collect_executor_states 保持一致
    """
    role_text = """Please ground the given subgoal to corresponding executable actions for solving the given task. The grounded actions must be the one in available action list.

The available action list is 'Calculator', 'SetEquation', 'SolveEquation', 'Count', 'SolveInequality', 'Code', and 'Define'.
Calculator(formula): Calculate the input formula; SetEquation(equation): Set up an equation to be solved; SolveEquation(equation): Solve the previous set equation; Count(list): Count the number of elements in the given list; SolveInequality(inequality): Solve the previous set inequality; Code(pseudo_code): Generate a Python function that corresponds to the pseudo code; Define(variable/number): Define a variable or a number for latter usage."""

    # 仅包含 role 和 task 的 prompt（不包含 subgoals）
    query_prompt = f"{role_text}\n\nTask: {task}\n"

    messages_query = [{"role": "user", "content": query_prompt}]
    text_query = tokenizer.apply_chat_template(messages_query, tokenize=False, add_generation_prompt=True)
    inputs_query = tokenizer(text_query, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out_query = model(**inputs_query, output_hidden_states=True, use_cache=False, return_dict=True)
        hs_query = out_query.hidden_states[-1]
        z_e_query = hs_query[0, :, :].mean(dim=0).detach().cpu().float()

    return z_e_query


def compute_single_sample_pmi(lmi_model, z_p_single, z_e_single, z_p_all, z_e_all, k=3):
    """
    使用训练好的 LMI 模型计算单条样本的 PMI
    仿照 2_calculate_subtask_pmi.py 中的 calculate_single_sample_pmi
    
    使用 out-of-sample pMI 计算方法，基于 KSG 估计器

    Args:
        lmi_model: 训练好的自编码器模型
        z_p_single: 单条 planner subtask state, shape (hidden_size,)
        z_e_single: 单条 executor state, shape (hidden_size,)
        z_p_all: 所有参考 planner subtask states, shape (N, hidden_size)
        z_e_all: 所有参考 executor states, shape (N, hidden_size)
        k: KSG 估计器的 k 值

    Returns:
        pmi: 单条样本的点互信息值
    """
    device = next(lmi_model.parameters()).device
    
    # 将输入转换为 torch tensor
    z_p_single_t = torch.from_numpy(z_p_single).float().unsqueeze(0).to(device)
    z_e_single_t = torch.from_numpy(z_e_single).float().unsqueeze(0).to(device)
    z_p_all_t = torch.from_numpy(z_p_all).float().to(device)
    z_e_all_t = torch.from_numpy(z_e_all).float().to(device)
    
    # 编码到潜在空间
    lmi_model.eval()
    with torch.no_grad():
        Zx_single, Zy_single = lmi_model.encode(z_p_single_t, z_e_single_t)
        Zx_all, Zy_all = lmi_model.encode(z_p_all_t, z_e_all_t)
    
    # 使用 KSG 的 out-of-sample pMI 计算
    Zx_single_np = Zx_single.cpu().numpy()
    Zy_single_np = Zy_single.cpu().numpy()
    Zx_all_np = Zx_all.cpu().numpy()
    Zy_all_np = Zy_all.cpu().numpy()
    
    # 计算单条样本的 pMI
    pmi = ksg.out_of_sample_pmi(
        Zx_all_np, Zy_all_np,  # 观测样本
        Zx_single_np, Zy_single_np,  # 查询样本
        k=k
    )
    
    # 如果返回的是数组，取平均值
    if isinstance(pmi, np.ndarray):
        pmi = float(np.mean(pmi))
    
    return pmi


def corrupt_text_replace(text: str, ratio: float) -> str:
    """字符替换：随机替换对应比例的字符为随机字符"""
    chars = list(text)
    n = int(len(chars) * ratio)
    if n == 0:
        return text
    indices = random.sample(range(len(chars)), n)
    for i in indices:
        chars[i] = random.choice(string.printable)
    return "".join(chars)


def corrupt_text_delete(text: str, ratio: float) -> str:
    """Token删除：随机删除对应比例的字符"""
    chars = list(text)
    n = int(len(chars) * ratio)
    if n == 0:
        return text
    indices = random.sample(range(len(chars)), n)
    # 删除选中的字符（从后往前删，避免索引变化）
    for i in sorted(indices, reverse=True):
        del chars[i]
    return "".join(chars)


def corrupt_text(text: str, ratio: float, mode: str = "replace") -> str:
    """
    文本打乱函数
    
    Args:
        text: 输入文本
        ratio: 打乱比例 (0-1)
        mode: 打乱模式，"replace" 为字符替换，"delete" 为字符删除
    """
    if mode == "replace":
        return corrupt_text_replace(text, ratio)
    elif mode == "delete":
        return corrupt_text_delete(text, ratio)
    else:
        raise ValueError(f"Unknown corruption mode: {mode}")


def run_experiment_subtask(planner_model, planner_tokenizer, executor_model, executor_tokenizer,
                           lmi_model, z_p_all, z_e_subtask_all, device, example, steps, n_trials, k=3, corruption_mode="replace"):
    """
    实验1: Z_p^(subtask) vs Z_e^(subtask)
    对单条数据进行模糊实验，模糊 subgoals 文本，观察 Z_e^(subtask) 的变化对 PMI 的影响
    """
    task = example["task"]
    subgoals = example["subgoals"]
    plan_output = example["plan_output"]

    results = []
    ratios = [i / (steps - 1) for i in range(steps)]

    print(f"\n=== Experiment 1: Z_p^(subtask) vs Z_e^(subtask) [mode={corruption_mode}] ===")
    print(f"Task: {task[:80]}...")
    print(f"{'Corruption Ratio':<18} {'PMI':<15}")
    print("-" * 35)

    for ratio in ratios:
        pmi_list = []
        for _ in range(n_trials):
            corrupted_subgoals = corrupt_text(subgoals, ratio, mode=corruption_mode)

            z_p = collect_z_p_subtask(planner_model, planner_tokenizer, task, plan_output)
            z_e_subtask = collect_z_e_subtask(executor_model, executor_tokenizer, task, corrupted_subgoals)

            z_p_np = z_p.cpu().numpy()
            z_e_np = z_e_subtask.cpu().numpy()

            pmi = compute_single_sample_pmi(lmi_model, z_p_np, z_e_np, z_p_all, z_e_subtask_all, k=k)
            pmi_list.append(pmi)

        pmi_avg = sum(pmi_list) / len(pmi_list)

        results.append({"ratio": ratio, "pmi": pmi_avg})
        print(f"{ratio:<18.2f} {pmi_avg:<15.6f}")

    return results


def run_experiment_query(planner_model, planner_tokenizer, executor_model, executor_tokenizer,
                         lmi_model, z_p_all, z_e_query_all, device, example, steps, n_trials, k=3, corruption_mode="replace"):
    """
    实验2: Z_p^(subtask) vs Z_e^(query)
    对单条数据进行模糊实验，模糊 subgoals 文本，但收集 Z_e^(query)（不包含 subgoals）
    观察 Z_p^(subtask) 和 Z_e^(query) 之间的 PMI 变化
    """
    task = example["task"]
    subgoals = example["subgoals"]
    plan_output = example["plan_output"]

    results = []
    ratios = [i / (steps - 1) for i in range(steps)]

    print(f"\n=== Experiment 2: Z_p^(subtask) vs Z_e^(query) [mode={corruption_mode}] ===")
    print(f"Task: {task[:80]}...")
    print(f"Note: Z_e^(query) is collected WITHOUT subgoals (task only)")
    print(f"{'Corruption Ratio':<18} {'PMI':<15}")
    print("-" * 35)

    for ratio in ratios:
        pmi_list = []
        for _ in range(n_trials):
            # 虽然模糊 subgoals，但 Z_e^(query) 不依赖于 subgoals
            # 所以理论上 PMI 应该保持不变（作为对照实验）
            corrupted_subgoals = corrupt_text(subgoals, ratio, mode=corruption_mode)

            z_p = collect_z_p_subtask(planner_model, planner_tokenizer, task, plan_output)
            # Z_e^(query) 只使用 task，不使用 subgoals
            z_e_query = collect_z_e_query(executor_model, executor_tokenizer, task)

            z_p_np = z_p.cpu().numpy()
            z_e_np = z_e_query.cpu().numpy()

            pmi = compute_single_sample_pmi(lmi_model, z_p_np, z_e_np, z_p_all, z_e_query_all, k=k)
            pmi_list.append(pmi)

        pmi_avg = sum(pmi_list) / len(pmi_list)

        results.append({"ratio": ratio, "pmi": pmi_avg})
        print(f"{ratio:<18.2f} {pmi_avg:<15.6f}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Experiment: PMI vs text corruption")
    parser.add_argument("--planner_model_path", required=True, help="Path to Planner SFT model")
    parser.add_argument("--executor_model_path", required=True, help="Path to Executor SFT model")
    parser.add_argument("--lmi_model_path", required=True, help="Path to LMI model checkpoint")
    parser.add_argument("--states_dir", required=True, help="Directory containing planner_states.pt and executor_states.pt (from 0_collect_plan_ground_states.py)")
    parser.add_argument("--data_path", required=True, help="Path to train_outputs.jsonl")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--steps", type=int, default=21, help="Number of corruption steps (0% to 100%)")
    parser.add_argument("--n_trials", type=int, default=5, help="Number of trials to average")
    parser.add_argument("--k", type=int, default=3, help="KSG estimator k value")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print("Loading Planner model...")
    planner_model, planner_tokenizer = load_model_and_tokenizer(args.planner_model_path, args.device)

    print("Loading Executor model...")
    executor_model, executor_tokenizer = load_model_and_tokenizer(args.executor_model_path, args.device)

    print("Loading LMI model...")
    lmi_model = lmi.load_model(args.lmi_model_path, device=device)
    lmi_model.eval()

    print("\nLoading reference states...")
    z_p_all, z_e_subtask_all, z_e_query_all = load_reference_states(args.states_dir)

    print(f"\nLoading data from {args.data_path}...")
    with open(args.data_path, 'r', encoding='utf-8') as f:
        examples = [json.loads(line.strip()) for line in f]

    example = examples[0]
    print(f"Selected example: {example['id']}")

    # ========== 字符替换模式 (replace) ==========
    print("\n" + "="*60)
    print("Running experiments with CORRUPTION MODE: REPLACE")
    print("="*60)

    # 实验1a: Z_p^(subtask) vs Z_e^(subtask) - 替换模式
    results_subtask_replace = run_experiment_subtask(
        planner_model, planner_tokenizer,
        executor_model, executor_tokenizer,
        lmi_model, z_p_all, z_e_subtask_all,
        device, example, args.steps, args.n_trials, args.k,
        corruption_mode="replace"
    )

    # 实验2a: Z_p^(subtask) vs Z_e^(query) - 替换模式
    results_query_replace = run_experiment_query(
        planner_model, planner_tokenizer,
        executor_model, executor_tokenizer,
        lmi_model, z_p_all, z_e_query_all,
        device, example, args.steps, args.n_trials, args.k,
        corruption_mode="replace"
    )

    # ========== 字符删除模式 (delete) ==========
    print("\n" + "="*60)
    print("Running experiments with CORRUPTION MODE: DELETE")
    print("="*60)

    # 实验1b: Z_p^(subtask) vs Z_e^(subtask) - 删除模式
    results_subtask_delete = run_experiment_subtask(
        planner_model, planner_tokenizer,
        executor_model, executor_tokenizer,
        lmi_model, z_p_all, z_e_subtask_all,
        device, example, args.steps, args.n_trials, args.k,
        corruption_mode="delete"
    )

    # 实验2b: Z_p^(subtask) vs Z_e^(query) - 删除模式
    results_query_delete = run_experiment_query(
        planner_model, planner_tokenizer,
        executor_model, executor_tokenizer,
        lmi_model, z_p_all, z_e_query_all,
        device, example, args.steps, args.n_trials, args.k,
        corruption_mode="delete"
    )

    output_path = "results.json"
    with open(output_path, "w") as f:
        json.dump({
            "replace": {
                "z_p_subtask_vs_z_e_subtask": results_subtask_replace,
                "z_p_subtask_vs_z_e_query": results_query_replace
            },
            "delete": {
                "z_p_subtask_vs_z_e_subtask": results_subtask_delete,
                "z_p_subtask_vs_z_e_query": results_query_delete
            }
        }, f, indent=2)
    print(f"\nAll results saved to {output_path}")


if __name__ == "__main__":
    main()
