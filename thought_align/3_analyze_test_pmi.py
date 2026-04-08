#!/usr/bin/env python3
"""
分析test.jsonl中每条样本的PMI与正确性之间的关系

流程:
1. 对每条样本提取 Z_p^(subtask), Z_e^(subtask), Z_e^(query)
2. 计算 PMI(Z_p^(subtask), Z_e^(subtask))
3. 计算 PMI(Z_p^(subtask), Z_e^(query))
4. 计算 R1 = PMI(Z_p, Z_e_subtask) - PMI(Z_p, Z_e_query)
5. 判断pred和answer是否相同，得到正确性(0/1)
6. 计算R1与正确性之间的相关系数
"""

import argparse
import json
import torch
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from scipy.stats import pearsonr, spearmanr
from lmi import lmi, ksg


def load_model_and_tokenizer(model_path: str, device: str = "cuda"):
    """使用 HuggingFace Transformers 加载模型和 tokenizer"""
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


def collect_z_p_subtask(model, tokenizer, task: str, subgoals: list) -> torch.Tensor:
    """
    收集 Planner 序列的 Z_p^(subtask): 输出子任务后的隐向量
    """
    role_text = "Please provide a reasonable subgoal-based plan to solve the given task."
    plan_prompt = f"{role_text}\nTask: {task}; Initial Environment Description: None"
    
    # 将subgoals列表转换为字符串
    if isinstance(subgoals, list):
        subgoals_str = " ".join(subgoals)
    else:
        subgoals_str = subgoals

    messages_subtask = [
        {"role": "user", "content": plan_prompt},
        {"role": "assistant", "content": subgoals_str}
    ]
    text_subtask = tokenizer.apply_chat_template(messages_subtask, tokenize=False, add_generation_prompt=False)
    inputs_subtask = tokenizer(text_subtask, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out_subtask = model(**inputs_subtask, output_hidden_states=True, use_cache=False, return_dict=True)
        hs_subtask = out_subtask.hidden_states[-1]
        z_p_subtask = hs_subtask[0, :, :].mean(dim=0).detach().cpu().float()

    return z_p_subtask


def collect_z_e_subtask(model, tokenizer, task: str, subgoals) -> torch.Tensor:
    """
    收集 Executor 序列的 Z_e^(subtask): 输入子任务后的隐向量
    """
    role_text = """Please ground the given subgoal to corresponding executable actions for solving the given task. The grounded actions must be the one in available action list.

The available action list is 'Calculator', 'SetEquation', 'SolveEquation', 'Count', 'SolveInequality', 'Code', and 'Define'.
Calculator(formula): Calculate the input formula; SetEquation(equation): Set up an equation to be solved; SolveEquation(equation): Solve the previous set equation; Count(list): Count the number of elements in the given list; SolveInequality(inequality): Solve the previous set inequality; Code(pseudo_code): Generate a Python function that corresponds to the pseudo code; Define(variable/number): Define a variable or a number for latter usage."""

    # 将subgoals列表转换为字符串
    if isinstance(subgoals, list):
        subgoals_str = " ".join(subgoals)
    else:
        subgoals_str = subgoals

    ground_prompt_full = f"{role_text}\n\nTask: {task} \nSubgoals to be grounded: {subgoals_str}\n"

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
    使用 out-of-sample pMI 计算方法，基于 KSG 估计器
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


def main():
    parser = argparse.ArgumentParser(description="Analyze PMI vs correctness on test.jsonl")
    parser.add_argument("--planner_model_path", required=True, help="Path to Planner SFT model")
    parser.add_argument("--executor_model_path", required=True, help="Path to Executor SFT model")
    parser.add_argument("--lmi_model_path", required=True, help="Path to LMI model checkpoint")
    parser.add_argument("--states_dir", required=True, help="Directory containing planner_states.pt and executor_states.pt")
    parser.add_argument("--test_data_path", default="test.jsonl", help="Path to test.jsonl")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--k", type=int, default=3, help="KSG estimator k value")
    parser.add_argument("--output_path", default="pmi_analysis_results.json", help="Output file path")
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

    print(f"\nLoading test data from {args.test_data_path}...")
    with open(args.test_data_path, 'r', encoding='utf-8') as f:
        examples = [json.loads(line.strip()) for line in f]
    
    print(f"Total test examples: {len(examples)}")

    # 存储结果
    results = []
    r1_values = []
    correctness_values = []

    print("\n" + "="*80)
    print("Processing each example...")
    print("="*80)

    for idx, example in enumerate(examples):
        print(f"\n[{idx+1}/{len(examples)}] Processing example...")
        
        task = example["question"]
        subgoals = example.get("subgoals", [])
        pred = example.get("pred", "")
        answer = example.get("answer", "")
        
        # 判断是否正确
        is_correct = 1 if str(pred).strip() == str(answer).strip() else 0
        
        try:
            # 收集三种隐状态
            z_p_subtask = collect_z_p_subtask(planner_model, planner_tokenizer, task, subgoals)
            z_e_subtask = collect_z_e_subtask(executor_model, executor_tokenizer, task, subgoals)
            z_e_query = collect_z_e_query(executor_model, executor_tokenizer, task)
            
            z_p_np = z_p_subtask.cpu().numpy()
            z_e_subtask_np = z_e_subtask.cpu().numpy()
            z_e_query_np = z_e_query.cpu().numpy()
            
            # 计算 PMI(Z_p^(subtask), Z_e^(subtask))
            pmi_subtask = compute_single_sample_pmi(
                lmi_model, z_p_np, z_e_subtask_np, z_p_all, z_e_subtask_all, k=args.k
            )
            
            # 计算 PMI(Z_p^(subtask), Z_e^(query))
            pmi_query = compute_single_sample_pmi(
                lmi_model, z_p_np, z_e_query_np, z_p_all, z_e_query_all, k=args.k
            )
            
            # 计算 R1
            r1 = pmi_subtask - pmi_query
            
            print(f"  PMI(Z_p, Z_e_subtask): {pmi_subtask:.6f}")
            print(f"  PMI(Z_p, Z_e_query): {pmi_query:.6f}")
            print(f"  R1 (difference): {r1:.6f}")
            print(f"  Pred: {pred}, Answer: {answer}, Correct: {is_correct}")
            
            result = {
                "idx": idx,
                "task": task[:100] + "..." if len(task) > 100 else task,
                "pred": pred,
                "answer": answer,
                "is_correct": is_correct,
                "pmi_p_subtask_e_subtask": float(pmi_subtask),
                "pmi_p_subtask_e_query": float(pmi_query),
                "r1": float(r1)
            }
            results.append(result)
            r1_values.append(r1)
            correctness_values.append(is_correct)
            
        except Exception as e:
            print(f"  Error processing example {idx}: {e}")
            continue

    # 计算相关系数
    print("\n" + "="*80)
    print("Correlation Analysis")
    print("="*80)
    
    if len(r1_values) > 1:
        r1_array = np.array(r1_values)
        correctness_array = np.array(correctness_values)
        
        # Pearson相关系数
        pearson_corr, pearson_p = pearsonr(r1_array, correctness_array)
        print(f"Pearson correlation between R1 and correctness: {pearson_corr:.6f} (p={pearson_p:.6f})")
        
        # Spearman相关系数
        spearman_corr, spearman_p = spearmanr(r1_array, correctness_array)
        print(f"Spearman correlation between R1 and correctness: {spearman_corr:.6f} (p={spearman_p:.6f})")
        
        # 计算正确和错误样本的R1均值
        correct_r1 = r1_array[correctness_array == 1]
        incorrect_r1 = r1_array[correctness_array == 0]
        
        print(f"\nR1 statistics:")
        print(f"  Correct samples (n={len(correct_r1)}): mean={np.mean(correct_r1):.6f}, std={np.std(correct_r1):.6f}")
        print(f"  Incorrect samples (n={len(incorrect_r1)}): mean={np.mean(incorrect_r1):.6f}, std={np.std(incorrect_r1):.6f}")
        
        correlation_results = {
            "pearson_correlation": float(pearson_corr),
            "pearson_p_value": float(pearson_p),
            "spearman_correlation": float(spearman_corr),
            "spearman_p_value": float(spearman_p),
            "correct_r1_mean": float(np.mean(correct_r1)) if len(correct_r1) > 0 else None,
            "correct_r1_std": float(np.std(correct_r1)) if len(correct_r1) > 0 else None,
            "incorrect_r1_mean": float(np.mean(incorrect_r1)) if len(incorrect_r1) > 0 else None,
            "incorrect_r1_std": float(np.std(incorrect_r1)) if len(incorrect_r1) > 0 else None,
            "total_samples": len(results),
            "correct_samples": int(np.sum(correctness_array)),
            "incorrect_samples": int(len(correctness_array) - np.sum(correctness_array))
        }
    else:
        print("Not enough samples to compute correlation")
        correlation_results = {"error": "Not enough samples"}

    # 保存结果
    output_data = {
        "correlation_summary": correlation_results,
        "individual_results": results
    }
    
    # with open(args.output_path, "w", encoding='utf-8') as f:
    #     json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    # print(f"\nResults saved to {args.output_path}")


if __name__ == "__main__":
    main()
