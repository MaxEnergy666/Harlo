import torch
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from transformers import AutoTokenizer
import numpy as np


def compute_mutual_info_simple(
    text1: str,
    text2: str,
    tokenizer,
    llm,
    sampling_params
) -> dict:
    """
    计算两个文本片段之间的互信息 I(text1; text2)
    """
    
    # Tokenize文本
    tokens1 = tokenizer(text1, add_special_tokens=True, return_tensors="pt")
    tokens2 = tokenizer(text2, add_special_tokens=True, return_tensors="pt")
    
    input_ids1 = tokens1["input_ids"][0].tolist()
    input_ids2 = tokens2["input_ids"][0].tolist()
    
    # 1. 计算 text2 的边际熵 H(Y)
    prompt_y = TokensPrompt(prompt_token_ids=input_ids2)
    output_y = llm.generate(
        prompts=[prompt_y],
        sampling_params=sampling_params
    )
    
    marginal_logprobs = []
    for item in output_y[0].prompt_logprobs[1:]:  # 跳过第一个token
        if item:
            for token_id, logprob_obj in item.items():
                marginal_logprobs.append(logprob_obj.logprob)
    
    # 2. 计算条件熵 H(Y|X)
    combined_input_ids = input_ids1 + input_ids2[1:]  # 避免重复的BOS token
    
    prompt_cond = TokensPrompt(prompt_token_ids=combined_input_ids)
    output_cond = llm.generate(
        prompts=[prompt_cond],
        sampling_params=sampling_params
    )
    
    # 提取 text2 部分的条件概率
    all_logprobs = output_cond[0].prompt_logprobs[1:]
    conditional_logprobs = all_logprobs[len(input_ids1)-1:]
    
    cond_logprobs_list = []
    for item in conditional_logprobs:
        if item:
            for token_id, logprob_obj in item.items():
                cond_logprobs_list.append(logprob_obj.logprob)
    
    # 3. 计算熵值
    marginal_entropy = -np.mean(marginal_logprobs) if marginal_logprobs else 0.0
    conditional_entropy = -np.mean(cond_logprobs_list) if cond_logprobs_list else 0.0
    
    # 4. 计算互信息
    mutual_info = marginal_entropy - conditional_entropy
    
    # 转换为bits
    mutual_info_bits = mutual_info / np.log(2)
    
    return {
        "mutual_info_bits": float(mutual_info_bits),
        "marginal_entropy_bits": float(marginal_entropy / np.log(2)),
        "conditional_entropy_bits": float(conditional_entropy / np.log(2)),
    }


if __name__ == "__main__":
    # 定义文本片段
    T = "帮我写一份关于人工智能在医疗影像诊断中应用的300字摘要，要求包含技术原理、当前进展和未来挑战三个部分，最后保存为markdown格式。"
    
    E_role = "你是一个执行助手，负责按照给定的子任务一步步完成操作，严格遵循子任务的要求，不添加额外内容。"
    
    S_all = """1. 撰写人工智能在医疗影像诊断中的技术原理部分，约100字
2. 撰写人工智能在医疗影像诊断中的当前进展部分，约100字
3. 撰写人工智能在医疗影像诊断中的未来挑战部分，约100字
4. 将以上三部分内容整合成一篇完整的摘要
5. 将最终的摘要保存为markdown格式"""
    
    E_role_plus_S_all = E_role + "\n" + S_all
    
    # 初始化模型
    model_path = "/root/autodl-tmp/Llama-3.1-70B-Instruct-FP8/"
    # model_path = "/root/autodl-fs/Qwen2.5-1.5B/"
    
    print(f"\n正在初始化模型: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    llm = LLM(
        model=model_path,
        tensor_parallel_size=1,
        dtype="auto",
        max_model_len=4096,
        gpu_memory_utilization=0.9
    )
    
    sampling_params = SamplingParams(
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=1,
        logprobs=0,
        prompt_logprobs=0,
    )
    
    # 计算 I(T; E_role + S_all)
    print("\n" + "=" * 70)
    print("计算 I(T; E_role + S_all)...")
    print("=" * 70)
    result1 = compute_mutual_info_simple(T, E_role_plus_S_all, tokenizer, llm, sampling_params)
    I_T_Erole_Sall = result1["mutual_info_bits"]
    print(f"I(T; E_role + S_all) = {I_T_Erole_Sall:.4f} bits")
    print(f"  - H(E_role + S_all) = {result1['marginal_entropy_bits']:.4f} bits")
    print(f"  - H(E_role + S_all | T) = {result1['conditional_entropy_bits']:.4f} bits")
    
    # 计算 I(T; E_role)
    print("\n" + "=" * 70)
    print("计算 I(T; E_role)...")
    print("=" * 70)
    result2 = compute_mutual_info_simple(T, E_role, tokenizer, llm, sampling_params)
    I_T_Erole = result2["mutual_info_bits"]
    print(f"I(T; E_role) = {I_T_Erole:.4f} bits")
    print(f"  - H(E_role) = {result2['marginal_entropy_bits']:.4f} bits")
    print(f"  - H(E_role | T) = {result2['conditional_entropy_bits']:.4f} bits")
    
    # 计算条件互信息 - 实验1
    print("\n" + "=" * 70)
    print("【实验1】最终结果")
    print("=" * 70)
    conditional_mi_1 = I_T_Erole_Sall - I_T_Erole
    print(f"\nI(T; S_all | E_role) = I(T; E_role + S_all) - I(T; E_role)")
    print(f"                     = {I_T_Erole_Sall:.4f} - {I_T_Erole:.4f}")
    print(f"                     = {conditional_mi_1:.4f} bits")
    
    print("\n" + "=" * 70)
    print("解释")
    print("=" * 70)
    print(f"条件互信息 I(T; S_all | E_role) = {conditional_mi_1:.4f} bits")
    print("\n这表示：在已知 Executor 角色 (E_role) 的前提下，")
    print("子任务集合 (S_all) 能够传递关于总任务 (T) 的信息量。")
    print("\n数值含义：")
    if conditional_mi_1 > 2:
        print(f"  - {conditional_mi_1:.2f} bits 表示子任务集合包含了大量关于总任务的信息")
        print("  - 说明 Planner 生成的子任务很好地捕捉了总任务的核心要求")
    elif conditional_mi_1 > 0.5:
        print(f"  - {conditional_mi_1:.2f} bits 表示子任务集合包含了中等程度的信息")
        print("  - 说明子任务部分反映了总任务的要求")
    else:
        print(f"  - {conditional_mi_1:.2f} bits 表示子任务集合包含的信息较少")
        print("  - 说明子任务可能没有完全捕捉到总任务的关键信息")
    
    # ==================== 实验2 ====================
    print("\n\n" + "=" * 70)
    print("【实验2】使用简化的子任务列表")
    print("=" * 70)
    
    S_simple = """1. 写一篇关于人工智能医疗应用的文章
2. 保存文章"""
    
    E_role_plus_S_simple = E_role + "\n" + S_simple
    
    print("\n【文本定义 - 实验2】")
    print(f"T (总任务): {T[:60]}...")
    print(f"E_role (Executor角色): {E_role[:60]}...")
    print(f"S_simple (简化子任务): {S_simple[:60]}...")
    
    # 计算 I(T; E_role + S_simple)
    print("\n" + "=" * 70)
    print("计算 I(T; E_role + S_simple)...")
    print("=" * 70)
    result3 = compute_mutual_info_simple(T, E_role_plus_S_simple, tokenizer, llm, sampling_params)
    I_T_Erole_Ssimple = result3["mutual_info_bits"]
    print(f"I(T; E_role + S_simple) = {I_T_Erole_Ssimple:.4f} bits")
    print(f"  - H(E_role + S_simple) = {result3['marginal_entropy_bits']:.4f} bits")
    print(f"  - H(E_role + S_simple | T) = {result3['conditional_entropy_bits']:.4f} bits")
    
    # 计算条件互信息 - 实验2 (I(T; E_role) 已经计算过)
    print("\n" + "=" * 70)
    print("【实验2】最终结果")
    print("=" * 70)
    conditional_mi_2 = I_T_Erole_Ssimple - I_T_Erole
    print(f"\nI(T; S_simple | E_role) = I(T; E_role + S_simple) - I(T; E_role)")
    print(f"                        = {I_T_Erole_Ssimple:.4f} - {I_T_Erole:.4f}")
    print(f"                        = {conditional_mi_2:.4f} bits")
    
    print("\n" + "=" * 70)
    print("解释")
    print("=" * 70)
    print(f"条件互信息 I(T; S_simple | E_role) = {conditional_mi_2:.4f} bits")
    print("\n这表示：在已知 Executor 角色 (E_role) 的前提下，")
    print("简化的子任务集合 (S_simple) 能够传递关于总任务 (T) 的信息量。")
    
    # ==================== 对比总结 ====================
    print("\n\n" + "=" * 70)
    print("【对比总结】")
    print("=" * 70)
    print(f"\n实验1 (详细子任务): I(T; S_all | E_role)     = {conditional_mi_1:.4f} bits")
    print(f"实验2 (简化子任务): I(T; S_simple | E_role)  = {conditional_mi_2:.4f} bits")
    print(f"\n差值: {conditional_mi_1 - conditional_mi_2:.4f} bits")