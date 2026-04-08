import torch
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from transformers import AutoTokenizer
import numpy as np


def compute_mutual_info(
    text1: str,
    text2: str,
    model_path: str = "/root/autodl-tmp/Llama-3.1-70B-Instruct-FP8/",
    tensor_parallel_size: int = 1,
    device: str = "cuda"
) -> dict:
    """
    计算两个文本片段之间的互信息 I(text1; text2)
    
    互信息计算公式: I(X;Y) = H(Y) - H(Y|X)
    其中:
        - H(Y) 是 text2 的边际熵
        - H(Y|X) 是在已知 text1 条件下 text2 的条件熵
    
    Args:
        text1: 第一个文本片段
        text2: 第二个文本片段
        model_path: 模型路径
        tensor_parallel_size: 张量并行大小
        device: 计算设备
    
    Returns:
        dict: 包含互信息、边际熵、条件熵和详细概率信息的字典
    """
    
    # 初始化tokenizer和模型
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    llm = LLM(
        model=model_path,
        tensor_parallel_size=tensor_parallel_size,
        dtype="auto",
        max_model_len=4096,
        gpu_memory_utilization=0.9
    )
    
    # 设置采样参数，只获取logprobs，不生成新token
    sampling_params = SamplingParams(
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=1,
        logprobs=0,
        prompt_logprobs=0,
    )
    
    # Tokenize文本
    tokens1 = tokenizer(text1, add_special_tokens=True, return_tensors="pt")
    tokens2 = tokenizer(text2, add_special_tokens=True, return_tensors="pt")
    
    input_ids1 = tokens1["input_ids"][0].tolist()
    input_ids2 = tokens2["input_ids"][0].tolist()
    
    # 1. 计算 text2 的边际熵 H(Y)
    # 即 P(text2) 的负对数似然
    prompt_y = TokensPrompt(prompt_token_ids=input_ids2)
    output_y = llm.generate(
        prompts=[prompt_y],
        sampling_params=sampling_params
    )
    
    marginal_logprobs = []
    for item in output_y[0].prompt_logprobs[1:]:  # 跳过第一个token（没有前置上下文）
        if item:
            for token_id, logprob_obj in item.items():
                marginal_logprobs.append(logprob_obj.logprob)
    
    # 2. 计算条件熵 H(Y|X)
    # 即 P(text2 | text1) 的负对数似然
    # 将 text1 和 text2 拼接，但只计算 text2 部分的概率
    combined_input_ids = input_ids1 + input_ids2[1:]  # 避免重复的BOS token
    
    prompt_cond = TokensPrompt(prompt_token_ids=combined_input_ids)
    output_cond = llm.generate(
        prompts=[prompt_cond],
        sampling_params=sampling_params
    )
    
    # 提取 text2 部分的条件概率（从text1长度之后开始）
    all_logprobs = output_cond[0].prompt_logprobs[1:]
    conditional_logprobs = all_logprobs[len(input_ids1)-1:]  # -1因为prompt_logprobs从第2个token开始
    
    cond_logprobs_list = []
    for item in conditional_logprobs:
        if item:
            for token_id, logprob_obj in item.items():
                cond_logprobs_list.append(logprob_obj.logprob)
    
    # 3. 计算熵值（负平均对数概率）
    # 注意：这里使用自然对数，单位为nats
    marginal_entropy = -np.mean(marginal_logprobs) if marginal_logprobs else 0.0
    conditional_entropy = -np.mean(cond_logprobs_list) if cond_logprobs_list else 0.0
    
    # 4. 计算互信息
    mutual_info = marginal_entropy - conditional_entropy
    
    # 转换为bits（除以ln(2)）
    mutual_info_bits = mutual_info / np.log(2)
    marginal_entropy_bits = marginal_entropy / np.log(2)
    conditional_entropy_bits = conditional_entropy / np.log(2)
    
    return {
        "mutual_info_nats": float(mutual_info),
        "mutual_info_bits": float(mutual_info_bits),
        "marginal_entropy_nats": float(marginal_entropy),
        "marginal_entropy_bits": float(marginal_entropy_bits),
        "conditional_entropy_nats": float(conditional_entropy),
        "conditional_entropy_bits": float(conditional_entropy_bits),
        "text1_tokens": len(input_ids1),
        "text2_tokens": len(input_ids2),
        "text1": text1,
        "text2": text2,
    }


def compute_mutual_info_batch(
    text_pairs: list[tuple[str, str]],
    model_path: str = "/root/autodl-fs/Llama-3.1-70B-Instruct-FP8/",
    tensor_parallel_size: int = 8,
    batch_size: int = 8
) -> list[dict]:
    """
    批量计算多对文本之间的互信息
    
    Args:
        text_pairs: 文本对列表，每个元素为 (text1, text2) 元组
        model_path: 模型路径
        tensor_parallel_size: 张量并行大小
        batch_size: 批处理大小
    
    Returns:
        list[dict]: 每个文本对的互信息结果列表
    """
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    llm = LLM(
        model=model_path,
        tensor_parallel_size=tensor_parallel_size,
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
    
    results = []
    
    for i in range(0, len(text_pairs), batch_size):
        batch = text_pairs[i:i + batch_size]
        
        # 准备batch数据
        batch_marginal_ids = []
        batch_combined_ids = []
        batch_info = []
        
        for text1, text2 in batch:
            tokens1 = tokenizer(text1, add_special_tokens=True, return_tensors="pt")
            tokens2 = tokenizer(text2, add_special_tokens=True, return_tensors="pt")
            
            input_ids1 = tokens1["input_ids"][0].tolist()
            input_ids2 = tokens2["input_ids"][0].tolist()
            combined_ids = input_ids1 + input_ids2[1:]
            
            batch_marginal_ids.append(TokensPrompt(prompt_token_ids=input_ids2))
            batch_combined_ids.append(TokensPrompt(prompt_token_ids=combined_ids))
            batch_info.append({
                "text1": text1,
                "text2": text2,
                "len1": len(input_ids1),
                "len2": len(input_ids2)
            })
        
        # 批量计算边际概率
        outputs_marginal = llm.generate(
            prompts=batch_marginal_ids,
            sampling_params=sampling_params
        )
        
        # 批量计算条件概率
        outputs_cond = llm.generate(
            prompts=batch_combined_ids,
            sampling_params=sampling_params
        )
        
        # 处理结果
        for j, info in enumerate(batch_info):
            # 边际熵
            marginal_logprobs = []
            for item in outputs_marginal[j].prompt_logprobs[1:]:
                if item:
                    for token_id, logprob_obj in item.items():
                        marginal_logprobs.append(logprob_obj.logprob)
            
            # 条件熵
            all_logprobs = outputs_cond[j].prompt_logprobs[1:]
            conditional_logprobs = []
            cond_part = all_logprobs[info["len1"]-1:]
            for item in cond_part:
                if item:
                    for token_id, logprob_obj in item.items():
                        conditional_logprobs.append(logprob_obj.logprob)
            
            # 计算
            marginal_entropy = -np.mean(marginal_logprobs) if marginal_logprobs else 0.0
            conditional_entropy = -np.mean(conditional_logprobs) if conditional_logprobs else 0.0
            mutual_info = marginal_entropy - conditional_entropy
            
            results.append({
                "mutual_info_nats": float(mutual_info),
                "mutual_info_bits": float(mutual_info / np.log(2)),
                "marginal_entropy_nats": float(marginal_entropy),
                "marginal_entropy_bits": float(marginal_entropy / np.log(2)),
                "conditional_entropy_nats": float(conditional_entropy),
                "conditional_entropy_bits": float(conditional_entropy / np.log(2)),
                "text1_tokens": info["len1"],
                "text2_tokens": info["len2"],
                "text1": info["text1"],
                "text2": info["text2"],
            })
    
    return results


if __name__ == "__main__":
    import json
    from datetime import datetime
    
    # 定义一批测试文本对
    test_pairs = [
        (
            "你是一名专业的规划者，根据总任务[快速排列一亿个整数]，提出了任务[撰写一个算法]。",
            "你是一名专业的执行者，你根据任务[撰写一个算法]，开始执行"
        ),
        (
            "你是一名专业的规划者，根据总任务[快速排列一亿个整数]，提出了任务[撰写一个排序算法]。",
            "你是一名专业的执行者，你根据任务[撰写一个排序算法]，开始执行"
        ),
        (
            "你是一名专业的规划者，根据总任务[快速排列一亿个整数]，提出了任务[撰写一个排序算法，速度最快]。",
            "你是一名专业的执行者，你根据任务[撰写一个排序算法，速度最快]，开始执行"
        ),
    ]
    
    # 批量计算互信息
    print("开始批量计算互信息...")
    print(f"共 {len(test_pairs)} 对文本")
    print("=" * 60)
    
    results = compute_mutual_info_batch(
        text_pairs=test_pairs,
        model_path="/root/autodl-tmp/Llama-3.1-70B-Instruct-FP8/",
        tensor_parallel_size=1,
        batch_size=4
    )
    
    # 打印结果
    for i, result in enumerate(results):
        print(f"\n【文本对 {i+1}】")
        print(f"Text 1: {result['text1'][:50]}...")
        print(f"Text 2: {result['text2'][:50]}...")
        print(f"互信息 (bits): {result['mutual_info_bits']:.4f}")
        print(f"边际熵 H(Y): {result['marginal_entropy_bits']:.4f}")
        print(f"条件熵 H(Y|X): {result['conditional_entropy_bits']:.4f}")
    
    # 保存为JSON文件
    output_data = {
        "timestamp": datetime.now().isoformat(),
        "model_path": "/root/autodl-tmp/Llama-3.1-70B-Instruct-FP8/",
        "total_pairs": len(test_pairs),
        "results": results
    }
    
    output_file = f"mutual_info_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    print("\n" + "=" * 60)
    print(f"结果已保存到: {output_file}")
    print("=" * 60)
