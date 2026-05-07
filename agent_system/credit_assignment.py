"""
Credit assignment module for trajectory reward shaping.

使用 actor 模型实时计算 log_prob 来获取 PMI 差异，替代原来的 PMI 客户端。
"""
from typing import List, Dict, Tuple, Optional
import numpy as np
import torch
import copy


def extract_string(value):
    """Helper function to extract string from various types"""
    if value is None:
        return ''
    if isinstance(value, str):
        return value
    if isinstance(value, np.ndarray):
        if value.size == 1:
            return str(value.item())
        else:
            return str(value[0]) if len(value) > 0 else ''
    if isinstance(value, (list, tuple)):
        return str(value[0]) if len(value) > 0 else ''
    return str(value)


def remove_planner_plan_from_executor_input(executor_input: str) -> str:
    """
    从 executor_input 中移除 planner plan 部分
    
    移除 "The planner's plan for this step is:" 到 "Your current observation is:" 之间的内容
    """
    start_marker = "The planner's plan is"
    end_marker = "[end of plan]"
    
    if start_marker in executor_input and end_marker in executor_input:
        start_idx = executor_input.find(start_marker)
        end_idx = executor_input.find(end_marker)
        
        if start_idx < end_idx:
            before = executor_input[:start_idx].rstrip()
            after = executor_input[end_idx:]
            return before + "\n" + after
    
    return executor_input


def prepare_batch_for_logprob_calculation(
    executor_inputs_with: List[str],
    executor_inputs_without: List[str],
    executor_outputs: List[str],
    tokenizer,
    max_length: int = 4096
) -> Tuple[Dict, Dict]:
    """
    准备用于计算 log_prob 的 batch 数据
    
    Args:
        executor_inputs_with: 包含 subtask 的 executor 输入列表
        executor_inputs_without: 不包含 subtask 的 executor 输入列表
        executor_outputs: executor 输出列表
        tokenizer: tokenizer 实例
        max_length: 最大序列长度
    
    Returns:
        batch_with, batch_without: 两个字典，包含 input_ids, attention_mask, position_ids, responses
    """
    import verl.utils.torch_functional as verl_F
    from verl import DataProto
    
    def encode_texts(inputs, outputs):
        """编码输入输出文本为模型输入格式"""
        input_ids_list = []
        attention_mask_list = []
        response_ids_list = []
        
        for inp, out in zip(inputs, outputs):
            # 截取到 </action> 为止
            action_end_marker = "</action>"
            action_end_idx = out.find(action_end_marker)
            if action_end_idx != -1:
                out = out[:action_end_idx + len(action_end_marker)]
            
            # 编码完整输入
            full_text = inp + out
            input_ids = tokenizer.encode(full_text, add_special_tokens=True)
            prompt_ids = tokenizer.encode(inp, add_special_tokens=True)
            response_ids = input_ids[len(prompt_ids):]
            
            # 截断
            if len(input_ids) > max_length:
                input_ids = input_ids[:max_length]
                if len(prompt_ids) > max_length:
                    prompt_ids = prompt_ids[:max_length]
                    response_ids = []
                else:
                    max_response_len = max_length - len(prompt_ids)
                    response_ids = response_ids[:max_response_len]
                    input_ids = prompt_ids + response_ids
            
            attention_mask = [1] * len(input_ids)
            
            input_ids_list.append(input_ids)
            attention_mask_list.append(attention_mask)
            response_ids_list.append(response_ids)
        
        # Padding
        max_len = max(len(ids) for ids in input_ids_list)
        max_response_len = max(len(ids) for ids in response_ids_list) if response_ids_list else 0
        
        padded_input_ids = []
        padded_attention_mask = []
        padded_responses = []
        
        for i, (input_ids, attention_mask, response_ids) in enumerate(zip(input_ids_list, attention_mask_list, response_ids_list)):
            pad_len = max_len - len(input_ids)
            padded_input_ids.append([tokenizer.pad_token_id] * pad_len + input_ids)
            padded_attention_mask.append([0] * pad_len + attention_mask)
            
            # Response padding (left pad)
            response_pad_len = max_response_len - len(response_ids)
            padded_responses.append([tokenizer.pad_token_id] * response_pad_len + response_ids)
        
        return {
            'input_ids': torch.tensor(padded_input_ids, dtype=torch.long),
            'attention_mask': torch.tensor(padded_attention_mask, dtype=torch.long),
            'responses': torch.tensor(padded_responses, dtype=torch.long),
        }
    
    batch_with = encode_texts(executor_inputs_with, executor_outputs)
    batch_without = encode_texts(executor_inputs_without, executor_outputs)
    
    # 计算 position_ids
    from verl.utils.model import compute_position_id_with_mask
    batch_with['position_ids'] = compute_position_id_with_mask(batch_with['attention_mask'])
    batch_without['position_ids'] = compute_position_id_with_mask(batch_without['attention_mask'])
    
    return batch_with, batch_without


def compute_log_probs_with_actor(
    batch: Dict,
    actor_rollout_wg,
    temperature: float = 1.0
) -> torch.Tensor:
    """
    使用 actor 模型计算 log_prob
    
    Args:
        batch: 包含 input_ids, attention_mask, position_ids, responses 的字典
        actor_rollout_wg: actor rollout worker group
        temperature: 温度参数
    
    Returns:
        log_probs: 每个样本的平均 log_prob (shape: [batch_size])
    """
    from verl import DataProto
    from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
    
    # 创建 DataProto
    data = DataProto.from_single_dict(batch)
    data.meta_info['temperature'] = temperature
    data.meta_info['micro_batch_size'] = len(batch['input_ids'])
    data.meta_info['use_dynamic_bsz'] = False
    
    # Pad to be divisible by world_size
    data_padded, pad_size = pad_dataproto_to_divisor(data, actor_rollout_wg.world_size)
    
    # 调用 actor 计算 log_prob
    # 返回的是 DataProto 对象，包含 old_log_probs 和 entropys
    output = actor_rollout_wg.compute_log_prob(data_padded)
    
    # Unpad to get original batch size
    output = unpad_dataproto(output, pad_size=pad_size)
    
    # 从 DataProto 中提取 log_probs
    if isinstance(output, DataProto):
        # 返回的是每个 token 的 log_prob，需要平均
        log_probs = output.batch['old_log_probs']  # shape: [batch_size, seq_len]
        # 计算每个样本的平均 log_prob
        log_probs_mean = log_probs.mean(dim=-1)  # shape: [batch_size]
        return log_probs_mean
    else:
        return output


def calculate_pmi_with_actor(
    planner_input: str,
    planner_output: str,
    executor_input: str,
    executor_output: str,
    actor_rollout_wg,
    tokenizer,
    temperature: float = 1.0
) -> Dict[str, float]:
    """
    使用 actor 模型计算 PMI
    
    Args:
        planner_input: Planner 输入（保留参数，兼容旧接口）
        planner_output: Planner 输出（保留参数，兼容旧接口）
        executor_input: Executor 输入（包含 task 和 subtask 信息）
        executor_output: Executor 输出（期望的动作）
        actor_rollout_wg: actor rollout worker group
        tokenizer: tokenizer 实例
        temperature: 温度参数
    
    Returns:
        {
            'pmi_after': 有 subtask 时的平均 log_prob,
            'pmi_before': 无 subtask 时的平均 log_prob,
            'pmi_diff': 信息增量 (pmi_after - pmi_before),
            'success': 是否成功
        }
    """
    try:
        # 准备两种条件的输入
        executor_input_with = executor_input
        executor_input_without = remove_planner_plan_from_executor_input(executor_input)
        
        # 准备 batch 数据
        batch_with, batch_without = prepare_batch_for_logprob_calculation(
            [executor_input_with],
            [executor_input_without],
            [executor_output],
            tokenizer
        )
        
        # 计算 log_prob
        log_prob_with = compute_log_probs_with_actor(batch_with, actor_rollout_wg, temperature)
        log_prob_without = compute_log_probs_with_actor(batch_without, actor_rollout_wg, temperature)
        
        # 转换为 numpy
        if isinstance(log_prob_with, torch.Tensor):
            log_prob_with = log_prob_with.item()
        if isinstance(log_prob_without, torch.Tensor):
            log_prob_without = log_prob_without.item()
        
        pmi_diff = log_prob_with - log_prob_without
        
        return {
            'pmi_after': log_prob_with,
            'pmi_before': log_prob_without,
            'pmi_diff': pmi_diff,
            'success': True
        }
        
    except Exception as e:
        print(f"[Credit] Error calculating PMI with actor: {e}")
        return {
            'pmi_after': 0.0,
            'pmi_before': 0.0,
            'pmi_diff': 0.0,
            'success': False
        }


def batch_calculate_pmi_with_actor(
    items: List[Dict[str, str]],
    actor_rollout_wg,
    tokenizer,
    temperature: float = 1.0
) -> List[Dict[str, float]]:
    """
    批量使用 actor 模型计算 PMI
    
    Args:
        items: 列表，每个元素包含 planner_input, planner_output, executor_input, executor_output
        actor_rollout_wg: actor rollout worker group
        tokenizer: tokenizer 实例
        temperature: 温度参数
    
    Returns:
        结果列表，每个元素包含 pmi_after, pmi_before, pmi_diff, success
    """
    try:
        # 准备批量数据
        executor_inputs_with = []
        executor_inputs_without = []
        executor_outputs = []
        
        for item in items:
            executor_input = item['executor_input']
            executor_output = item['executor_output']
            
            executor_inputs_with.append(executor_input)
            executor_inputs_without.append(remove_planner_plan_from_executor_input(executor_input))
            executor_outputs.append(executor_output)
        
        # 准备 batch 数据
        batch_with, batch_without = prepare_batch_for_logprob_calculation(
            executor_inputs_with,
            executor_inputs_without,
            executor_outputs,
            tokenizer
        )
        
        # 批量计算 log_prob
        log_probs_with = compute_log_probs_with_actor(batch_with, actor_rollout_wg, temperature)
        log_probs_without = compute_log_probs_with_actor(batch_without, actor_rollout_wg, temperature)
        
        # 转换为 numpy
        if isinstance(log_probs_with, torch.Tensor):
            log_probs_with = log_probs_with.cpu().numpy()
        if isinstance(log_probs_without, torch.Tensor):
            log_probs_without = log_probs_without.cpu().numpy()
        
        # 组装结果
        results = []
        for i in range(len(items)):
            # 处理标量和张量的情况
            if isinstance(log_probs_with, np.ndarray):
                pmi_after = float(log_probs_with[i]) if log_probs_with.ndim > 0 else float(log_probs_with)
                pmi_before = float(log_probs_without[i]) if log_probs_without.ndim > 0 else float(log_probs_without)
            elif isinstance(log_probs_with, torch.Tensor):
                pmi_after = float(log_probs_with[i].item()) if log_probs_with.dim() > 0 else float(log_probs_with.item())
                pmi_before = float(log_probs_without[i].item()) if log_probs_without.dim() > 0 else float(log_probs_without.item())
            else:
                pmi_after = float(log_probs_with)
                pmi_before = float(log_probs_without)
            
            pmi_diff = pmi_after - pmi_before
            
            results.append({
                'pmi_after': pmi_after,
                'pmi_before': pmi_before,
                'pmi_diff': pmi_diff,
                'success': True
            })
        
        return results
        
    except Exception as e:
        print(f"[Credit] Error in batch PMI calculation with actor: {e}")
        return [{'pmi_after': 0.0, 'pmi_before': 0.0, 'pmi_diff': 0.0, 'success': False}] * len(items)


def assign_credit_by_planner_executor_groups(
    trajectory: List[Dict],
    actor_rollout_wg=None,
    tokenizer=None,
    temperature: float = 1.0
) -> Tuple[List[float], List[Dict]]:
    """
    Assign credit based on planner-executor PMI alignment using actor model.
    New paradigm: One planner at the beginning, followed by multiple executors.
    - Planner's credit = 0 (planner only gets counterfactual reward from ablation study)
    - Each executor's credit = its PMI_diff with the planner (will be filtered by correlation)
    
    Args:
        trajectory: List of step data, containing 'agent_type', 'text_actions', 'input_texts' fields
        actor_rollout_wg: actor rollout worker group (optional, for backward compatibility)
        tokenizer: tokenizer instance (optional, for backward compatibility)
        temperature: temperature parameter for log_prob calculation
        
    Returns:
        Tuple of (credit_bonuses, credit_details)
        - credit_bonuses: List of credit bonuses for each step (raw pmi_diff, not clipped)
        - credit_details: List of detailed info for logging
    """
    credits = []
    credit_details = []
    
    # First pass: collect planner info and all executor steps
    planner_input_text = None
    planner_output_text = None
    executor_steps = []  # List of (step_idx, input_text, output_text)
    
    for step_idx, step_data in enumerate(trajectory):
        agent_type_raw = step_data.get('agent_type', 'executor')
        agent_type = extract_string(agent_type_raw)
        
        text_actions_raw = step_data.get('text_actions', '')
        text_actions = extract_string(text_actions_raw)
        
        input_texts_raw = step_data.get('input_texts', '')
        input_texts = extract_string(input_texts_raw)
        
        if agent_type == 'planner':
            planner_input_text = input_texts
            planner_output_text = text_actions
        else:
            executor_steps.append({
                'step': step_idx,
                'input_text': input_texts,
                'output_text': text_actions,
            })
    
    # Second pass: calculate PMI for each executor step with the planner
    executor_pmi_values = {}  # step_idx -> pmi info (raw values, no credit assigned yet)
    
    if planner_input_text is not None and planner_output_text is not None and executor_steps:
        # Prepare batch items for all executor steps
        batch_items = []
        for exec_step in executor_steps:
            batch_items.append({
                'planner_input': planner_input_text,
                'planner_output': planner_output_text,
                'executor_input': exec_step['input_text'],
                'executor_output': exec_step['output_text']
            })
        
        if actor_rollout_wg is not None and tokenizer is not None:
            try:
                results = batch_calculate_pmi_with_actor(
                    batch_items,
                    actor_rollout_wg,
                    tokenizer,
                    temperature
                )
                
                for idx, exec_step in enumerate(executor_steps):
                    result = results[idx]
                    step_idx = exec_step['step']
                    
                    if result.get('success'):
                        pmi_after = result['pmi_after']
                        pmi_before = result['pmi_before']
                        pmi_diff = result['pmi_diff']
                    else:
                        pmi_after = 0.0
                        pmi_before = 0.0
                        pmi_diff = 0.0
                    
                    executor_pmi_values[step_idx] = {
                        'pmi_after': pmi_after,
                        'pmi_before': pmi_before,
                        'pmi_diff': pmi_diff,
                    }
            except Exception as e:
                print(f"[Credit] Error in batch calculation with actor: {e}")
                for exec_step in executor_steps:
                    executor_pmi_values[exec_step['step']] = {
                        'pmi_after': 0.0,
                        'pmi_before': 0.0,
                        'pmi_diff': 0.0,
                    }
        else:
            # 如果没有提供 actor_rollout_wg，返回零值
            print("[Credit] Warning: actor_rollout_wg or tokenizer not provided, returning zero pmi values")
            for exec_step in executor_steps:
                executor_pmi_values[exec_step['step']] = {
                    'pmi_after': 0.0,
                    'pmi_before': 0.0,
                    'pmi_diff': 0.0,
                }
    
    # Third pass: collect raw pmi_diff values for each step
    # Note: Planner gets 0 pmi values (counterfactual reward handled separately)
    # Executor gets raw pmi_diff (credit will be assigned based on correlation in rollout_loop)
    for step_idx, step_data in enumerate(trajectory):
        agent_type_raw = step_data.get('agent_type', 'executor')
        agent_type = extract_string(agent_type_raw)
        
        if agent_type == 'planner':
            # Planner gets 0 (counterfactual reward is handled separately in rollout_loop)
            pmi_after = 0.0
            pmi_before = 0.0
            pmi_diff = 0.0
        else:
            # Executor gets raw pmi_diff
            pmi_info = executor_pmi_values.get(step_idx, {
                'pmi_after': 0.0,
                'pmi_before': 0.0,
                'pmi_diff': 0.0,
            })
            pmi_after = pmi_info['pmi_after']
            pmi_before = pmi_info['pmi_before']
            pmi_diff = pmi_info['pmi_diff']
        
        # Return raw pmi_diff as credit (will be filtered by correlation in rollout_loop)
        credits.append(pmi_diff)
        
        credit_details.append({
            'step': step_idx,
            'agent_type': agent_type,
            'pmi_after': pmi_after,
            'pmi_before': pmi_before,
            'pmi_diff': pmi_diff,
            'num_executor_steps': len(executor_steps),
        })
    
    return credits, credit_details


def compute_correlation_filter(
    pmi_diffs: np.ndarray,
    success_labels: np.ndarray,
    correlation_threshold: float = 0.1
) -> Tuple[np.ndarray, np.ndarray]:
    """
    计算 pmi_diff 与成功率之间的相关系数，并返回相关性 mask
    
    Args:
        pmi_diffs: 每个 step 的 pmi_diff 值，shape: [batch_size, num_steps]
        success_labels: 每个 episode 的成功标签，shape: [batch_size]
        correlation_threshold: 相关系数阈值，低于此值的 step 不给 bonus
        
    Returns:
        correlation_mask: 每个 step 是否相关的 mask，shape: [batch_size, num_steps]
        correlations: 每个 step 的相关系数数组，shape: [num_steps]
    """
    batch_size, num_steps = pmi_diffs.shape
    
    if batch_size < 3 or num_steps == 0:
        # 样本太少，无法计算相关性，所有 step 都给予 bonus
        return np.ones_like(pmi_diffs, dtype=bool), np.zeros(num_steps)
    
    # 计算每个 step 的 pmi_diff 与成功率的相关系数
    correlations = []
    for step_idx in range(num_steps):
        step_pmi = pmi_diffs[:, step_idx]
        # 计算 Pearson 相关系数
        if np.std(step_pmi) > 1e-6 and np.std(success_labels) > 1e-6:
            correlation = np.corrcoef(step_pmi, success_labels)[0, 1]
            if np.isnan(correlation):
                correlation = 0.0
        else:
            correlation = 0.0
        correlations.append(correlation)
    
    correlations = np.array(correlations)
    
    # 对于每个 episode，只有正相关性超过阈值的 step 才给予 bonus
    # 负相关意味着 PMI 越高成功率越低，不应该给予奖励
    correlation_mask = np.zeros_like(pmi_diffs, dtype=bool)
    for step_idx in range(num_steps):
        # 只考虑正相关（PMI 越高，成功率越高）
        if correlations[step_idx] >= correlation_threshold:
            correlation_mask[:, step_idx] = True
    
    return correlation_mask, correlations
