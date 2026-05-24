"""
信息增量相关工具函数

用于计算 monitor 标签输出在不同输入条件下的 log_prob 差异
"""

import numpy as np
import torch
from typing import List, Tuple
from verl import DataProto
from verl.utils.model import compute_position_id_with_mask


def remove_planning_from_observation(obs_text: str) -> str:
    """
    从 observation 中移除 planning 部分

    移除 "Your previous overall plan is:" 到 "Now it's your turn to take an action" 之间的内容
    """
    start_marker = "Your previous overall plan is:"
    end_marker = "Now it's your turn to take an action"

    if start_marker in obs_text and end_marker in obs_text:
        start_idx = obs_text.find(start_marker)
        end_idx = obs_text.find(end_marker)

        if start_idx < end_idx:
            before = obs_text[:start_idx].rstrip()
            after = obs_text[end_idx:]
            return before + "\n" + after

    return obs_text


def compute_monitor_logprob_with_without_planning(
    batch_input,
    batch_output,
    text_actions: List[str],
    raw_prompts,
    actor_rollout_wg,
    tokenizer,
    temperature: float = 1.0
) -> Tuple[List[float], List[float], List[float]]:
    """
    计算 monitor 标签输出的 log_prob，分别在有 planning 和没有 planning 的条件下

    Args:
        batch_input: 输入 batch（包含原始 observation）
        batch_output: 输出 batch（包含生成的 responses）
        text_actions: 解码后的文本输出
        raw_prompts: 原始 prompt 列表
        actor_rollout_wg: actor rollout worker group
        tokenizer: tokenizer 实例
        temperature: 温度参数

    Returns:
        logprob_with: 有 planning 时的 log_prob 列表
        logprob_without: 无 planning 时的 log_prob 列表
        logprob_diff: 两者差值列表
    """
    from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto

    batch_size = len(text_actions)
    logprob_with = [0.0] * batch_size
    logprob_without = [0.0] * batch_size
    logprob_diff = [0.0] * batch_size

    # 找出包含 monitor 标签的样本
    monitor_indices = []
    for i, text in enumerate(text_actions):
        if "<monitor>" in text and "</monitor>" in text:
            monitor_indices.append(i)

    if not monitor_indices:
        return logprob_with, logprob_without, logprob_diff

    try:
        # 为每个 monitor 样本准备两种输入
        inputs_with_planning = []
        inputs_without_planning = []
        outputs = []

        for idx in monitor_indices:
            # 获取 observation 文本
            if idx < len(raw_prompts) and raw_prompts[idx] is not None:
                raw_prompt = raw_prompts[idx]
                if isinstance(raw_prompt, np.ndarray):
                    raw_prompt = raw_prompt.tolist()
                if isinstance(raw_prompt, list) and len(raw_prompt) > 0:
                    if isinstance(raw_prompt[0], dict):
                        obs_content = raw_prompt[0].get('content', '')
                    else:
                        obs_content = str(raw_prompt[0])
                else:
                    obs_content = str(raw_prompt)
            else:
                obs_content = ""

            # 获取模型输出
            response_ids = batch_output.batch['responses'][idx]
            output_text = tokenizer.decode(response_ids, skip_special_tokens=True)

            # 截取到 </action> 为止
            action_end_marker = "</action>"
            action_end_idx = output_text.find(action_end_marker)
            if action_end_idx != -1:
                output_text = output_text[:action_end_idx + len(action_end_marker)]

            inputs_with_planning.append(obs_content)
            inputs_without_planning.append(remove_planning_from_observation(obs_content))
            outputs.append(output_text)

        # 准备 batch 数据并计算 log_prob
        def prepare_batch(inputs_list, outputs_list):
            input_ids_list = []
            attention_mask_list = []
            response_ids_list = []

            for inp, out in zip(inputs_list, outputs_list):
                full_text = inp + out
                input_ids = tokenizer.encode(full_text, add_special_tokens=True)
                prompt_ids = tokenizer.encode(inp, add_special_tokens=True)
                response_ids = input_ids[len(prompt_ids):]

                max_length = 4096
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

            max_len = max(len(ids) for ids in input_ids_list)
            max_response_len = max(len(ids) for ids in response_ids_list) if response_ids_list else 0

            padded_input_ids = []
            padded_attention_mask = []
            padded_responses = []

            for input_ids, attention_mask, response_ids in zip(input_ids_list, attention_mask_list, response_ids_list):
                pad_len = max_len - len(input_ids)
                padded_input_ids.append([tokenizer.pad_token_id] * pad_len + input_ids)
                padded_attention_mask.append([0] * pad_len + attention_mask)

                response_pad_len = max_response_len - len(response_ids)
                padded_responses.append([tokenizer.pad_token_id] * response_pad_len + response_ids)

            batch_dict = {
                'input_ids': torch.tensor(padded_input_ids, dtype=torch.long),
                'attention_mask': torch.tensor(padded_attention_mask, dtype=torch.long),
                'responses': torch.tensor(padded_responses, dtype=torch.long),
            }
            batch_dict['position_ids'] = compute_position_id_with_mask(batch_dict['attention_mask'])
            return batch_dict

        # 计算两种条件下的 log_prob
        for use_planning, inputs in [(True, inputs_with_planning), (False, inputs_without_planning)]:
            batch_dict = prepare_batch(inputs, outputs)

            data = DataProto.from_single_dict(batch_dict)
            data.meta_info['temperature'] = temperature
            data.meta_info['micro_batch_size'] = len(inputs)
            data.meta_info['use_dynamic_bsz'] = False

            data_padded, pad_size = pad_dataproto_to_divisor(data, actor_rollout_wg.world_size)
            output = actor_rollout_wg.compute_log_prob(data_padded)
            output = unpad_dataproto(output, pad_size=pad_size)

            if isinstance(output, DataProto):
                log_probs = output.batch['old_log_probs']
                log_probs_mean = log_probs.mean(dim=-1).cpu().numpy()
            else:
                log_probs_mean = output.cpu().numpy() if torch.is_tensor(output) else output

            for i, idx in enumerate(monitor_indices):
                if i < len(log_probs_mean):
                    if use_planning:
                        logprob_with[idx] = float(log_probs_mean[i])
                    else:
                        logprob_without[idx] = float(log_probs_mean[i])

        # 计算差值
        for idx in monitor_indices:
            logprob_diff[idx] = logprob_with[idx] - logprob_without[idx]

    except Exception as e:
        print(f"[Monitor LogProb] Error computing log_prob: {e}")

    return logprob_with, logprob_without, logprob_diff
