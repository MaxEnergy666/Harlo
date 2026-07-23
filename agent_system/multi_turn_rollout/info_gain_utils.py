"""
Utilities for counterfactual information-gain computation.

For each executor step, compare action log-probabilities with and without
the plan in context: IG_t = log pi(a_t | s_t, P) - log pi(a_t | s_t, empty).
"""

import numpy as np
import torch
from typing import List, Tuple
from verl import DataProto
from verl.utils.model import compute_position_id_with_mask


def compute_all_info_gain_logprobs(
    total_batch_list: List[List[dict]],
    actor_rollout_wg,
    tokenizer,
) -> None:
    """
    After rollout, batch-compute log-probs under planning / no-planning contexts
    for all non-first (executor) steps.
    """
    from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto

    all_ig_steps = []
    for traj_idx, trajectory in enumerate(total_batch_list):
        for step_idx, step_data in enumerate(trajectory):
            if not step_data.get('active_masks', False):
                continue
            logprob_data = step_data.get('info_gain_logprob_data', None)
            if logprob_data is not None:
                all_ig_steps.append({
                    'traj_idx': traj_idx,
                    'step_idx': step_idx,
                    'logprob_data': logprob_data,
                })

    if not all_ig_steps:
        return

    try:
        inputs_with_planning = []
        inputs_without_planning = []
        outputs = []
        step_indices = []

        for step_info in all_ig_steps:
            logprob_data = step_info['logprob_data']
            obs_content = logprob_data['obs_content']
            response_ids = logprob_data['response_ids']

            output_text = tokenizer.decode(response_ids, skip_special_tokens=True)

            action_end_marker = "</action>"
            action_end_idx = output_text.find(action_end_marker)
            if action_end_idx != -1:
                output_text = output_text[:action_end_idx + len(action_end_marker)]

            inputs_with_planning.append(obs_content)
            inputs_without_planning.append(remove_planning_from_observation(obs_content))
            outputs.append(output_text)
            step_indices.append(step_info)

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

        logprob_with_list = [0.0] * len(all_ig_steps)
        logprob_without_list = [0.0] * len(all_ig_steps)

        temperature = all_ig_steps[0]['logprob_data']['temperature'] if all_ig_steps else 1.0

        for use_planning, inputs in [(True, inputs_with_planning), (False, inputs_without_planning)]:
            if not inputs:
                continue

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

            for i in range(len(all_ig_steps)):
                if i < len(log_probs_mean):
                    if use_planning:
                        logprob_with_list[i] = float(log_probs_mean[i])
                    else:
                        logprob_without_list[i] = float(log_probs_mean[i])

        for i, step_info in enumerate(step_indices):
            traj_idx = step_info['traj_idx']
            step_idx = step_info['step_idx']

            logprob_with = logprob_with_list[i]
            logprob_without = logprob_without_list[i]
            logprob_diff = logprob_with - logprob_without

            step_data = total_batch_list[traj_idx][step_idx]
            step_data['info_gain_logprob_with'] = logprob_with
            step_data['info_gain_logprob_without'] = logprob_without
            step_data['info_gain_logprob_diff'] = logprob_diff

    except Exception as e:
        print(f"[InfoGain] Error computing log_prob in batch: {e}")
        import traceback
        traceback.print_exc()


def remove_planning_from_observation(obs_text: str) -> str:
    """
    Remove the plan segment from an executor observation for the counterfactual
    (no-plan) context used in information-gain computation.
    
    Instead of deleting the plan entirely (which would break context structure),
    we replace it with a neutral placeholder "[No plan]" to maintain semantic
    consistency while ablating the planning information.
    """
    start_marker = "Your previous overall plan is:"
    end_marker = "As an EXECUTOR, your role is to execute actions based on the plan provided by the PLANNER."
    placeholder = "Your previous overall plan is: [No plan]"

    if start_marker in obs_text and end_marker in obs_text:
        start_idx = obs_text.find(start_marker)
        end_idx = obs_text.find(end_marker)

        if start_idx < end_idx:
            # Extract the segment before the plan section
            before = obs_text[:start_idx].rstrip()
            # Extract the segment after the plan content (starting from the end_marker)
            after = obs_text[end_idx:]
            # Reconstruct with placeholder
            return before + "\n" + placeholder + "\n" + after

    # Fallback: if markers are not found, return original text with a warning
    # (This should not happen under normal conditions)
    return obs_text


def compute_info_gain_logprob_with_without_planning(
    batch_input,
    batch_output,
    text_actions: List[str],
    raw_prompts,
    actor_rollout_wg,
    tokenizer,
    temperature: float = 1.0,
) -> Tuple[List[float], List[float], List[float]]:
    """
    Compute per-sample log-probs with and without the plan in context.

    Returns:
        logprob_with, logprob_without, logprob_diff (IG)
    """
    from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto

    batch_size = len(text_actions)
    logprob_with = [0.0] * batch_size
    logprob_without = [0.0] * batch_size
    logprob_diff = [0.0] * batch_size

    sample_indices = list(range(batch_size))
    if not sample_indices:
        return logprob_with, logprob_without, logprob_diff

    try:
        inputs_with_planning = []
        inputs_without_planning = []
        outputs = []

        for idx in sample_indices:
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

            response_ids = batch_output.batch['responses'][idx]
            output_text = tokenizer.decode(response_ids, skip_special_tokens=True)

            action_end_marker = "</action>"
            action_end_idx = output_text.find(action_end_marker)
            if action_end_idx != -1:
                output_text = output_text[:action_end_idx + len(action_end_marker)]

            inputs_with_planning.append(obs_content)
            inputs_without_planning.append(remove_planning_from_observation(obs_content))
            outputs.append(output_text)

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

            for i, idx in enumerate(sample_indices):
                if i < len(log_probs_mean):
                    if use_planning:
                        logprob_with[idx] = float(log_probs_mean[i])
                    else:
                        logprob_without[idx] = float(log_probs_mean[i])

        for idx in sample_indices:
            logprob_diff[idx] = logprob_with[idx] - logprob_without[idx]

    except Exception as e:
        print(f"[InfoGain] Error computing log_prob: {e}")

    return logprob_with, logprob_without, logprob_diff
