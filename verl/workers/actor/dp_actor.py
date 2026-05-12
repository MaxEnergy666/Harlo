# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Single Process Actor
"""

from contextlib import nullcontext
import itertools
import json
import logging
import os
from typing import Optional,Tuple

import numpy as np
import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, compute_policy_loss, compute_policy_loss_gspo, kl_penalty
from verl.utils.debug import GPUMemoryLogger
from verl.utils.device import get_device_name, get_torch_device, is_cuda_available, is_npu_available
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import get_reverse_idx, rearrange_micro_batches
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import gather_outpus_and_unpad, ulysses_pad_and_slice_inputs, ulysses_pad
from verl.workers.actor import BasePPOActor

if is_cuda_available:
    from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
elif is_npu_available:
    from transformers.integrations.npu_flash_attention import index_first_axis, pad_input, rearrange, unpad_input


__all__ = ["DataParallelPPOActor"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class DataParallelPPOActor(BasePPOActor):
    def __init__(self, config, actor_module: nn.Module, actor_optimizer: torch.optim.Optimizer = None):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer

        self.use_remove_padding = self.config.get("use_remove_padding", False)
        print(f"Actor use_remove_padding={self.use_remove_padding}")
        self.use_fused_kernels = self.config.get("use_fused_kernels", False)
        print(f"Actor use_fused_kernels={self.use_fused_kernels}")

        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        self.compute_entropy_from_logits = (
            torch.compile(verl_F.entropy_from_logits, dynamic=True)
            if self.config.get("use_torch_compile", True)  #  use torch compile by default
            else verl_F.entropy_from_logits
        )
        self.device_name = get_device_name()

    def _forward_micro_batch(self, micro_batch, temperature, calculate_entropy=False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            entropy: # (bs, response_len)
            log_probs: # (bs, response_len)
        """
        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch:
            for key in micro_batch["multi_modal_inputs"][0].keys():
                multi_modal_inputs[key] = torch.cat([inputs[key] for inputs in micro_batch["multi_modal_inputs"]], dim=0)

        with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            entropy = None
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)  # (bsz, 3, seqlen) -> (3, bsz, seqlen)

            if self.use_remove_padding:
                input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                if position_ids.dim() == 3:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices).transpose(0, 1).unsqueeze(1)  # (3, bsz, seqlen) -> (3, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices).transpose(0, 1)

                # for compute the log_prob
                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

                # pad and slice the inputs if sp > 1
                if self.use_ulysses_sp:
                    is_vlm_model = "multi_modal_inputs" in micro_batch
                    if is_vlm_model:
                        # vlm model's inputs will be sliced after embedding
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    else:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled,
                        position_ids_rmpad=None,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature

                output = self.actor_module(
                    input_ids=input_ids_rmpad,
                    attention_mask=None,
                    position_ids=position_ids_rmpad,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs.squeeze(0)  # (total_nnz,)
                    entropy_rmpad = output.entropy.squeeze(0)  # (total_nnz,)

                else:
                    logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                    logits_rmpad.div_(temperature)

                    # if use_sp: ((total_nnz / sp) + pad) ; if not use_sp: (batch, seqlen)
                    inplace_backward = True
                    if calculate_entropy:
                        inplace_backward = False
                    log_probs = logprobs_from_logits( #计算交叉熵loss
                        logits=logits_rmpad,
                        labels=input_ids_rmpad_rolled,
                        inplace_backward=inplace_backward,
                    )

                    # compute entropy
                    if calculate_entropy:
                        entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)  # ((total_nnz / sp) + pad)

                # gather log_prob if sp > 1,一般是false
                if self.use_ulysses_sp:
                    # gather and unpad for the ulysses sp
                    log_probs = gather_outpus_and_unpad(
                        log_probs,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )
                    if calculate_entropy:
                        entropy_rmpad = gather_outpus_and_unpad(
                            entropy_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                # pad back to (bsz, seqlen)
                if calculate_entropy:
                    full_entropy = pad_input( #逆向padding，将entropy_rmpad还原为(bsz, seqlen)
                        hidden_states=entropy_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                full_log_probs = pad_input(
                    hidden_states=log_probs.unsqueeze(-1),
                    indices=indices,
                    batch=batch_size,
                    seqlen=seqlen,
                )

                # only return response part:
                if calculate_entropy:
                    entropy = full_entropy.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)

            else:  # not using rmpad and no ulysses sp
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                output = self.actor_module(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs[:, -response_length - 1 : -1]
                    entropy = output.entropy[:, -response_length - 1 : -1]  # (bsz, response_length)

                else:
                    logits = output.logits

                    logits.div_(temperature)
                    logits = logits[:, -response_length - 1 : -1, :]  # (bsz, response_length, vocab_size)
                    log_probs = logprobs_from_logits(logits, micro_batch["responses"])
                    if calculate_entropy:
                        entropy = verl_F.entropy_from_logits(logits)  # (bsz, response_length)

            return entropy, log_probs


    def _optimizer_step(self):
        assert self.config.grad_clip is not None
        
        # 关键修复：只裁剪当前 optimizer 绑定的参数的梯度
        # 获取当前 optimizer 的参数列表
        optimizer_params = []
        for group in self.actor_optimizer.param_groups:
            optimizer_params.extend(group['params'])

        if isinstance(self.actor_module, FSDP):
            # FSDP 的 clip_grad_norm_ 会裁剪所有参数，我们需要手动处理
            # 只裁剪 optimizer 参数的梯度
            grad_norm = torch.nn.utils.clip_grad_norm_(optimizer_params, max_norm=self.config.grad_clip)
        elif isinstance(self.actor_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(optimizer_params, max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(optimizer_params, max_norm=self.config.grad_clip)

        # if grad_norm is not finite, skip the update
        if not torch.isfinite(grad_norm):
            print(f"WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}")
            self.actor_optimizer.zero_grad()
        else:
            self.actor_optimizer.step()
        return grad_norm

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_prob(self, data: DataProto, calculate_entropy=False) -> torch.Tensor:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            torch.Tensor: the log_prob tensor
        """
        # set to eval
        self.actor_module.eval()

        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        if has_multi_modal_inputs:
            num_micro_batches = data.batch.batch_size[0] // micro_batch_size
            non_tensor_select_keys = ["multi_modal_inputs"]
            micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
        elif use_dynamic_bsz:
            # split using dynamic bsz
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, indices = rearrange_micro_batches(batch=batch, max_token_len=max_token_len)
        else:
            micro_batches = batch.split(micro_batch_size)

        log_probs_lst = []
        entropy_lst = []
        for micro_batch in micro_batches:
            if isinstance(micro_batch, DataProto):
                micro_batch = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            with torch.no_grad():
                entropy, log_probs = self._forward_micro_batch(micro_batch, temperature=temperature, calculate_entropy=calculate_entropy)
            log_probs_lst.append(log_probs)
            if calculate_entropy:
                entropy_lst.append(entropy)

        log_probs = torch.concat(log_probs_lst, dim=0)
        entropys = None
        if calculate_entropy:
            entropys = torch.concat(entropy_lst, dim=0)
        if use_dynamic_bsz:
            indices = list(itertools.chain.from_iterable(indices))
            assert len(indices) == log_probs.size(0), f"{len(indices)} vs. {log_probs.size()}"
            revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
            log_probs = log_probs[revert_indices]

        return log_probs, entropys

    def _forward_micro_batch_log_prob(self, micro_batch, temperature, calculate_entropy=False) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        """
        再次前向一次 for computing log probabilities of responses.
        
        Args:
            micro_batch: Dict containing input_ids, attention_mask, position_ids, responses
            temperature: Temperature for scaling logits
            calculate_entropy: Whether to compute entropy
            
        Returns:
            entropy: (batch_size, response_length) or None
            log_probs: (batch_size, response_length)
        """
        response_length = micro_batch["responses"].size(-1)
        
        with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            entropy = None
            
            # Standard forward pass (no remove_padding optimization for simplicity)
            output = self.actor_module(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
            )
            
            logits = output.logits
            logits = logits / temperature
            
            # Extract response part: logits[:, -response_length - 1 : -1, :] predicts responses
            logits = logits[:, -response_length - 1 : -1, :]  # (batch_size, response_length, vocab_size)
            
            # Compute log probabilities
            log_probs = logprobs_from_logits(logits, micro_batch["responses"])
            
            # Compute entropy if requested
            if calculate_entropy:
                entropy = verl_F.entropy_from_logits(logits)  # (batch_size, response_length)
            
            return entropy, log_probs

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_prob_inverse(self, data: DataProto, calculate_entropy=False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Compute the log probability of the responses (actions) given the inverse dynamics prompt.
        
        This method is used to calculate π2's probability of generating specific actions,
        which can be used for importance sampling in policy updates.
        
        优化：如果data中已经包含generation_log_probs（在生成时计算的），直接返回，避免重复前向传播。
        
        Args:
            data (DataProto): A DataProto containing keys:
                - input_ids: tensor of shape [batch_size, sequence_length]. torch.int64.
                    Note that input_ids is the concatenation of prompt and response.
                - attention_mask: tensor of shape [batch_size, sequence_length]. torch.int64.
                - position_ids: tensor of shape [batch_size, sequence_length]. torch.int64.
                - responses: tensor of shape [batch_size, response_length]. torch.int64.
                    The action tokens generated by the inverse dynamics model.
                - generation_log_probs (optional): tensor of shape [batch_size, response_length]. torch.float32.
                    Pre-computed log probabilities from generation time (if available).
            calculate_entropy (bool): Whether to compute entropy along with log probabilities.
                
        Returns:
            Tuple[torch.Tensor, Optional[torch.Tensor]]:
                - log_probs: tensor of shape [batch_size, response_length]. The log probability
                    of each token in the response.
                - entropy: tensor of shape [batch_size, response_length] or None.
                    The entropy at each token position if calculate_entropy=True.
        """
        # 优化：检查是否已有缓存的log概率（从生成时计算的）
        if "generation_log_probs" in data.batch and not calculate_entropy:
            log_probs = data.batch["generation_log_probs"]
            logger.info(f"Using cached generation_log_probs, skipping forward pass. Shape: {log_probs.shape}")
            return log_probs, None
        
        # 如果需要entropy或者没有缓存的log_probs，执行完整的前向传播
        if "generation_log_probs" in data.batch and calculate_entropy:
            logger.info("Entropy calculation requested, performing forward pass despite cached log_probs")
        
        # Set model to evaluation mode
        self.actor_module.eval()
        
        # Get configuration from meta_info
        micro_batch_size = data.meta_info.get("micro_batch_size", 8)
        temperature = data.meta_info.get("temperature", 1.0)
        use_dynamic_bsz = data.meta_info.get("use_dynamic_bsz", False)
        
        # Select required keys
        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        batch = data.select(batch_keys=select_keys).batch
        
        # Split into micro batches
        if use_dynamic_bsz:
            max_token_len = data.meta_info.get("max_token_len", 8192) * self.ulysses_sequence_parallel_size
            micro_batches, indices = rearrange_micro_batches(batch=batch, max_token_len=max_token_len)
        else:
            micro_batches = batch.split(micro_batch_size)
        
        log_probs_lst = []
        entropy_lst = []
        
        for micro_batch in micro_batches:
            if isinstance(micro_batch, DataProto):
                micro_batch = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            
            with torch.no_grad():
                entropy, log_probs = self._forward_micro_batch_log_prob(
                    micro_batch, 
                    temperature=temperature, 
                    calculate_entropy=calculate_entropy
                )
            log_probs_lst.append(log_probs)
            if calculate_entropy and entropy is not None:
                entropy_lst.append(entropy)
        
        # Concatenate results
        log_probs = torch.concat(log_probs_lst, dim=0)
        entropys = None
        if calculate_entropy and len(entropy_lst) > 0:
            entropys = torch.concat(entropy_lst, dim=0)
        
        # Revert indices if using dynamic batch size
        if use_dynamic_bsz:
            indices = list(itertools.chain.from_iterable(indices))
            assert len(indices) == log_probs.size(0), f"{len(indices)} vs. {log_probs.size()}"
            revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
            log_probs = log_probs[revert_indices]
            if entropys is not None:
                entropys = entropys[revert_indices]
        
        return log_probs, entropys
    
    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        # make sure we are in training mode
        self.actor_module.train()
        # 关键修复：确保使用 actor adapter（如果模型支持adapter切换）
        # 这个检查应该在训练开始前进行，防止使用错误的adapter状态
        if hasattr(self.actor_module, "set_adapter"):
            try:
                # 尝试获取当前adapter
                current_adapter = None
                if hasattr(self.actor_module, "active_adapters"):
                    current_adapter = self.actor_module.active_adapters
                elif hasattr(self.actor_module, "get_active_adapters"):
                    current_adapter = self.actor_module.get_active_adapters()
                
                # 如果不是actor adapter，强制切换
                if current_adapter != "actor":
                    if isinstance(current_adapter, (list, tuple)):
                        if len(current_adapter) == 0 or current_adapter[0] != "actor":
                            self.actor_module.set_adapter("actor")
                    elif current_adapter != "actor":
                        self.actor_module.set_adapter("actor")
            except Exception as e:
                # 如果切换失败，记录警告但继续训练
                logger.warning(f"Failed to ensure actor adapter in update_policy: {e}")

        # breakpoint()
        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        multi_turn = data.meta_info.get("multi_turn", False)

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages"]
        if multi_turn:
            select_keys.append("loss_mask")
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
        
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        # 检查是否启用状态预测
        # 可以通过配置或数据中是否存在状态预测字段来判断
        state_prediction_enable = self.config.get("state_prediction_enable", False)
        # 
        #  
        # 
        # 
        # 
        # 

        # 确定需要包含的 non_tensor_batch_keys
        non_tensor_select_keys = []
        if has_multi_modal_inputs:
            non_tensor_select_keys.append("multi_modal_inputs")
        
        # 如果启用状态预测，添加状态预测相关的 non_tensor_batch_keys
        if state_prediction_enable:
            for key in ["predicted_next_state", "next_state_gt","predicted_next_state_list"]:
                if key in data.non_tensor_batch:
                    non_tensor_select_keys.append(key)

        # 使用完整的 DataProto 来 select（包含 batch 和 non_tensor_batch）
        selected_data = data.select(
            batch_keys=select_keys,
            non_tensor_batch_keys=non_tensor_select_keys if non_tensor_select_keys else None
        )

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        num_mini_batches = data.batch.batch_size[0] // self.config.ppo_mini_batch_size
        dataloader = selected_data.chunk(num_mini_batches)

        metrics = {}
        for epoch in range(self.config.ppo_epochs):
            for batch_idx, data in enumerate(dataloader):
                # split batch into micro_batches
                mini_batch = data
                if has_multi_modal_inputs:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    num_micro_batches = mini_batch.batch.batch_size[0] // self.config.ppo_micro_batch_size_per_gpu
                    micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
                elif self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    # split batch into micro_batches
                    # 使用 DataProto 的 chunk 方法，确保 non_tensor_batch 也被包含
                    num_micro_batches = mini_batch.batch.batch_size[0] // self.config.ppo_micro_batch_size_per_gpu
                    micro_batches = mini_batch.chunk(num_micro_batches)

                self.actor_optimizer.zero_grad()

                for data in micro_batches:
                    
                    # Support all hardwares
                    if isinstance(data, DataProto):
                        data = {**data.batch.to(get_torch_device().current_device()), **data.non_tensor_batch}
                    else:
                        data = data.to(get_torch_device().current_device())  # actor device is cpu when using offload
                    responses = data["responses"]
                    response_length = responses.size(1)
                    attention_mask = data["attention_mask"]
                    if multi_turn:
                        response_mask = data["loss_mask"][:, -response_length:]
                    else:
                        response_mask = attention_mask[:, -response_length:]

                    old_log_prob = data["old_log_probs"]
                    advantages = data["advantages"]

                    clip_ratio = self.config.clip_ratio
                    clip_ratio_low = self.config.clip_ratio_low if self.config.clip_ratio_low is not None else clip_ratio
                    clip_ratio_high = self.config.clip_ratio_high if self.config.clip_ratio_high is not None else clip_ratio
                    clip_ratio_c = self.config.get("clip_ratio_c", 3.0)
                    entropy_coeff = self.config.entropy_coeff
                    loss_agg_mode = self.config.loss_agg_mode

                    # all return: (bsz, response_length)
                    calculate_entropy = False
                    if entropy_coeff != 0:
                        calculate_entropy = True
                    entropy, log_prob = self._forward_micro_batch(micro_batch=data, temperature=temperature, calculate_entropy=calculate_entropy)
                    
                    loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
                    if loss_mode == "vanilla":
                        policy_loss_fn = compute_policy_loss
                    elif loss_mode == "gspo":
                        policy_loss_fn = compute_policy_loss_gspo
                    else:
                        raise ValueError(f"Unsupported loss_mode: {loss_mode}")

                    pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = policy_loss_fn(
                        old_log_prob=old_log_prob,
                        log_prob=log_prob,
                        advantages=advantages,
                        response_mask=response_mask,
                        cliprange=clip_ratio,
                        cliprange_low=clip_ratio_low,
                        cliprange_high=clip_ratio_high,
                        clip_ratio_c=clip_ratio_c,
                        loss_agg_mode=loss_agg_mode,
                    )

                    if entropy_coeff != 0:
                        entropy_loss = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        # compute policy loss
                        policy_loss = pg_loss - entropy_loss * entropy_coeff
                    else:
                        policy_loss = pg_loss

                    if self.config.use_kl_loss:
                        ref_log_prob = data["ref_log_prob"]
                        # compute kl loss
                        kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type)
                        kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        metrics["actor/kl_loss"] = kl_loss.detach().item()
                        metrics["actor/kl_coef"] = self.config.kl_loss_coef
                
                    # breakpoint()

                    if self.config.use_dynamic_bsz:
                        # relative to the dynamic bsz
                        loss = policy_loss * (len(data) / self.config.ppo_mini_batch_size)
                    else:
                        loss = policy_loss / self.gradient_accumulation
                    loss.backward()

                    data = {
                        "actor/pg_loss": pg_loss.detach().item(),
                        "actor/pg_clipfrac": pg_clipfrac.detach().item(),
                        "actor/ppo_kl": ppo_kl.detach().item(),
                        "actor/pg_clipfrac_lower": pg_clipfrac_lower.detach().item(),
                    }
                    append_to_dict(metrics, data)

                grad_norm = self._optimizer_step()
                data = {"actor/grad_norm": grad_norm.detach().item()}
                append_to_dict(metrics, data)
        self.actor_optimizer.zero_grad()
        return metrics
    
    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy_sft(self, data: DataProto):
        """
        使用SFT数据更新actor模型（用于逆动力学模型训练）
        
        Args:
            data: DataProto包含SFT训练数据
                - input_ids: (batch_size, seq_len)
                - attention_mask: (batch_size, seq_len)  
                - position_ids: (batch_size, seq_len)
                - loss_mask: (batch_size, seq_len) - 标记哪些位置需要计算loss
                
        Returns:
            dict: 包含训练metrics的字典
        """
        # 设置模型为训练模式

        # breakpoint()

        self.actor_module.train()
        
        # 获取配置

        micro_batch_size = data.meta_info["sft_micro_batch_size"]
        
        # 准备数据
        batch_data = data.batch
        batch_size = batch_data["input_ids"].shape[0]
        
        if batch_size == 0:
            return {"sft/loss": 0.0, "sft/num_samples": 0, "sft/num_batches": 0}
        
        # 将数据分割为micro batches
        num_micro_batches = (batch_size + micro_batch_size - 1) // micro_batch_size
        
        loss_fct = nn.CrossEntropyLoss(reduction="none")
        total_loss = 0.0
        total_tokens = 0
        num_batches = 0
        
        # 梯度累积
        self.actor_optimizer.zero_grad()

        # 关键修复：获取当前 optimizer 的参数集合，用于后续梯度清零
        optimizer_param_set = set()
        for group in self.actor_optimizer.param_groups:
            optimizer_param_set.update(group['params'])
        
        for i in range(num_micro_batches):
            start_idx = i * micro_batch_size
            end_idx = min((i + 1) * micro_batch_size, batch_size)
            
            # 获取当前 micro batch
            input_ids = batch_data["input_ids"][start_idx:end_idx].to(get_torch_device().current_device())
            attention_mask = batch_data["attention_mask"][start_idx:end_idx].to(get_torch_device().current_device())
            position_ids = batch_data["position_ids"][start_idx:end_idx].to(get_torch_device().current_device())
            loss_mask = batch_data["loss_mask"][start_idx:end_idx].to(get_torch_device().current_device())
            
            # loss_mask 对应的是 next-token prediction，所以需要去掉最后一个位置
            # loss_mask[:, :-1] 对应 logits[:, :-1] 预测 labels[:, 1:],维度变化：(batch_size, seq_len) -> (batch_size * seq_len,)
            loss_mask_shifted = loss_mask[:, :-1].reshape(-1)
            
            # 前向传播
            with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):

                # Labels are input_ids shifted by 1
                labels = input_ids[:, 1:].contiguous()
                
                output = self.actor_module(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=False,
                )
                # shape: (batch_size, seq_len, vocab_size)
                logits = output.logits
                
                # Shift logits to align with labels,维度变化：(batch_size, seq_len, vocab_size) -> (batch_size * (seq_len - 1), vocab_size)
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels.contiguous()
                
                # Flatten for loss computation
                vocab_size = shift_logits.size(-1)
                shift_logits = shift_logits.view(-1, vocab_size)
                shift_labels = shift_labels.view(-1)
                
                # Compute per-token loss
                loss_per_token = loss_fct(shift_logits, shift_labels)
                
                # Apply loss mask
                loss_mask_shifted = loss_mask_shifted.to(loss_per_token.device)
                masked_loss = loss_per_token * loss_mask_shifted
                
                # Compute mean loss (only over valid tokens)
                valid_tokens = loss_mask_shifted.sum()
                if valid_tokens > 0:
                    loss_mean = masked_loss.sum() / valid_tokens
                else:
                    loss_mean = masked_loss.sum()  # Will be 0
                
                # Scale by gradient accumulation
                loss_scaled = loss_mean / num_micro_batches
            
            # Backward pass
            loss_scaled.backward()
            
            # 关键修复：清零非目标参数的梯度，防止影响其他adapter
            for name, param in self.actor_module.named_parameters():
                if param not in optimizer_param_set and param.grad is not None:
                    param.grad = None
                    
            # Accumulate metrics
            total_loss += loss_mean.detach().item()
            total_tokens += valid_tokens.detach().item()
            num_batches += 1
            
            # 内存清理：释放中间变量
            del loss_mean, loss_scaled, masked_loss, loss_per_token
            del shift_logits, shift_labels, logits, output
            del input_ids, attention_mask, position_ids, loss_mask, loss_mask_shifted
        
        # Gradient clipping and optimizer step
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        grad_norm = self._optimizer_step()
        
        # 关键修复：在optimizer step后添加同步点，确保所有rank都完成了参数更新
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
            # print(f"[update_policy_sft] Rank {rank},optimizer step完成, grad_norm: {grad_norm}， optimizer step后的barrier同步完成")
        
        # Compute average loss
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        
        metrics = {
            "sft/loss": avg_loss,
            "sft/num_samples": int(total_tokens),
            "sft/num_batches": num_batches,
            "sft/grad_norm": grad_norm.detach().item() if torch.is_tensor(grad_norm) else grad_norm,
        }
        
        return metrics
    
    def _compute_loss_and_backward(self, batch, do_backward=True):
        """Compute loss with optional sequence parallelism and remove padding features"""
        use_sp = self.use_remove_padding and self.config.ulysses_sequence_parallel_size > 1

        # Move inputs to GPU and prepare loss mask
        input_ids = batch["input_ids"].to(self.device_name)
        attention_mask = batch["attention_mask"].to(self.device_name)
        position_ids = batch["position_ids"].to(self.device_name)
        loss_mask = batch.pop("loss_mask")[:, :-1].reshape(-1).to(self.device_name)
        loss_fct = nn.CrossEntropyLoss(reduction="none")

        # Context manager for sequence parallel if needed
        context = self.sharding_manager if use_sp else nullcontext()
        with context, torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
            
            # Standard forward pass without sequence parallel
            labels = input_ids[:, 1:].contiguous()
            output = self.fsdp_model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False)
            logits = output.logits

            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels.contiguous()
            # Flatten the tokens
            shift_logits = shift_logits.view(-1, self.model.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)
            loss = loss * loss_mask.to(loss.device)
        
            valid_token_this_rank = torch.sum(loss_mask)

            if self.config.data.balance_dp_token:
                torch.distributed.all_reduce(valid_token_this_rank)
                dp_size = self.ulysses_device_mesh.size("dp") if use_sp else torch.distributed.get_world_size()
            else:
                dp_size = 1

            loss = torch.sum(loss) / (valid_token_this_rank + 1e-8) * dp_size

            if do_backward:
                loss.backward()
            return loss