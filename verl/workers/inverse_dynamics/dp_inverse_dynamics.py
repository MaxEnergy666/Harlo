# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
Implement a multiprocess DataParallel Inverse Dynamics model for SFT training.
"""

import itertools
import logging
import os

import torch
import torch.distributed
from torch import nn, optim
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from verl import DataProto
from verl.utils.debug import GPUMemoryLogger
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import get_reverse_idx, rearrange_micro_batches
from verl.utils.torch_functional import masked_mean
from verl.workers.inverse_dynamics import BaseInverseDynamics
from verl.utils.device import get_device_name, get_torch_device, is_npu_available, is_cuda_available
from verl.utils.model import compute_position_id_with_mask

if is_cuda_available:
    from flash_attn.bert_padding import pad_input, unpad_input, rearrange, index_first_axis
elif is_npu_available:
    from transformers.integrations.npu_flash_attention import pad_input, unpad_input, rearrange, index_first_axis

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class DataParallelInverseDynamics(BaseInverseDynamics):
    """
    Data Parallel implementation of Inverse Dynamics model for SFT training.
    
    This class handles the actual forward/backward pass and optimizer step for
    training the inverse dynamics model using supervised fine-tuning.
    """
    
    def __init__(self, config, inv_dyn_module: nn.Module, inv_dyn_optimizer: optim.Optimizer):
        super().__init__(config=config)
        self.inv_dyn_module = inv_dyn_module
        self.inv_dyn_optimizer = inv_dyn_optimizer
        self.use_remove_padding = self.config.model.get("use_remove_padding", False)
        print(f"InverseDynamics use_remove_padding={self.use_remove_padding}")

        self.ulysses_sequence_parallel_size = self.config.get("ulysses_sequence_parallel_size", 1)
        self.device_name = get_device_name()

    def _forward_micro_batch(self, micro_batch):
        """
        Forward pass for a micro batch, computing loss for SFT training.
        
        Args:
            micro_batch: Dict containing input_ids, attention_mask, position_ids, labels
            
        Returns:
            tuple: (loss, logits)
        """
        with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch.get("position_ids", None)
            labels = micro_batch.get("labels", input_ids.clone())  # For SFT, labels are usually input_ids shifted
            
            # Compute position_ids if not provided
            if position_ids is None:
                position_ids = compute_position_id_with_mask(attention_mask)

            output = self.inv_dyn_module(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                labels=labels,
                use_cache=False,
            )
            return output.loss, output.logits

    def _optimizer_step(self):
        """Perform optimizer step with gradient clipping."""
        assert self.config.grad_clip is not None

        if isinstance(self.inv_dyn_module, FSDP):
            grad_norm = self.inv_dyn_module.clip_grad_norm_(self.config.grad_clip)
        elif isinstance(self.inv_dyn_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.inv_dyn_module.parameters(), max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.inv_dyn_module.parameters(), max_norm=self.config.grad_clip)

        # if grad_norm is not finite, skip the update
        if not torch.isfinite(grad_norm):
            print(f"WARN: inverse dynamics grad_norm is not finite: {grad_norm}")
            self.inv_dyn_optimizer.zero_grad()
        else:
            self.inv_dyn_optimizer.step()
        return grad_norm

    @GPUMemoryLogger(role="dp inverse_dynamics", logger=logger)
    def update_policy_sft(self, data: DataProto):
        """
        使用SFT数据更新逆动力学模型
        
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
        self.inv_dyn_module.train()
        
        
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
        self.inv_dyn_optimizer.zero_grad()
        
        for i in range(num_micro_batches):
            start_idx = i * micro_batch_size
            end_idx = min((i + 1) * micro_batch_size, batch_size)
            
            # 获取当前 micro batch
            input_ids = batch_data["input_ids"][start_idx:end_idx].to(get_torch_device().current_device())
            attention_mask = batch_data["attention_mask"][start_idx:end_idx].to(get_torch_device().current_device())
            position_ids = batch_data["position_ids"][start_idx:end_idx].to(get_torch_device().current_device())
            loss_mask = batch_data["loss_mask"][start_idx:end_idx].to(get_torch_device().current_device())
            
            # loss_mask 对应的是 next-token prediction，所以需要去掉最后一个位置
            # loss_mask[:, :-1] 对应 logits[:, :-1] 预测 labels[:, 1:]
            loss_mask_shifted = loss_mask[:, :-1].reshape(-1)
            
            # 前向传播
            with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):

                # Labels are input_ids shifted by 1
                labels = input_ids[:, 1:].contiguous()
                
                output = self.inv_dyn_module(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=False,
                )
                
                logits = output.logits
                
                # Shift logits to align with labels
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
            
            # Accumulate metrics
            total_loss += loss_mean.detach().item()
            total_tokens += valid_tokens.detach().item()
            num_batches += 1
        
        # Gradient clipping and optimizer step
        grad_norm = self._optimizer_step()
        
        # Compute average loss
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        
        metrics = {
            "sft/loss": avg_loss,
            "sft/num_samples": int(total_tokens),
            "sft/num_batches": num_batches,
            "sft/grad_norm": grad_norm.detach().item() if torch.is_tensor(grad_norm) else grad_norm,
        }
        
        return metrics
    
