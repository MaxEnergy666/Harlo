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
The main entry point to run the PPO algorithm
"""

import logging
import os
import warnings
from typing import List, Union

import psutil
import torch
import torch.distributed
from codetiming import Timer
from omegaconf import DictConfig, open_dict
from torch.distributed.device_mesh import init_device_mesh

import verl.utils.torch_functional as verl_F
from verl.utils.py_functional import convert_to_regular_types
from verl import DataProto
from verl.models.transformers.monkey_patch import apply_monkey_patch
from verl.single_controller.base import Worker
from verl.single_controller.base.decorator import Dispatch, register
from verl.utils import hf_processor, hf_tokenizer
from verl.utils.activation_offload import enable_activation_offloading
from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from verl.utils.debug import log_gpu_memory_usage
from verl.utils.flops_counter import FlopsCounter
from verl.utils.fs import copy_to_local
from verl.utils.fsdp_utils import (
    CPUOffloadPolicy,
    MixedPrecisionPolicy,
    apply_fsdp2,
    fsdp2_load_full_state_dict,
    fsdp_version,
    get_fsdp_wrap_policy,
    get_init_weight_context_manager,
    init_fn,
    load_fsdp_model_to_gpu,
    load_fsdp_optimizer,
    offload_fsdp_model_to_cpu,
    offload_fsdp_optimizer,
    layered_summon_lora_params,
    FSDPModule,
    fsdp2_clip_grad_norm_,
)
from verl.utils.import_utils import import_external_libs
from verl.utils.model import compute_position_id_with_mask
from verl.workers.sharding_manager.fsdp_ulysses import FSDPUlyssesShardingManager
from verl.utils.device import get_device_name, get_torch_device, is_cuda_available, is_npu_available


from peft import LoraConfig, TaskType, get_peft_model
from codetiming import Timer

import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from peft import PeftModel
from safetensors.torch import save_file, load_file
from dataclasses import asdict
import json


logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

device_name = get_device_name()


def create_device_mesh(world_size, fsdp_size):
    if fsdp_size < 0 or fsdp_size >= world_size:
        device_mesh = init_device_mesh(device_name, mesh_shape=(world_size,), mesh_dim_names=["fsdp"])
    else:
        device_mesh = init_device_mesh(device_name, mesh_shape=(world_size // fsdp_size, fsdp_size), mesh_dim_names=["ddp", "fsdp"])
    return device_mesh


def get_sharding_strategy(device_mesh):
    from torch.distributed.fsdp import ShardingStrategy

    if device_mesh.ndim == 1:
        sharding_strategy = ShardingStrategy.FULL_SHARD
    elif device_mesh.ndim == 2:
        sharding_strategy = ShardingStrategy.HYBRID_SHARD
    else:
        raise NotImplementedError(f"Get device mesh ndim={device_mesh.ndim}, but only support 1 or 2")
    return sharding_strategy


class ActorRolloutRefWorker(Worker):
    """
    This worker can be instantiated as a standalone actor or a standalone rollout or a standalone reference policy
    or a hybrid engine based on the config.rollout
    """

    def __init__(self, config: DictConfig, role: str):
        super().__init__()
        self.config = config
        import torch.distributed

        if not torch.distributed.is_initialized():
            rank = int(os.environ.get("RANK", 0))
            world_size = int(os.environ.get("WORLD_SIZE", 1))
            torch.distributed.init_process_group(backend="cpu:gloo,cuda:nccl" if is_cuda_available else "cpu:gloo,npu:hccl", rank=rank, world_size=world_size)

        # build device mesh for FSDP
        world_size = torch.distributed.get_world_size()
        # TODO(sgm): support FSDP hybrid shard for larger model
        self.device_mesh = create_device_mesh(world_size=world_size, fsdp_size=self.config.actor.fsdp_config.fsdp_size)

        # build device mesh for Ulysses Sequence Parallel
        self.ulysses_device_mesh = None
        self.ulysses_sequence_parallel_size = self.config.actor.get("ulysses_sequence_parallel_size", 1)
        dp = world_size // self.ulysses_sequence_parallel_size
        if self.ulysses_sequence_parallel_size > 1:
            self.ulysses_device_mesh = init_device_mesh(device_name, mesh_shape=(dp, self.ulysses_sequence_parallel_size), mesh_dim_names=["dp", "sp"])

        self.ulysses_sharding_manager = FSDPUlyssesShardingManager(self.ulysses_device_mesh)
        self._lora_rank = self.config.model.get('lora_rank', 0) or 0
        self._lora_alpha = self.config.model.get('lora_alpha', 16)
        self._target_modules = self.config.model.get('target_modules', "all-linear")
        # inverse adapter超参（若未配置则复用actor的LoRA配置）
        inverse_lora_rank = self.config.model.get('inverse_lora_rank')
        self._inverse_lora_rank = inverse_lora_rank if inverse_lora_rank is not None else self._lora_rank
        inverse_lora_alpha = self.config.model.get('inverse_lora_alpha')
        self._inverse_lora_alpha = inverse_lora_alpha if inverse_lora_alpha is not None else self._lora_alpha
        inverse_target_modules = self.config.model.get('inverse_target_modules')
        self._inverse_target_modules = inverse_target_modules if inverse_target_modules is not None else self._target_modules
        self._is_lora = (self._lora_rank > 0) or (self._inverse_lora_rank > 0)
        self._max_lora_rank = max(self._lora_rank, self._inverse_lora_rank)

        self.role = role
        assert self.role in ["actor", "rollout", "ref", "actor_rollout", "actor_rollout_ref"]

        self._is_actor = self.role in ["actor", "actor_rollout", "actor_rollout_ref"]
        self._is_rollout = self.role in ["rollout", "actor_rollout", "actor_rollout_ref"]
        self._is_ref = self.role in ["ref", "actor_rollout_ref"]

        self._is_offload_param = False
        self._is_offload_optimizer = False
        if self._is_actor:
            self._is_offload_param = self.config.actor.fsdp_config.get("param_offload", False)
            self._is_offload_optimizer = self.config.actor.fsdp_config.get("optimizer_offload", False)
        elif self._is_ref:
            # TODO: it seems that manual offload is slowly than FSDP offload
            self._is_offload_param = self.config.ref.fsdp_config.get("param_offload", False)

        # normalize config
        if self._is_actor:
            self.config.actor.ppo_mini_batch_size *= self.config.rollout.n
            self.config.actor.ppo_mini_batch_size //= self.device_mesh.size() // self.ulysses_sequence_parallel_size
            assert self.config.actor.ppo_mini_batch_size > 0, f"ppo_mini_batch_size {self.config.actor.ppo_mini_batch_size} should be larger than 0 after normalization"
            # micro bsz
            if self.config.actor.ppo_micro_batch_size is not None:
                self.config.actor.ppo_micro_batch_size //= self.device_mesh.size() // self.ulysses_sequence_parallel_size
                self.config.actor.ppo_micro_batch_size_per_gpu = self.config.actor.ppo_micro_batch_size

            if self.config.actor.ppo_micro_batch_size_per_gpu is not None:
                assert self.config.actor.ppo_mini_batch_size % self.config.actor.ppo_micro_batch_size_per_gpu == 0, f"normalized ppo_mini_batch_size {self.config.actor.ppo_mini_batch_size} should be divisible by ppo_micro_batch_size_per_gpu {self.config.actor.ppo_micro_batch_size_per_gpu}"
                assert self.config.actor.ppo_mini_batch_size // self.config.actor.ppo_micro_batch_size_per_gpu > 0, f"normalized ppo_mini_batch_size {self.config.actor.ppo_mini_batch_size} should be larger than ppo_micro_batch_size_per_gpu {self.config.actor.ppo_micro_batch_size_per_gpu}"

        # normalize rollout config
        if self._is_rollout and self.config.rollout.log_prob_micro_batch_size is not None:
            self.config.rollout.log_prob_micro_batch_size //= self.device_mesh.size() // self.ulysses_sequence_parallel_size
            self.config.rollout.log_prob_micro_batch_size_per_gpu = self.config.rollout.log_prob_micro_batch_size
        # normalize ref config
        if self._is_ref and self.config.ref.log_prob_micro_batch_size is not None:
            self.config.ref.log_prob_micro_batch_size //= self.device_mesh.size() // self.ulysses_sequence_parallel_size
            self.config.ref.log_prob_micro_batch_size_per_gpu = self.config.ref.log_prob_micro_batch_size

        # adapter -> lora_int_id 映射（固定，避免随机生成）
        default_lora_ids = {"actor": 1, "inverse": 2}
        self.lora_ids = default_lora_ids
        if hasattr(self.config, "rollout") and hasattr(self.config.rollout, "lora_ids"):
            try:
                # 允许用户在 config 中覆盖
                self.lora_ids = {**default_lora_ids, **dict(self.config.rollout.lora_ids)}
            except Exception:
                self.lora_ids = default_lora_ids

    def _build_model_optimizer(
        self,
        model_path,
        fsdp_config,
        optim_config,
        override_model_config,
        use_remove_padding=False,
        use_fused_kernels=False,
        enable_gradient_checkpointing=False,
        trust_remote_code=False,
        use_liger=False,
        role="actor",
        enable_activation_offload=False,
    ):
        from torch import optim
        from torch.distributed.fsdp import CPUOffload, MixedPrecision
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForVision2Seq

        from verl.utils.model import get_generation_config, print_model_size, update_model_config
        from verl.utils.torch_dtypes import PrecisionType

        assert role in ["actor", "ref"]

        log_gpu_memory_usage(f"Before init {role} from HF AutoModel", logger=logger)
        local_path = model_path

        # note that we have to create model in fp32. Otherwise, the optimizer is in bf16, which is incorrect
        # TODO(zhangchi.usc1992): 1. support create from random initialized model. 2. Support init with FSDP directly
        self.tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        self.processor = hf_processor(local_path, trust_remote_code=trust_remote_code)

        torch_dtype = fsdp_config.get("model_dtype", None)
        if torch_dtype is None:
            torch_dtype = torch.float32 if self._is_actor else torch.bfloat16
        else:
            torch_dtype = PrecisionType.to_dtype(torch_dtype)

        # override model kwargs
        actor_model_config = AutoConfig.from_pretrained(local_path, trust_remote_code=trust_remote_code, attn_implementation="flash_attention_2")
                
        # patch for kimi-vl
        if getattr(actor_model_config, "model_type", None) == "kimi_vl":
            actor_model_config.text_config.topk_method = "greedy"

        self.generation_config = get_generation_config(local_path, trust_remote_code=trust_remote_code)

        override_config_kwargs = {
            "bos_token_id": self.tokenizer.bos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        override_config_kwargs.update(override_model_config)
        update_model_config(actor_model_config, override_config_kwargs=override_config_kwargs)
        if self.rank == 0:
            print(f"Model config after override: {actor_model_config}")

        # NOTE(fix me): tie_word_embedding causes meta_tensor init to hang
        init_context = get_init_weight_context_manager(use_meta_tensor=not actor_model_config.tie_word_embeddings, mesh=self.device_mesh)

        with init_context(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if type(actor_model_config) in AutoModelForVision2Seq._model_mapping.keys():
                actor_module_class = AutoModelForVision2Seq
            else:
                actor_module_class = AutoModelForCausalLM

            actor_module = actor_module_class.from_pretrained(
                pretrained_model_name_or_path=local_path,
                torch_dtype=torch_dtype,
                config=actor_model_config,
                trust_remote_code=trust_remote_code,
            )

            # Apply Liger kernel to the model if use_liger is set to True
            if use_liger:
                from liger_kernel.transformers.monkey_patch import _apply_liger_kernel_to_instance

                _apply_liger_kernel_to_instance(model=actor_module)

            apply_monkey_patch(
                model=actor_module,
                use_remove_padding=use_remove_padding,
                ulysses_sp_size=self.ulysses_sequence_parallel_size,
                use_fused_kernels=use_fused_kernels,
            )

            # some parameters may not in torch_dtype. TODO(zhangchi.usc1992) remove this after we switch to fsdp2
            actor_module.to(torch_dtype)

            if enable_gradient_checkpointing:
                actor_module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if self._is_lora:
                print("Applying LoRA to actor module")
                actor_module.enable_input_require_grads()
                # Convert config to regular Python types before creating PEFT model
                lora_config = {
                    'task_type': TaskType.CAUSAL_LM,
                    'r': self.config.model.lora_rank,
                    'lora_alpha': self.config.model.lora_alpha,
                    'target_modules': convert_to_regular_types(self.config.model.target_modules),
                    'bias': "none"
                }
            # 主 adapter：actor
            actor_module = get_peft_model(actor_module, LoraConfig(**lora_config), adapter_name="actor")
            # 追加 inverse adapter（可用独立超参）
            if self.config.use_inverse_dynamics:
                inverse_lora_config = LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=self._inverse_lora_rank,
                    lora_alpha=self._inverse_lora_alpha,
                    target_modules=convert_to_regular_types(self._inverse_target_modules),
                    bias="none",
                )
                actor_module.add_adapter("inverse", inverse_lora_config)
                print(f"[DEBUG] Added inverse adapter. LoRA config: {asdict(inverse_lora_config)}")
                # 验证 adapter 是否添加成功
                actor_module.set_adapter("inverse")  # 临时激活
                # （可选）前向一次 dummy input，强制参数初始化,print(model.active_adapters)
                actor_module.set_adapter("actor")    # 切回 actor
                if hasattr(actor_module, "peft_config"):
                    print(f"[DEBUG] Available adapters: {list(actor_module.peft_config.keys())}")
        torch.distributed.barrier()
        if self.rank == 0:
            print_model_size(actor_module)

        log_gpu_memory_usage(f"After init {role} from HF AutoModel", logger=logger)

        # We wrap FSDP for rollout as well
        mixed_precision_config = fsdp_config.get("mixed_precision", None)
        if mixed_precision_config is not None:
            param_dtype = PrecisionType.to_dtype(mixed_precision_config.get("param_dtype", "bf16"))
            reduce_dtype = PrecisionType.to_dtype(mixed_precision_config.get("reduce_dtype", "fp32"))
            buffer_dtype = PrecisionType.to_dtype(mixed_precision_config.get("buffer_dtype", "fp32"))
        else:
            param_dtype = torch.bfloat16
            reduce_dtype = torch.float32
            buffer_dtype = torch.float32

        mixed_precision = MixedPrecision(param_dtype=param_dtype, reduce_dtype=reduce_dtype, buffer_dtype=buffer_dtype)

        auto_wrap_policy = get_fsdp_wrap_policy(module=actor_module, config=fsdp_config.get("wrap_policy", None), is_lora=self.config.model.get('lora_rank', 0) > 0)

        if self._is_rollout and self.config.rollout.name == "hf":
            # TODO(zhangchi.usc1992, shengguangming) fix me. Current, auto_wrap_policy causes HFRollout to hang in Gemma
            auto_wrap_policy = None

        print(f"wrap_policy: {auto_wrap_policy}")

        fsdp_mesh = self.device_mesh
        sharding_strategy = get_sharding_strategy(fsdp_mesh)

        # TODO: add transformer policy
        # We force reference policy to use CPUOffload to save memory.
        # We force turn off CPUOffload for actor because it causes incorrect results when using grad accumulation
        cpu_offload = None if role == "actor" else CPUOffload(offload_params=True)
        fsdp_strategy = self.config.actor.strategy
        if fsdp_strategy == "fsdp":
            actor_module_fsdp = FSDP(
                actor_module,
                cpu_offload=cpu_offload,
                param_init_fn=init_fn,
                use_orig_params=True,
                auto_wrap_policy=auto_wrap_policy,
                device_id=get_torch_device().current_device(),
                sharding_strategy=sharding_strategy,  # zero3
                mixed_precision=mixed_precision,
                sync_module_states=True,
                device_mesh=self.device_mesh,
                forward_prefetch=False,
            )
        elif fsdp_strategy == "fsdp2":
            assert CPUOffloadPolicy is not None, "PyTorch version >= 2.4 is required for using fully_shard API (FSDP2)"
            mp_policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=reduce_dtype, cast_forward_inputs=True)
            if role == "actor" and fsdp_config.offload_policy:
                cpu_offload = CPUOffloadPolicy(pin_memory=True)
                self._is_offload_param = False
                self._is_offload_optimizer = False
            else:
                cpu_offload = None if role == "actor" else CPUOffloadPolicy(pin_memory=True)

            fsdp_kwargs = {
                "mesh": fsdp_mesh,
                "mp_policy": mp_policy,
                "offload_policy": cpu_offload,
                "reshard_after_forward": fsdp_config.reshard_after_forward,
            }
            full_state = actor_module.state_dict()
            apply_fsdp2(actor_module, fsdp_kwargs, fsdp_config)
            fsdp2_load_full_state_dict(actor_module, full_state, fsdp_mesh, cpu_offload)
            actor_module_fsdp = actor_module
        else:
            raise NotImplementedError(f"not implement {fsdp_strategy}")

        if enable_activation_offload:
            enable_activation_offloading(actor_module_fsdp, fsdp_strategy, enable_gradient_checkpointing)

        log_gpu_memory_usage(f"After {role} FSDP init", logger=logger)

        # TODO: add more optimizer args into config
        if role == "actor" and optim_config is not None:
            from verl.utils.torch_functional import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup
            def _collect_adapter_params(module, adapter_name: str):
                params=[p for n, p in module.named_parameters() if adapter_name in n]
                print(f">>>>>> Collecting adapter params for {adapter_name},length of named_parameters: {len(params)}")
                return params

            actor_trainable_params = actor_module_fsdp.parameters()
            if self._is_lora:
                collected = _collect_adapter_params(actor_module_fsdp, "actor")
                if len(collected) > 0:
                    actor_trainable_params = collected

            actor_optimizer = optim.AdamW(
                actor_trainable_params,
                lr=optim_config.lr,
                betas=optim_config.get("betas", (0.9, 0.999)),
                weight_decay=optim_config.get("weight_decay", 1e-2),
            )

            total_steps = optim_config.get("total_training_steps", 0)
            num_warmup_steps = int(optim_config.get("lr_warmup_steps", -1))
            warmup_style = optim_config.get("warmup_style", "constant")
            min_lr_ratio = optim_config.get("min_lr_ratio", 0.0)
            num_cycles = optim_config.get("num_cycles", 0.5)
            if num_warmup_steps < 0:
                num_warmup_steps_ratio = optim_config.get("lr_warmup_steps_ratio", 0.0)
                num_warmup_steps = int(num_warmup_steps_ratio * total_steps)

            print(f"Total steps: {total_steps}, num_warmup_steps: {num_warmup_steps}")

            if warmup_style == "constant":
                actor_lr_scheduler = get_constant_schedule_with_warmup(optimizer=actor_optimizer, num_warmup_steps=num_warmup_steps)
            elif warmup_style == "cosine":
                actor_lr_scheduler = get_cosine_schedule_with_warmup(optimizer=actor_optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=total_steps, min_lr_ratio=min_lr_ratio, num_cycles=num_cycles)
            else:
                raise NotImplementedError(f"Warmup style {warmup_style} is not supported")

            log_gpu_memory_usage(f"After {role} optimizer init", logger=logger)
        else:
            actor_optimizer = None
            actor_lr_scheduler = None

        # 逆动力学adapter的优化器/调度器（复用同一骨干）
        self.inverse_optimizer = None
        self.inverse_lr_scheduler = None
        # 这里的self.config是actor_rollout_ref之下的配置
        inverse_cfg = getattr(self.config, "inverse_dynamics", None)
        print(f"[DEBUG] Creating inverse optimizer: _is_lora={self._is_lora}, _inverse_lora_rank={self._inverse_lora_rank}, inverse_cfg={inverse_cfg is not None}")
        if self._is_lora and self._inverse_lora_rank > 0 and inverse_cfg is not None and hasattr(inverse_cfg, "optim"):
            inv_optim = inverse_cfg.optim
            # 检查 adapter 是否存在
            if hasattr(actor_module_fsdp, "_fsdp_wrapped_module"):
                base_module = actor_module_fsdp._fsdp_wrapped_module
            else:
                base_module = actor_module_fsdp
            if hasattr(base_module, "peft_config"):
                print(f"[DEBUG] Available adapters in FSDP module: {list(base_module.peft_config.keys())}")
            
            # 关键修复：在收集inverse参数之前，需要先激活inverse adapter
            # 因为PEFT中只有激活的adapter参数才会被注册到named_parameters()中
            # FSDP包装后，需要在FSDP模块上调用set_adapter（参考_set_trainable_adapter方法）
            original_adapter = None
            if hasattr(actor_module_fsdp, "set_adapter"):
                # 尝试获取当前激活的adapter
                if hasattr(base_module, "active_adapters"):
                    original_adapter = base_module.active_adapters
                elif hasattr(base_module, "get_active_adapters"):
                    original_adapter = base_module.get_active_adapters()
                
                # 临时激活inverse adapter以收集其参数
                try:
                    actor_module_fsdp.set_adapter("inverse")
                    print(f"[DEBUG] Temporarily activated 'inverse' adapter to collect parameters")
                except Exception as e:
                    print(f"[WARNING] Failed to activate 'inverse' adapter: {e}")
            
            inv_params = _collect_adapter_params(actor_module_fsdp, "inverse")
            print(f"[DEBUG] Collected {len(inv_params)} inverse adapter parameters")
            
            # 恢复原来的adapter（通常是"actor"）,actor_module_fsdp.active_adapter 查看当前激活的adapter
            if hasattr(actor_module_fsdp, "set_adapter"):
                try:
                    if original_adapter is not None:
                        if isinstance(original_adapter, (list, tuple)) and len(original_adapter) > 0:
                            actor_module_fsdp.set_adapter(original_adapter[0] if isinstance(original_adapter[0], str) else original_adapter)
                        elif isinstance(original_adapter, str):
                            actor_module_fsdp.set_adapter(original_adapter)
                        else:
                            actor_module_fsdp.set_adapter("actor")  # fallback to actor
                    else:
                        actor_module_fsdp.set_adapter("actor")  # default to actor
                    print(f"[DEBUG] Restored adapter to: {original_adapter if original_adapter else 'actor'}")
                except Exception as e:
                    print(f"[WARNING] Failed to restore adapter, falling back to 'actor': {e}")
                    try:
                        actor_module_fsdp.set_adapter("actor")
                    except:
                        pass
            if len(inv_params) > 0:
                self.inverse_optimizer = optim.AdamW(
                    inv_params,
                    lr=inv_optim.lr,
                    betas=inv_optim.get("betas", (0.9, 0.999)),
                    weight_decay=inv_optim.get("weight_decay", 1e-2),
                )
                inv_total_steps = inv_optim.get("total_training_steps", 0)
                inv_num_warmup_steps = int(inv_optim.get("lr_warmup_steps", -1))
                inv_warmup_style = inv_optim.get("warmup_style", "constant")
                inv_min_lr_ratio = inv_optim.get("min_lr_ratio", 0.0)
                inv_num_cycles = inv_optim.get("num_cycles", 0.5)
                if inv_num_warmup_steps < 0:
                    inv_num_warmup_steps_ratio = inv_optim.get("lr_warmup_steps_ratio", 0.0)
                    inv_num_warmup_steps = int(inv_num_warmup_steps_ratio * inv_total_steps)

                if inv_warmup_style == "constant":
                    self.inverse_lr_scheduler = get_constant_schedule_with_warmup(optimizer=self.inverse_optimizer, num_warmup_steps=inv_num_warmup_steps)
                elif inv_warmup_style == "cosine":
                    self.inverse_lr_scheduler = get_cosine_schedule_with_warmup(optimizer=self.inverse_optimizer, num_warmup_steps=inv_num_warmup_steps, num_training_steps=inv_total_steps, min_lr_ratio=inv_min_lr_ratio, num_cycles=inv_num_cycles)
                else:
                    raise NotImplementedError(f"Warmup style {inv_warmup_style} is not supported")

        return actor_module_fsdp, actor_optimizer, actor_lr_scheduler, actor_model_config

    def _load_inverse_adapter_from_checkpoint(self, checkpoint_path: str):
        """
        从外部 checkpoint 加载 inverse adapter 权重。
        
        该方法用于在模型初始化时，从预训练的 inverse dynamics 模型加载权重到当前的 inverse adapter。
        支持标准的 PEFT LoRA checkpoint 格式（包含 adapter_model.safetensors 和 adapter_config.json）。
        
        注意：外部 checkpoint 的 adapter name 可能是 "default"（PEFT 默认名称），
        本方法会自动将参数名映射到 "inverse" adapter。
        
        Args:
            checkpoint_path: checkpoint 目录路径，应包含 adapter_model.safetensors 文件
        """
        import re
        
        adapter_model_path = os.path.join(checkpoint_path, "adapter_model.safetensors")
        adapter_config_path = os.path.join(checkpoint_path, "adapter_config.json")
        
        if not os.path.exists(adapter_model_path):
            if self.rank == 0:
                print(f"[_load_inverse_adapter_from_checkpoint] adapter_model.safetensors not found at {adapter_model_path}")
            return
        
        if self.rank == 0:
            print(f"[_load_inverse_adapter_from_checkpoint] Loading inverse adapter from checkpoint: {checkpoint_path}")
            # 打印 checkpoint 配置信息（如果存在）
            if os.path.exists(adapter_config_path):
                with open(adapter_config_path, 'r') as f:
                    ckpt_config = json.load(f)
                print(f"[_load_inverse_adapter_from_checkpoint] Checkpoint adapter config: r={ckpt_config.get('r')}, "
                      f"lora_alpha={ckpt_config.get('lora_alpha')}, target_modules={ckpt_config.get('target_modules')}")
        
        try:
            # 检查 inverse adapter 是否存在
            if not isinstance(self.actor_module, PeftModel):
                if self.rank == 0:
                    print(f"[_load_inverse_adapter_from_checkpoint] actor_module is not a PeftModel, cannot load adapter")
                return
            
            if "inverse" not in self.actor_module.peft_config:
                if self.rank == 0:
                    print(f"[_load_inverse_adapter_from_checkpoint] 'inverse' adapter not found in peft_config. "
                          f"Available adapters: {list(self.actor_module.peft_config.keys())}")
                return
            
            def _detect_checkpoint_format(state_dict: dict) -> str:
                """
                检测 checkpoint 的格式类型。
                
                返回值:
                - "no_adapter": 旧格式，没有 adapter name，如 lora_A.weight
                - "with_adapter": 新格式，有 adapter name，如 lora_A.{adapter_name}.weight
                """
                for key in state_dict.keys():
                    # 检查是否有 adapter name 的格式: lora_A.xxx.weight 或 lora_B.xxx.weight
                    if re.search(r'\.lora_[AB]\.[^.]+\.weight$', key):
                        return "with_adapter"
                    # 旧格式: lora_A.weight 或 lora_B.weight
                    if re.search(r'\.lora_[AB]\.weight$', key):
                        return "no_adapter"
                return "unknown"
            
            def _convert_to_adapter_format(state_dict: dict, target_adapter: str) -> dict:
                """
                将旧格式（无 adapter name）的 state_dict 转换为新格式（有 adapter name）。
                
                旧格式: base_model.model.model.layers.0.mlp.down_proj.lora_A.weight
                新格式: base_model.model.model.layers.0.mlp.down_proj.lora_A.{target_adapter}.weight
                """
                converted_dict = {}
                for key, value in state_dict.items():
                    new_key = key
                    # 将 .lora_A.weight 转换为 .lora_A.{target_adapter}.weight
                    # 将 .lora_B.weight 转换为 .lora_B.{target_adapter}.weight
                    new_key = re.sub(r'(\.lora_[AB])\.weight$', rf'\1.{target_adapter}.weight', new_key)
                    converted_dict[new_key] = value
                return converted_dict
            
            def _remap_adapter_name_in_state_dict(state_dict: dict, source_adapter: str, target_adapter: str) -> dict:
                """
                将 state_dict 中的 adapter name 从 source_adapter 映射到 target_adapter。
                
                PEFT 的参数名格式通常为:
                - base_model.model.model.layers.X.self_attn.q_proj.lora_A.{adapter_name}.weight
                - base_model.model.model.layers.X.self_attn.q_proj.lora_B.{adapter_name}.weight
                
                此函数将 .lora_A.{source_adapter}. 替换为 .lora_A.{target_adapter}. 等
                """
                remapped_dict = {}
                for key, value in state_dict.items():
                    new_key = key
                    # 匹配 .lora_A.{adapter_name}.weight 或 .lora_B.{adapter_name}.weight 模式
                    pattern = rf'(\.lora_[AB])\.{re.escape(source_adapter)}\.weight$'
                    replacement = rf'\1.{target_adapter}.weight'
                    new_key = re.sub(pattern, replacement, new_key)
                    remapped_dict[new_key] = value
                return remapped_dict
            
            def _load_adapter_weights_directly(model, state_dict: dict, target_adapter: str):
                """
                直接将 state_dict 中的权重加载到模型的指定 adapter 中。
                通过精确匹配 key 来加载权重。
                
                注意：为了避免内存问题，checkpoint的tensor应该保持在CPU上，
                只有在加载时才移到GPU（如果需要）。
                """
                import torch
                
                # 收集模型中 inverse adapter 的参数
                # named_parameters() 返回的 key 可能和 state_dict() 返回的不同
                # 所以我们需要建立映射关系
                inverse_params = {}
                for name, param in model.named_parameters():
                    if f'.{target_adapter}.' in name:
                        inverse_params[name] = param
                
                if dist.get_rank() == 0:
                    sample_model_keys = list(inverse_params.keys())[:3]
                    sample_ckpt_keys = list(state_dict.keys())[:3]
                    print(f"[_load_inverse_adapter_from_checkpoint] Sample model param keys: {sample_model_keys}")
                    print(f"[_load_inverse_adapter_from_checkpoint] Sample checkpoint keys: {sample_ckpt_keys}")
                
                # 建立从 checkpoint key 到模型参数的映射
                # 需要处理可能的 key 格式差异（如 FSDP 包装前缀）
                def normalize_key(key):
                    """移除 FSDP 包装前缀，只保留核心参数路径"""
                    # 移除 _fsdp_wrapped_module. 前缀
                    normalized = key.replace('._fsdp_wrapped_module.', '.')
                    normalized = normalized.replace('_fsdp_wrapped_module.', '')
                    return normalized
                
                # 建立 normalized key 到参数的映射
                normalized_params = {}
                for name, param in inverse_params.items():
                    norm_key = normalize_key(name)
                    normalized_params[norm_key] = (name, param)
                
                loaded_keys = []
                missing_keys = []
                
                # 确保 checkpoint 的 tensor 在 CPU 上，避免占用 GPU 内存
                for ckpt_key, ckpt_value in state_dict.items():
                    # 确保 checkpoint tensor 在 CPU
                    if isinstance(ckpt_value, torch.Tensor) and ckpt_value.is_cuda:
                        ckpt_value = ckpt_value.cpu()
                        state_dict[ckpt_key] = ckpt_value
                    
                    # 尝试直接匹配
                    if ckpt_key in inverse_params:
                        model_param = inverse_params[ckpt_key]
                        if ckpt_value.shape == model_param.shape:
                            if ckpt_value.device != model_param.device:
                                ckpt_value = ckpt_value.to(model_param.device)
                            model_param.data.copy_(ckpt_value)
                            loaded_keys.append(ckpt_key)
                            continue
                    
                    # 尝试 normalized key 匹配
                    norm_ckpt_key = normalize_key(ckpt_key)
                    if norm_ckpt_key in normalized_params:
                        original_name, model_param = normalized_params[norm_ckpt_key]
                        if ckpt_value.shape == model_param.shape:
                            if ckpt_value.device != model_param.device:
                                ckpt_value = ckpt_value.to(model_param.device)
                            model_param.data.copy_(ckpt_value)
                            loaded_keys.append(ckpt_key)
                            continue
                    
                    missing_keys.append(ckpt_key)
                
                if dist.get_rank() == 0 and len(loaded_keys) == 0 and len(missing_keys) > 0:
                    # 打印更多调试信息
                    print(f"[_load_inverse_adapter_from_checkpoint] DEBUG: No keys matched!")
                    print(f"[_load_inverse_adapter_from_checkpoint] Model has {len(inverse_params)} inverse params")
                    if len(inverse_params) > 0:
                        print(f"[_load_inverse_adapter_from_checkpoint] First 3 model keys: {list(inverse_params.keys())[:3]}")
                        print(f"[_load_inverse_adapter_from_checkpoint] First 3 normalized keys: {list(normalized_params.keys())[:3]}")
                    print(f"[_load_inverse_adapter_from_checkpoint] First 3 ckpt keys: {list(state_dict.keys())[:3]}")
                    print(f"[_load_inverse_adapter_from_checkpoint] First 3 normalized ckpt keys: {[normalize_key(k) for k in list(state_dict.keys())[:3]]}")
                
                return loaded_keys, missing_keys
            
            def _verify_adapter_loaded(model, checkpoint_state_dict: dict, loaded_keys: list, target_adapter: str):
                """
                验证 adapter 权重是否成功加载。
                
                Args:
                    model: 模型对象
                    checkpoint_state_dict: checkpoint 中的 state_dict
                    loaded_keys: 成功加载的 key 列表（checkpoint 格式）
                    target_adapter: 目标 adapter 名称
                
                Returns:
                    tuple: (matched_count, mismatched_count, verification_passed)
                """
                import torch
                
                if dist.get_rank() != 0:
                    return 0, 0, False
                
                # normalize_key 函数，与加载函数中使用相同的逻辑
                def normalize_key(key):
                    """移除 FSDP 包装前缀，只保留核心参数路径"""
                    normalized = key.replace('._fsdp_wrapped_module.', '.')
                    normalized = normalized.replace('_fsdp_wrapped_module.', '')
                    return normalized
                
                # 使用 named_parameters 直接访问参数，避免 state_dict() 的 clone 操作
                model_params = {}
                normalized_to_original = {}  # normalized key -> original model key
                for name, param in model.named_parameters():
                    if f'.{target_adapter}.' in name:
                        model_params[name] = param
                        norm_key = normalize_key(name)
                        normalized_to_original[norm_key] = name
                
                matched_count = 0
                mismatched_count = 0
                total_checked = 0
                
                print(f"\n{'='*70}")
                print(f"[VERIFY] Starting verification of {target_adapter} adapter weights...")
                print(f"{'='*70}")
                
                # 验证所有加载的参数（最多验证20个，避免输出过多）
                verify_keys = loaded_keys[:20] if len(loaded_keys) > 20 else loaded_keys
                
                for ckpt_key in verify_keys:
                    if ckpt_key not in checkpoint_state_dict:
                        continue
                    
                    # 使用 normalized key 来匹配模型参数
                    norm_ckpt_key = normalize_key(ckpt_key)
                    
                    # 查找对应的模型参数
                    model_key = None
                    model_param = None
                    
                    if ckpt_key in model_params:
                        model_key = ckpt_key
                        model_param = model_params[ckpt_key]
                    elif norm_ckpt_key in normalized_to_original:
                        model_key = normalized_to_original[norm_ckpt_key]
                        model_param = model_params[model_key]
                    else:
                        continue
                    
                    total_checked += 1
                    # 直接访问参数，然后移到CPU进行比较，避免在GPU上clone
                    model_val = model_param.detach().cpu().clone()  # detach避免梯度追踪
                    
                    # checkpoint tensor 应该已经在 CPU 上
                    ckpt_val = checkpoint_state_dict[ckpt_key]
                    if isinstance(ckpt_val, torch.Tensor) and ckpt_val.is_cuda:
                        ckpt_val = ckpt_val.cpu()
                    elif not isinstance(ckpt_val, torch.Tensor):
                        continue
                    
                    # 检查形状
                    if model_val.shape != ckpt_val.shape:
                        mismatched_count += 1
                        print(f"[VERIFY] ❌ {key}: shape mismatch! model={model_val.shape}, ckpt={ckpt_val.shape}")
                        continue
                    
                    # 计算差异
                    max_diff = (model_val - ckpt_val).abs().max().item()
                    mean_diff = (model_val - ckpt_val).abs().mean().item()
                    
                    # 判断是否匹配（允许很小的数值误差）
                    if max_diff < 1e-5:
                        matched_count += 1
                        if matched_count <= 3:  # 只打印前3个成功的示例
                            print(f"[VERIFY] ✅ {key}")
                            print(f"         max_diff={max_diff:.2e}, mean_diff={mean_diff:.2e}")
                    else:
                        mismatched_count += 1
                        print(f"[VERIFY] ❌ {key}: NOT matched!")
                        print(f"         max_diff={max_diff:.2e}, mean_diff={mean_diff:.2e}")
                        # 打印一些数值样例
                        if model_val.numel() > 0:
                            print(f"         model sample: {model_val.flatten()[:3].tolist()}")
                            print(f"         ckpt sample:   {ckpt_val.flatten()[:3].tolist()}")
                
                # 总结
                print(f"\n{'='*70}")
                print(f"[VERIFY] Verification Summary:")
                print(f"  Total checked: {total_checked}")
                print(f"  ✅ Matched: {matched_count}")
                print(f"  ❌ Mismatched: {mismatched_count}")
                
                verification_passed = matched_count > mismatched_count and matched_count > 0
                
                if verification_passed:
                    print(f"  ✅ VERIFICATION PASSED: Weights appear to be loaded correctly!")
                elif mismatched_count > 0:
                    print(f"  ❌ VERIFICATION FAILED: Weights do NOT match checkpoint!")
                else:
                    print(f"  ⚠️  WARNING: Could not verify (no parameters checked)")
                
                print(f"{'='*70}\n")
                
                return matched_count, mismatched_count, verification_passed
            
            # 使用 FSDP.summon_full_params 来加载 adapter 权重
            if fsdp_version(self.actor_module_fsdp) == 1:
                # 在加载前清理GPU缓存，释放一些内存
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                with FSDP.summon_full_params(self.actor_module_fsdp, writeback=True):
                    # 加载 safetensors 文件，确保tensor在CPU上
                    adapter_state_dict = load_file(adapter_model_path)
                    # 将所有tensor移到CPU，避免占用GPU内存
                    for key, value in adapter_state_dict.items():
                        if isinstance(value, torch.Tensor) and value.is_cuda:
                            adapter_state_dict[key] = value.cpu()
                    
                    if self.rank == 0:
                        # 打印原始 checkpoint 的 key 样例
                        sample_keys = list(adapter_state_dict.keys())[:3]
                        print(f"[_load_inverse_adapter_from_checkpoint] Sample checkpoint keys: {sample_keys}")
                    
                    # 检测 checkpoint 格式
                    ckpt_format = _detect_checkpoint_format(adapter_state_dict)
                    if self.rank == 0:
                        print(f"[_load_inverse_adapter_from_checkpoint] Detected checkpoint format: '{ckpt_format}'")
                    
                    if ckpt_format == "no_adapter":
                        # 旧格式：没有 adapter name，需要添加
                        adapter_state_dict = _convert_to_adapter_format(adapter_state_dict, "inverse")
                        if self.rank == 0:
                            sample_keys = list(adapter_state_dict.keys())[:3]
                            print(f"[_load_inverse_adapter_from_checkpoint] Converted keys (sample): {sample_keys}")
                    elif ckpt_format == "with_adapter":
                        # 新格式：有 adapter name，检测并重映射
                        source_adapter = "default"
                        for key in adapter_state_dict.keys():
                            match = re.search(r'\.lora_[AB]\.([^.]+)\.weight$', key)
                            if match:
                                source_adapter = match.group(1)
                                break
                        
                        if self.rank == 0:
                            print(f"[_load_inverse_adapter_from_checkpoint] Detected source adapter name: '{source_adapter}'")
                        
                        if source_adapter != "inverse":
                            adapter_state_dict = _remap_adapter_name_in_state_dict(adapter_state_dict, source_adapter, "inverse")
                            if self.rank == 0:
                                sample_keys = list(adapter_state_dict.keys())[:3]
                                print(f"[_load_inverse_adapter_from_checkpoint] Remapped keys (sample): {sample_keys}")
                    
                    # 保存当前激活的 adapter
                    original_adapter = None
                    if hasattr(self.actor_module, "active_adapters"):
                        original_adapter = self.actor_module.active_adapters
                    
                    try:
                        # 临时激活 inverse adapter
                        self.actor_module.set_adapter("inverse")
                        
                        # 在加载前保存一些权重值用于验证（在 summon_full_params 上下文中）
                        # 注意：为了避免内存问题，我们不再预先保存权重值
                        # 验证时会直接从模型参数中读取
                        
                        # 直接加载权重到模型
                        loaded_keys, missing_keys = _load_adapter_weights_directly(
                            self.actor_module, adapter_state_dict, "inverse"
                        )
                        
                        if self.rank == 0:
                            print(f"[_load_inverse_adapter_from_checkpoint] Successfully loaded {len(loaded_keys)} parameters (FSDP1)")
                            if missing_keys:
                                print(f"[_load_inverse_adapter_from_checkpoint] Warning: {len(missing_keys)} keys from checkpoint not matched")
                                if len(missing_keys) <= 5:
                                    print(f"[_load_inverse_adapter_from_checkpoint] Missing keys: {missing_keys}")
                        
                        # 验证加载是否成功
                        if len(loaded_keys) > 0:
                            matched_count, mismatched_count, verification_passed = _verify_adapter_loaded(
                                self.actor_module, adapter_state_dict, loaded_keys, "inverse"
                            )
                    except Exception as e:
                        if self.rank == 0:
                            print(f"[_load_inverse_adapter_from_checkpoint] Failed to load inverse adapter (FSDP1): {e}")
                            import traceback
                            traceback.print_exc()
                    finally:
                        # 恢复原来的 adapter（默认 actor）
                        try:
                            if original_adapter is not None:
                                if isinstance(original_adapter, (list, tuple)) and len(original_adapter) > 0:
                                    self.actor_module.set_adapter(original_adapter[0] if isinstance(original_adapter[0], str) else original_adapter)
                                elif isinstance(original_adapter, str):
                                    self.actor_module.set_adapter(original_adapter)
                                else:
                                    self.actor_module.set_adapter("actor")
                            else:
                                self.actor_module.set_adapter("actor")
                        except:
                            self.actor_module.set_adapter("actor")
            else:
                # FSDP2 的情况
                # 在加载前清理GPU缓存，释放一些内存
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                adapter_state_dict = load_file(adapter_model_path)
                # 将所有tensor移到CPU，避免占用GPU内存
                for key, value in adapter_state_dict.items():
                    if isinstance(value, torch.Tensor) and value.is_cuda:
                        adapter_state_dict[key] = value.cpu()
                
                # 检测 checkpoint 格式并转换
                ckpt_format = _detect_checkpoint_format(adapter_state_dict)
                if self.rank == 0:
                    print(f"[_load_inverse_adapter_from_checkpoint] Detected checkpoint format: '{ckpt_format}'")
                
                if ckpt_format == "no_adapter":
                    adapter_state_dict = _convert_to_adapter_format(adapter_state_dict, "inverse")
                elif ckpt_format == "with_adapter":
                    source_adapter = "default"
                    for key in adapter_state_dict.keys():
                        match = re.search(r'\.lora_[AB]\.([^.]+)\.weight$', key)
                        if match:
                            source_adapter = match.group(1)
                            break
                    if source_adapter != "inverse":
                        adapter_state_dict = _remap_adapter_name_in_state_dict(adapter_state_dict, source_adapter, "inverse")
                
                original_adapter = None
                if hasattr(self.actor_module, "active_adapters"):
                    original_adapter = self.actor_module.active_adapters
                
                try:
                    self.actor_module.set_adapter("inverse")
                    loaded_keys, missing_keys = _load_adapter_weights_directly(
                        self.actor_module, adapter_state_dict, "inverse"
                    )
                    if self.rank == 0:
                        print(f"[_load_inverse_adapter_from_checkpoint] Successfully loaded {len(loaded_keys)} parameters (FSDP2)")
                        if missing_keys:
                            print(f"[_load_inverse_adapter_from_checkpoint] Warning: {len(missing_keys)} keys from checkpoint not matched")
                    
                    # 验证加载是否成功
                    if len(loaded_keys) > 0:
                        matched_count, mismatched_count, verification_passed = _verify_adapter_loaded(
                            self.actor_module, adapter_state_dict, loaded_keys, "inverse"
                        )
                except Exception as e:
                    if self.rank == 0:
                        print(f"[_load_inverse_adapter_from_checkpoint] Failed to load inverse adapter (FSDP2): {e}")
                        import traceback
                        traceback.print_exc()
                finally:
                    try:
                        if original_adapter is not None:
                            if isinstance(original_adapter, (list, tuple)) and len(original_adapter) > 0:
                                self.actor_module.set_adapter(original_adapter[0] if isinstance(original_adapter[0], str) else original_adapter)
                            elif isinstance(original_adapter, str):
                                self.actor_module.set_adapter(original_adapter)
                            else:
                                self.actor_module.set_adapter("actor")
                        else:
                            self.actor_module.set_adapter("actor")
                    except:
                        self.actor_module.set_adapter("actor")
            
            dist.barrier()
            if self.rank == 0:
                print(f"[_load_inverse_adapter_from_checkpoint] Finished loading inverse adapter from {checkpoint_path}")
                
        except Exception as e:
            if self.rank == 0:
                print(f"[_load_inverse_adapter_from_checkpoint] Error loading inverse adapter: {e}")
                import traceback
                traceback.print_exc()

    def _build_rollout(self, trust_remote_code=False):
        from torch.distributed.device_mesh import init_device_mesh

        # TODO(sgm): support FSDP hybrid shard for larger model
        infer_tp = self.config.rollout.tensor_model_parallel_size
        dp = self.world_size // infer_tp
        assert self.world_size % infer_tp == 0, f"rollout world_size: {self.world_size} is not divisible by infer_tp: {infer_tp}"
        rollout_device_mesh = init_device_mesh(device_name, mesh_shape=(dp, infer_tp), mesh_dim_names=["dp", "infer_tp"])
        rollout_name = self.config.rollout.name
        if rollout_name == "hf":
            from verl.workers.rollout import HFRollout
            from verl.workers.sharding_manager.base import BaseShardingManager

            rollout = HFRollout(module=self.actor_module_fsdp, config=self.config.rollout)
            rollout_sharding_manager = BaseShardingManager()
            # TODO: a sharding manager that do nothing?

        elif rollout_name == "vllm":
            from verl.workers.rollout.vllm_rollout import vllm_mode, vLLMRollout
            from verl.workers.sharding_manager.fsdp_vllm import FSDPVLLMShardingManager

            log_gpu_memory_usage(f"Before building {rollout_name} rollout", logger=logger)
            local_path = copy_to_local(self.config.model.path, use_shm=self.config.model.get('use_shm', False))
            # 允许 vLLM 同时缓存多套 LoRA（actor+inverse）
            if self._is_lora:
                max_loras_cfg = self.config.rollout.get("lora_max_loras", 2)
                lora_kwargs = {
                    "lora_kwargs": {
                        "enable_lora": True,
                        "max_loras": max_loras_cfg,
                        "max_lora_rank": self._max_lora_rank,
                    }
                }
            else:
                lora_kwargs = {}
            if vllm_mode == "customized":
                rollout = vLLMRollout(
                    actor_module=self.actor_module_fsdp,
                    config=self.config.rollout,
                    tokenizer=self.tokenizer,
                    model_hf_config=self.actor_model_config,
                    trust_remote_code=trust_remote_code,
                    **lora_kwargs)
            elif vllm_mode == "spmd":
                from verl.workers.rollout.vllm_rollout import vLLMAsyncRollout

                vllm_rollout_cls = vLLMRollout if self.config.rollout.mode == "sync" else vLLMAsyncRollout
                rollout = vllm_rollout_cls(
                    model_path=local_path,
                    config=self.config.rollout,
                    tokenizer=self.tokenizer,
                    model_hf_config=self.actor_model_config,
                    device_mesh=rollout_device_mesh,
                    trust_remote_code=trust_remote_code,
                    **lora_kwargs)
            else:
                raise NotImplementedError("vllm_mode must be 'customized' or 'spmd'")

            log_gpu_memory_usage(f"After building {rollout_name} rollout", logger=logger)
            full_params = torch.distributed.get_world_size() == 1
            rollout_sharding_manager = FSDPVLLMShardingManager(
                module=self.actor_module_fsdp,
                inference_engine=rollout.inference_engine,
                model_config=self.actor_model_config,
                full_params=full_params,
                device_mesh=rollout_device_mesh,
                offload_param=self._is_offload_param,
                load_format=self.config.rollout.load_format,
                layered_summon=self.config.rollout.get('layered_summon', False),
                lora_ids=self.lora_ids,
                pin_lora=self.config.rollout.get("pin_lora", False),
            )
            log_gpu_memory_usage("After building sharding manager", logger=logger)

        elif rollout_name in ["sglang", "sglang_async"]:
            if rollout_name == "sglang_async":
                warnings.warn(
                    "'sglang_async' has been deprecated and merged into 'sglang'. "
                    "Please use 'sglang' going forward.",
                    DeprecationWarning,
                    stacklevel=2,
                )
            from verl.workers.rollout.sglang_rollout import SGLangRollout
            # NOTE(linjunrong): Due to recent fp8 support in SGLang. Now importing any symbol relate to
            # SGLang's model_runner would check CUDA device capability. However, due to verl's setting,
            # the main process of ray can not find any CUDA device, which would potentially lead to:
            # "RuntimeError: No CUDA GPUs are available".
            # For this reason, sharding_manager.__init__ should not import FSDPSGLangShardingManager and
            # we import it here use the abs path.
            # check: https://github.com/sgl-project/sglang/blob/00f42707eaddfc2c0528e5b1e0094025c640b7a0/python/sglang/srt/layers/quantization/fp8_utils.py#L76

            from verl.workers.sharding_manager.fsdp_sglang import FSDPSGLangShardingManager

            local_path = copy_to_local(self.config.model.path)
            log_gpu_memory_usage(f"Before building {rollout_name} rollout", logger=logger)
            rollout = SGLangRollout(
                actor_module=local_path,
                config=self.config.rollout,
                tokenizer=self.tokenizer,
                model_hf_config=self.actor_model_config,
                trust_remote_code=trust_remote_code,
            )
            log_gpu_memory_usage(f"After building {rollout_name} rollout", logger=logger)

            if torch.distributed.get_world_size() == 1:
                self.config.rollout.load_format = "dummy_hf"
            rollout_sharding_manager = FSDPSGLangShardingManager(
                module=self.actor_module_fsdp,
                inference_engine=rollout._engine,
                model_config=self.actor_model_config,
                full_params="hf" in self.config.rollout.load_format,
                device_mesh=rollout_device_mesh,
                offload_param=self._is_offload_param,
            )
            log_gpu_memory_usage("After building sharding manager", logger=logger)

        else:
            raise NotImplementedError(f"Rollout name: {self.config.rollout.name} is not supported")

        return rollout, rollout_sharding_manager

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        print(f">>>>> 进入actor init_model")
        from verl.workers.actor import DataParallelPPOActor

        # This is used to import external_lib into the huggingface systems
        import_external_libs(self.config.model.get("external_lib", None))

        from omegaconf import OmegaConf

        override_model_config = OmegaConf.to_container(self.config.model.get("override_config", OmegaConf.create()))

        use_remove_padding = self.config.model.get("use_remove_padding", False)
        use_shm = self.config.model.get('use_shm', False)
        use_fused_kernels = self.config.model.get("use_fused_kernels", False)

        if self._is_actor or self._is_rollout:
            # we need the model for actor and rollout
            if self._is_actor:
                optim_config = self.config.actor.optim
                fsdp_config = self.config.actor.fsdp_config
            else:
                optim_config = None
                fsdp_config = OmegaConf.create()

            local_path = copy_to_local(self.config.model.path, use_shm=use_shm)
            (
                self.actor_module_fsdp,
                self.actor_optimizer,
                self.actor_lr_scheduler,
                self.actor_model_config,
            ) = self._build_model_optimizer(
                model_path=local_path,
                fsdp_config=fsdp_config,
                optim_config=optim_config,
                override_model_config=override_model_config,
                use_remove_padding=use_remove_padding,
                use_fused_kernels=use_fused_kernels,
                enable_gradient_checkpointing=self.config.model.get("enable_gradient_checkpointing", False),
                trust_remote_code=self.config.model.get("trust_remote_code", False),
                use_liger=self.config.model.get("use_liger", False),
                role="actor",
                enable_activation_offload=self.config.model.get("enable_activation_offload", False),
            )

            # get the original unwrapped module
            if fsdp_version(self.actor_module_fsdp) == 1:
                self.actor_module = self.actor_module_fsdp._fsdp_wrapped_module

            if self._is_offload_param:
                offload_fsdp_model_to_cpu(self.actor_module_fsdp)
                log_gpu_memory_usage("After offload actor model during init", logger=logger)

            if self._is_offload_optimizer:
                offload_fsdp_optimizer(optimizer=self.actor_optimizer)
                log_gpu_memory_usage("After offload actor optimizer during init", logger=logger)
            
            # ================= 加载 inverse adapter checkpoint（如果配置启用）=================
            # 用于从外部预训练的 inverse dynamics 模型加载权重到当前的 inverse adapter
            inverse_cfg = getattr(self.config, "inverse_dynamics", None)
            if (self._is_lora and 
                self.config.use_inverse_dynamics and 
                inverse_cfg is not None and 
                inverse_cfg.get("load_from_checkpoint", False)):
                
                checkpoint_path = inverse_cfg.get("checkpoint_path", None)
                if checkpoint_path is not None and os.path.exists(checkpoint_path):
                    self._load_inverse_adapter_from_checkpoint(checkpoint_path)
                else:
                    if self.rank == 0:
                        print(f"[init_model] inverse adapter checkpoint path not found or not specified: {checkpoint_path}")
            # ================= inverse adapter checkpoint 加载结束 =================
        
        # load from checkpoint
        if self._is_actor:
            OmegaConf.set_struct(self.config.actor, True)
            with open_dict(self.config.actor):
                self.config.actor.use_remove_padding = use_remove_padding
                self.config.actor.use_fused_kernels = use_fused_kernels
            self.actor = DataParallelPPOActor(
                config=self.config.actor, 
                actor_module=self.actor_module_fsdp, 
                actor_optimizer=self.actor_optimizer
            )
            # 传递 tokenizer 给 actor（用于状态预测）
            if hasattr(self, 'tokenizer'):
                self.actor.tokenizer = self.tokenizer

        if self._is_rollout:
            self.rollout, self.rollout_sharding_manager = self._build_rollout(trust_remote_code=self.config.model.get("trust_remote_code", False))

        if self._is_ref:
            local_path = copy_to_local(self.config.model.path, use_shm=use_shm)
            self.ref_module_fsdp = self._build_model_optimizer(
                model_path=local_path,
                fsdp_config=self.config.ref.fsdp_config,
                optim_config=None,
                override_model_config=override_model_config,
                use_remove_padding=use_remove_padding,
                use_fused_kernels=use_fused_kernels,
                trust_remote_code=self.config.model.get("trust_remote_code", False),
                use_liger=self.config.model.get("use_liger", False),
                role="ref",
            )[0]
            OmegaConf.set_struct(self.config.ref, True)
            with open_dict(self.config.ref):
                self.config.ref.use_remove_padding = use_remove_padding
                self.config.ref.use_fused_kernels = use_fused_kernels
            self.ref_policy = DataParallelPPOActor(config=self.config.ref, actor_module=self.ref_module_fsdp)

        if self._is_actor:
            self.flops_counter = FlopsCounter(self.actor_model_config)
            self.checkpoint_manager = FSDPCheckpointManager(
                model=self.actor_module_fsdp,
                optimizer=self.actor.actor_optimizer,
                lr_scheduler=self.actor_lr_scheduler,
                processing_class=self.processor if self.processor is not None else self.tokenizer,
                checkpoint_contents=self.config.actor.checkpoint.contents,
            )
            # 仅保存 LoRA 时的轮转列表（save_lora_only 时使用）
            self._actor_lora_only_saved_paths = []

    def _load_adapter_weights_for_checkpoint(self, model, state_dict: dict, target_adapter: str):
        """
        直接将 state_dict 中的权重加载到模型的指定 adapter 中。
        通过精确匹配 key 来加载权重，绕过 FSDP 的 state_dict hooks。
        
        支持两种 checkpoint 格式：
        1. 旧格式（无 adapter name）：lora_A.weight, lora_B.weight
        2. 新格式（有 adapter name）：lora_A.{adapter_name}.weight
        
        Args:
            model: PeftModel 对象
            state_dict: checkpoint 中的 state_dict
            target_adapter: 目标 adapter 名称（如 'actor' 或 'inverse'）
            
        Returns:
            tuple: (loaded_keys, missing_keys)
        """
        import re
        
        # 收集模型中目标 adapter 的参数
        adapter_params = {}
        for name, param in model.named_parameters():
            # 匹配 .lora_A.{adapter_name}. 或 .lora_B.{adapter_name}.
            if f'.{target_adapter}.' in name:
                adapter_params[name] = param
        
        if dist.get_rank() == 0:
            print(f"[_load_adapter_weights_for_checkpoint] Model has {len(adapter_params)} '{target_adapter}' adapter params")
            if len(adapter_params) > 0:
                sample_keys = list(adapter_params.keys())[:3]
                print(f"[_load_adapter_weights_for_checkpoint] Sample model keys: {sample_keys}")
            sample_ckpt_keys = list(state_dict.keys())[:3]
            print(f"[_load_adapter_weights_for_checkpoint] Sample checkpoint keys: {sample_ckpt_keys}")
        
        def normalize_key(key):
            """移除 FSDP 包装前缀，只保留核心参数路径"""
            normalized = key.replace('._fsdp_wrapped_module.', '.')
            normalized = normalized.replace('_fsdp_wrapped_module.', '')
            return normalized
        
        def convert_old_to_new_format(ckpt_key, adapter_name):
            """
            将旧格式的 checkpoint key 转换为新格式。
            
            旧格式: base_model.model.model.layers.0.mlp.down_proj.lora_A.weight
            新格式: base_model.model.model.layers.0.mlp.down_proj.lora_A.{adapter_name}.weight
            """
            # 匹配 .lora_A.weight 或 .lora_B.weight（旧格式，没有 adapter name）
            new_key = re.sub(r'(\.lora_[AB])\.weight$', rf'\1.{adapter_name}.weight', ckpt_key)
            return new_key
        
        # 建立 normalized key 到参数的映射
        normalized_params = {}
        for name, param in adapter_params.items():
            norm_key = normalize_key(name)
            normalized_params[norm_key] = (name, param)
        
        loaded_keys = []
        missing_keys = []
        
        for ckpt_key, ckpt_value in state_dict.items():
            # 确保 checkpoint tensor 在正确的设备上
            if isinstance(ckpt_value, torch.Tensor) and ckpt_value.is_cuda:
                ckpt_value = ckpt_value.cpu()
            
            matched = False
            
            # 尝试直接匹配
            if ckpt_key in adapter_params:
                model_param = adapter_params[ckpt_key]
                if ckpt_value.shape == model_param.shape:
                    if ckpt_value.device != model_param.device:
                        ckpt_value = ckpt_value.to(model_param.device)
                    model_param.data.copy_(ckpt_value)
                    loaded_keys.append(ckpt_key)
                    matched = True
            
            if not matched:
                # 尝试 normalized key 匹配
                norm_ckpt_key = normalize_key(ckpt_key)
                if norm_ckpt_key in normalized_params:
                    original_name, model_param = normalized_params[norm_ckpt_key]
                    if ckpt_value.shape == model_param.shape:
                        if ckpt_value.device != model_param.device:
                            ckpt_value = ckpt_value.to(model_param.device)
                        model_param.data.copy_(ckpt_value)
                        loaded_keys.append(ckpt_key)
                        matched = True
            
            if not matched:
                # 尝试将旧格式（lora_A.weight）转换为新格式（lora_A.{adapter}.weight）
                converted_key = convert_old_to_new_format(ckpt_key, target_adapter)
                converted_key_norm = normalize_key(converted_key)
                
                if converted_key_norm in normalized_params:
                    original_name, model_param = normalized_params[converted_key_norm]
                    if ckpt_value.shape == model_param.shape:
                        if ckpt_value.device != model_param.device:
                            ckpt_value = ckpt_value.to(model_param.device)
                        model_param.data.copy_(ckpt_value)
                        loaded_keys.append(ckpt_key)
                        matched = True
            
            if not matched:
                # 尝试匹配不同 adapter 名称的情况（checkpoint 可能是 default, 需要映射到 target_adapter）
                # 例如: lora_A.default.weight -> lora_A.{target_adapter}.weight
                mapped_key = re.sub(r'(\.lora_[AB])\.(\w+)\.weight$', rf'\1.{target_adapter}.weight', ckpt_key)
                mapped_key_norm = normalize_key(mapped_key)
                
                if mapped_key_norm in normalized_params:
                    original_name, model_param = normalized_params[mapped_key_norm]
                    if ckpt_value.shape == model_param.shape:
                        if ckpt_value.device != model_param.device:
                            ckpt_value = ckpt_value.to(model_param.device)
                        model_param.data.copy_(ckpt_value)
                        loaded_keys.append(ckpt_key)
                        matched = True
            
            if not matched:
                missing_keys.append(ckpt_key)
        
        if dist.get_rank() == 0:
            if len(loaded_keys) == 0 and len(state_dict) > 0:
                print(f"[_load_adapter_weights_for_checkpoint] WARNING: No keys matched!")
                if len(adapter_params) > 0:
                    print(f"[_load_adapter_weights_for_checkpoint] First 3 model keys: {list(adapter_params.keys())[:3]}")
                    print(f"[_load_adapter_weights_for_checkpoint] First 3 normalized model keys: {list(normalized_params.keys())[:3]}")
                print(f"[_load_adapter_weights_for_checkpoint] First 3 ckpt keys: {list(state_dict.keys())[:3]}")
                # 显示转换后的 key
                sample_ckpt = list(state_dict.keys())[:3]
                converted_samples = [convert_old_to_new_format(k, target_adapter) for k in sample_ckpt]
                print(f"[_load_adapter_weights_for_checkpoint] First 3 converted ckpt keys: {converted_samples}")
                converted_norm = [normalize_key(k) for k in converted_samples]
                print(f"[_load_adapter_weights_for_checkpoint] First 3 converted+normalized ckpt keys: {converted_norm}")
            else:
                print(f"[_load_adapter_weights_for_checkpoint] Matched {len(loaded_keys)} keys")
        
        return loaded_keys, missing_keys

    def _set_trainable_adapter(self, adapter_name: str):
        """切换当前活跃adapter，并只保留该adapter参数的梯度"""
        if hasattr(self.actor_module_fsdp, "set_adapter"):
            try:
                self.actor_module_fsdp.set_adapter(adapter_name)
            except Exception as e:
                logger.warning(f"Failed to set adapter to {adapter_name}: {e}")
        
        # 改进：更精确的参数名匹配和梯度清零
        # 在FSDP包装下，参数名可能包含 _fsdp_wrapped_module 前缀
        # PEFT中adapter参数通常命名为 ...lora_A.{adapter_name} 或 ...lora_B.{adapter_name}
        
        target_param_names = set()
        all_params = {}
        
        # 第一步：收集所有参数
        for name, param in self.actor_module_fsdp.named_parameters():
            all_params[name] = param
        
        # 第二步：识别目标adapter的参数
        for name in all_params.keys():
            is_target_adapter = False
            
            # 匹配规则1: ...lora_A.{adapter_name}.weight 或 ...lora_B.{adapter_name}.weight
            if f".lora_A.{adapter_name}." in name or f".lora_B.{adapter_name}." in name:
                is_target_adapter = True
            # 匹配规则2: ...{adapter_name}.lora_A.weight 或 ...{adapter_name}.lora_B.weight
            elif f".{adapter_name}.lora_A" in name or f".{adapter_name}.lora_B" in name:
                is_target_adapter = True
            # 匹配规则3: 参数名以 adapter_name 结尾（用于某些PEFT变体）
            elif name.endswith(f".{adapter_name}") or name.endswith(f".{adapter_name}.weight") or name.endswith(f".{adapter_name}.bias"):
                is_target_adapter = True
        
            if is_target_adapter:
                target_param_names.add(name)
        
        # 第三步：设置requires_grad并清零梯度
        for name, param in all_params.items():
            if name in target_param_names:
                param.requires_grad = True
            else:
                param.requires_grad = False
                # 关键：清零非目标参数的梯度
                if param.grad is not None:
                    param.grad = None

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_actor(self, data: DataProto):
        # Support all hardwares
        data = data.to(get_torch_device().current_device())

        assert self._is_actor
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)
        if self._is_offload_optimizer:
            load_fsdp_optimizer(optimizer=self.actor_optimizer, device_id=get_torch_device().current_device())

        if self._is_lora:
            self._set_trainable_adapter("actor")

        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data=data)
            # perform training
            with Timer(name="update_policy", logger=None) as timer:
                metrics = self.actor.update_policy(data=data)
            delta_time = timer.last
            global_num_tokens = data.meta_info["global_token_num"]
            estimated_flops, promised_flops = self.flops_counter.estimate_flops(global_num_tokens, delta_time)
            metrics["perf/mfu/actor"] = estimated_flops * self.config.actor.ppo_epochs / promised_flops / self.world_size
            metrics["perf/max_memory_allocated_gb"] = get_torch_device().max_memory_allocated() / (1024**3)
            metrics["perf/max_memory_reserved_gb"] = get_torch_device().max_memory_reserved() / (1024**3)
            metrics["perf/cpu_memory_used_gb"] = psutil.virtual_memory().used / (1024**3)

            lr = self.actor_lr_scheduler.get_last_lr()[0]
            metrics["actor/lr"] = lr
            self.actor_lr_scheduler.step()

            # TODO: here, we should return all metrics
            output = DataProto(meta_info={"metrics": metrics})

            output = self.ulysses_sharding_manager.postprocess_data(data=output)
            output = output.to("cpu")

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)
            log_gpu_memory_usage("After offload actor model during update_actor", logger=logger)
        if self._is_offload_optimizer:
            offload_fsdp_optimizer(optimizer=self.actor_optimizer)
            log_gpu_memory_usage("After offload actor optimizer during update_actor", logger=logger)

        return output


    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_actor_sft_liuxc(self, data: DataProto):
        """
        使用SFT数据更新actor模型（简化版，用于逆动力学模型训练）
        
        Args:
            data: DataProto包含SFT训练数据（input_ids, attention_mask, position_ids, loss_mask）
                  meta_info中可选包含:
                  - num_epochs: 训练epoch数（默认1）
        """
        from contextlib import nullcontext
        
        # Support all hardwares
        data = data.to(get_torch_device().current_device())
        # breakpoint()
        assert self._is_actor
        
        # 关键修复：在开始训练前，保存当前adapter状态并确保环境干净
        original_adapter = None
        if self._is_lora:
            if hasattr(self.actor_module_fsdp, "_fsdp_wrapped_module"):
                base_module = self.actor_module_fsdp._fsdp_wrapped_module
            else:
                base_module = self.actor_module_fsdp
            if hasattr(base_module, "active_adapters"):
                original_adapter = base_module.active_adapters

        adapter_name = data.meta_info.get("adapter_name", "actor")
        target_optimizer = self.actor_optimizer
        target_lr_scheduler = self.actor_lr_scheduler
        if adapter_name == "inverse" and self.inverse_optimizer is not None:
            target_optimizer = self.inverse_optimizer
            target_lr_scheduler = self.inverse_lr_scheduler

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)
        if self._is_offload_optimizer:
            # 修复：根据adapter_name决定加载哪个optimizer
            load_fsdp_optimizer(optimizer=target_optimizer, device_id=get_torch_device().current_device())
        
        if self._is_lora:
            self._set_trainable_adapter(adapter_name)

            # 关键修复：在训练前，清零所有非目标参数的梯度
            for name, param in self.actor_module_fsdp.named_parameters():
                if adapter_name not in name and param.grad is not None:
                    param.grad = None

        # 临时切换 actor 内部使用的 optimizer
        orig_optimizer = self.actor.actor_optimizer
        self.actor.actor_optimizer = target_optimizer

        # 检查是否有ulysses_sharding_manager
        use_ulysses = hasattr(self, 'ulysses_sharding_manager') and self.ulysses_sharding_manager is not None
        
        # 获取batch信息用于调试
        batch_info = data.meta_info.get("batch_info", "unknown")
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0 
        try:
            with self.ulysses_sharding_manager if use_ulysses else nullcontext():
                if use_ulysses:
                    data = self.ulysses_sharding_manager.preprocess_data(data=data)
                
                # perform SFT training
                with Timer(name="update_policy_sft", logger=None) as timer:
                    metrics = self.actor.update_policy_sft(data=data)
                
                # 记录性能指标
                metrics["sft/perf/max_memory_allocated_gb"] = get_torch_device().max_memory_allocated() / (1024**3)
                metrics["sft/perf/max_memory_reserved_gb"] = get_torch_device().max_memory_reserved() / (1024**3)
                metrics["sft/perf/cpu_memory_used_gb"] = psutil.virtual_memory().used / (1024**3)
                metrics["sft/perf/time"] = timer.last

                # 记录学习率
                if target_lr_scheduler is not None:
                    lr = target_lr_scheduler.get_last_lr()[0]
                    metrics["sft/lr"] = lr
                    target_lr_scheduler.step()

                output = DataProto(meta_info={"metrics": metrics})

                if use_ulysses:
                    output = self.ulysses_sharding_manager.postprocess_data(data=output)
                # 关键修复：在数据转换到CPU前添加同步点，确保所有rank都完成了训练
                if torch.distributed.is_initialized():
                    torch.distributed.barrier()
                    # print(f"[SFT训练] Rank {rank}, Batch {batch_info}, barrier同步完成")
                output = output.to("cpu")
        finally:
            # 关键修复：确保在异常情况下也能恢复状态
            # 恢复原optimizer引用
            self.actor.actor_optimizer = orig_optimizer
            
            # 关键修复：训练后强制恢复 adapter 到 "actor" 状态
            if self._is_lora and adapter_name != "actor":
                self._set_trainable_adapter("actor")
                
                # 关键修复：清零所有非actor参数的梯度，防止影响后续训练
                for name, param in self.actor_module_fsdp.named_parameters():
                    if "actor" not in name and param.grad is not None:
                        param.grad = None

        # 关键修复：在卸载模型和optimizer前添加同步点，确保所有rank都完成了数据处理
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)
            log_gpu_memory_usage("After offload actor model during update_actor_sft", logger=logger)
        if self._is_offload_optimizer:
            # 修复：根据adapter_name决定卸载哪个optimizer
            offload_fsdp_optimizer(optimizer=target_optimizer)
            log_gpu_memory_usage("After offload actor optimizer during update_actor_sft", logger=logger)

        return output

    # @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    # def update_actor_sft(self, data: DataProto, num_epochs: int = 1, micro_batch_size: int = None):
    #     """
    #     使用SFT数据更新actor模型（用于逆动力学模型训练）
        
    #     Args:
    #         data: DataProto包含SFT训练数据（input_ids, attention_mask, position_ids, loss_mask）
    #         num_epochs: 训练epoch数
    #         micro_batch_size: micro batch size，如果为None则使用config中的ppo_micro_batch_size
    #     """
    #     from contextlib import nullcontext
    #     from torch import nn
    #     # breakpoint()
    #     # Support all hardwares
    #     data = data.to(get_torch_device().current_device())
        
    #     assert self._is_actor
    #     if self._is_offload_param:
    #         load_fsdp_model_to_gpu(self.actor_module_fsdp)
    #     if self._is_offload_optimizer:
    #         load_fsdp_optimizer(optimizer=self.actor_optimizer, device_id=get_torch_device().current_device())
        
    #     # 获取配置
    #     use_remove_padding = self.config.model.get("use_remove_padding", False)
    #     use_sp = use_remove_padding and self.ulysses_sequence_parallel_size > 1
        
    #     if micro_batch_size is None:
    #         micro_batch_size = self.config.actor.ppo_micro_batch_size_per_gpu
        
    #     # 准备数据
    #     batch_size = data.batch["input_ids"].shape[0]
    #     if batch_size == 0:
    #         return DataProto(meta_info={"metrics": {"sft/loss": 0.0, "sft/num_samples": 0}})
        
    #     # 将数据分割为micro batches
    #     def split_into_micro_batches(batch_data, micro_batch_size):
    #         """将batch分割为micro batches"""
    #         num_micro_batches = (batch_size + micro_batch_size - 1) // micro_batch_size
    #         micro_batches = []
    #         for i in range(num_micro_batches):
    #             start_idx = i * micro_batch_size
    #             end_idx = min((i + 1) * micro_batch_size, batch_size)
    #             micro_batch = {
    #                 "input_ids": batch_data["input_ids"][start_idx:end_idx],
    #                 "attention_mask": batch_data["attention_mask"][start_idx:end_idx],
    #                 "position_ids": batch_data["position_ids"][start_idx:end_idx],
    #                 "loss_mask": batch_data["loss_mask"][start_idx:end_idx],
    #             }
    #             micro_batches.append(micro_batch)
    #         return micro_batches
        
    #     loss_fct = nn.CrossEntropyLoss(reduction="none")
    #     total_loss = 0.0
    #     total_tokens = 0
    #     num_batches = 0
        
    #     # 导入ulysses相关函数（如果需要）
    #     if use_sp:
    #         if is_cuda_available:
    #             from flash_attn.bert_padding import pad_input, unpad_input, rearrange, index_first_axis
    #         elif is_npu_available:
    #             from transformers.integrations.npu_flash_attention import pad_input, unpad_input, rearrange, index_first_axis
    #         from verl.utils.ulysses import gather_outpus_and_unpad, ulysses_pad_and_slice_inputs, get_ulysses_sequence_parallel_world_size
        
    #     with self.ulysses_sharding_manager if use_sp else nullcontext():
    #         self.actor_module_fsdp.train()
            
    #         batch_data = {
    #             "input_ids": data.batch["input_ids"],
    #             "attention_mask": data.batch["attention_mask"],
    #             "position_ids": data.batch["position_ids"],
    #             "loss_mask": data.batch["loss_mask"],
    #         }
            
    #         for epoch in range(num_epochs):
    #             micro_batches = split_into_micro_batches(batch_data, micro_batch_size)
    #             for micro_batch in micro_batches:
    #                 self.actor_optimizer.zero_grad()
                    
    #                 # 移动到GPU
    #                 input_ids = micro_batch["input_ids"].to(get_torch_device().current_device())
    #                 attention_mask = micro_batch["attention_mask"].to(get_torch_device().current_device())
    #                 position_ids = micro_batch["position_ids"].to(get_torch_device().current_device())
    #                 loss_mask = micro_batch["loss_mask"][:, :-1].reshape(-1).to(get_torch_device().current_device())
                    
    #                 # 计算loss
    #                 with torch.autocast(device_type=device_name, dtype=torch.bfloat16):
    #                     if not use_sp:
    #                         # Standard forward pass without sequence parallel
    #                         labels = input_ids[:, 1:].contiguous()
    #                         output = self.actor_module_fsdp(
    #                             input_ids=input_ids,
    #                             attention_mask=attention_mask,
    #                             position_ids=position_ids,
    #                             use_cache=False
    #                         )
    #                         logits = output.logits
                            
    #                         shift_logits = logits[..., :-1, :].contiguous()
    #                         shift_labels = labels.contiguous()
    #                         # Flatten the tokens
    #                         shift_logits = shift_logits.view(-1, self.actor_model_config.vocab_size)
    #                         shift_labels = shift_labels.view(-1)
    #                         # Enable model parallelism
    #                         shift_labels = shift_labels.to(shift_logits.device)
    #                         loss = loss_fct(shift_logits, shift_labels)
    #                         loss = loss * loss_mask.to(loss.device)
    #                     else:
    #                         # Sequence parallel path
    #                         batch_size_mb, seqlen = input_ids.shape
    #                         # Remove padding
    #                         input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)
    #                         input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)
                            
    #                         # Unpad position_ids to align rotary
    #                         position_ids_rmpad = index_first_axis(
    #                             rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
    #                         ).transpose(0, 1)
                            
    #                         # Pad and slice inputs for sequence parallelism
    #                         input_ids_rmpad_sliced, position_ids_rmpad_padded, pad_size = ulysses_pad_and_slice_inputs(
    #                             input_ids_rmpad, position_ids_rmpad, sp_size=get_ulysses_sequence_parallel_world_size()
    #                         )
    #                         # For computing loss
    #                         input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)
    #                         input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
    #                             input_ids_rmpad_rolled, None, get_ulysses_sequence_parallel_world_size()
    #                         )
    #                         input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)
                            
    #                         # Forward pass
    #                         output = self.actor_module_fsdp(
    #                             input_ids=input_ids_rmpad_sliced,
    #                             attention_mask=None,  # Not needed with flash attention varlen
    #                             position_ids=position_ids_rmpad_padded,
    #                             use_cache=False,
    #                         )
                            
    #                         # Compute loss locally then aggregate
    #                         logits_rmpad = output.logits.squeeze(0)
    #                         input_ids_rmpad_rolled = input_ids_rmpad_rolled.to(logits_rmpad.device)
    #                         loss = loss_fct(logits_rmpad, input_ids_rmpad_rolled)
    #                         # Gather and unpad for sequence parallelism
    #                         loss = gather_outpus_and_unpad(loss, gather_dim=0, unpad_dim=0, padding_size=pad_size)
                            
    #                         # This is the loss collected from all ulysses ranks
    #                         full_loss = pad_input(hidden_states=loss.unsqueeze(-1), indices=indices, batch=batch_size_mb, seqlen=seqlen)
    #                         full_loss = full_loss.squeeze(-1)[:, :-1]  # Remove last token's loss
    #                         full_loss = full_loss.reshape(-1)
    #                         loss_mask = loss_mask.to(full_loss.device)
    #                         loss = full_loss * loss_mask
                    
    #                 # 计算平均loss
    #                 valid_token_this_rank = torch.sum(loss_mask)
    #                 # 对于SFT训练，通常不需要balance_dp_token，直接使用1
    #                 dp_size = 1
                    
    #                 loss_mean = torch.sum(loss) / (valid_token_this_rank + 1e-8) * dp_size
                    
    #                 # Backward
    #                 loss_mean.backward()
                    
    #                 # Gradient clipping
    #                 if self.config.actor.get("clip_grad", None) is not None:
    #                     if fsdp_version(self.actor_module_fsdp) == 1:
    #                         self.actor_module_fsdp.clip_grad_norm_(max_norm=self.config.actor.clip_grad)
    #                     else:
    #                         from verl.utils.fsdp_utils import fsdp2_clip_grad_norm_
    #                         fsdp2_clip_grad_norm_(self.actor_module_fsdp.parameters(), max_norm=self.config.actor.clip_grad)
                    
    #                 # Optimizer step
    #                 self.actor_optimizer.step()
                    
    #                 # 记录metrics
    #                 total_loss += loss_mean.item()
    #                 total_tokens += valid_token_this_rank.item()
    #                 num_batches += 1
            
    #         # 更新lr scheduler
    #         if self.actor_lr_scheduler is not None:
    #             self.actor_lr_scheduler.step()
        
    #     # 计算平均loss
    #     avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    #     lr = self.actor_lr_scheduler.get_last_lr()[0] if self.actor_lr_scheduler is not None else 0.0
        
    #     metrics = {
    #         "sft/loss": avg_loss,
    #         "sft/num_samples": total_tokens,
    #         "sft/num_batches": num_batches,
    #         "sft/lr": lr,
    #     }
        
    #     output = DataProto(meta_info={"metrics": metrics})
    #     output = output.to("cpu")
        
    #     if self._is_offload_param:
    #         offload_fsdp_model_to_cpu(self.actor_module_fsdp)
    #     if self._is_offload_optimizer:
    #         offload_fsdp_optimizer(optimizer=self.actor_optimizer)
        
    #     return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def generate_sequences(self, prompts: DataProto):
        # Support all hardwares

        prompts = prompts.to(get_torch_device().current_device())
        # print(f">>>>>>> prompts: {prompts}")
        assert self._is_rollout

        adapter_name = prompts.meta_info.get("adapter_name", "actor")
        lora_int_id = prompts.meta_info.get("lora_int_id", self.lora_ids.get(adapter_name, None))

        meta_info = {
            "eos_token_id": self.generation_config.eos_token_id if self.generation_config is not None else self.tokenizer.eos_token_id,
            "pad_token_id": self.generation_config.pad_token_id if self.generation_config is not None else self.tokenizer.pad_token_id,
            "adapter_name": adapter_name,
        }
        if lora_int_id is not None:
            meta_info["lora_int_id"] = int(lora_int_id)
        prompts.meta_info.update(meta_info)

        # 提取 admissible_actions 用于约束解码（如果存在）
        admissible_actions = prompts.meta_info.pop('admissible_actions', None)

        # 告诉 sharding_manager 本次要同步哪个 adapter 的 LoRA
        if hasattr(self.rollout_sharding_manager, "set_active_adapter"):
            self.rollout_sharding_manager.set_active_adapter(adapter_name)
        with self.rollout_sharding_manager:
            log_gpu_memory_usage("After entering rollout sharding manager", logger=logger)

            prompts = self.rollout_sharding_manager.preprocess_data(prompts)
            
            # 将 admissible_actions 传递给 rollout（用于约束解码）
            generate_kwargs = {}
            if admissible_actions is not None:
                generate_kwargs['admissible_actions'] = admissible_actions
            
            output = self.rollout.generate_sequences(prompts=prompts, **generate_kwargs)
            
            log_gpu_memory_usage("After rollout generation", logger=logger)

            output = self.rollout_sharding_manager.postprocess_data(output)

        output = output.to("cpu")

        # clear kv cache
        get_torch_device().empty_cache()
        return output


    def generate_sequences_with_adapter(self, prompts: DataProto, adapter_name: str = "actor"):
        """封装：指定 adapter 生成，同时打上 adapter_name/lora_int_id 标记
        
        注意：这个方法不使用 @register 装饰器，因为 adapter_name 是字符串类型，
        不符合 DP_COMPUTE_PROTO 装饰器对 kwargs 的要求（必须是 DataProto）。
        调用方应该在调用前设置 prompts.meta_info["adapter_name"]，或者直接调用 generate_sequences。
        """
        prompts.meta_info["adapter_name"] = adapter_name
        lora_int_id = self.lora_ids.get(adapter_name, None)
        if lora_int_id is not None:
            prompts.meta_info["lora_int_id"] = lora_int_id
        # 直接调用 generate_sequences，它会处理 DataProto 的分发
        return self.generate_sequences(prompts)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_log_prob(self, data: DataProto):
        # when is_lora is True, we use the actor without lora applied to calculate the log_prob
        # which is mostly used for ref log_prob calculation
        assert self._is_actor
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)

        # 关键修复：强制确保使用 "actor" adapter
        # 防止因为之前的 SFT 训练导致 adapter 状态错误
        if self._is_lora:
            # 先保存当前adapter状态（如果需要）
            current_adapter = None
            if hasattr(self.actor_module_fsdp, "_fsdp_wrapped_module"):
                base_module = self.actor_module_fsdp._fsdp_wrapped_module
            else:
                base_module = self.actor_module_fsdp
            if hasattr(base_module, "active_adapters"):
                current_adapter = base_module.active_adapters
            
            # 强制切换到 actor adapter（除非是计算ref_log_prob）
            is_lora = data.meta_info.pop("is_lora", False)
            if not is_lora:
                # 如果不是计算 ref_log_prob，确保使用 actor adapter
                self._set_trainable_adapter("actor")
        else:
            is_lora = data.meta_info.pop("is_lora", False)
        # Support all hardwares
        from contextlib import nullcontext
        
        adapter_ctx = self.actor.actor_module.disable_adapter() if is_lora else nullcontext()
        data = data.to(get_torch_device().current_device())
        # we should always recompute old_log_probs when it is HybridEngine
        data.meta_info["micro_batch_size"] = self.config.rollout.log_prob_micro_batch_size_per_gpu
        data.meta_info["max_token_len"] = self.config.rollout.log_prob_max_token_len_per_gpu
        data.meta_info["use_dynamic_bsz"] = self.config.rollout.log_prob_use_dynamic_bsz
        data.meta_info["temperature"] = self.config.rollout.temperature
        # perform recompute log_prob
        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data)
            with adapter_ctx:
                output, entropys = self.actor.compute_log_prob(data=data, calculate_entropy=True)
            output = DataProto.from_dict(
                tensors={"old_log_probs": output, "entropys": entropys},
                meta_info={"temperature": self.config.rollout.temperature},
            )
            output = self.ulysses_sharding_manager.postprocess_data(output)

        output = output.to("cpu")

        # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
        # unshard the root FSDP module
        if self.world_size > 1 and fsdp_version(self.actor.actor_module) == 1:
            self.actor.actor_module._handle.reshard(True)

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)
            log_gpu_memory_usage("After offload actor model during compute_log_prob", logger=logger)

        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_ref_log_prob(self, data: DataProto):
        if self._is_lora:
            # if _is_lora, actor without lora applied is the ref
            data.meta_info['is_lora'] = True
            data = self.compute_log_prob(data)
            # this old_log_probs is in fact ref_log_prob
            data = DataProto.from_dict(tensors={'ref_log_prob': data.batch['old_log_probs']})
            return data
        assert self._is_ref
        # else:
        # otherwise, the class have a standalone ref model
        # Support all hardwares
        data = data.to(get_torch_device().current_device())

        micro_batch_size = self.config.ref.log_prob_micro_batch_size_per_gpu
        data.meta_info["micro_batch_size"] = micro_batch_size
        data.meta_info["temperature"] = self.config.rollout.temperature
        data.meta_info["max_token_len"] = self.config.ref.log_prob_max_token_len_per_gpu
        data.meta_info["use_dynamic_bsz"] = self.config.ref.log_prob_use_dynamic_bsz
        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data)
            output, _ = self.ref_policy.compute_log_prob(data=data, calculate_entropy=False)
            output = DataProto.from_dict(tensors={"ref_log_prob": output})
            output = self.ulysses_sharding_manager.postprocess_data(output)

        output = output.to("cpu")

        # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
        # unshard the root FSDP module
        if self.world_size > 1 and fsdp_version(self.ref_policy.actor_module) == 1:
            self.ref_policy.actor_module._handle.reshard(True)

        return output
    
    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_log_prob_inverse(self, data: DataProto):
        """
        Compute the log probability of actions using the inverse dynamics model (π2).
        
        This method calculates π2's probability of generating specific actions given
        state transition information. Used for importance sampling in policy updates.
        
        Args:
            data: DataProto containing:
                - input_ids: (batch_size, seq_len) inverse dynamics prompt + action tokens
                - attention_mask: (batch_size, seq_len)
                - position_ids: (batch_size, seq_len)
                - responses: (batch_size, response_len) action tokens
                
        Returns:
            DataProto with:
                - inv_dyn_log_probs: (batch_size, response_len) log probability of each action token
                - inv_dyn_entropy: (batch_size, response_len) entropy at each position (optional)
        """
        # Move data to GPU
        data = data.to(get_torch_device().current_device())
        
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.inv_dyn_module)
        
        # Compute log probabilities
        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data=data)
            
            # Call the inverse dynamics model's compute_log_prob method
            log_probs, entropy = self.actor.compute_log_prob_inverse(
                data=data, 
                calculate_entropy=True
            )
            
            # Build output DataProto
            tensors = {"inv_dyn_log_probs": log_probs}
            if entropy is not None:
                tensors["inv_dyn_entropy"] = entropy
            
            output = DataProto.from_dict(tensors=tensors)
            output = self.ulysses_sharding_manager.postprocess_data(data=output)
        
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.inv_dyn_module)
        
        output = output.to("cpu")
        return output

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        # only support save and load ckpt for actor
        assert self._is_actor
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)

        # 是否只保存 LoRA 参数（不保存 base model / optimizer / extra）
        save_lora_only = self.config.actor.checkpoint.get("save_lora_only", False)

        if save_lora_only:
            # 仅保存 LoRA：不调用 checkpoint_manager，只建目录并保存 lora_adapter（及可选 inverse_optimizer）
            if local_path is not None:
                from verl.utils.checkpoint.checkpoint_manager import BaseCheckpointManager
                local_path = BaseCheckpointManager.local_mkdir(local_path)
            dist.barrier()
        else:
            # 原有逻辑：先保存完整 checkpoint（model + optimizer + extra）
            self.checkpoint_manager.save_checkpoint(local_path=local_path, hdfs_path=hdfs_path, global_step=global_step, max_ckpt_to_keep=max_ckpt_to_keep)
            dist.barrier()

        if self._is_lora and isinstance(self.actor_module, PeftModel):
            lora_save_root = os.path.join(local_path, "lora_adapter")
            adapter_names = ["actor", "inverse"]
            try:
                # 确保模型在GPU上（对于FSDP1需要）
                if fsdp_version(self.actor_module_fsdp) == 1 and isinstance(self.actor_module_fsdp, FSDP):
                    self.actor_module_fsdp = self.actor_module_fsdp.cuda()
                
                for adapter_name in adapter_names:
                    if adapter_name not in self.actor_module.peft_config:
                        if dist.get_rank() == 0:
                            print(f"[save_and_load][rank-{self.rank}]: Adapter '{adapter_name}' not in peft_config, skipping save...")
                        continue
                    
                    lora_save_path = os.path.join(lora_save_root, adapter_name)
                    if dist.get_rank() == 0:
                        os.makedirs(lora_save_path, exist_ok=True)
                        print(f"[save_and_load][rank-{self.rank}]: Saving LoRA adapter '{adapter_name}' to {lora_save_path}")
                    
                    # 使用layered_summon_lora_params收集adapter参数（支持FSDP1和FSDP2）
                    lora_params = layered_summon_lora_params(self.actor_module_fsdp, adapter_name=adapter_name)
                    
                    if dist.get_rank() == 0:
                        if len(lora_params) == 0:
                            print(f"[save_and_load][rank-{self.rank}]: Warning: No parameters collected for adapter '{adapter_name}'")
                        else:
                            peft_cfg_obj = self.actor_module.peft_config.get(adapter_name, {})
                            peft_config = asdict(peft_cfg_obj) if peft_cfg_obj else {}
                            if peft_config:
                                peft_config['task_type'] = peft_config['task_type'].value
                                peft_config['peft_type'] = peft_config['peft_type'].value
                                if 'target_modules' in peft_config:
                                    peft_config['target_modules'] = list(peft_config['target_modules'])
                            save_file(lora_params, os.path.join(lora_save_path, "adapter_model.safetensors"))
                            with open(os.path.join(lora_save_path, "adapter_config.json"), "w", encoding='utf-8') as f:
                                json.dump(peft_config, f, ensure_ascii=False, indent=4)
                            print(f"[save_and_load][rank-{self.rank}]: Successfully saved adapter '{adapter_name}' with {len(lora_params)} parameters")
            except Exception as e:
                if dist.get_rank() == 0:
                    print(f"[save_and_load][rank-{self.rank}]: Save LoRA Adapter Error ({e})")
                    import traceback
                    traceback.print_exc()

            dist.barrier()
            if dist.get_rank() == 0:
                print(f"[save_and_load][rank-{self.rank}]: Finished saving LoRA adapters to {lora_save_root}")

        # 保存 inverse adapter 的优化器/调度器
        if self._is_lora and self.inverse_optimizer is not None and dist.get_rank() == 0:
            inv_opt_path = os.path.join(local_path, "inverse_optimizer.pt")
            print(f"[save_and_load][rank-{self.rank}]: Saving inverse optimizer and scheduler to {inv_opt_path}")
            torch.save(
                {
                    "optimizer": self.inverse_optimizer.state_dict(),
                    "lr_scheduler": self.inverse_lr_scheduler.state_dict() if self.inverse_lr_scheduler is not None else None,
                },
                inv_opt_path,
            )
            print(f"[save_and_load][rank-{self.rank}]: Successfully saved inverse optimizer and scheduler")

        # save_lora_only 时的轮转：只保留最近 max_ckpt_to_keep 个 actor 目录
        if save_lora_only and max_ckpt_to_keep and isinstance(max_ckpt_to_keep, int) and max_ckpt_to_keep > 0:
            self._actor_lora_only_saved_paths.append(local_path)
            if len(self._actor_lora_only_saved_paths) > max_ckpt_to_keep:
                keep_start = len(self._actor_lora_only_saved_paths) - max_ckpt_to_keep
                to_remove = self._actor_lora_only_saved_paths[:keep_start]
                self._actor_lora_only_saved_paths = self._actor_lora_only_saved_paths[keep_start:]
                self.checkpoint_manager.remove_previous_save_local_path(to_remove)

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=False):
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)

        # load_lora_only=True：只加载 LoRA，不加载完整 model/optimizer/extra 及 inverse_optimizer
        # load_lora_only=False：若有完整 ckpt 先加载，再加载 lora_adapter 和 inverse_optimizer
        load_lora_only = self.config.actor.checkpoint.get("load_lora_only", False)
        model_shard_path = os.path.join(local_path, f"model_world_size_{self.checkpoint_manager.world_size}_rank_{self.checkpoint_manager.rank}.pt")
        has_full_ckpt = local_path is not None and os.path.isfile(model_shard_path)

        if load_lora_only:
            if dist.get_rank() == 0 and local_path is not None:
                print(f"[load_checkpoint][rank-{self.rank}]: load_lora_only=True, skipping full checkpoint (only load LoRA).")
        else:
            if has_full_ckpt:
                self.checkpoint_manager.load_checkpoint(local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load)
                if dist.get_rank() == 0:
                    print(f"[load_checkpoint][rank-{self.rank}]: Loaded full checkpoint from {local_path}")
            else:
                if dist.get_rank() == 0 and local_path is not None:
                    print(f"[load_checkpoint][rank-{self.rank}]: No full checkpoint at {local_path} (missing {model_shard_path}), skipping full model/optimizer load.")

        # 加载 LoRA adapter（actor 和 inverse）
        if local_path is not None and self._is_lora and isinstance(self.actor_module, PeftModel):
            lora_save_root = os.path.join(local_path, "lora_adapter")
            adapter_names = ["actor", "inverse"]
            
            if os.path.exists(lora_save_root):
                try:
                    from peft.utils.save_and_load import set_peft_model_state_dict
                    
                    for adapter_name in adapter_names:
                        lora_load_path = os.path.join(lora_save_root, adapter_name)
                        adapter_model_path = os.path.join(lora_load_path, "adapter_model.safetensors")
                        adapter_config_path = os.path.join(lora_load_path, "adapter_config.json")
                        
                        # 检查adapter文件是否存在
                        if not os.path.exists(adapter_model_path):
                            if dist.get_rank() == 0:
                                print(f"[save_and_load][rank-{self.rank}]: Adapter '{adapter_name}' not found at {adapter_model_path}, skipping...")
                            continue
                        
                        # 检查adapter是否在peft_config中（如果不存在，可能需要先添加）
                        if adapter_name not in self.actor_module.peft_config:
                            if dist.get_rank() == 0:
                                print(f"[save_and_load][rank-{self.rank}]: Adapter '{adapter_name}' not in peft_config, skipping load...")
                            continue
                        
                        # 加载adapter权重
                        if dist.get_rank() == 0:
                            print(f"[save_and_load][rank-{self.rank}]: Loading LoRA adapter '{adapter_name}' from {lora_load_path}")
                        
                        # 使用直接加载方式，绕过FSDP的state_dict hooks
                        # 加载safetensors文件
                        adapter_state_dict = load_file(adapter_model_path)
                        
                        if dist.get_rank() == 0:
                            print(f"[save_and_load][rank-{self.rank}]: Loaded {len(adapter_state_dict)} params from checkpoint for adapter '{adapter_name}'")
                        
                        # 使用FSDP.summon_full_params来直接加载adapter权重
                        if fsdp_version(self.actor_module_fsdp) == 1:
                            with FSDP.summon_full_params(self.actor_module_fsdp, writeback=True):
                                try:
                                    # 直接加载权重，绕过FSDP hooks
                                    loaded_keys, missing_keys = self._load_adapter_weights_for_checkpoint(
                                        self.actor_module, adapter_state_dict, adapter_name
                                    )
                                    if dist.get_rank() == 0:
                                        print(f"[save_and_load][rank-{self.rank}]: Successfully loaded adapter '{adapter_name}' weights (FSDP1),Loaded {len(loaded_keys)} LoRA parameters, {len(missing_keys)} missing")
                                except Exception as e:
                                    if dist.get_rank() == 0:
                                        print(f"[save_and_load][rank-{self.rank}]: Failed to load adapter '{adapter_name}' (FSDP1): {e}")
                                        import traceback
                                        traceback.print_exc()
                        else:
                            # FSDP2的情况
                            try:
                                loaded_keys, missing_keys = self._load_adapter_weights_for_checkpoint(
                                    self.actor_module, adapter_state_dict, adapter_name
                                )
                                if dist.get_rank() == 0:
                                    print(f"[save_and_load][rank-{self.rank}]: Successfully loaded adapter '{adapter_name}' weights (FSDP2)")
                                    print(f"[save_and_load][rank-{self.rank}]: Loaded {len(loaded_keys)} LoRA parameters, {len(missing_keys)} missing")
                            except Exception as e:
                                if dist.get_rank() == 0:
                                    print(f"[save_and_load][rank-{self.rank}]: Failed to load adapter '{adapter_name}' (FSDP2): {e}")
                                    import traceback
                                    traceback.print_exc()
                    
                    dist.barrier()
                    if dist.get_rank() == 0:
                        print(f"[save_and_load][rank-{self.rank}]: Finished loading LoRA adapters from {lora_save_root}")
                except Exception as e:
                    if dist.get_rank() == 0:
                        print(f"[save_and_load][rank-{self.rank}]: Load LoRA Adapter Error: {e}")
                    import traceback
                    if dist.get_rank() == 0:
                        traceback.print_exc()
            else:
                if dist.get_rank() == 0:
                    print(f"[save_and_load][rank-{self.rank}]: LoRA adapter directory not found at {lora_save_root}, skipping adapter load...")

        # 加载 inverse adapter 的优化器/调度器（load_lora_only=True 时不加载）
        if load_lora_only:
            inv_opt_path = None
        elif local_path is not None:
            inv_opt_path = os.path.join(local_path, "inverse_optimizer.pt")
        else:
            inv_opt_path = None
        if inv_opt_path is not None and self._is_lora and self.inverse_optimizer is not None and os.path.exists(inv_opt_path):
            if dist.get_rank() == 0:
                print(f"[save_and_load][rank-{self.rank}]: Loading inverse optimizer and scheduler from {inv_opt_path}")
            inv_ckpt = torch.load(inv_opt_path, map_location="cpu")
            try:
                self.inverse_optimizer.load_state_dict(inv_ckpt.get("optimizer", {}))
                if self.inverse_lr_scheduler is not None and inv_ckpt.get("lr_scheduler") is not None:
                    self.inverse_lr_scheduler.load_state_dict(inv_ckpt["lr_scheduler"])
                if dist.get_rank() == 0:
                    print(f"[save_and_load][rank-{self.rank}]: Successfully loaded inverse optimizer and scheduler")
            except Exception as e:
                print(f"[save_and_load][rank-{self.rank}]: Load inverse optimizer failed: {e}")

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)

        if self._is_offload_optimizer:
            offload_fsdp_optimizer(self.actor_optimizer)


class CriticWorker(Worker):
    def __init__(self, config):
        super().__init__()
        import torch.distributed

        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend="nccl" if is_cuda_available else "hccl")
        self.config = config

        # build device mesh for Ulysses Sequence Parallel
        world_size = torch.distributed.get_world_size()
        from torch.distributed.device_mesh import init_device_mesh

        fsdp_size = self.config.model.fsdp_config.fsdp_size
        self.device_mesh = create_device_mesh(world_size=world_size, fsdp_size=fsdp_size)

        self.ulysses_device_mesh = None
        self.ulysses_sequence_parallel_size = self.config.get("ulysses_sequence_parallel_size", 1)
        dp = world_size // self.ulysses_sequence_parallel_size
        if self.ulysses_sequence_parallel_size > 1:
            self.ulysses_device_mesh = init_device_mesh(device_name, mesh_shape=(dp, self.ulysses_sequence_parallel_size), mesh_dim_names=["dp", "sp"])

        self.ulysses_sharding_manager = FSDPUlyssesShardingManager(self.ulysses_device_mesh)

        # set FSDP offload params
        self._is_offload_param = self.config.model.fsdp_config.param_offload
        self._is_offload_optimizer = self.config.model.fsdp_config.optimizer_offload

        # normalize config
        self.config.ppo_mini_batch_size *= self.config.rollout_n
        self.config.ppo_mini_batch_size //= torch.distributed.get_world_size() // self.ulysses_sequence_parallel_size
        if self.config.ppo_micro_batch_size is not None:
            self.config.ppo_micro_batch_size //= torch.distributed.get_world_size() // self.ulysses_sequence_parallel_size
            self.config.forward_micro_batch_size //= torch.distributed.get_world_size() // self.ulysses_sequence_parallel_size
            self.config.ppo_micro_batch_size_per_gpu = self.config.ppo_micro_batch_size
            self.config.forward_micro_batch_size_per_gpu = self.config.forward_micro_batch_size

        if self.config.ppo_micro_batch_size_per_gpu is not None:
            assert self.config.ppo_mini_batch_size % self.config.ppo_micro_batch_size_per_gpu == 0, f"normalized ppo_mini_batch_size {self.config.ppo_mini_batch_size} should be divisible by ppo_micro_batch_size_per_gpu {self.config.ppo_micro_batch_size_per_gpu}"
            assert self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu > 0, f"normalized ppo_mini_batch_size {self.config.ppo_mini_batch_size} should be larger than ppo_micro_batch_size_per_gpu {self.config.ppo_micro_batch_size_per_gpu}"
        self._is_lora = self.config.model.get('lora_rank', 0) > 0

    def _build_critic_model_optimizer(self, config):
        # the following line is necessary
        from torch import optim
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from torch.distributed.fsdp import MixedPrecision

        from verl.utils.model import print_model_size
        from verl.utils.torch_dtypes import PrecisionType

        use_shm = config.model.get('use_shm', False)
        local_path = copy_to_local(config.model.path, use_shm=use_shm)
        # note that the tokenizer between actor and critic may be different. So override tokenizer info with actor info
        # using random initialized model from any architecture. May not be the same as Actor.

        tokenizer_path = copy_to_local(config.model.tokenizer_path, use_shm=use_shm)
        self.tokenizer = hf_tokenizer(tokenizer_path, trust_remote_code=config.model.get("trust_remote_code", False))
        self.processor = hf_processor(tokenizer_path, trust_remote_code=config.model.get("trust_remote_code", False))

        from omegaconf import OmegaConf

        override_config = OmegaConf.to_container(self.config.model.get("override_config", OmegaConf.create()))
        override_config_kwargs = {
            "bos_token_id": self.tokenizer.bos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        override_config_kwargs.update(override_config)
        if self.rank == 0:
            print(f"Critic overriding config {override_config_kwargs}")

        torch_dtype = self.config.model.fsdp_config.get("model_dtype", "fp32")
        torch_dtype = PrecisionType.to_dtype(torch_dtype)

        from transformers import AutoConfig, AutoModelForTokenClassification

        critic_model_config = AutoConfig.from_pretrained(local_path, attn_implementation="flash_attention_2", trust_remote_code=config.model.get("trust_remote_code", False))
        critic_model_config.num_labels = 1
        # patch for kimi-vl
        if getattr(critic_model_config, "model_type", None) == "kimi_vl":
            critic_model_config.text_config.topk_method = "greedy"

        init_context = get_init_weight_context_manager(use_meta_tensor=not critic_model_config.tie_word_embeddings, mesh=self.device_mesh)

        with init_context(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            critic_model_config.classifier_dropout = 0.0
            critic_model_config.hidden_dropout = "0"
            critic_module = AutoModelForTokenClassification.from_pretrained(
                pretrained_model_name_or_path=local_path,
                torch_dtype=torch_dtype,
                config=critic_model_config,
                trust_remote_code=config.model.get("trust_remote_code", False),
            )

            use_remove_padding = config.model.get("use_remove_padding", False)

            apply_monkey_patch(
                model=critic_module,
                use_remove_padding=use_remove_padding,
                ulysses_sp_size=self.ulysses_sequence_parallel_size,
            )

            # some parameters may not in torch_dtype
            critic_module.to(torch_dtype)

            if config.model.get("enable_gradient_checkpointing", False):
                critic_module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        
        if self._is_lora:
            print("Applying LoRA to critic module")
            critic_module.enable_input_require_grads()
            # Convert config to regular Python types before creating PEFT model
            lora_config = {
                'task_type': TaskType.CAUSAL_LM,
                'r': self.config.model.lora_rank,
                'lora_alpha': self.config.model.lora_alpha,
                'target_modules': convert_to_regular_types(self.config.model.target_modules),
                'bias': "none",
            }
            critic_module = get_peft_model(critic_module, LoraConfig(**lora_config))

        if self.rank == 0:
            print_model_size(critic_module)

        self.critic_model_config = critic_model_config

        fsdp_config = self.config.model.fsdp_config
        mixed_precision_config = fsdp_config.get("mixed_precision", None)
        if mixed_precision_config is not None:
            param_dtype = PrecisionType.to_dtype(mixed_precision_config.get("param_dtype", "bf16"))
            reduce_dtype = PrecisionType.to_dtype(mixed_precision_config.get("reduce_dtype", "fp32"))
            buffer_dtype = PrecisionType.to_dtype(mixed_precision_config.get("buffer_dtype", "fp32"))
        else:
            param_dtype = torch.bfloat16
            reduce_dtype = torch.float32
            buffer_dtype = torch.float32

        mixed_precision = MixedPrecision(param_dtype=param_dtype, reduce_dtype=reduce_dtype, buffer_dtype=buffer_dtype)

        auto_wrap_policy = get_fsdp_wrap_policy(module=critic_module, config=self.config.model.fsdp_config.wrap_policy, is_lora=self.config.model.get('lora_rank', 0) > 0)

        log_gpu_memory_usage("Before critic FSDP", logger=None)

        fsdp_mesh = self.device_mesh
        sharding_strategy = get_sharding_strategy(fsdp_mesh)

        # Note: We force turn off CPUOffload for critic because it causes incorrect results when using grad accumulation
        if config.strategy == "fsdp":
            critic_module = FSDP(
                critic_module,
                param_init_fn=init_fn,
                use_orig_params=False,
                auto_wrap_policy=auto_wrap_policy,
                device_id=get_torch_device().current_device(),
                sharding_strategy=sharding_strategy,
                mixed_precision=mixed_precision,
                sync_module_states=True,
                forward_prefetch=False,
                device_mesh=self.device_mesh,
                cpu_offload=None,
            )
        elif config.strategy == "fsdp2":
            assert CPUOffloadPolicy is not None, "PyTorch version >= 2.4 is required for using fully_shard API (FSDP2)"
            mp_policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=reduce_dtype, cast_forward_inputs=True)
            offload_policy = None
            if fsdp_config.offload_policy:
                self._is_offload_param = False
                self._is_offload_optimizer = False
                offload_policy = CPUOffloadPolicy(pin_memory=True)

            fsdp_kwargs = {
                "mesh": fsdp_mesh,
                "mp_policy": mp_policy,
                "offload_policy": offload_policy,
                "reshard_after_forward": fsdp_config.reshard_after_forward,
            }
            full_state = critic_module.state_dict()
            apply_fsdp2(critic_module, fsdp_kwargs, fsdp_config)
            fsdp2_load_full_state_dict(critic_module, full_state, fsdp_mesh, offload_policy)
        else:
            raise NotImplementedError(f"Unknown strategy {config.strategy}")

        if config.model.get("enable_activation_offload", False):
            enable_gradient_checkpointing = config.model.get("enable_gradient_checkpointing", False)
            enable_activation_offloading(critic_module, config.strategy, enable_gradient_checkpointing)

        log_gpu_memory_usage("After critic FSDP", logger=None)

        critic_optimizer = optim.AdamW(
            critic_module.parameters(),
            lr=config.optim.lr,
            betas=config.optim.get("betas", (0.9, 0.999)),
            weight_decay=config.optim.get("weight_decay", 1e-2),
        )

        total_steps = config.optim.get("total_training_steps", 0)
        num_warmup_steps = int(config.optim.get("lr_warmup_steps", -1))
        warmup_style = config.optim.get("warmup_style", "constant")
        if num_warmup_steps < 0:
            num_warmup_steps_ratio = config.optim.get("lr_warmup_steps_ratio", 0.0)
            num_warmup_steps = int(num_warmup_steps_ratio * total_steps)

        print(f"Total steps: {total_steps}, num_warmup_steps: {num_warmup_steps}")

        from verl.utils.torch_functional import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup

        if warmup_style == "constant":
            critic_lr_scheduler = get_constant_schedule_with_warmup(optimizer=critic_optimizer, num_warmup_steps=num_warmup_steps)
        elif warmup_style == "cosine":
            critic_lr_scheduler = get_cosine_schedule_with_warmup(optimizer=critic_optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=total_steps)
        else:
            raise NotImplementedError(f"Warmup style {warmup_style} is not supported")

        return critic_module, critic_optimizer, critic_lr_scheduler

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        # This is used to import external_lib into the huggingface systems
        import_external_libs(self.config.model.get("external_lib", None))

        from verl.workers.critic import DataParallelPPOCritic

        self.critic_module, self.critic_optimizer, self.critic_lr_scheduler = self._build_critic_model_optimizer(self.config)

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.critic_module)
            log_gpu_memory_usage("After offload critic model during init", logger=logger)
        if self._is_offload_optimizer:
            offload_fsdp_optimizer(optimizer=self.critic_optimizer)
            log_gpu_memory_usage("After offload critic optimizer during init", logger=logger)

        self.critic = DataParallelPPOCritic(config=self.config, critic_module=self.critic_module, critic_optimizer=self.critic_optimizer)

        self.flops_counter = FlopsCounter(self.critic_model_config)
        self.checkpoint_manager = FSDPCheckpointManager(
            model=self.critic_module,
            optimizer=self.critic_optimizer,
            lr_scheduler=self.critic_lr_scheduler,
            processing_class=self.processor if self.processor is not None else self.tokenizer,
            checkpoint_contents=self.config.checkpoint.contents,
        )

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_values(self, data: DataProto):
        # Support all hardwares
        data = data.to(get_torch_device().current_device())

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.critic_module)
        micro_batch_size = self.config.forward_micro_batch_size_per_gpu
        data.meta_info["micro_batch_size"] = micro_batch_size
        data.meta_info["max_token_len"] = self.config.forward_max_token_len_per_gpu
        data.meta_info["use_dynamic_bsz"] = self.config.use_dynamic_bsz
        # perform forward computation
        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data=data)
            values = self.critic.compute_values(data=data)
            output = DataProto.from_dict(tensors={"values": values})
            output = self.ulysses_sharding_manager.postprocess_data(data=output)

        output = output.to("cpu")
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.critic_module)
        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_critic(self, data: DataProto):
        # Support all hardwares
        data = data.to(get_torch_device().current_device())
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.critic_module)
        if self._is_offload_optimizer:
            load_fsdp_optimizer(optimizer=self.critic_optimizer, device_id=get_torch_device().current_device())

        # perform forward computation
        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data=data)

            with Timer(name="update_critic", logger=None) as timer:
                metrics = self.critic.update_critic(data=data)
            delta_time = timer.last

            global_num_tokens = data.meta_info["global_token_num"]
            estimated_flops, promised_flops = self.flops_counter.estimate_flops(global_num_tokens, delta_time)
            metrics["perf/mfu/critic"] = estimated_flops * self.config.ppo_epochs / promised_flops / self.world_size

            self.critic_lr_scheduler.step()
            lr = self.critic_lr_scheduler.get_last_lr()[0]
            metrics["critic/lr"] = lr

            output = DataProto(batch=None, meta_info={"metrics": metrics})
            output = self.ulysses_sharding_manager.postprocess_data(data=output)

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.critic_module)
        if self._is_offload_optimizer:
            offload_fsdp_optimizer(optimizer=self.critic_optimizer)

        output = output.to("cpu")
        return output

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        import torch

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.critic_module)

        self.checkpoint_manager.save_checkpoint(local_path=local_path, hdfs_path=hdfs_path, global_step=global_step, max_ckpt_to_keep=max_ckpt_to_keep)

        torch.distributed.barrier()
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.critic_module)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=True):
        import torch

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.critic_module)

        self.checkpoint_manager.load_checkpoint(local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load)

        torch.distributed.barrier()
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.critic_module)

        if self._is_offload_optimizer:
            offload_fsdp_optimizer(self.critic_optimizer)


# TODO(sgm): we may need to extract it to dp_reward_model.py
class RewardModelWorker(Worker):
    """
    Note that we only implement the reward model that is subclass of AutoModelForTokenClassification.
    """

    def __init__(self, config):
        super().__init__()
        import torch.distributed

        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend="nccl" if is_cuda_available else "hccl")
        self.config = config

        # build device mesh for Ulysses Sequence Parallel
        world_size = torch.distributed.get_world_size()
        from torch.distributed.device_mesh import init_device_mesh

        fsdp_size = self.config.model.fsdp_config.fsdp_size
        self.device_mesh = create_device_mesh(world_size=world_size, fsdp_size=fsdp_size)

        self.ulysses_device_mesh = None
        self.ulysses_sequence_parallel_size = self.config.get("ulysses_sequence_parallel_size", 1)
        dp = world_size // self.ulysses_sequence_parallel_size
        if self.ulysses_sequence_parallel_size > 1:
            self.ulysses_device_mesh = init_device_mesh(device_name, mesh_shape=(dp, self.ulysses_sequence_parallel_size), mesh_dim_names=["dp", "sp"])

        self.ulysses_sharding_manager = FSDPUlyssesShardingManager(self.ulysses_device_mesh)

        self.use_remove_padding = self.config.model.get("use_remove_padding", False)

        # normalize config
        if self.config.micro_batch_size is not None:
            self.config.micro_batch_size //= torch.distributed.get_world_size()
            self.config.micro_batch_size_per_gpu = self.config.micro_batch_size

    def _build_model(self, config):
        # the following line is necessary
        from torch.distributed.fsdp import CPUOffload
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from transformers import AutoConfig, AutoModelForTokenClassification

        use_shm = config.model.get('use_shm', False)
        # download the checkpoint from hdfs
        local_path = copy_to_local(config.model.path, use_shm=use_shm)

        if self.config.model.input_tokenizer is None:
            self._do_switch_chat_template = False
        else:
            self._do_switch_chat_template = True
            input_tokenizer_local_path = copy_to_local(config.model.input_tokenizer, use_shm=use_shm)
            self.input_tokenizer = hf_tokenizer(input_tokenizer_local_path, trust_remote_code=config.model.get("trust_remote_code", False))
            self.tokenizer = hf_tokenizer(local_path, trust_remote_code=config.model.get("trust_remote_code", False))

        trust_remote_code = config.model.get("trust_remote_code", False)
        model_config = AutoConfig.from_pretrained(local_path, trust_remote_code=trust_remote_code)
        model_config.num_labels = 1

        # note that we have to create model in fp32. Otherwise, the optimizer is in bf16, which is incorrect
        init_context = get_init_weight_context_manager(use_meta_tensor=not model_config.tie_word_embeddings, mesh=self.device_mesh)

        with init_context(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model_config.classifier_dropout = 0.0
            reward_module = AutoModelForTokenClassification.from_pretrained(
                pretrained_model_name_or_path=local_path,
                config=model_config,
                torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
                trust_remote_code=trust_remote_code,
            )

            apply_monkey_patch(
                model=reward_module,
                use_remove_padding=config.model.get("use_remove_padding", False),
                ulysses_sp_size=self.ulysses_sequence_parallel_size,
            )

            reward_module.to(torch.bfloat16)

        auto_wrap_policy = get_fsdp_wrap_policy(module=reward_module, config=self.config.model.fsdp_config)

        fsdp_mesh = self.device_mesh
        sharding_strategy = get_sharding_strategy(fsdp_mesh)

        if config.strategy == "fsdp":
            reward_module = FSDP(
                reward_module,
                param_init_fn=init_fn,
                use_orig_params=False,
                auto_wrap_policy=auto_wrap_policy,
                device_id=get_torch_device().current_device(),
                sharding_strategy=sharding_strategy,  # zero3
                sync_module_states=True,
                cpu_offload=CPUOffload(offload_params=True),
                forward_prefetch=False,
                device_mesh=self.device_mesh,
            )
        elif config.strategy == "fsdp2":
            assert CPUOffloadPolicy is not None, "PyTorch version >= 2.4 is required for using fully_shard API (FSDP2)"
            cpu_offload = CPUOffloadPolicy(pin_memory=True)
            fsdp_kwargs = {
                "mesh": fsdp_mesh,
                "offload_policy": cpu_offload,
                "reshard_after_forward": config.model.fsdp_config.reshard_after_forward,
            }
            full_state = reward_module.state_dict()
            apply_fsdp2(reward_module, fsdp_kwargs, config.model.fsdp_config)
            fsdp2_load_full_state_dict(reward_module, full_state, fsdp_mesh, cpu_offload)
        else:
            raise NotImplementedError(f"Unknown strategy: {config.strategy}")
        return reward_module

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        # This is used to import external_lib into the huggingface systems
        import_external_libs(self.config.model.get("external_lib", None))
        self.reward_module = self._build_model(config=self.config)

    def _forward_micro_batch(self, micro_batch):
        if is_cuda_available:
            from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
        elif is_npu_available:
            from transformers.integrations.npu_flash_attention import pad_input, unpad_input, rearrange, index_first_axis

        from verl.utils.ulysses import gather_outpus_and_unpad, ulysses_pad_and_slice_inputs

        with torch.no_grad(), torch.autocast(device_type=device_name, dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]

            if self.use_remove_padding:
                input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                position_ids_rmpad = index_first_axis(rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices).transpose(0, 1)

                # pad and slice the inputs if sp > 1
                if self.ulysses_sequence_parallel_size > 1:
                    input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(input_ids_rmpad, position_ids_rmpad, sp_size=self.ulysses_sequence_parallel_size)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                output = self.reward_module(input_ids=input_ids_rmpad, attention_mask=None, position_ids=position_ids_rmpad, use_cache=False)  # prevent model thinks we are generating
                reward_rmpad = output.logits
                reward_rmpad = reward_rmpad.squeeze(0)  # (total_nnz)

                # gather output if sp > 1
                if self.ulysses_sequence_parallel_size > 1:
                    reward_rmpad = gather_outpus_and_unpad(reward_rmpad, gather_dim=0, unpad_dim=0, padding_size=pad_size)

                # pad it back
                rm_score = pad_input(reward_rmpad, indices=indices, batch=batch_size, seqlen=seqlen).squeeze(-1)
            else:
                output = self.reward_module(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False)
                rm_score = output.logits  # (batch_size, seq_len, 1)
                rm_score = rm_score.squeeze(-1)

            # extract the result of the last valid token
            eos_mask_idx = torch.argmax(position_ids * attention_mask, dim=-1)  # (bsz,)
            rm_score = rm_score[torch.arange(batch_size), eos_mask_idx]
            return rm_score

    def _expand_to_token_level(self, data: DataProto, scores: torch.Tensor):
        batch_size = data.batch.batch_size[0]
        # expand as token_level_reward
        attention_mask = data.batch["attention_mask"]
        position_ids = data.batch["position_ids"]
        response_length = data.batch["responses"].shape[-1]
        eos_mask_idx = torch.argmax(position_ids * attention_mask, dim=-1)  # (bsz,)
        token_level_scores = torch.zeros_like(attention_mask, dtype=scores.dtype)  # (bsz, seqlen)
        token_level_scores[torch.arange(batch_size), eos_mask_idx] = scores

        # select the response part
        token_level_scores = token_level_scores[:, -response_length:]

        return token_level_scores

    def _switch_chat_template(self, data: DataProto):
        src_max_length = data.batch["attention_mask"].shape[-1]

        src_tokenizer = self.input_tokenizer
        target_tokenizer = self.tokenizer

        rm_input_ids = []
        rm_attention_mask = []

        for i in range(data.batch.batch_size[0]):
            # extract raw prompt
            if isinstance(data.non_tensor_batch["raw_prompt"][i], list):
                chat: list = data.non_tensor_batch["raw_prompt"][i]
            else:
                chat: list = data.non_tensor_batch["raw_prompt"][i].tolist()

            # extract response
            response_ids = data.batch["responses"][i]
            response_length = response_ids.shape[-1]
            valid_response_length = data.batch["attention_mask"][i][-response_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # decode
            response = src_tokenizer.decode(valid_response_ids)
            # remove bos and eos
            response = response.replace(src_tokenizer.eos_token, "")

            chat.append({"role": "assistant", "content": response})

            prompt_with_chat_template = target_tokenizer.apply_chat_template(chat, add_generation_prompt=False, tokenize=False)
            if self.rank == 0 and i == 0:
                # for debugging purpose
                print(f"Switch template. chat: {prompt_with_chat_template}")

            # the maximum length is actually determined by the reward model itself
            max_length = self.config.get("max_length", src_max_length)
            if max_length is None:
                max_length = src_max_length

            model_inputs = target_tokenizer(prompt_with_chat_template, return_tensors="pt", add_special_tokens=False)
            input_ids, attention_mask = verl_F.postprocess_data(
                input_ids=model_inputs["input_ids"],
                attention_mask=model_inputs["attention_mask"],
                max_length=max_length,
                pad_token_id=target_tokenizer.pad_token_id,
                left_pad=False,  # right padding
                truncation=self.config.get("truncation", "right"),
            )  # truncate from the right

            rm_input_ids.append(input_ids)
            rm_attention_mask.append(attention_mask)

        rm_input_ids = torch.cat(rm_input_ids, dim=0)
        rm_attention_mask = torch.cat(rm_attention_mask, dim=0)

        rm_position_ids = compute_position_id_with_mask(rm_attention_mask)

        rm_inputs = {"input_ids": rm_input_ids, "attention_mask": rm_attention_mask, "position_ids": rm_position_ids}

        return DataProto.from_dict(rm_inputs)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_rm_score(self, data: DataProto):
        import itertools

        from verl.utils.seqlen_balancing import get_reverse_idx, rearrange_micro_batches

        # Support all hardwares
        data = data.to(get_torch_device().current_device())
        if self._do_switch_chat_template:
            rm_data = self._switch_chat_template(data)
        else:
            rm_input_ids = data.batch["input_ids"]
            rm_attention_mask = data.batch["attention_mask"]
            rm_position_ids = data.batch["position_ids"]
            rm_inputs = {
                "input_ids": rm_input_ids,
                "attention_mask": rm_attention_mask,
                "position_ids": rm_position_ids,
            }
            rm_data = DataProto.from_dict(rm_inputs)

        # Support all hardwares
        rm_data.batch = rm_data.batch.to(get_torch_device().current_device())

        # perform forward computation
        with self.ulysses_sharding_manager:
            rm_data = self.ulysses_sharding_manager.preprocess_data(data=rm_data)
            data = self.ulysses_sharding_manager.preprocess_data(data=data)

            use_dynamic_bsz = self.config.use_dynamic_bsz
            if use_dynamic_bsz:
                max_token_len = self.config.forward_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                micro_batches, indices = rearrange_micro_batches(batch=rm_data.batch, max_token_len=max_token_len)
            else:
                micro_batches = rm_data.batch.split(self.config.micro_batch_size_per_gpu)
            output = []
            for micro_batch in micro_batches:
                rm_score = self._forward_micro_batch(micro_batch)
                output.append(rm_score)
            scores = torch.cat(output, dim=0)  # (batch_size)

            if use_dynamic_bsz:
                indices = list(itertools.chain.from_iterable(indices))
                assert len(indices) == scores.size(0), f"{len(indices)} vs. {scores.size()}"
                revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
                scores = scores[revert_indices]

            token_level_scores = self._expand_to_token_level(data, scores)
            # Note that this is only the scores, may not be the final rewards used to train RL
            output = DataProto.from_dict(tensors={"rm_scores": token_level_scores})
            output = self.ulysses_sharding_manager.postprocess_data(data=output)

        # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
        # unshard the root FSDP module
        if self.world_size > 1 and fsdp_version(self.reward_module) == 1:
            self.reward_module._handle.reshard(True)

        output = output.to("cpu")
        return output

# ================================= Inverse Dynamics Worker =================================
class InverseDynamicsWorker(Worker):
    """
    Worker for inverse dynamics model - uses SFT training to predict actions from trajectories.
    Implementation follows the same pattern as CriticWorker.
    """
    def __init__(self, config):
        super().__init__()
        import torch.distributed

        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend="nccl" if is_cuda_available else "hccl")
        self.config = config

        # build device mesh for Ulysses Sequence Parallel
        world_size = torch.distributed.get_world_size()
        from torch.distributed.device_mesh import init_device_mesh

        fsdp_size = self.config.model.fsdp_config.fsdp_size
        self.device_mesh = create_device_mesh(world_size=world_size, fsdp_size=fsdp_size)

        self.ulysses_device_mesh = None
        self.ulysses_sequence_parallel_size = self.config.get("ulysses_sequence_parallel_size", 1)
        dp = world_size // self.ulysses_sequence_parallel_size
        if self.ulysses_sequence_parallel_size > 1:
            self.ulysses_device_mesh = init_device_mesh(device_name, mesh_shape=(dp, self.ulysses_sequence_parallel_size), mesh_dim_names=["dp", "sp"])

        self.ulysses_sharding_manager = FSDPUlyssesShardingManager(self.ulysses_device_mesh)

        # set FSDP offload params
        self._is_offload_param = self.config.model.fsdp_config.param_offload
        self._is_offload_optimizer = self.config.model.fsdp_config.optimizer_offload

        # normalize config (similar to CriticWorker)
        self.config.ppo_mini_batch_size *= self.config.rollout_n
        self.config.ppo_mini_batch_size //= torch.distributed.get_world_size() // self.ulysses_sequence_parallel_size
        if self.config.ppo_micro_batch_size is not None:
            self.config.ppo_micro_batch_size //= torch.distributed.get_world_size() // self.ulysses_sequence_parallel_size
            self.config.forward_micro_batch_size //= torch.distributed.get_world_size() // self.ulysses_sequence_parallel_size
            self.config.ppo_micro_batch_size_per_gpu = self.config.ppo_micro_batch_size
            self.config.forward_micro_batch_size_per_gpu = self.config.forward_micro_batch_size

        if self.config.ppo_micro_batch_size_per_gpu is not None:
            assert self.config.ppo_mini_batch_size % self.config.ppo_micro_batch_size_per_gpu == 0, f"normalized ppo_mini_batch_size {self.config.ppo_mini_batch_size} should be divisible by ppo_micro_batch_size_per_gpu {self.config.ppo_micro_batch_size_per_gpu}"
            assert self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu > 0, f"normalized ppo_mini_batch_size {self.config.ppo_mini_batch_size} should be larger than ppo_micro_batch_size_per_gpu {self.config.ppo_micro_batch_size_per_gpu}"
        self._is_lora = self.config.model.get('lora_rank', 0) > 0

    def _build_inverse_dynamics_model_optimizer(self, config):
        """Build the inverse dynamics model and optimizer (similar to CriticWorker)."""
        from torch import optim
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from torch.distributed.fsdp import MixedPrecision

        from verl.utils.model import print_model_size
        from verl.utils.torch_dtypes import PrecisionType

        use_shm = config.model.get('use_shm', False)
        local_path = copy_to_local(config.model.path, use_shm=use_shm)

        tokenizer_path = copy_to_local(config.model.tokenizer_path, use_shm=use_shm)
        self.tokenizer = hf_tokenizer(tokenizer_path, trust_remote_code=config.model.get("trust_remote_code", False))
        self.processor = hf_processor(tokenizer_path, trust_remote_code=config.model.get("trust_remote_code", False))

        from omegaconf import OmegaConf

        override_config = OmegaConf.to_container(self.config.model.get("override_config", OmegaConf.create()))
        override_config_kwargs = {
            "bos_token_id": self.tokenizer.bos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        override_config_kwargs.update(override_config)
        if self.rank == 0:
            print(f"InverseDynamics overriding config {override_config_kwargs}")

        torch_dtype = self.config.model.fsdp_config.get("model_dtype", "fp32")
        torch_dtype = PrecisionType.to_dtype(torch_dtype)

        from transformers import AutoConfig, AutoModelForCausalLM

        # Use CausalLM for inverse dynamics (SFT training on action prediction)
        inv_dyn_model_config = AutoConfig.from_pretrained(local_path, attn_implementation="flash_attention_2", trust_remote_code=config.model.get("trust_remote_code", False))
        
        # patch for kimi-vl
        if getattr(inv_dyn_model_config, "model_type", None) == "kimi_vl":
            inv_dyn_model_config.text_config.topk_method = "greedy"

        init_context = get_init_weight_context_manager(use_meta_tensor=not inv_dyn_model_config.tie_word_embeddings, mesh=self.device_mesh)

        with init_context(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            inv_dyn_module = AutoModelForCausalLM.from_pretrained(
                pretrained_model_name_or_path=local_path,
                torch_dtype=torch_dtype,
                config=inv_dyn_model_config,
                trust_remote_code=config.model.get("trust_remote_code", False),
            )

            use_remove_padding = config.model.get("use_remove_padding", False)

            apply_monkey_patch(
                model=inv_dyn_module,
                use_remove_padding=use_remove_padding,
                ulysses_sp_size=self.ulysses_sequence_parallel_size,
            )

            # some parameters may not in torch_dtype
            inv_dyn_module.to(torch_dtype)

            if config.model.get("enable_gradient_checkpointing", False):
                inv_dyn_module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        
        if self._is_lora:
            print("Applying LoRA to inverse dynamics module")
            inv_dyn_module.enable_input_require_grads()
            lora_config = {
                'task_type': TaskType.CAUSAL_LM,
                'r': self.config.model.lora_rank,
                'lora_alpha': self.config.model.lora_alpha,
                'target_modules': convert_to_regular_types(self.config.model.target_modules),
                'bias': "none",
            }
            inv_dyn_module = get_peft_model(inv_dyn_module, LoraConfig(**lora_config))

        if self.rank == 0:
            print_model_size(inv_dyn_module)

        self.inv_dyn_model_config = inv_dyn_model_config

        fsdp_config = self.config.model.fsdp_config
        mixed_precision_config = fsdp_config.get("mixed_precision", None)
        if mixed_precision_config is not None:
            param_dtype = PrecisionType.to_dtype(mixed_precision_config.get("param_dtype", "bf16"))
            reduce_dtype = PrecisionType.to_dtype(mixed_precision_config.get("reduce_dtype", "fp32"))
            buffer_dtype = PrecisionType.to_dtype(mixed_precision_config.get("buffer_dtype", "fp32"))
        else:
            param_dtype = torch.bfloat16
            reduce_dtype = torch.float32
            buffer_dtype = torch.float32

        mixed_precision = MixedPrecision(param_dtype=param_dtype, reduce_dtype=reduce_dtype, buffer_dtype=buffer_dtype)

        auto_wrap_policy = get_fsdp_wrap_policy(module=inv_dyn_module, config=self.config.model.fsdp_config.wrap_policy, is_lora=self.config.model.get('lora_rank', 0) > 0)

        log_gpu_memory_usage("Before inverse dynamics FSDP", logger=None)

        fsdp_mesh = self.device_mesh
        sharding_strategy = get_sharding_strategy(fsdp_mesh)

        if config.strategy == "fsdp":
            inv_dyn_module = FSDP(
                inv_dyn_module,
                param_init_fn=init_fn,
                use_orig_params=False,
                auto_wrap_policy=auto_wrap_policy,
                device_id=get_torch_device().current_device(),
                sharding_strategy=sharding_strategy,
                mixed_precision=mixed_precision,
                sync_module_states=True,
                forward_prefetch=False,
                device_mesh=self.device_mesh,
                cpu_offload=None,
            )
        elif config.strategy == "fsdp2":
            assert CPUOffloadPolicy is not None, "PyTorch version >= 2.4 is required for using fully_shard API (FSDP2)"
            mp_policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=reduce_dtype, cast_forward_inputs=True)
            offload_policy = None
            if fsdp_config.offload_policy:
                self._is_offload_param = False
                self._is_offload_optimizer = False
                offload_policy = CPUOffloadPolicy(pin_memory=True)

            fsdp_kwargs = {
                "mesh": fsdp_mesh,
                "mp_policy": mp_policy,
                "offload_policy": offload_policy,
                "reshard_after_forward": fsdp_config.reshard_after_forward,
            }
            full_state = inv_dyn_module.state_dict()
            apply_fsdp2(inv_dyn_module, fsdp_kwargs, fsdp_config)
            fsdp2_load_full_state_dict(inv_dyn_module, full_state, fsdp_mesh, offload_policy)
        else:
            raise NotImplementedError(f"Unknown strategy {config.strategy}")

        if config.model.get("enable_activation_offload", False):
            enable_gradient_checkpointing = config.model.get("enable_gradient_checkpointing", False)
            enable_activation_offloading(inv_dyn_module, config.strategy, enable_gradient_checkpointing)

        log_gpu_memory_usage("After inverse dynamics FSDP", logger=None)

        inv_dyn_optimizer = optim.AdamW(
            inv_dyn_module.parameters(),
            lr=config.optim.lr,
            betas=config.optim.get("betas", (0.9, 0.999)),
            weight_decay=config.optim.get("weight_decay", 1e-2),
        )

        total_steps = config.optim.get("total_training_steps", 0)
        num_warmup_steps = int(config.optim.get("lr_warmup_steps", -1))
        warmup_style = config.optim.get("warmup_style", "constant")
        if num_warmup_steps < 0:
            num_warmup_steps_ratio = config.optim.get("lr_warmup_steps_ratio", 0.0)
            num_warmup_steps = int(num_warmup_steps_ratio * total_steps)

        print(f"InverseDynamics - Total steps: {total_steps}, num_warmup_steps: {num_warmup_steps}")

        from verl.utils.torch_functional import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup

        if warmup_style == "constant":
            inv_dyn_lr_scheduler = get_constant_schedule_with_warmup(optimizer=inv_dyn_optimizer, num_warmup_steps=num_warmup_steps)
        elif warmup_style == "cosine":
            inv_dyn_lr_scheduler = get_cosine_schedule_with_warmup(optimizer=inv_dyn_optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=total_steps)
        else:
            raise NotImplementedError(f"Warmup style {warmup_style} is not supported")

        return inv_dyn_module, inv_dyn_optimizer, inv_dyn_lr_scheduler
    

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        """Initialize the inverse dynamics model."""
        # This is used to import external_lib into the huggingface systems
        import_external_libs(self.config.model.get("external_lib", None))
        # breakpoint()

        from verl.workers.inverse_dynamics import DataParallelInverseDynamics

        self.inv_dyn_module, self.inv_dyn_optimizer, self.inv_dyn_lr_scheduler = self._build_inverse_dynamics_model_optimizer(self.config)

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.inv_dyn_module)
            log_gpu_memory_usage("After offload inverse dynamics model during init", logger=logger)
        if self._is_offload_optimizer:
            offload_fsdp_optimizer(optimizer=self.inv_dyn_optimizer)
            log_gpu_memory_usage("After offload inverse dynamics optimizer during init", logger=logger)

        self.inverse_dynamics = DataParallelInverseDynamics(
            config=self.config,
            inv_dyn_module=self.inv_dyn_module,
            inv_dyn_optimizer=self.inv_dyn_optimizer
        )

        self.flops_counter = FlopsCounter(self.inv_dyn_model_config)
        self.checkpoint_manager = FSDPCheckpointManager(
            model=self.inv_dyn_module,
            optimizer=self.inv_dyn_optimizer,
            lr_scheduler=self.inv_dyn_lr_scheduler,
            processing_class=self.processor if self.processor is not None else self.tokenizer,
            checkpoint_contents=self.config.checkpoint.contents,
        )
        
        # 构建 rollout 用于推理
        self.rollout, self.rollout_sharding_manager = self._build_rollout()
        
        print(f">>>>>>> InverseDynamics - Initialized model finished <<<<<<")

    def _build_rollout(self, trust_remote_code=False):
        """
        Build rollout for inference.
        支持 hf, vllm, sglang 等多种推理引擎。
        """
        from torch.distributed.device_mesh import init_device_mesh

        infer_tp = self.config.rollout.tensor_model_parallel_size
        dp = self.world_size // infer_tp
        assert self.world_size % infer_tp == 0, f"rollout world_size: {self.world_size} is not divisible by infer_tp: {infer_tp}"
        rollout_device_mesh = init_device_mesh(device_name, mesh_shape=(dp, infer_tp), mesh_dim_names=["dp", "infer_tp"])
        rollout_name = self.config.rollout.name
        
        if rollout_name == "hf":
            from verl.workers.rollout import HFRollout
            from verl.workers.sharding_manager.base import BaseShardingManager

            rollout = HFRollout(module=self.inv_dyn_module, config=self.config.rollout)
            rollout_sharding_manager = BaseShardingManager()

        elif rollout_name == "vllm":
            from verl.workers.rollout.vllm_rollout import vllm_mode, vLLMRollout
            from verl.workers.sharding_manager.fsdp_vllm import FSDPVLLMShardingManager

            log_gpu_memory_usage(f"Before building {rollout_name} rollout", logger=logger)
            local_path = copy_to_local(self.config.model.path, use_shm=self.config.model.get('use_shm', False))
            lora_rank = self.config.model.get('lora_rank', 0)
            # 允许 vLLM 同时缓存多套 LoRA（actor+inverse）
            if self._is_lora:
                max_loras_cfg = self.config.rollout.get("lora_max_loras", 2)
                lora_kwargs = {
                    "lora_kwargs": {
                        "enable_lora": True,
                        "max_loras": max_loras_cfg,
                        "max_lora_rank": max(self._max_lora_rank, lora_rank),
                    }
                }
            else:
                lora_kwargs = {}
            
            if vllm_mode == "customized":
                rollout = vLLMRollout(
                    actor_module=self.inv_dyn_module,
                    config=self.config.rollout,
                    tokenizer=self.tokenizer,
                    model_hf_config=self.inv_dyn_model_config,
                    trust_remote_code=trust_remote_code,
                    **lora_kwargs)
            elif vllm_mode == "spmd":
                from verl.workers.rollout.vllm_rollout import vLLMAsyncRollout

                vllm_rollout_cls = vLLMRollout if self.config.rollout.mode == "sync" else vLLMAsyncRollout
                rollout = vllm_rollout_cls(
                    model_path=local_path,
                    config=self.config.rollout,
                    tokenizer=self.tokenizer,
                    model_hf_config=self.inv_dyn_model_config,
                    device_mesh=rollout_device_mesh,
                    trust_remote_code=trust_remote_code,
                    **lora_kwargs)
            else:
                raise NotImplementedError("vllm_mode must be 'customized' or 'spmd'")

            log_gpu_memory_usage(f"After building {rollout_name} rollout", logger=logger)
            full_params = torch.distributed.get_world_size() == 1
            rollout_sharding_manager = FSDPVLLMShardingManager(
                module=self.inv_dyn_module,
                inference_engine=rollout.inference_engine,
                model_config=self.inv_dyn_model_config,
                full_params=full_params,
                device_mesh=rollout_device_mesh,
                offload_param=self._is_offload_param,
                load_format=self.config.rollout.load_format,
                layered_summon=self.config.rollout.get('layered_summon', False),
            )
            log_gpu_memory_usage("After building sharding manager", logger=logger)

        elif rollout_name in ["sglang", "sglang_async"]:
            if rollout_name == "sglang_async":
                warnings.warn(
                    "'sglang_async' has been deprecated and merged into 'sglang'. "
                    "Please use 'sglang' going forward.",
                    DeprecationWarning,
                    stacklevel=2,
                )
            from verl.workers.rollout.sglang_rollout import SGLangRollout
            from verl.workers.sharding_manager.fsdp_sglang import FSDPSGLangShardingManager

            local_path = copy_to_local(self.config.model.path)
            log_gpu_memory_usage(f"Before building {rollout_name} rollout", logger=logger)
            rollout = SGLangRollout(
                actor_module=local_path,
                config=self.config.rollout,
                tokenizer=self.tokenizer,
                model_hf_config=self.inv_dyn_model_config,
                trust_remote_code=trust_remote_code,
            )
            log_gpu_memory_usage(f"After building {rollout_name} rollout", logger=logger)

            if torch.distributed.get_world_size() == 1:
                self.config.rollout.load_format = "dummy_hf"
            rollout_sharding_manager = FSDPSGLangShardingManager(
                module=self.inv_dyn_module,
                inference_engine=rollout._engine,
                model_config=self.inv_dyn_model_config,
                full_params="hf" in self.config.rollout.load_format,
                device_mesh=rollout_device_mesh,
                offload_param=self._is_offload_param,
            )
            log_gpu_memory_usage("After building sharding manager", logger=logger)

        else:
            raise NotImplementedError(f"Rollout name: {self.config.rollout.name} is not supported")

        return rollout, rollout_sharding_manager

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_inverse_dynamics(self, data: DataProto):
        """
        Update inverse dynamics model using supervised learning (SFT).
        
        Args:
            data: DataProto containing input_ids, attention_mask, labels for SFT training.
            
        Returns:
            DataProto with training metrics.
        """
        # Support all hardwares
        data = data.to(get_torch_device().current_device())

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.inv_dyn_module)
        if self._is_offload_optimizer:
            load_fsdp_optimizer(optimizer=self.inv_dyn_optimizer, device_id=get_torch_device().current_device())

        # perform forward computation and update
        with self.ulysses_sharding_manager:
            data = self.ulysses_sharding_manager.preprocess_data(data=data)
            with Timer(name="update_inverse_dynamics", logger=None) as timer:
                metrics = self.inverse_dynamics.update_policy_sft(data=data)
            delta_time = timer.last

            # Update learning rate
            self.inv_dyn_lr_scheduler.step()
            lr = self.inv_dyn_lr_scheduler.get_last_lr()[0]
            metrics["inverse_dynamics/lr"] = lr

            output = DataProto(batch=None, meta_info={"metrics": metrics})
            output = self.ulysses_sharding_manager.postprocess_data(data=output)

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.inv_dyn_module)
        if self._is_offload_optimizer:
            offload_fsdp_optimizer(optimizer=self.inv_dyn_optimizer)

        output = output.to("cpu")
        return output

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        """Save inverse dynamics model checkpoint."""
        import torch

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.inv_dyn_module)

        self.checkpoint_manager.save_checkpoint(local_path=local_path, hdfs_path=hdfs_path, global_step=global_step, max_ckpt_to_keep=max_ckpt_to_keep)

        torch.distributed.barrier()
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.inv_dyn_module)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=True):
        """Load inverse dynamics model checkpoint."""
        import torch

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.inv_dyn_module)

        self.checkpoint_manager.load_checkpoint(local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load)

        torch.distributed.barrier()
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.inv_dyn_module)

        if self._is_offload_optimizer:
            offload_fsdp_optimizer(self.inv_dyn_optimizer)

    def _optimizer_step_sft(self):
        """Perform optimizer step with gradient clipping for SFT training."""
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        
        grad_clip = self.config.get("grad_clip", 1.0)
        
        if isinstance(self.inv_dyn_module, FSDP):
            grad_norm = self.inv_dyn_module.clip_grad_norm_(grad_clip)
        elif isinstance(self.inv_dyn_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.inv_dyn_module.parameters(), max_norm=grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.inv_dyn_module.parameters(), max_norm=grad_clip)

        # if grad_norm is not finite, skip the update
        if not torch.isfinite(grad_norm):
            print(f"WARN: inverse dynamics sft grad_norm is not finite: {grad_norm}")
            self.inv_dyn_optimizer.zero_grad()
        else:
            self.inv_dyn_optimizer.step()
        
        self.inv_dyn_optimizer.zero_grad()
        return grad_norm

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def generate_sequences(self, prompts: DataProto):
        """
        Generate sequences using the inverse dynamics model.
        使用与 ActorRolloutRefWorker 相同的调用方式。
        
        Args:
            prompts: DataProto containing input_ids, attention_mask for generation.
            
        Returns:
            DataProto with generated sequences.
        """
        # Support all hardwares
        prompts = prompts.to(get_torch_device().current_device())
        
        # 添加 token id 到 meta_info
        meta_info = {
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        prompts.meta_info.update(meta_info)
        
        # 使用 rollout_sharding_manager 管理模型状态
        with self.rollout_sharding_manager:
            log_gpu_memory_usage("After entering inverse dynamics rollout sharding manager", logger=logger)
            
            prompts = self.rollout_sharding_manager.preprocess_data(prompts)
            output = self.rollout.generate_sequences(prompts=prompts)
            
            log_gpu_memory_usage("After inverse dynamics rollout generation", logger=logger)
            
            output = self.rollout_sharding_manager.postprocess_data(output)
        
        output = output.to("cpu")
        
        # clear cache
        get_torch_device().empty_cache()
        return output

# ================================= Async related workers =================================
class AsyncActorRolloutRefWorker(ActorRolloutRefWorker):
    def _build_rollout(self, trust_remote_code=False):
        rollout, rollout_sharding_manager = super()._build_rollout(trust_remote_code)

        # NOTE: rollout is not actually initialized here, it's deferred
        # to be initialized by AsyncvLLMServer.

        self.vllm_tp_size = self.config.rollout.tensor_model_parallel_size
        self.vllm_dp_rank = int(os.environ["RANK"]) // self.vllm_tp_size
        self.vllm_tp_rank = int(os.environ["RANK"]) % self.vllm_tp_size

        # used for sleep/wake_up
        rollout.sharding_manager = rollout_sharding_manager

        return rollout, rollout_sharding_manager

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def generate_sequences(self, prompts: DataProto):
        raise NotImplementedError("AsyncActorRolloutRefWorker does not support generate_sequences")

    @register(dispatch_mode=Dispatch.DIRECT_ROLLOUT_METHOD)
    def execute_method(self, method: Union[str, bytes], *args, **kwargs):
        """Called by ExternalRayDistributedExecutor collective_rpc."""
        if self.vllm_tp_rank == 0 and method != "execute_model":
            print(f"[DP={self.vllm_dp_rank},TP={self.vllm_tp_rank}] execute_method: {method if isinstance(method, str) else 'Callable'}")
        return self.rollout.execute_method(method, *args, **kwargs)

    @register(dispatch_mode=Dispatch.DIRECT_ROLLOUT_METHOD)
    def resume(self):
        return self.rollout.resume()

    @register(dispatch_mode=Dispatch.DIRECT_ROLLOUT_METHOD)
    def offload(self):
        return self.rollout.offload()