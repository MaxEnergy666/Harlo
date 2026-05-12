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

import inspect
import logging
import os
import time
from collections import OrderedDict
from typing import List

import torch
from peft import PeftModel
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp.api import FullStateDictConfig, ShardedStateDictConfig, StateDictType
from torch.distributed.fsdp.fully_sharded_data_parallel import FullyShardedDataParallel as FSDP

try:
    # for torch 2.5+
    from torch.distributed.tensor import DTensor
except ImportError:
    from torch.distributed._tensor import DTensor

from dataclasses import asdict

from verl import DataProto
from verl.protocol import all_gather_data_proto
from verl.third_party.vllm import LLM, vllm_version
from verl.third_party.vllm import parallel_state as vllm_ps
from verl.utils.debug import GPUMemoryLogger, log_gpu_memory_usage
from verl.utils.device import get_torch_device
from verl.utils.fsdp_utils import fsdp_version, layered_summon_lora_params, load_fsdp_model_to_gpu, offload_fsdp_model_to_cpu
from verl.utils.torch_functional import check_cuda_is_available
from verl.utils.vllm_utils import TensorLoRARequest, VLLMHijack, is_version_ge, patch_vllm_moe_model_weight_loader

from .base import BaseShardingManager

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))



class FSDPVLLMShardingManager(BaseShardingManager):
    @check_cuda_is_available()
    def __init__(
        self,
        module: FSDP,
        inference_engine: LLM,
        model_config,
        full_params: bool = False,
        device_mesh: DeviceMesh = None,
        offload_param: bool = False,
        load_format: str = 'dummy_hf',
        layered_summon: bool = True,
        lora_ids: dict = None,
        pin_lora: bool = False,
    ):
        self.module = module
        # For AsyncLLM, inference_engine and model_runner are defer intialized in vLLMAsyncRollout.load_model
        self.inference_engine = inference_engine
        # self.model_runner = inference_engine.llm_engine.model_executor.driver_worker.worker.model_runner if inference_engine else None

        if "vllm_v_0_6_3" in str(type(self.inference_engine)) or "vllm_v_0_5_4" in str(type(self.inference_engine)):
            # vLLM <= v0.6.3
            self.model_runner = self.inference_engine.llm_engine.model_executor.worker.model_runner if self.inference_engine else None
        else:
            # vLLM > v0.6.3
            self.model_runner = self.inference_engine.llm_engine.model_executor.driver_worker.worker.model_runner if self.inference_engine else None

        self.model_config = model_config
        self.device_mesh = device_mesh
        self.offload_param = offload_param
        self.load_format = load_format
        self.layered_summon = layered_summon
        self.active_adapter = "actor"
        default_lora_ids = {"actor": 1, "inverse": 2}
        self.lora_ids = default_lora_ids if lora_ids is None else {**default_lora_ids, **lora_ids}
        self.pin_lora = pin_lora

        # Full params
        self.full_params = full_params
        if full_params and fsdp_version(self.module) == 1:
            FSDP.set_state_dict_type(self.module, state_dict_type=StateDictType.FULL_STATE_DICT, state_dict_config=FullStateDictConfig())
        elif fsdp_version(self.module) == 1:
            FSDP.set_state_dict_type(
                self.module,
                state_dict_type=StateDictType.SHARDED_STATE_DICT,
                state_dict_config=ShardedStateDictConfig(),
            )

        self.tp_size = self.device_mesh["infer_tp"].size()
        self.tp_rank = self.device_mesh["infer_tp"].get_local_rank()

        # Note that torch_random_states may be different on each dp rank
        self.torch_random_states = get_torch_device().get_rng_state()
        # get a random rng states
        if self.device_mesh is not None:
            gen_dp_rank = self.device_mesh["dp"].get_local_rank()
            get_torch_device().manual_seed(gen_dp_rank + 1000)  # make sure all tp ranks have the same random states
            self.gen_random_states = get_torch_device().get_rng_state()
            get_torch_device().set_rng_state(self.torch_random_states)
        else:
            self.gen_random_states = None

        self.base_sync_done: bool = 'dummy' not in load_format
        if is_version_ge(pkg='vllm', minver='0.7.3'):
            VLLMHijack.hijack()

    def set_active_adapter(self, adapter_name: str):
        """Set active adapter name for the next vLLM weight sync."""
        if adapter_name is None:
            return
        self.active_adapter = adapter_name

    @GPUMemoryLogger(role="fsdp vllm sharding_manager", logger=logger)
    def __enter__(self):
    
        def __collect_lora_params(adapter_name: str)->OrderedDict:
            """
            collect lora params or full params if base model is not ready in vllm
            work with if isinstance(self.module._fsdp_wrapped_module, PeftModel)
            """
            from peft.utils.save_and_load import get_peft_model_state_dict

            lora_params = OrderedDict()
            if fsdp_version(self.module) > 0:
                if self.layered_summon:
                    if not self.base_sync_done:
                        raise ValueError("To use layered_summon, you must make sure base-model is preloaded in vllm, e.g. let rollout.load_format=safetensors")
                    lora_params = layered_summon_lora_params(self.module, adapter_name=adapter_name)
                else:
                    # 当 base_sync_done=True 时，使用 layered_summon_lora_params 来避免 FSDP 上下文冲突
                    # 直接调用 get_peft_model_state_dict 会导致嵌套上下文冲突
                    if self.base_sync_done:
                        lora_params = layered_summon_lora_params(self.module, adapter_name=adapter_name)
                    else:
                        model = self.module._fsdp_wrapped_module.base_model.model
                        orig_dev = 'cpu' if 'cpu' in next(model.parameters()).device.type else 'cuda'
                        model = model.to('cpu')
                        for name, param in model.state_dict().items():
                            if any(x in name for x in ['_flat_param', 'lora_']):
                                continue
                            name = name.replace("_fsdp_wrapped_module.","").replace(".base_layer","")
                            lora_params[name] = param.full_tensor().detach().cpu() if hasattr(param, 'full_tensor') else param.detach().cpu()
                        model = model.to(orig_dev)
                    torch.cuda.empty_cache()
            else:
                if self.base_sync_done:
                    lora_params = get_peft_model_state_dict(self.module._fsdp_wrapped_module, adapter_name=adapter_name)
                else:
                    model = self.module._fsdp_wrapped_module.base_model.model
                    orig_dev = 'cpu' if 'cpu' in next(model.parameters()).device.type else 'cuda'
                    model = model.to('cpu')
                    for name, param in model.state_dict().items():
                        if any(x in name for x in ['_flat_param', 'lora_']):
                            continue
                        name = name.replace("_fsdp_wrapped_module.","").replace(".base_layer","")
                        lora_params[name] = param.detach().cpu()
                    model = model.to(orig_dev)
            return lora_params

        # NOTE: Basically, we only need `get_torch_device().empty_cache()` before vllm wake_up and
        # after vllm sleep, since vllm has its own caching memory allocator CuMemAllocator.
        # Out of vllm scope, we should avoid empty cache to let pytorch using caching memory
        # to speed up memory allocations.
        #
        # pytorch: https://pytorch.org/docs/stable/notes/cuda.html#memory-management
        # vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/device_allocator/cumem.py#L103
        get_torch_device().empty_cache()

        log_gpu_memory_usage("Before state_dict() in sharding manager memory", logger=logger)
        if self.offload_param:
            load_fsdp_model_to_gpu(self.module)

        adapter_name = getattr(self, "active_adapter", "actor")
        peft_config = None
        lora_params_for_sync = None  # 用于在 base model 加载完成后同步 LoRA adapter
        if isinstance(self.module._fsdp_wrapped_module, PeftModel):
            # 获取 peft_config，即使 adapter 未激活也应该能获取到
            peft_config = self.module._fsdp_wrapped_module.peft_config.get(adapter_name, None)
            if peft_config is None:
                # 如果获取不到，记录警告并列出所有可用的 adapters
                available_adapters = list(self.module._fsdp_wrapped_module.peft_config.keys())
                logger.warning(f"Adapter '{adapter_name}' not found in peft_config. "
                             f"Available adapters: {available_adapters}. "
                             f"This may cause the adapter not to be synced to vLLM.")
            else:
                logger.info(f"Found peft_config for adapter '{adapter_name}': {type(peft_config)}")
            
            params = __collect_lora_params(adapter_name=adapter_name)
            
            # 如果 base_sync_done 为 False，params 包含的是 base model 参数
            # 我们需要单独收集 LoRA 参数，以便在 base model 加载完成后同步
            if not self.base_sync_done and peft_config is not None:
                from peft.utils.save_and_load import get_peft_model_state_dict
                if fsdp_version(self.module) > 0:
                    # 移除 FSDP.summon_full_params 上下文管理器，直接调用 get_peft_model_state_dict
                    # 这样可以避免嵌套上下文冲突（get_peft_model_state_dict 内部会调用 state_dict()）
                    lora_params_for_sync = get_peft_model_state_dict(self.module._fsdp_wrapped_module, adapter_name=adapter_name)
                    lora_params_for_sync = {name: param.full_tensor().detach().cpu() if hasattr(param, 'full_tensor') else param.detach().cpu() 
                                            for name, param in lora_params_for_sync.items()}
                    torch.cuda.empty_cache()
                else:
                    lora_params_for_sync = get_peft_model_state_dict(self.module._fsdp_wrapped_module, adapter_name=adapter_name)
                logger.info(f"Collected LoRA params for adapter '{adapter_name}' (will sync after base model is loaded): {len(lora_params_for_sync)} params")
        else:
            params = self.module.state_dict()
        log_gpu_memory_usage("After state_dict() in sharding manager memory", logger=logger)

        # Copy, not share memory
        load_format = "hf" if self.full_params else "dtensor"

        if vllm_version in (
            "0.5.4",
            "0.6.3",
        ):
            self.inference_engine.sync_model_weights(params, load_format=load_format)
            log_gpu_memory_usage("After sync model weights in sharding manager", logger=logger)
            del params
        else:
            if "tags" in inspect.signature(self.inference_engine.wake_up).parameters:
                self.inference_engine.wake_up(tags=["weights"])
            else:
                self.inference_engine.wake_up()

            # update model params
            self.update_params(params, peft_config=peft_config, adapter_name=adapter_name, lora_params_for_sync=lora_params_for_sync)
            log_gpu_memory_usage("After sync model weights in sharding manager", logger=logger)
            del params
            if self.offload_param:
                offload_fsdp_model_to_cpu(self.module)
            get_torch_device().empty_cache()

            if "tags" in inspect.signature(self.inference_engine.wake_up).parameters:
                self.inference_engine.wake_up(tags=["kv_cache"])

        log_gpu_memory_usage("After del state_dict and empty_cache in sharding manager", logger=logger)

        # important: need to manually set the random states of each tp to be identical.
        if self.device_mesh is not None:
            self.torch_random_states = get_torch_device().get_rng_state()
            get_torch_device().set_rng_state(self.gen_random_states)

    @GPUMemoryLogger(role="fsdp vllm sharding_manager", logger=logger)
    def __exit__(self, exc_type, exc_value, traceback):
        # TODO(ZSL): check this
        if vllm_version in (
            "0.5.4",
            "0.6.3",
        ):
            self.inference_engine.offload_model_weights()
        else:
            self.inference_engine.sleep(level=1)

        self.module.train()

        # add empty cache after each compute
        get_torch_device().empty_cache()

        # restore random states
        if self.device_mesh is not None:
            self.gen_random_states = get_torch_device().get_rng_state()
            get_torch_device().set_rng_state(self.torch_random_states)

    @GPUMemoryLogger(role="fsdp vllm sharding_manager", logger=logger)
    def preprocess_data(self, data: DataProto) -> DataProto:
        """All gather across tp group to make each rank has identical input."""
        if self.tp_size == 1:
            return data

        # TODO: Current impl doesn't consider FSDP with torch micro-dp
        if vllm_version in (
            "0.5.4",
            "0.6.3",
        ):
            group = vllm_ps.get_tensor_model_parallel_group()
        else:
            group = vllm_ps.get_tensor_model_parallel_group().device_group

        all_gather_data_proto(data=data, process_group=group)
        return data

    @GPUMemoryLogger(role="fsdp vllm sharding_manager", logger=logger)
    def postprocess_data(self, data: DataProto) -> DataProto:
        """Get chunk data of this tp rank since we do all gather in preprocess."""
        if self.tp_size == 1:
            return data

        return data.chunk(chunks=self.tp_size)[self.tp_rank]

    def update_params(self, updated_params, adapter_name: str = None, peft_config=None, lora_params_for_sync=None):
        model = self.model_runner.model
        adapter_name = adapter_name or getattr(self, "active_adapter", "actor")
        
        # 如果是 PeftModel 但没有提供 peft_config，尝试从模型中获取
        if peft_config is None and isinstance(self.module._fsdp_wrapped_module, PeftModel):
            peft_config = self.module._fsdp_wrapped_module.peft_config.get(adapter_name, None)
            if peft_config is not None:
                logger.info(f"Retrieved peft_config for adapter '{adapter_name}' in update_params")
            else:
                available_adapters = list(self.module._fsdp_wrapped_module.peft_config.keys())
                logger.warning(f"Could not retrieve peft_config for adapter '{adapter_name}' in update_params. "
                             f"Available adapters: {available_adapters}. "
                             f"Adapter will not be synced to vLLM via LoRA mechanism.")
        
        if peft_config:
            lora_int_id = self.lora_ids.get(adapter_name, 1)
            if self.base_sync_done:
                # base model 已同步，直接同步 LoRA adapter
                logger.info(f"Syncing LoRA adapter '{adapter_name}' (id={lora_int_id}) to vLLM. LoRA params count: {len(updated_params)}")
                if len(updated_params) == 0:
                    logger.warning(f"No LoRA parameters found for adapter '{adapter_name}'. This may indicate the adapter was not loaded correctly.")
                lora_reqest = TensorLoRARequest(
                    lora_name=str(adapter_name),
                    lora_int_id=lora_int_id,
                    lora_path="simon_lora_path",
                    peft_config=asdict(peft_config),
                    lora_tensors=updated_params,
                )
                # 先移除再添加，避免重复/过期缓存
                try:
                    self.inference_engine.llm_engine.remove_lora(lora_int_id)
                    logger.debug(f"Removed existing LoRA adapter {lora_int_id} from vLLM")
                except Exception as e:
                    logger.debug(f"No existing LoRA adapter {lora_int_id} to remove: {e}")
                try:
                    self.inference_engine.llm_engine.add_lora(lora_reqest)
                    logger.info(f"Successfully added LoRA adapter '{adapter_name}' (id={lora_int_id}) to vLLM with {len(updated_params)} parameters")
                except Exception as e:
                    logger.error(f"Failed to add LoRA adapter '{adapter_name}' (id={lora_int_id}) to vLLM: {e}")
                    import traceback
                    traceback.print_exc()
                    raise
                if self.pin_lora and hasattr(self.inference_engine.llm_engine, "pin_lora"):
                    try:
                        self.inference_engine.llm_engine.pin_lora(lora_int_id)
                        logger.debug(f"Pinned LoRA adapter {lora_int_id} in vLLM")
                    except Exception as e:
                        logger.warning(f"Failed to pin LoRA adapter {lora_int_id}: {e}")
                # 验证LoRA是否成功加载到vLLM
                existing_loras = list(self.inference_engine.llm_engine.list_loras())
                if lora_int_id in existing_loras:
                    logger.info(f"✓ Verified: LoRA adapter '{adapter_name}' (id={lora_int_id}) is now active in vLLM")
                else:
                    logger.warning(f"✗ Warning: LoRA adapter '{adapter_name}' (id={lora_int_id}) not found in vLLM after sync. Existing LoRAs: {existing_loras}")
                return
            else:
                # base model 还未同步，需要先处理参数名称
                def replace_lora_wrapper(k):
                    stacked_params = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
                    if any([k.endswith(f"{s}.weight") for s in stacked_params]):
                        return k.replace(".weight", ".base_layer.weight")
                    if any([k.endswith(f"{s}.bias") for s in stacked_params]):
                        return k.replace(".bias", ".base_layer.bias")
                    return k
                updated_params = {replace_lora_wrapper(k): v for k, v in updated_params.items()}
                # 保存 LoRA adapter 信息，在 base model 加载完成后同步
                # 使用传入的 lora_params_for_sync，如果没有则使用 updated_params（但 updated_params 此时是 base model 参数）
                lora_tensors = lora_params_for_sync if lora_params_for_sync is not None else {}
                if lora_params_for_sync is None:
                    logger.warning(f"lora_params_for_sync is None for adapter '{adapter_name}', will not be able to sync LoRA adapter after base model is loaded")
                self._pending_lora_sync = {
                    'adapter_name': adapter_name,
                    'lora_int_id': lora_int_id,
                    'peft_config': peft_config,
                    'lora_tensors': lora_tensors
                }
                logger.info(f"Base model not synced yet, saved LoRA adapter '{adapter_name}' (id={lora_int_id}) for sync after base model is loaded (params: {len(lora_tensors)})")

        patch_vllm_moe_model_weight_loader(model)
        device = get_torch_device().current_device()  # used when fsdp2 set cpu_offload_policy
        loaded_params = model.load_weights(((name, param.to(device, non_blocking=True).full_tensor() if isinstance(param, DTensor) else param) for name, param in updated_params.items()))

        was_base_sync_done = self.base_sync_done
        self.base_sync_done = True
        
        # 如果这是第一次同步 base model，并且有待同步的 LoRA adapter，现在同步它
        if not was_base_sync_done and hasattr(self, '_pending_lora_sync'):
            pending = self._pending_lora_sync
            logger.info(f"Base model loaded, now syncing pending LoRA adapter '{pending['adapter_name']}' (id={pending['lora_int_id']})")
            lora_reqest = TensorLoRARequest(
                lora_name=str(pending['adapter_name']),
                lora_int_id=pending['lora_int_id'],
                lora_path="simon_lora_path",
                peft_config=asdict(pending['peft_config']),
                lora_tensors=pending['lora_tensors'],
            )
            try:
                self.inference_engine.llm_engine.remove_lora(pending['lora_int_id'])
            except Exception:
                pass
            self.inference_engine.llm_engine.add_lora(lora_reqest)
            if self.pin_lora and hasattr(self.inference_engine.llm_engine, "pin_lora"):
                try:
                    self.inference_engine.llm_engine.pin_lora(pending['lora_int_id'])
                except Exception:
                    pass
            logger.info(f"vLLM load weights for adapter={pending['adapter_name']}, lora_id={pending['lora_int_id']}, loaded_params: {len(pending['lora_tensors'])}")
            delattr(self, '_pending_lora_sync')
        
        logger.info(f"vLLM load weights, loaded_params: {len(loaded_params) if loaded_params else -1}")
