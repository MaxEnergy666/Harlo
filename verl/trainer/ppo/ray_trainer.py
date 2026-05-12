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
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import json
import os
import pickle
import random
import uuid
from collections import defaultdict

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from pprint import pprint
from typing import Any, Dict, List, Optional, Type

import numpy as np
from agent_system.environments.prompts.alfworld import INVERSE_DYNAMICS_TEMPLATE
from agent_system.environments.prompts.babyai import INVERSE_DYNAMICS_PROMPT as BABYAI_INVERSE_DYNAMICS_PROMPT
from agent_system.environments.prompts.webshop import WEBSHOP_INVERSE_DYNAMICS_TEMPLATE
import ray
import torch
from codetiming import Timer
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.base import Worker
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    process_validation_metrics,
)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path
from verl.utils.metric import (
    reduce_metrics,
)
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.torch_functional import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger
from verl.workers.rollout.async_server import AsyncLLMServerManager
from gigpo import core_gigpo

from agent_system.multi_turn_rollout import TrajectoryCollector, adjust_batch
from agent_system.multi_turn_rollout.logger_utils import setup_level_logger
from cold_start.collect_alfworld_trajectories import collect_alfworld_trajectories
import logging

WorkerType = Type[Worker]


class Role(Enum):
    """
    To create more roles dynamically, you can subclass Role and add new members
    """

    Actor = 0
    Rollout = 1
    ActorRollout = 2
    Critic = 3
    RefPolicy = 4
    RewardModel = 5
    ActorRolloutRef = 6
    InverseDynamics = 7  # 仅在 use_separate_model=True 时使用


class AdvantageEstimator(str, Enum):
    """
    Using an enumeration class to avoid spelling errors in adv_estimator
    """

    GAE = "gae"
    GRPO = "grpo"
    REINFORCE_PLUS_PLUS = "reinforce_plus_plus"
    REINFORCE_PLUS_PLUS_BASELINE = "reinforce_plus_plus_baseline"
    REMAX = "remax"
    RLOO = "rloo"
    GRPO_PASSK = "grpo_passk"
    GiGPO = 'gigpo'


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    """

    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, we recommend using max_colocate_count=1 that merge all WorkerGroups into one.
            # For Megatron backend, we recommend using max_colocate_count>1
            # that can utilize different WorkerGroup for differnt models
            resource_pool = RayResourcePool(process_on_nodes=process_on_nodes, use_gpu=True, max_colocate_count=1, name_prefix=resource_pool_name)
            self.resource_pool_dict[resource_pool_name] = resource_pool

        self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker_cls"""
        return self.resource_pool_dict[self.mapping[role]]

    def get_n_gpus(self) -> int:
        """Get the number of gpus in this cluster."""
        return sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])

    def _check_resource_available(self):
        """Check if the resource pool can be satisfied in this ray cluster."""
        node_available_resources = ray.state.available_resources_per_node()
        node_available_gpus = {node: node_info.get("GPU", 0) if "GPU" in node_info else node_info.get("NPU", 0) for node, node_info in node_available_resources.items()}

        # check total required gpus can be satisfied
        total_available_gpus = sum(node_available_gpus.values())
        total_required_gpus = sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])
        if total_available_gpus < total_required_gpus:
            raise ValueError(f"Total available GPUs {total_available_gpus} is less than total desired GPUs {total_required_gpus}")

        # check each resource pool can be satisfied, O(#resource_pools * #nodes)
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            num_gpus, num_nodes = process_on_nodes[0], len(process_on_nodes)
            for node, available_gpus in node_available_gpus.items():
                if available_gpus >= num_gpus:
                    node_available_gpus[node] -= num_gpus
                    num_nodes -= 1
                    if num_nodes == 0:
                        break
            if num_nodes > 0:
                raise ValueError(f"Resource pool {resource_pool_name}: {num_gpus}*{num_nodes}" + "cannot be satisfied in this ray cluster")


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty="kl", multi_turn=False):
    """Apply KL penalty to the token-level rewards.

    This function computes the KL divergence between the reference policy and current policy,
    then applies a penalty to the token-level rewards based on this divergence.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        kl_ctrl (core_algos.AdaptiveKLController): Controller for adaptive KL penalty.
        kl_penalty (str, optional): Type of KL penalty to apply. Defaults to "kl".
        multi_turn (bool, optional): Whether the data is from a multi-turn conversation. Defaults to False.

    Returns:
        tuple: A tuple containing:
            - The updated data with token-level rewards adjusted by KL penalty
            - A dictionary of metrics related to the KL penalty
    """
    responses = data.batch["responses"]
    response_length = responses.size(1)
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]

    if multi_turn:
        loss_mask = data.batch["loss_mask"]
        response_mask = loss_mask[:, -response_length:]
    else:
        attention_mask = data.batch["attention_mask"]
        response_mask = attention_mask[:, -response_length:]

    # compute kl between ref_policy and current policy
    # When apply_kl_penalty, algorithm.use_kl_in_reward=True, so the reference model has been enabled.
    kld = core_algos.kl_penalty(data.batch["old_log_probs"], data.batch["ref_log_prob"], kl_penalty=kl_penalty)  # (batch_size, response_length)
    kld = kld * response_mask
    beta = kl_ctrl.value

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}

    return data, metrics

def apply_invalid_action_penalty(data: DataProto, invalid_action_penalty_coef=float):
    reward_tensor = data.batch['token_level_scores']
    if 'step_rewards' in data.batch.keys():
        step_rewards = data.batch['step_rewards']
    for i in range(len(data)):
        data_item = data[i]  # DataProtoItem

        prompt_ids = data_item.batch['prompts']

        prompt_length = prompt_ids.shape[-1]

        valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()

        action_valids = data_item.non_tensor_batch['is_action_valid'].astype(np.float32)
        action_invalids = torch.tensor(1 - action_valids, dtype=torch.float32, device=prompt_ids.device).squeeze(0)
        # invalid action penalty
        # assert reward_tensor[i, valid_response_length - 1] != 0.0, f'i={i}'
        reward_tensor[i, valid_response_length - 1] -= invalid_action_penalty_coef * action_invalids

        if 'step_rewards' in data.batch.keys():
            step_rewards[i] -= invalid_action_penalty_coef * action_invalids
    
    valid_action_ratio = np.mean(data.non_tensor_batch['is_action_valid'].astype(np.float32)).item()
    metrics = {'episode/valid_action_ratio': valid_action_ratio}
    return data, metrics

def compute_response_mask(data: DataProto):
    """Compute the attention mask for the response part of the sequence.

    This function extracts the portion of the attention mask that corresponds to the model's response,
    which is used for masking computations that should only apply to response tokens.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.

    Returns:
        torch.Tensor: The attention mask for the response tokens.
    """
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]


def compute_advantage(data: DataProto, adv_estimator, gamma=1.0, lam=1.0, num_repeat=1, multi_turn=False, norm_adv_by_std_in_grpo=True, step_advantage_w=1.0, gigpo_mode="mean_std_norm", gigpo_enable_similarity=False, gigpo_similarity_thresh=0.95, gigpo_format_reward_weight=0.1, gigpo_prediction_reward_weight=0.2, **kwargs):
    """Compute advantage estimates for policy optimization.

    This function computes advantage estimates using various estimators like GAE, GRPO, REINFORCE++, etc.
    The advantage estimates are used to guide policy optimization in RL algorithms.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        adv_estimator: The advantage estimator to use (e.g., GAE, GRPO, REINFORCE++).
        gamma (float, optional): Discount factor for future rewards. Defaults to 1.0.
        lam (float, optional): Lambda parameter for GAE. Defaults to 1.0.
        num_repeat (int, optional): Number of times to repeat the computation. Defaults to 1.
        multi_turn (bool, optional): Whether the data is from a multi-turn conversation. Defaults to False.
        norm_adv_by_std_in_grpo (bool, optional): Whether to normalize advantages by standard deviation in GRPO. Defaults to True.

    Returns:
        DataProto: The updated data with computed advantages and returns.
    """
    # Back-compatible with trainers that do not compute response mask in fit
    if "response_mask" not in data.batch:
        data.batch["response_mask"] = compute_response_mask(data)
    # prepare response group
    # TODO: add other ways to estimate advantages

    env_name=kwargs.get("env_name", "alfworld")

    if adv_estimator == AdvantageEstimator.GAE:
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        if kwargs.get("use_pf_ppo", False):
            data = core_algos.compute_pf_ppo_reweight_data(
                data,
                kwargs.get("pf_ppo_reweight_method", "pow"),
                kwargs.get("pf_ppo_weight_pow", 2.0),
            )
    elif adv_estimator == AdvantageEstimator.GRPO:
        # TODO: test on more adv estimator type
        grpo_calculation_mask = data.batch["response_mask"]
        if multi_turn:
            # If multi-turn, replace the mask with the relevant part of loss_mask
            response_length = grpo_calculation_mask.size(1)  # Get length from the initial response mask
            grpo_calculation_mask = data.batch["loss_mask"][:, -response_length:]  # This mask is the one intended for GRPO
        # Call compute_grpo_outcome_advantage with parameters matching its definition
        advantages, returns = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            traj_index=data.non_tensor_batch['traj_uid'],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        
        # 如果存在逆动力学权重，将其乘到优势上，形成加权优势
        if "inv_dyn_step_weight" in data.non_tensor_batch and kwargs.get("use_inverse_weight", False):
            inv_dyn_weight = data.non_tensor_batch["inv_dyn_step_weight"]
            # 转换为 tensor 并移到 advantages 的设备上
            weight_tensor = torch.as_tensor(inv_dyn_weight, dtype=torch.float32, device=advantages.device)
            # reshape 为 (batch_size, 1) 以便广播到 (batch_size, response_length)
            weight_tensor = weight_tensor.unsqueeze(1)
            # 将权重乘到优势上
            advantages = advantages * weight_tensor
        
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.GRPO_PASSK:
        advantages, returns = core_algos.compute_grpo_passk_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            traj_index=data.non_tensor_batch['traj_uid'],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE:
        advantages, returns = core_algos.compute_reinforce_plus_plus_baseline_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            traj_index=data.non_tensor_batch['traj_uid'],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS:
        advantages, returns = core_algos.compute_reinforce_plus_plus_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REMAX:
        advantages, returns = core_algos.compute_remax_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            reward_baselines=data.batch["reward_baselines"],
            response_mask=data.batch["response_mask"],
        )

        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.RLOO:
        advantages, returns = core_algos.compute_rloo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            traj_index=data.non_tensor_batch['traj_uid'],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.GiGPO:
        # 获取额外的奖励数据（如果存在）
        format_reward_flags = data.non_tensor_batch.get('format_reward_flags', None)
        prediction_rewards = data.non_tensor_batch.get('prediction_rewards', None)
        task_progress_rewards = data.non_tensor_batch.get('task_progress_rewards', None)
        current_states = data.non_tensor_batch.get('current_state', None)
        curent_state_anchor = None
        print(f"[adv] 环境名 env_name={env_name}")
        if "alfworld" in env_name and current_states is not None:
            curent_state_anchor = np.array([json.dumps({
                        "current_position": current_states[i].get('current_position', {}),
                        "item_in_hand": current_states[i].get('item_in_hand', {})
                    })  for i in range(len(current_states))], dtype=object)
        elif "babyai" in env_name and current_states is not None:
            curent_state_anchor = np.array([json.dumps({
                        "agent_state": current_states[i].get('agent_state', {}),
                        "front_cell": current_states[i].get('front_cell', {})
                    })  for i in range(len(current_states))], dtype=object)
        elif "webshop" in env_name and current_states is not None:
            # Webshop 的 current_state 是 dict（由 rollout_loop 写入），这里直接序列化用于 step-level grouping
            # 去掉 query 字段以避免过度分片，query 只是用户搜索词不影响状态转移
            curent_state_anchor = np.array(
                [
                    json.dumps(
                        {k: v for k, v in current_states[i].items() if k != 'query'},
                        ensure_ascii=False
                    )
                    if isinstance(current_states[i], dict)
                    else str(current_states[i])
                    for i in range(len(current_states))
                ],
                dtype=object,
            )

        advantages, returns, additional_advantages, step_group_uids, step_advantages = core_gigpo.compute_gigpo_outcome_advantage(
            token_level_rewards=data.batch['token_level_rewards'], # for episode group reward computing
            step_rewards=data.batch['step_rewards'], # for step group reward computing
            response_mask=data.batch['response_mask'],
            anchor_obs=data.non_tensor_batch['anchor_obs'],
            index=data.non_tensor_batch['uid'],
            traj_index=data.non_tensor_batch['traj_uid'],
            step_advantage_w=step_advantage_w,
            mode=gigpo_mode,
            enable_similarity=gigpo_enable_similarity,
            similarity_thresh=gigpo_similarity_thresh,
            format_reward_flags=format_reward_flags,
            prediction_rewards=prediction_rewards,
            task_progress_rewards=task_progress_rewards,
            curent_state_anchor=curent_state_anchor,
            additional_reward_w=1.0,  # 可以后续从配置中读取
            format_reward_weight=gigpo_format_reward_weight,
            prediction_reward_weight=gigpo_prediction_reward_weight,
            )
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns
        data.batch['additional_advantages'] = additional_advantages
        data.batch['step_advantages'] = step_advantages  # 存储 step_advantages 以便导出到 Excel
        # 存储 step_group_uids 到 non_tensor_batch 中，以便后续导出到 Excel
        data.non_tensor_batch['step_group_uids'] = step_group_uids
    else:
        raise NotImplementedError
    return data


@contextmanager
def _timer(name: str, timing_raw: Dict[str, float]):
    """Context manager for timing code execution.

    This utility function measures the execution time of code within its context
    and accumulates the timing information in the provided dictionary.

    Args:
        name (str): The name/identifier for this timing measurement.
        timing_raw (Dict[str, float]): Dictionary to store timing information.

    Yields:
        None: This is a context manager that yields control back to the code block.
    """
    with Timer(name=name, logger=None) as timer:
        yield
    if name not in timing_raw:
        timing_raw[name] = 0
    timing_raw[name] += timer.last


class RayPPOTrainer:
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
        processor=None,
        reward_fn=None,
        val_reward_fn=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
        device_name="cuda",
        traj_collector: TrajectoryCollector = None,
        envs=None,
        val_envs=None,
    ):
        """Initialize distributed PPO trainer with Ray backend."""

        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn
        self.envs = envs
        self.val_envs = val_envs
        self.traj_collector = traj_collector

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Currently, only support hybrid engine"

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping, f"{role_worker_mapping.keys()=}"

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = Role.RefPolicy in role_worker_mapping
        self.use_rm = Role.RewardModel in role_worker_mapping
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name
        self.validation_generations_logger = ValidationGenerationsLogger()

        # 初始化日志记录器
        log_dir = './logs'
        console_level = logging.INFO
        enable_console = True
        
        # 尝试从config中获取日志配置
        if hasattr(config, 'log'):
            log_config = config.log
            if hasattr(log_config, 'dir'):
                log_dir = log_config.dir
            if hasattr(log_config, 'console_level'):
                console_level_str = str(log_config.console_level).upper()
                console_level = getattr(logging, console_level_str, logging.INFO)
            if hasattr(log_config, 'enable_console'):
                enable_console = bool(log_config.enable_console)
        elif hasattr(config, '__dict__'):
            log_dict = config.__dict__.get('log', {})
            if isinstance(log_dict, dict):
                log_dir = log_dict.get('dir', './logs')
                console_level_str = str(log_dict.get('console_level', 'INFO')).upper()
                console_level = getattr(logging, console_level_str, logging.INFO)
                enable_console = log_dict.get('enable_console', True)
        
        self.logger = setup_level_logger(
            logger_name='RayPPOTrainer',
            log_dir=log_dir,
            console_level=console_level,
            enable_console=enable_console
        )

        # if ref_in_actor is True, the reference policy will be actor without lora applied
        self.ref_in_actor = config.actor_rollout_ref.model.get('lora_rank', 0) > 0

        # state prediction enable flag
        self.state_prediction_enable = config.algorithm.get("state_prediction_enable", False)

        # define in-reward KL control
        # kl loss control currently not suppoorted
        if config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(config.algorithm.kl_ctrl)

        # use inverse dynamics flag
        self.use_inverse_dynamics = config.algorithm.get("use_inverse_dynamics", False)
        inverse_dynamics_config = config.get("inverse_dynamics", {})
        self.use_separate_inverse_dynamics = inverse_dynamics_config.get("use_separate_model", False)
        self.use_constrained_decoding = inverse_dynamics_config.get("use_constrained_decoding", False)
        self.use_inverse_weight = inverse_dynamics_config.get("use_inverse_weight", False)
        self.use_cold_start = inverse_dynamics_config.get("use_cold_start", False)

        # SFT训练配置（用于逆动力学模型阶段性更新）
        sft_config = config.algorithm.get("sft", {})
        self.sft_enable = sft_config.get("enable", True)
        self.sft_update_freq = sft_config.get("update_freq", 1)
        self.sft_mini_batch_size = sft_config.get("mini_batch_size", 64)
        self.sft_micro_batch_size = sft_config.get("micro_batch_size", 8)
        self.sft_num_epochs = sft_config.get("num_epochs", 1)
        self.sft_data_cache_path = sft_config.get("data_cache_path", None)
        self.sft_reset_after_update = sft_config.get("reset_after_update", False)
        # SFT buffer 配置
        self.sft_buffer_max_size = sft_config.get("buffer_max_size", 100000)  # buffer 最大容量
        self.sft_buffer_sample_size = sft_config.get("buffer_sample_size", 1000)  # 每次SFT更新时从buffer中采样的数量
        self.sft_buffer_eviction_policy = sft_config.get("buffer_eviction_policy", "random")  # buffer 淘汰策略: "fifo" 或 "random"
        self.logger.info(f"[SFT] SFT buffer eviction policy: {self.sft_buffer_eviction_policy}")
        # SFT 验证配置
        self.sft_val_split_ratio = sft_config.get("val_split_ratio", 0.2)  # 验证集比例，默认20%
        self.logger.info(f"[SFT] SFT validation split ratio: {self.sft_val_split_ratio}")
        # 初始化 SFT buffer（存储轨迹数据字典列表）
        self.sft_buffer = []
        
        # 调试配置（用于跳过耗时的轨迹收集）
        debug_config = config.algorithm.get("debug", {})
        self.debug_gen_batch_cache_enable = debug_config.get("gen_batch_cache_enable", False)
        self.debug_gen_batch_cache_path = debug_config.get("gen_batch_cache_path", None) or "/root/autodl-tmp/liuxc/Verl-agent-Reverse/data-generation/gen_batch.pkl"
        # 阶段性导出 gen_batch_output 到 Excel 的频率（<=0 表示关闭）
        _excel_freq = debug_config.get("export_gen_batch_excel_freq", 15)
        try:
            self.debug_export_gen_batch_excel_freq = int(_excel_freq) if _excel_freq is not None else 0
        except Exception:
            # 兜底：配置不合法时使用默认值 15
            self.debug_export_gen_batch_excel_freq = 15
        
        # 如果复用Actor，则通过Actor访问；如果独立，则通过独立Worker访问
        if self.use_inverse_dynamics:
            if self.use_separate_inverse_dynamics:
                self.use_inverse_dynamics_worker = Role.InverseDynamics in role_worker_mapping
            else:
                # 复用Actor，检查Actor是否支持逆动力学
                self.use_inverse_dynamics_worker = False
                # 逆动力学功能将通过actor_rollout_wg访问
        else:
            self.use_inverse_dynamics_worker = False

        if self.config.algorithm.adv_estimator == AdvantageEstimator.GAE:
            self.use_critic = True
        elif self.config.algorithm.adv_estimator in [
            AdvantageEstimator.GRPO,
            AdvantageEstimator.GRPO_PASSK,
            AdvantageEstimator.REINFORCE_PLUS_PLUS,
            AdvantageEstimator.REMAX,
            AdvantageEstimator.RLOO,
            AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE,
            AdvantageEstimator.GiGPO
        ]:
            self.use_critic = False
        else:
            raise NotImplementedError

        self._validate_config()
        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

    def _validate_config(self):
        config = self.config
        # number of GPUs total
        n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes

        # 1. Check total batch size for data correctness
        real_train_batch_size = config.data.train_batch_size * config.actor_rollout_ref.rollout.n
        assert real_train_batch_size % n_gpus == 0, f"real_train_batch_size ({real_train_batch_size}) must be divisible by total n_gpus ({n_gpus})."

        # A helper function to check "micro_batch_size" vs "micro_batch_size_per_gpu"
        # We throw an error if the user sets both. The new convention is "..._micro_batch_size_per_gpu".
        def check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
            settings = {
                "actor_rollout_ref.actor": "micro_batch_size",
                "critic": "micro_batch_size",
                "reward_model": "micro_batch_size",
                "actor_rollout_ref.ref": "log_prob_micro_batch_size",
                "actor_rollout_ref.rollout": "log_prob_micro_batch_size",
            }

            if name in settings:
                param = settings[name]
                param_per_gpu = f"{param}_per_gpu"

                if mbs is None and mbs_per_gpu is None:
                    raise ValueError(f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param_per_gpu}'.")

                if mbs is not None and mbs_per_gpu is not None:
                    raise ValueError(f"[{name}] You have set both '{name}.{param}' AND '{name}.{param_per_gpu}'. Please remove '{name}.{param}' because only '*_{param_per_gpu}'" + "is supported (the former is deprecated).")

        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            # actor: ppo_micro_batch_size vs. ppo_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.actor.ppo_micro_batch_size,
                config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu,
                "actor_rollout_ref.actor",
            )

            if self.use_reference_policy:
                # reference: log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
                check_mutually_exclusive(
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size,
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu,
                    "actor_rollout_ref.ref",
                )

            #  The rollout section also has log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size,
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu,
                "actor_rollout_ref.rollout",
            )

        if self.use_critic and not config.critic.use_dynamic_bsz:
            # Check for critic micro-batch size conflicts
            check_mutually_exclusive(config.critic.ppo_micro_batch_size, config.critic.ppo_micro_batch_size_per_gpu, "critic")

        # Check for reward model micro-batch size conflicts
        if config.reward_model.enable and not config.reward_model.use_dynamic_bsz:
            check_mutually_exclusive(config.reward_model.micro_batch_size, config.reward_model.micro_batch_size_per_gpu, "reward_model")

        # Actor
        # check if train_batch_size is larger than ppo_mini_batch_size
        # if NOT dynamic_bsz, we must ensure:
        #    ppo_mini_batch_size is divisible by ppo_micro_batch_size
        #    ppo_micro_batch_size * sequence_parallel_size >= n_gpus
        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            # assert config.data.train_batch_size >= config.actor_rollout_ref.actor.ppo_mini_batch_size
            sp_size = config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1)
            if config.actor_rollout_ref.actor.ppo_micro_batch_size is not None:
                assert config.actor_rollout_ref.actor.ppo_mini_batch_size % config.actor_rollout_ref.actor.ppo_micro_batch_size == 0
                assert config.actor_rollout_ref.actor.ppo_micro_batch_size * sp_size >= n_gpus

        assert config.actor_rollout_ref.actor.loss_agg_mode in [
            "token-mean",
            "seq-mean-token-sum",
            "seq-mean-token-mean",
            "seq-mean-token-sum-norm",
        ], f"Invalid loss_agg_mode: {config.actor_rollout_ref.actor.loss_agg_mode}"

        if config.algorithm.use_kl_in_reward and config.actor_rollout_ref.actor.use_kl_loss:
            self.logger.warning("You have both enabled in-reward kl and kl loss.")

        # critic
        if self.use_critic and not config.critic.use_dynamic_bsz:
            # assert config.data.train_batch_size >= config.critic.ppo_mini_batch_size
            sp_size = config.critic.get("ulysses_sequence_parallel_size", 1)
            if config.critic.ppo_micro_batch_size is not None:
                assert config.critic.ppo_mini_batch_size % config.critic.ppo_micro_batch_size == 0
                assert config.critic.ppo_micro_batch_size * sp_size >= n_gpus

        # Check if use_remove_padding is enabled when using sequence parallelism for fsdp
        if config.actor_rollout_ref.actor.strategy == "fsdp" and (config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1) > 1 or config.actor_rollout_ref.ref.get("ulysses_sequence_parallel_size", 1) > 1):
            assert config.actor_rollout_ref.model.use_remove_padding, "When using sequence parallelism for actor/ref policy, you must enable `use_remove_padding`."

        if self.use_critic and config.critic.strategy == "fsdp":
            if config.critic.get("ulysses_sequence_parallel_size", 1) > 1:
                assert config.critic.model.use_remove_padding, "When using sequence parallelism for critic, you must enable `use_remove_padding`."

        if config.data.get("val_batch_size", None) is not None:
            self.logger.warning("val_batch_size is deprecated. Validation datasets are sent to inference engines as a whole batch, which will schedule the memory themselves.")

        # check eval config
        if config.actor_rollout_ref.rollout.val_kwargs.do_sample:
            assert config.actor_rollout_ref.rollout.temperature > 0, "validation gen temperature should be greater than 0 when enabling do_sample"

        # check multi_turn with tool config
        if config.actor_rollout_ref.rollout.multi_turn.enable:
            assert config.actor_rollout_ref.rollout.multi_turn.tool_config_path is not None, "tool_config_path must be set when enabling multi_turn with tool, due to no role-playing support"
            assert config.algorithm.adv_estimator in [AdvantageEstimator.GRPO], "only GRPO is tested for multi-turn with tool"

        self.logger.info("[validate_config] All configuration checks passed successfully!")

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler):
        """
        Creates the train and validation dataloaders.
        """
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

        if train_dataset is None:
            train_dataset = create_rl_dataset(self.config.data.train_files, self.config.data, self.tokenizer, self.processor)
        if val_dataset is None:
            val_dataset = create_rl_dataset(self.config.data.val_files, self.config.data, self.tokenizer, self.processor)
        self.train_dataset, self.val_dataset = train_dataset, val_dataset

        if train_sampler is None:
            train_sampler = create_rl_sampler(self.config.data, self.train_dataset)
        if collate_fn is None:
            from verl.utils.dataset.rl_dataset import collate_fn as default_collate_fn

            collate_fn = default_collate_fn

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=self.config.data.get("dataloader_num_workers", 8),
            drop_last=True,
            collate_fn=collate_fn,
            sampler=train_sampler,
        )

        val_batch_size = self.config.data.val_batch_size  # Prefer config value if set
        if val_batch_size is None:
            val_batch_size = len(self.val_dataset)

        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=self.config.data.get("dataloader_num_workers", 8),
            shuffle=False,
            drop_last=False,
            collate_fn=collate_fn,
        )

        assert len(self.train_dataloader) >= 1, "Train dataloader is empty!"
        assert len(self.val_dataloader) >= 1, "Validation dataloader is empty!"

        self.logger.info(f"Size of train dataloader: {len(self.train_dataloader)}, Size of val dataloader: {len(self.val_dataloader)}")

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        self.logger.info(f"Total training steps: {self.total_training_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = total_training_steps
        except Exception as e:
            self.logger.warning(f"Could not set total_training_steps in config. Structure missing? Error: {e}")

    def _dump_generations(self, inputs, outputs, scores, reward_extra_infos_dict, dump_path):
        """Dump rollout/validation samples as JSONL."""
        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"{self.global_steps}.jsonl")

        n = len(inputs)
        base_data = {
            "input": inputs,
            "output": outputs,
            "score": scores,
            "step": [self.global_steps] * n,
        }

        for k, v in reward_extra_infos_dict.items():
            if len(v) == n:
                base_data[k] = v

        with open(filename, "w") as f:
            for i in range(n):
                entry = {k: v[i] for k, v in base_data.items()}
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        self.logger.info(f"Dumped generations to {filename}")

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""

        generations_to_log = self.config.trainer.log_val_generations

        if generations_to_log == 0:
            return

        import numpy as np

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Log to each configured logger
        self.validation_generations_logger.log(self.config.trainer.logger, samples, self.global_steps)

    def _validate(self):
        reward_tensor_lst = []
        data_source_lst = []
        tool_calling_list = []
        traj_uid_list = []
        success_rate_dict = {}

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_scores = []

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            # repeat test batch
            test_batch = test_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n, interleave=True)

            # we only do validation on rule-based rm
            if self.config.reward_model.enable and test_batch[0].non_tensor_batch["reward_model"]["style"] == "model":
                return {}

            # Store original inputs
            input_ids = test_batch.batch["input_ids"]
            # TODO: Can we keep special tokens except for padding tokens?
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)

            batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_batch_keys_to_pop = ["raw_prompt_ids", "data_source"]
            if "multi_modal_data" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("multi_modal_data")
            if "raw_prompt" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("raw_prompt")
            if "tools_kwargs" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("tools_kwargs")
            if "env_kwargs" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("env_kwargs")
            test_gen_batch = test_batch.pop(
                batch_keys=batch_keys_to_pop,
                non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
            )

            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
            }
            self.logger.debug(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            # # pad to be divisible by dp_size
            # test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, self.actor_rollout_wg.world_size)
            # test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)

            # # unpad
            # test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)

            ################ agent-environment loop ###############
            test_output_gen_batch = self.traj_collector.multi_turn_loop(
                                                    gen_batch=test_gen_batch,
                                                    actor_rollout_wg=self.actor_rollout_wg,
                                                    envs=self.val_envs,
                                                    is_train=False,
                                                    inverse_dynamics_wg=None,
                                                    )
            self.logger.info('validation generation end')

# 导出验证数据到Excel
            try:
                from datetime import datetime
                output_dir = "data_out"
                if not os.path.exists(output_dir):
                    os.makedirs(output_dir, exist_ok=True)
                now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                experiment_name = getattr(self.config.trainer, 'experiment_name', 'default')
                seed = getattr(self.config.env, 'seed', 'unknown')
                #这里获取当前的global_steps
                global_steps = self.global_steps
                output_path = f"{output_dir}/val_{experiment_name}_seed{seed}_step{global_steps}_{now_str}.xlsx"
                self.export_gen_batch_to_excel(
                    gen_batch_output=test_output_gen_batch,
                    output_path=output_path
                )
                print(f"Validation data exported to Excel: {output_path}")
            except Exception as e:
                print(f"Failed to export validation data to Excel: {e}")

            del test_batch
            test_batch = test_output_gen_batch
            # Store generated outputs
            output_ids = test_output_gen_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            # test_batch = test_batch.union(test_output_gen_batch)

            # evaluate using reward_function
            result = self.val_reward_fn(test_batch, return_dict=True)
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_tensor_lst.append(reward_tensor)
            data_source_lst.append(test_batch.non_tensor_batch.get('data_source', ['unknown'] * reward_tensor.shape[0]))
            tool_calling_list.append(test_output_gen_batch.non_tensor_batch['tool_callings'])
            traj_uid_list.append(test_output_gen_batch.non_tensor_batch['traj_uid'])
            # success rate
            for k in test_batch.non_tensor_batch.keys():
                if 'success_rate' in k:
                    if k not in success_rate_dict:
                        success_rate_dict[k] = []
                    success_rate_dict[k].append(test_batch.non_tensor_batch[k][0])
                    # all success_rate should be the same
                    for i in range(1, len(test_batch.non_tensor_batch[k])):
                        assert test_batch.non_tensor_batch[k][0] == test_batch.non_tensor_batch[k][i], f'not all success_rate are the same, 0: {test_batch.non_tensor_batch[k][0]}, {i}: {test_batch.non_tensor_batch[k][i]}'

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        reward_tensor = torch.cat(reward_tensor_lst, dim=0).sum(-1).cpu()  # (batch_size,)
        data_sources = np.concatenate(data_source_lst, axis=0)
        tool_callings = np.concatenate(tool_calling_list, axis=0)
        traj_uids = np.concatenate(traj_uid_list, axis=0)
        success_rate = {k: np.mean(v) for k, v in success_rate_dict.items()}

        # evaluate test_score based on data source
        data_source_reward = {}
        for i in range(reward_tensor.shape[0]):
            data_source = data_sources[i]
            if data_source not in data_source_reward:
                data_source_reward[data_source] = []
            data_source_reward[data_source].append(reward_tensor[i].item())

        # evaluate tool call based on data source
        # the values in tool_callings represent the tool call count for each trajectory; however, since the batch is expanded by step, we only need to take one value for each unique trajectories.
        data_source_tool_calling = {}
        unique_traj_uid, unique_idx = np.unique(traj_uids, return_index=True)
        unique_data_sources = data_sources[unique_idx]
        unique_tool_callings = tool_callings[unique_idx]

        for i in range(unique_tool_callings.shape[0]):
            data_source = unique_data_sources[i]
            if data_source not in data_source_tool_calling:
                data_source_tool_calling[data_source] = []
            data_source_tool_calling[data_source].append(unique_tool_callings[i].item())

        metric_dict = {}
        for data_source, rewards in data_source_reward.items():
            metric_dict[f'val/{data_source}/test_score'] = np.mean(rewards)

        for data_source, tool_calls in data_source_tool_calling.items():
            metric_dict[f'val/{data_source}/tool_call_count/mean'] = np.mean(tool_calls)
            metric_dict[f'val/{data_source}/tool_call_count/max'] = np.max(tool_calls)
            metric_dict[f'val/{data_source}/tool_call_count/min'] = np.min(tool_calls)

        for k, v in success_rate.items():
            metric_dict[f'val/{k}'] = v

        return metric_dict

    def init_workers(self):
        """Initialize distributed training workers using Ray backend.

        Creates:
        1. Ray resource pools from configuration
        2. Worker groups for each role (actor, critic, etc.)
        """
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout],
                config=self.config.actor_rollout_ref,
                role="actor_rollout",
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=self.config.critic)
            self.resource_pool_to_cls[resource_pool]["critic"] = critic_cls

        # create reference policy if needed
        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RefPolicy], config=self.config.actor_rollout_ref, role="ref")
            self.resource_pool_to_cls[resource_pool]["ref"] = ref_policy_cls

        # create a reward model if reward_fn is None
        if self.use_rm:
            # we create a RM here
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model)
            self.resource_pool_to_cls[resource_pool]["rm"] = rm_cls

        # create inverse dynamics model if needed (only when use_separate_model=True)
        if self.use_inverse_dynamics and self.use_separate_inverse_dynamics:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.InverseDynamics)
            inv_dyn_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.InverseDynamics], 
                config=self.config.inverse_dynamics
            )
            self.resource_pool_to_cls[resource_pool]["inverse_dynamics"] = inv_dyn_cls
        # 如果复用Actor，逆动力学参数会随Actor一起保存，不需要单独处理

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`.
        # Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg = {}
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls, device_name=self.device_name, **wg_kwargs)
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

        if self.use_critic:
            self.critic_wg = all_wg["critic"]
            self.critic_wg.init_model()

        if self.use_reference_policy and not self.ref_in_actor:
            self.ref_policy_wg = all_wg["ref"]
            self.ref_policy_wg.init_model()

        if self.use_rm:
            self.rm_wg = all_wg["rm"]
            self.rm_wg.init_model()

        if self.use_inverse_dynamics and self.use_separate_inverse_dynamics:
            self.inverse_dynamics_wg = all_wg["inverse_dynamics"]
            self.inverse_dynamics_wg.init_model()

        
        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg["actor_rollout"]
        # 传递 inverse_cold_start_path 到环境变量，以便 ActorRolloutRefWorker 可以访问
        if self.use_inverse_dynamics and not self.use_separate_inverse_dynamics:
            inverse_cold_start_path = self.config.inverse_dynamics.get('inverse_cold_start_path', None)
            if inverse_cold_start_path and str(inverse_cold_start_path).lower() != "null":
                import os
                os.environ['INVERSE_COLD_START_PATH'] = str(inverse_cold_start_path)
        self.actor_rollout_wg.init_model()

        # create async rollout manager and request scheduler
        self.async_rollout_mode = False
        if self.config.actor_rollout_ref.rollout.mode == "async":
            self.async_rollout_mode = True
            self.async_rollout_manager = AsyncLLMServerManager(
                config=self.config.actor_rollout_ref,
                worker_group=self.actor_rollout_wg,
            )

    def _save_checkpoint(self):
        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")

        self.logger.info(f"local_global_step_folder: {local_global_step_folder}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            self.logger.warning("remove_previous_ckpt_in_save is deprecated, set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead")
        max_actor_ckpt_to_keep = self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        max_critic_ckpt_to_keep = self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1

        self.actor_rollout_wg.save_checkpoint(actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep)

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, "critic")
            critic_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "critic")
            self.critic_wg.save_checkpoint(critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep)

        if self.use_inverse_dynamics and self.use_separate_inverse_dynamics:
            inv_dyn_local_path = os.path.join(local_global_step_folder, "inverse_dynamics")
            inv_dyn_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "inverse_dynamics")
            self.inverse_dynamics_wg.save_checkpoint(inv_dyn_local_path, inv_dyn_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep)
        # 如果复用Actor，逆动力学参数会随Actor一起保存，不需要单独处理

        # save dataloader
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)

        # latest checkpointed iteration tracker (for atomic usage)
        local_latest_checkpointed_iteration = os.path.join(self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt")
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                self.logger.info("Training from scratch")
                return 0
        else:
            if self.config.trainer.resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, "resume ckpt must specify the global_steps"
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        self.logger.info(f"Load from checkpoint folder: {global_step_folder}")
        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        self.logger.info(f"Setting global step to {self.global_steps}")
        self.logger.info(f"Resuming from {global_step_folder}")

        actor_path = os.path.join(global_step_folder, "actor")
        critic_path = os.path.join(global_step_folder, "critic")
        # load actor
        self.actor_rollout_wg.load_checkpoint(actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load)
        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load)

        if self.use_inverse_dynamics and self.use_separate_inverse_dynamics:
            inv_dyn_path = os.path.join(global_step_folder, "inverse_dynamics")
            if os.path.exists(inv_dyn_path):
                self.inverse_dynamics_wg.load_checkpoint(inv_dyn_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load)

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            self.logger.warning(f"No dataloader state found at {dataloader_local_path}, will start from scratch")

    def load_model_from_cold_start(self, model_path: str, del_local_after_load: bool = False):
        """
        Load pretrained model from a fixed path.
        
        Args:
            model_path (str): Path to the model directory. The directory should contain:
                - actor/ subdirectory with actor model checkpoint
                - critic/ subdirectory with critic model checkpoint (if use_critic is True)
            del_local_after_load (bool): Whether to delete local checkpoint after loading. Defaults to False.
        
        Example:
            model_path structure:
            /path/to/pretrained_model/
                actor/
                    model.pt
                    optimizer.pt
                    ...
                critic/
                    model.pt
                    optimizer.pt
                    ...
        """
        # Handle relative paths
        if not os.path.isabs(model_path):
            working_dir = os.getcwd()
            model_path = os.path.join(working_dir, model_path)
        
        # Check if model path exists
        if not os.path.exists(model_path):
            raise ValueError(f"Model path does not exist: {model_path}")
        
        self.logger.info(f"Loading pretrained model from: {model_path}")
        
        # Load actor model
        actor_path = os.path.join(model_path, "actor")
        if not os.path.exists(actor_path):
            raise ValueError(f"Actor model path does not exist: {actor_path}")
        
        self.logger.info(f"Loading actor model from: {actor_path}")
        self.actor_rollout_wg.load_checkpoint(
            actor_path, 
            del_local_after_load=del_local_after_load
        )
        
        # Load critic model if needed
        if self.use_critic:
            critic_path = os.path.join(model_path, "critic")
            if not os.path.exists(critic_path):
                self.logger.warning(f"Critic model path does not exist: {critic_path}, skipping critic loading")
            else:
                self.logger.info(f"Loading critic model from: {critic_path}")
                self.critic_wg.load_checkpoint(
                    critic_path, 
                    del_local_after_load=del_local_after_load
                )
        
        if self.use_inverse_dynamics and self.use_separate_inverse_dynamics:
            inv_dyn_path = os.path.join(model_path, "inverse_dynamics")
            if not os.path.exists(inv_dyn_path):
                self.logger.warning(f"Inverse Dynamics model path does not exist: {inv_dyn_path}, skipping inverse dynamics loading")
            else:
                self.logger.info(f"Loading inverse dynamics model from: {inv_dyn_path}")
                self.inverse_dynamics_wg.load_checkpoint(inv_dyn_path, del_local_after_load=del_local_after_load)
        
        self.logger.info("Pretrained model loaded successfully")

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen"):
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1).tolist()  # (train_batch_size,)
        world_size = self.actor_rollout_wg.world_size
        global_partition_lst = get_seqlen_balanced_partitions(global_seqlen_lst, k_partitions=world_size, equal_size=True)
        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(seqlen_list=global_seqlen_lst, partitions=global_partition_lst, prefix=logging_prefix)
        metrics.update(global_balance_stats)

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )
        # breakpoint()
        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")
        env_name = self.config.env.env_name.lower()
        print(f"启动环境 env_name: {env_name}")
        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None
        from datetime import datetime
        now_str = datetime.now().strftime("%Y%m%d_%H%M%S")  # 加入时分秒，避免重名
        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}
                batch: DataProto = DataProto.from_single_dict(batch_dict)

                # pop those keys for generation
                batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
                non_tensor_batch_keys_to_pop = ["raw_prompt_ids", "data_source"]
                if "multi_modal_data" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("multi_modal_data")
                if "raw_prompt" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("raw_prompt")
                if "tools_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("tools_kwargs")
                if "env_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("env_kwargs")
                gen_batch = batch.pop(
                    batch_keys=batch_keys_to_pop,
                    non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                )

                is_last_step = self.global_steps >= self.total_training_steps
                
                
                with _timer("step", timing_raw):
                    # generate a batch
                    with _timer("gen", timing_raw):
                        # if not self.async_rollout_mode:
                        #     gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                        # else:
                        #     self.async_rollout_manager.wake_up()
                        #     gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch)
                        #     self.async_rollout_manager.sleep()
                        # 使用配置中的调试缓存设置
                        cache_file = self.debug_gen_batch_cache_path
                        cache_enable = self.debug_gen_batch_cache_enable
                        
                        # 根据batch_size生成缓存文件名（使用环境进程数作为batch_size）
                        cache_file_with_batch_size = None
                        batch_size = self.envs.envs.num_processes
                        if cache_enable and cache_file and batch_size is not None:
                            cache_dir = os.path.dirname(cache_file)
                            cache_basename = os.path.basename(cache_file)
                            cache_name, cache_ext = os.path.splitext(cache_basename)
                            cache_file_with_batch_size = os.path.join(cache_dir, f"{cache_name}_{batch_size}{cache_ext}")
                        
                        # 如果存在带batch_size的缓存文件，直接加载
                        if cache_enable and cache_file_with_batch_size and os.path.exists(cache_file_with_batch_size):
                            try:
                                gen_batch_output = DataProto.load_from_disk(cache_file_with_batch_size)
                                self.logger.info(f"Loaded gen_batch_output from cache: {cache_file_with_batch_size}")
                            except Exception as e:
                                self.logger.info(f"Failed to load from cache: {e}, will generate new data")
                                # 如果加载失败，继续生成
                                gen_batch_output = None
                        else:
                            gen_batch_output = None
                        
                        # 如果缓存不存在或加载失败，需要和环境交互生成
                        if gen_batch_output is None:
                            ################ agent-environment loop ###############
                            gen_batch_output = self.traj_collector.multi_turn_loop(
                                                                    gen_batch=gen_batch,
                                                                    actor_rollout_wg=self.actor_rollout_wg,
                                                                    envs=self.envs,
                                                                    is_train=True,
                                                                    inverse_dynamics_wg=None,
                                                                    )
                            
                            # 如果启用了缓存，保存到带batch_size的文件
                            if cache_enable and cache_file_with_batch_size:
                                try:
                                    os.makedirs(os.path.dirname(cache_file_with_batch_size) or ".", exist_ok=True)
                                    gen_batch_output.save_to_disk(cache_file_with_batch_size)
                                    self.logger.info(f"Saved gen_batch_output to cache: {cache_file_with_batch_size}")
                                except Exception as e:
                                    self.logger.info(f"Failed to save to cache: {e}")

                        # 将轨迹数据添加到 SFT buffer（无论是否从缓存加载）
                        if gen_batch_output is not None and self.use_inverse_dynamics and self.sft_enable:
                            self._add_to_sft_buffer(gen_batch_output)

                    

                    # 判断是否需要进行SFT更新：
                    # 按照 sft_update_freq 的间隔进行更新（冷启动已在rollout之前执行，这里只处理普通SFT更新）
                    is_scheduled_update = (self.global_steps % self.sft_update_freq == 0)
                    should_update_sft = (
                            self.sft_enable and 
                            self.use_inverse_dynamics and 
                            is_scheduled_update
                        )
                    
                    if should_update_sft:
                        # ==================== 普通SFT更新：从buffer中采样数据 ====================
                        # 整个块用try包裹，确保即使出错也不影响PPO训练主流程
                        try:
                            # 1. 从 SFT buffer 中采样固定数量的数据
                            list_data_inverse_dynamic = []
                            if len(self.sft_buffer) > 0:
                                # 从 buffer 中随机采样
                                sample_size = min(self.sft_buffer_sample_size, len(self.sft_buffer))
                                list_data_inverse_dynamic = random.sample(self.sft_buffer, sample_size)
                                self.logger.info(f"[Step {self.global_steps}] 从 SFT buffer 中采样 {len(list_data_inverse_dynamic)} 条数据（buffer 总大小: {len(self.sft_buffer)}）")
                            else:
                                self.logger.warning(f"[Step {self.global_steps}] SFT buffer 为空，跳过SFT更新")

                            # 2. 转换为SFT格式
                            if len(list_data_inverse_dynamic) > 0:
                                sft_dataset = self.convert_to_sft_format(list_data_inverse_dynamic)
                            else:
                                sft_dataset = []

                            # 2.1 在转换为 SFT 格式后保存到 data_out/inverse/
                            if len(sft_dataset) > 0:
                                try:
                                    from datetime import datetime
                                    inverse_out_dir = "data_out/inverse"
                                    os.makedirs(inverse_out_dir, exist_ok=True)
                                    now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                                    inverse_json_path = os.path.join(inverse_out_dir, f"step_{self.global_steps}_{now_str}.json")
                                    with open(inverse_json_path, "w", encoding="utf-8") as f:
                                        json.dump(sft_dataset, f, ensure_ascii=False, indent=2, default=str)
                                    self.logger.info(f"[Step {self.global_steps}] SFT格式数据已保存到 {inverse_json_path}（{len(sft_dataset)} 条）")
                                except Exception as e:
                                    self.logger.warning(f"[Step {self.global_steps}] 保存 SFT 格式数据失败: {e}")
                            
                            # 3. 检查是否需要进行SFT更新
                            should_train = len(list_data_inverse_dynamic) > 0 and len(sft_dataset) > 0
                            
                            if should_train:
                                    # 使用sft默认配置
                                    sft_mini_batch_size = self.sft_mini_batch_size
                                    sft_micro_batch_size = self.sft_micro_batch_size
                                    sft_num_epochs = self.sft_num_epochs
                                    training_type = "SFT更新"
                                    
                                    self.logger.info(f"[Step {self.global_steps}] 开始{training_type}训练:")
                                    self.logger.info(f"  - 数据量: {len(sft_dataset)} 条")
                                    self.logger.info(f"  - Mini batch size: {sft_mini_batch_size}")
                                    self.logger.info(f"  - Micro batch size: {sft_micro_batch_size}")
                                    self.logger.info(f"  - Epoch数: {sft_num_epochs}")
                                    
                                    # 保存为临时parquet文件
                                    import tempfile
                                    import pandas as pd
                                    from verl.utils.dataset import SFTDataset
                                    from torch.utils.data import DataLoader
                                    
                                    temp_dir = tempfile.mkdtemp(prefix="sft_")
                                    
                                    # ==================== 划分训练集和验证集 ====================
                                    # 打乱数据集
                                    random.shuffle(sft_dataset)
                                    # 测试
                                    # sft_dataset[0:300]
                                    
                                    # 计算划分点
                                    val_split_ratio = self.sft_val_split_ratio
                                    split_idx = int(len(sft_dataset) * (1 - val_split_ratio))
                                    train_sft_dataset = sft_dataset[:split_idx]
                                    val_sft_dataset = sft_dataset[split_idx:]
                                    
                                    # 关键修复：在数据集层面填充训练集，使其长度能被batch_size整除
                                    # 这样后续DataLoader产生的每个batch大小都会一致，避免同步问题
                                    original_train_size = len(train_sft_dataset)
                                    if original_train_size > 0 and sft_mini_batch_size > 0:
                                        # 计算目标大小：向上取整到batch_size的倍数
                                        target_size = ((original_train_size + sft_mini_batch_size - 1) // sft_mini_batch_size) * sft_mini_batch_size
                                        
                                        if target_size > original_train_size:
                                            # 需要填充的数量
                                            num_to_pad = target_size - original_train_size
                                            # 通过重复数据来填充（循环重复）
                                            padding_data = (train_sft_dataset * ((num_to_pad // original_train_size) + 1))[:num_to_pad]
                                            train_sft_dataset = train_sft_dataset + padding_data
                                            
                                            self.logger.info(f"[Step {self.global_steps}] 训练集填充: {original_train_size} -> {len(train_sft_dataset)} (batch_size={sft_mini_batch_size})")
                                    
                                    self.logger.info(f"[Step {self.global_steps}] 数据集划分:")
                                    self.logger.info(f"  - 训练集: {len(train_sft_dataset)} 条 ({len(train_sft_dataset)/len(sft_dataset)*100:.1f}%)")
                                    self.logger.info(f"  - 验证集: {len(val_sft_dataset)} 条 ({len(val_sft_dataset)/len(sft_dataset)*100:.1f}%)")
                                    
                                    # 保存训练集和验证集为parquet
                                    train_parquet = os.path.join(temp_dir, "sft_train.parquet")
                                    val_parquet = os.path.join(temp_dir, "sft_val.parquet")
                                    
                                    pd.DataFrame(train_sft_dataset).to_parquet(train_parquet, index=False)
                                    if len(val_sft_dataset) > 0:
                                        pd.DataFrame(val_sft_dataset).to_parquet(val_parquet, index=False)
                                    
                                    # 创建SFTDataset
                                    sft_data_config = {
                                        'prompt_key': 'prompt',
                                        'response_key': 'response',
                                        'max_length': self.config.data.get('max_prompt_length', 2048),
                                        'truncation': self.config.data.get('truncation', 'right'),
                                    }
                                    
                                    train_dataset = SFTDataset(
                                        parquet_files=[train_parquet],
                                        tokenizer=self.tokenizer,
                                        config=sft_data_config
                                    )
                                    
                                    val_dataset = None
                                    if len(val_sft_dataset) > 0:
                                        val_dataset = SFTDataset(
                                            parquet_files=[val_parquet],
                                            tokenizer=self.tokenizer,
                                            config=sft_data_config
                                        )
                                    
                                    # 创建DataLoader
                                    train_dataloader = DataLoader(
                                        train_dataset,
                                        batch_size=sft_mini_batch_size,  # 使用配置的batch size
                                        shuffle=False,
                                        num_workers=0,
                                        pin_memory=False,
                                    )
                                    
                                    val_dataloader = None
                                    if val_dataset is not None:
                                        val_dataloader = DataLoader(
                                            val_dataset,
                                            batch_size=sft_mini_batch_size,
                                            shuffle=False,
                                            num_workers=0,
                                            pin_memory=False,
                                        )
                                    
                                    # ==================== 普通SFT训练逻辑 ====================
                                    # 遍历DataLoader，转换为DataProto并训练
                                    # 注意：由于在数据集层面已经填充，每个batch的大小应该都是一致的
                                    all_batches = []
                                    batch_count = 0
                                    expected_batch_size = None
                                    for batch in train_dataloader:
                                        batch_count += 1
                                        batch_proto = DataProto.from_single_dict(
                                            {
                                                'input_ids': batch['input_ids'],
                                                'attention_mask': batch['attention_mask'],
                                                'position_ids': batch['position_ids'],
                                                'loss_mask': batch['loss_mask'],
                                            },
                                            meta_info={
                                                'num_epochs': self.sft_num_epochs,
                                                'sft_micro_batch_size': self.sft_micro_batch_size,
                                                'batch_info': f"{batch_count}",  # 添加batch信息用于调试
                                            },
                                            auto_padding=True,
                                        )
                                        
                                        # 验证batch大小一致性（用于调试）
                                        current_batch_size = len(batch_proto)
                                        if expected_batch_size is None:
                                            expected_batch_size = current_batch_size
                                        elif current_batch_size != expected_batch_size:
                                            self.logger.warning(f"[Step {self.global_steps}] Batch {batch_count} 大小不一致: 期望 {expected_batch_size}, 实际 {current_batch_size}")

                                        all_batches.append(batch_proto)
                                    
                                    self.logger.info(f"[Step {self.global_steps}] 共准备 {len(all_batches)} 个batch，每个batch大小: {expected_batch_size}")
                                    self.logger.info(f"------------------------- 开始SFT训练: ---------------------------")
                                    # 对每个batch进行SFT训练
                                    if len(all_batches) > 0:
                                        import time
                                        # 记录SFT训练开始时间
                                        sft_train_start_time = time.time()
                                        
                                        total_sft_loss = 0.0
                                        total_sft_samples = 0
                                        num_sft_batches = 0
                                        for batch_idx, batch_proto in enumerate(all_batches):
                                            # 记录单次训练开始时间
                                            batch_start_time = time.time()
                                            
                                            batch_proto.meta_info["adapter_name"] = "inverse"
                                            sft_output = self.actor_rollout_wg.update_actor_sft_liuxc(
                                                data=batch_proto
                                            )
                                            
                                            # 记录单次训练结束时间并计算耗时
                                            batch_end_time = time.time()
                                            batch_duration = batch_end_time - batch_start_time
                                            # 累积metrics
                                            sft_batch_metrics = sft_output.meta_info.get("metrics", {})
                                            batch_loss = sft_batch_metrics.get("sft/loss", 0.0)
                                            batch_num = sft_batch_metrics.get("sft/num_batches", 1)
                                            total_sft_loss += batch_loss * batch_num
                                            total_sft_samples += sft_batch_metrics.get("sft/num_samples", 0)
                                            num_sft_batches += batch_num

                                            # 清理中间变量（内存优化）- 修复OOM问题
                                            # 记录内存使用情况（如果可用）
                                            
                                            max_mem = sft_batch_metrics.get("sft/perf/max_memory_allocated_gb", 0)                         
                                            # 删除中间变量释放内存
                                            del sft_batch_metrics
                                            sft_output = None
                                            
                                            # 定期清理GPU缓存（每20个batch清理一次）
                                            # if batch_idx % 20 == 0 and batch_idx > 0:
                                            #     import torch
                                            #     if torch.cuda.is_available():
                                            #         torch.cuda.empty_cache()
                                            #         self.logger.info(f"  Batch {batch_idx+1}: 清理GPU缓存")
                                            
                                            # if batch_idx % 10 == 0:
                                            self.logger.info(f"Batch {batch_idx+1}/{len(all_batches)}, Loss: {batch_loss:.4f},training time: {batch_duration:.2f}s,内存使用: {max_mem:.2f} GB")
                                        
                                        # 记录SFT训练结束时间并计算总耗时
                                        sft_train_end_time = time.time()
                                        sft_train_duration = sft_train_end_time - sft_train_start_time
                                        
                                        # 计算平均metrics
                                        avg_sft_loss = total_sft_loss / num_sft_batches if num_sft_batches > 0 else 0.0
                                        
                                        sft_metrics = {
                                            "sft/loss": avg_sft_loss,
                                            "sft/num_samples": total_sft_samples,
                                            "sft/num_batches": num_sft_batches,
                                            "sft/train_time": sft_train_duration,  # 训练时间（秒）
                                        }
                                        self.logger.info(f"[Step {self.global_steps}] SFT训练完成:")
                                        
                                        self.logger.info(f"  - 平均Loss: {avg_sft_loss:.4f}")
                                        self.logger.info(f"  - 总样本数: {total_sft_samples}")
                                        self.logger.info(f"  - 总batch数: {num_sft_batches}")
                                        self.logger.info(f"  - 训练时间: {sft_train_duration:.2f} 秒 ({sft_train_duration/60:.2f} 分钟)")
                                        
                                        metrics.update(sft_metrics)
                                        self.logger.info(f"[Step {self.global_steps}] SFT training completed: {sft_metrics}")
                                        # ==================== 在验证集上评估模型 ====================
                                        if val_dataloader is not None and len(val_sft_dataset) > 0:
                                            self.logger.info(f"[Step {self.global_steps}] 开始在验证集上评估模型...")
                                            import time
                                            val_start_time = time.time()
                                            
                                            val_accuracy = self._validate_sft_model(val_dataloader, val_sft_dataset)
                                            
                                            val_end_time = time.time()
                                            val_duration = val_end_time - val_start_time
                                            
                                            # 将验证指标添加到metrics
                                            val_metrics_prefix = "sft"
                                            
                                            val_metrics = {
                                                f"{val_metrics_prefix}/val_accuracy": val_accuracy,
                                                f"{val_metrics_prefix}/val_samples": len(val_sft_dataset),
                                                f"{val_metrics_prefix}/val_time": val_duration,  # 验证时间（秒）
                                            }
                                            metrics.update(val_metrics)
                                            self.logger.info(f"[Step {self.global_steps}] 验证集评估完成:")
                                            self.logger.info(f"  - 准确率: {val_accuracy:.4f}")
                                            self.logger.info(f"  - 验证样本数: {len(val_sft_dataset)}")
                                            self.logger.info(f"  - 验证时间: {val_duration:.2f} 秒 ({val_duration/60:.2f} 分钟)")

                                    # 清理临时文件
                                    import shutil
                                    shutil.rmtree(temp_dir, ignore_errors=True)
                                    
                                    # 根据配置决定是否清空 buffer
                                    if self.sft_reset_after_update:
                                        self.sft_buffer.clear()
                                        self.logger.info(f"[Step {self.global_steps}] SFT buffer 已清空（根据配置 sft_reset_after_update=True）")
                                    
                        except Exception as e:
                            self.logger.error(f"[Step {self.global_steps}] Inverse dynamics data collection/SFT training failed: {e}", exc_info=True)
                            import traceback
                            traceback.print_exc()
                            #报错的话，导出当前的gen_batch_output到Excel
                            try:
                                from datetime import datetime
                                now_str = datetime.now().strftime("%Y%m%d")
                                output_dir = "data_out"
                                if not os.path.exists(output_dir):
                                    os.makedirs(output_dir, exist_ok=True)
                                output_path = f"{output_dir}/output_step_erro_{now_str}_{self.global_steps}.xlsx"
                                self.export_gen_batch_to_excel(
                                    gen_batch_output=gen_batch_output,
                                    output_path=output_path
                                )
                            except Exception as e:
                                self.logger.error(f"[Step {self.global_steps}] Failed to export to Excel: {e}", exc_info=True)
                            # 继续PPO训练，不中断
                        # ==================== 逆动力学数据收集和SFT训练结束 ====================


                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        with _timer("gen_max", timing_raw):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info["do_sample"] = False
                            gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)

                            batch = batch.union(gen_baseline_output)
                            reward_baseline_tensor = self.reward_fn(batch)
                            reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                            batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                            batch.batch["reward_baselines"] = reward_baseline_tensor

                            del gen_baseline_batch, gen_baseline_output

                    # batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object)
                    # # repeat to align with repeated responses in rollout
                    # batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    # batch = batch.union(gen_batch_output)
                    del batch
                    batch = gen_batch_output

                    if self.config.algorithm.adv_estimator == AdvantageEstimator.GiGPO:
                        step_rewards_tensor = core_gigpo.compute_step_discounted_returns(
                            batch=batch,
                            gamma=self.config.algorithm.gamma
                        )
                        batch.batch['step_rewards'] = step_rewards_tensor
                    
                    batch = adjust_batch(self.config, batch)

                    batch.batch["response_mask"] = compute_response_mask(batch)
                    # balance the number of valid tokens on each dp rank.
                    # Note that this breaks the order of data inside the batch.
                    # Please take care when you implement group based adv computation such as GRPO and rloo
                    # 保存原始索引，以便后续恢复顺序（用于导出Excel等场景）
                    if self.config.trainer.balance_batch:
                        # 在重新排序之前，保存原始索引到 non_tensor_batch
                        original_indices = np.arange(len(batch))
                        batch.non_tensor_batch["original_indices"] = original_indices
                        self._balance_batch(batch, metrics=metrics)

                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    with _timer("reward", timing_raw):
                        # compute reward model score
                        if self.use_rm:
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        if self.config.reward_model.launch_reward_fn_async:
                            future_reward = compute_reward_async.remote(batch, self.config, self.tokenizer)
                        else:
                            reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)

                    # recompute old_log_probs
                    with _timer("old_log_prob", timing_raw):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_loss = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        old_log_prob_metrics = {"actor/entropy_loss": entropy_loss.detach().item()}
                        metrics.update(old_log_prob_metrics)
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                        if "rollout_log_probs" in batch.batch.keys():
                            # TODO: we may want to add diff of probs too.
                            rollout_old_log_probs = batch.batch["rollout_log_probs"]
                            actor_old_log_probs = batch.batch["old_log_probs"]
                            attention_mask = batch.batch["attention_mask"]
                            responses = batch.batch["responses"]
                            response_length = responses.size(1)
                            response_mask = attention_mask[:, -response_length:]

                            rollout_probs = torch.exp(rollout_old_log_probs)
                            actor_probs = torch.exp(actor_old_log_probs)
                            rollout_probs_diff = torch.abs(rollout_probs - actor_probs)
                            rollout_probs_diff = torch.masked_select(rollout_probs_diff, response_mask.bool())
                            rollout_probs_diff_max = torch.max(rollout_probs_diff)
                            rollout_probs_diff_mean = torch.mean(rollout_probs_diff)
                            rollout_probs_diff_std = torch.std(rollout_probs_diff)
                            metrics.update(
                                {
                                    "training/rollout_probs_diff_max": rollout_probs_diff_max.detach().item(),
                                    "training/rollout_probs_diff_mean": rollout_probs_diff_mean.detach().item(),
                                    "training/rollout_probs_diff_std": rollout_probs_diff_std.detach().item(),
                                }
                            )

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with _timer("ref", timing_raw):
                            if not self.ref_in_actor:
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            else:
                                ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with _timer("values", timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with _timer("adv", timing_raw):
                        # we combine with rule-based rm
                        reward_extra_infos_dict: dict[str, list]
                        if self.config.reward_model.launch_reward_fn_async:
                            reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                        batch.batch["token_level_scores"] = reward_tensor

                        self.logger.info(f"reward_extra_infos_dict keys: {list(reward_extra_infos_dict.keys())}")
                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                        # compute rewards. apply_invalid_action_penalty if available
                        if self.config.actor_rollout_ref.actor.get('use_invalid_action_penalty', True):
                            batch, invalid_metrics = apply_invalid_action_penalty(batch,
                                                                                  invalid_action_penalty_coef=self.config.actor_rollout_ref.actor.invalid_action_penalty_coef,
                                                                                  )
                            metrics.update(invalid_metrics)

                        # compute rewards. apply_kl_penalty if available
                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty)
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        # compute advantages, executed on the driver process

                        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)  # GRPO adv normalization factor

                        # 计算逆动力学策略的权重,通过在batch内标准化由seq_logprob得出的权重，乘在loss函数前
                        if self.config.algorithm.use_inverse_dynamics and self.use_inverse_weight:
                            logp = batch.non_tensor_batch["inv_dyn_seq_logprob"]
                            # 处理可能的嵌套列表或 object 类型，确保转换为数值列表
                            if isinstance(logp, np.ndarray):
                                if logp.dtype == np.object_:
                                    # object 类型，展平并转换
                                    logp = np.array([float(x) for x in logp.flatten() if x is not None])
                                else:
                                    logp = logp.flatten()
                            
                            if isinstance(logp, list):
                                # 展平嵌套列表并转换为 float
                                flat_logp = []
                                for item in logp:
                                    if isinstance(item, (list, np.ndarray)):
                                        flat_logp.extend([float(x) for x in item if x is not None])
                                    else:
                                        flat_logp.append(float(item) if item is not None else 0.0)
                                logp = flat_logp
                            # 转成 tensor（float32 即可）
                            ell = torch.as_tensor(logp, dtype=torch.float32)
                            # batch 内标准化
                            mu = ell.mean()
                            # 兼容新旧版本的 PyTorch
                            try:
                                std = ell.std(correction=0)  # 新版本使用 correction # population std，更稳定
                            except TypeError:
                                std = ell.std(unbiased=False)  # 旧版本使用 unbiased
                            z = (ell - mu) / (std + 1e-6)           # z-score
                            # sigmoid 映射到权重
                            beta = 1.0
                            sig = torch.sigmoid(beta * z)
                            w_min, w_max = 0.5, 1.5
                            w = w_min + (w_max - w_min) * sig
                            #batch normalize（非常重要）
                            w = w / w.mean()
                            # 存回 batch（仍然按 step 对齐）
                            # 必须存储为 np.ndarray 类型，因为 DataProto.chunk() 要求 non_tensor_batch 中的值都是 np.ndarray
                            batch.non_tensor_batch["inv_dyn_step_weight"] = w.detach().cpu().numpy()
                            
                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,
                            use_pf_ppo=self.config.algorithm.use_pf_ppo,
                            pf_ppo_reweight_method=self.config.algorithm.pf_ppo.reweight_method,
                            pf_ppo_weight_pow=self.config.algorithm.pf_ppo.weight_pow,
                            step_advantage_w=self.config.algorithm.gigpo.step_advantage_w,
                            gigpo_mode=self.config.algorithm.gigpo.mode,
                            gigpo_enable_similarity= self.config.algorithm.gigpo.enable_similarity,
                            gigpo_similarity_thresh=self.config.algorithm.gigpo.similarity_thresh,
                            gigpo_format_reward_weight=self.config.algorithm.gigpo.format_reward_weight,
                            gigpo_prediction_reward_weight=self.config.algorithm.gigpo.prediction_reward_weight,
                            use_inverse_weight=self.use_inverse_weight,
                            env_name=env_name,
                        )

                    # update critic
                    if self.use_critic:
                        with _timer("update_critic", timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        # update actor
                        with _timer("update_actor", timing_raw):
                            batch_size = len(batch) if batch.batch is not None else (len(batch.non_tensor_batch[list(batch.non_tensor_batch.keys())[0]]) if batch.non_tensor_batch else 0)
                            batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        update_actor_time = timing_raw.get("update_actor", 0)
                        self.logger.info(f"Update actor - step: {self.global_steps}, batch_size: {batch_size},time={update_actor_time}")
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        with _timer("dump_rollout_generations", timing_raw):
                            self.logger.info(f"batch.batch keys: {list(batch.batch.keys())}")
                            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
                            outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
                            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
                            self._dump_generations(
                                inputs=inputs,
                                outputs=outputs,
                                scores=scores,
                                reward_extra_infos_dict=reward_extra_infos_dict,
                                dump_path=rollout_data_dir,
                            )

                    # 阶段性导出数据到Excel
                    try:
                        if self.debug_export_gen_batch_excel_freq > 0 and self.global_steps % self.debug_export_gen_batch_excel_freq == 0:
                            with _timer("data/export_excel", timing_raw):
                                output_dir = "data_out"
                                if not os.path.exists(output_dir):
                                    os.makedirs(output_dir, exist_ok=True)
                                output_path = f"{output_dir}/output_step_{now_str}_{self.global_steps}.xlsx"
                                self.export_gen_batch_to_excel(
                                    gen_batch_output=batch,
                                    output_path=output_path
                                )
                            # 在with块外部读取时间，确保时间已更新
                            export_time = timing_raw.get('data/export_excel', 0)
                            self.logger.info(f"Exported to Excel: {output_path}, time: {export_time:.2f}s")
                    # 不影响后面的流程
                    except Exception as e:
                        self.logger.info(f"Failed to export to Excel: {e}")

                    # validate
                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0):
                        with _timer("testing", timing_raw):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.save_freq == 0):
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1
                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

    def _add_to_sft_buffer(self, gen_batch_output: DataProto):
        """
        从 gen_batch_output 中提取轨迹数据并添加到 SFT buffer 中
        
        Args:
            gen_batch_output: 包含轨迹数据的 DataProto 对象
        """
        if not self.use_inverse_dynamics or not self.sft_enable:
            return
        
        try:
            # 提取轨迹数据
            non_tensor_batch_keys_to_select = ["goal", "current_state", "admissible_actions", "next_state_gt", "state_delta_gt", "action"]
            non_tensor_batch = gen_batch_output.select(
                non_tensor_batch_keys=non_tensor_batch_keys_to_select,
            ).non_tensor_batch
            
            # 将 non_tensor_batch (dict of lists/arrays) 转成轨迹步骤的字典列表
            dict_keys = [k for k in non_tensor_batch_keys_to_select if k in non_tensor_batch]
            max_len = max(len(non_tensor_batch[k]) for k in dict_keys) if dict_keys else 0
            
            traj_step_list = []
            for i in range(max_len):
                step = {}
                for k in dict_keys:
                    vals = non_tensor_batch[k]
                    if isinstance(vals, (list, np.ndarray)):
                        if i < len(vals):
                            v = vals[i]
                        else:
                            v = ""
                        # 如果值是numpy类型则转为Python类型
                        if hasattr(v, "item"):
                            # 只有大小为1的数组才能用item()
                            if hasattr(v, "size") and v.size == 1:
                                v = v.item()
                            elif isinstance(v, np.ndarray):
                                # 多元素数组转为列表
                                v = v.tolist() if v.size > 1 else str(v)
                        step[k] = v
                    else:
                        # 不是序列,直接赋值
                        step[k] = vals
                traj_step_list.append(step)
            
            # 添加到 buffer
            self.sft_buffer.extend(traj_step_list)
            
            # 如果 buffer 超过最大容量，根据策略删除数据
            if len(self.sft_buffer) > self.sft_buffer_max_size:
                excess = len(self.sft_buffer) - self.sft_buffer_max_size
                if self.sft_buffer_eviction_policy == "random":
                    # 随机丢弃策略：随机选择要删除的条目
                    indices_to_remove = random.sample(range(len(self.sft_buffer)), excess)
                    # 按降序排序，从后往前删除，避免索引变化
                    indices_to_remove.sort(reverse=True)
                    for idx in indices_to_remove:
                        self.sft_buffer.pop(idx)
                    self.logger.info(f"[SFT Buffer] Buffer exceeded max size, randomly removed {excess} entries. Current size: {len(self.sft_buffer)}")
                else:
                    # FIFO策略：删除最旧的数据（默认策略）
                    self.sft_buffer = self.sft_buffer[excess:]
                    self.logger.info(f"[SFT Buffer] Buffer exceeded max size, removed {excess} oldest entries. Current size: {len(self.sft_buffer)}")
            else:
                self.logger.info(f"[SFT Buffer] Added {len(traj_step_list)} entries. Current buffer size: {len(self.sft_buffer)}")
        except Exception as e:
            self.logger.error(f"[SFT Buffer] Failed to add data to buffer: {e}", exc_info=True)
            import traceback
            traceback.print_exc()

    def convert_to_sft_format(
        self, 
        trajectories: List[Dict[str, Any]],
        prompt_template: str = None,
        task: str = None,
        env_name: str = None,
    ) -> List[Dict[str, Any]]:
        """
        将轨迹数据转换为SFT训练格式
        
        Args:
            trajectories: 轨迹数据列表，每个元素包含 (state_anchor, action, next_state_anchor, admissible_actions)
            prompt_template: 可选的prompt模板，如果为None则根据环境名称自动选择
            task: 任务描述（如果为None，会尝试从轨迹数据中提取）
            env_name: 环境名称（如 'alfworld', 'babyai'），用于自动选择模板
            
        Returns:
            List[Dict]: SFT格式的数据集，包含 'prompt' 和 'response' 字段
        """
        import json
        
        # 如果没有提供模板，根据环境名称自动选择
        if prompt_template is None:
            # 获取环境名称（优先使用传入的参数，否则从config中获取）
            if env_name is None:
                if hasattr(self, 'config') and hasattr(self.config, 'env') and hasattr(self.config.env, 'env_name'):
                    env_name = self.config.env.env_name.lower()
                else:
                    env_name = ""
            
            # 根据环境名称选择模板
            if "babyai" in env_name:
                prompt_template = BABYAI_INVERSE_DYNAMICS_PROMPT
            elif "webshop" in env_name:
                prompt_template = WEBSHOP_INVERSE_DYNAMICS_TEMPLATE
            elif "alfworld" in env_name:
                prompt_template = INVERSE_DYNAMICS_TEMPLATE
            else:
                # 默认使用 ALF World 模板
                prompt_template = INVERSE_DYNAMICS_TEMPLATE
                self.logger.warning(f"未知环境类型: {env_name}，使用默认 ALF World 模板")
            print(f"使用环境: {env_name}，选择的模板: {prompt_template}")

                
        sft_dataset = []                   
        for idx, traj in enumerate(trajectories):
            # 提取anchor状态（优先使用state_anchor和next_state_anchor）
            state_anchor = traj.get('current_state', '')
            next_state_anchor = traj.get('next_state_gt', '')
            state_delta_anchor = traj.get('state_delta_gt', '')

            # 提取admissible_actions
            admissible_actions = traj.get('admissible_actions', [])
            if not admissible_actions:
                # 尝试从state中提取（旧格式）
                admissible_actions = []
            
            action = traj.get('action', '')
            
            # 提取任务描述
            current_task = task or traj.get('goal', '')

            is_webshop_template = prompt_template == WEBSHOP_INVERSE_DYNAMICS_TEMPLATE
            
            # 跳过无效数据
            if is_webshop_template:
                if not state_anchor or not action or state_delta_anchor is None or state_delta_anchor == "":
                    self.logger.warning(
                        f"跳过无效轨迹 {idx}: state_anchor={bool(state_anchor)}, action={bool(action)}, state_delta_anchor={bool(state_delta_anchor)}"
                    )
                    continue
            elif not state_anchor or not action or not next_state_anchor:
                self.logger.warning(f"跳过无效轨迹 {idx}: state_anchor={bool(state_anchor)}, action={bool(action)}, next_state_anchor={bool(next_state_anchor)}")
                continue
            
            # 将状态转换为JSON字符串（如果是字典）
            if isinstance(state_anchor, dict):
                current_state_str = json.dumps(state_anchor, indent=2, ensure_ascii=False)
            else:
                current_state_str = str(state_anchor)
                
            if isinstance(next_state_anchor, dict):
                next_state_str = json.dumps(next_state_anchor, indent=2, ensure_ascii=False)
            else:
                next_state_str = str(next_state_anchor)

            if isinstance(state_delta_anchor, dict):
                state_delta_str = json.dumps(state_delta_anchor, indent=2, ensure_ascii=False)
            else:
                state_delta_str = str(state_delta_anchor)

            # 格式化可用动作列表
            if isinstance(admissible_actions, list) and len(admissible_actions) > 0:
                # 格式化为列表形式：每行一个动作，前面加 "- "
                formatted_actions = '\n'.join([f'  - {action}' for action in admissible_actions])
            elif isinstance(admissible_actions, str):
                # 如果是字符串，直接使用
                formatted_actions = admissible_actions
            else:
                formatted_actions = '  (no actions available)'
            
            # 根据模板类型格式化prompt
            if prompt_template == BABYAI_INVERSE_DYNAMICS_PROMPT:
                # BabyAI 模板：只需要 current_state 和 next_state
                prompt = prompt_template.format(
                    current_state=current_state_str,
                    next_state=next_state_str
                )
            elif prompt_template == WEBSHOP_INVERSE_DYNAMICS_TEMPLATE:
                # WebShop 模板：使用 ground-truth state_delta 作为输入
                prompt = prompt_template.format(
                    current_state=current_state_str,
                    state_delta=state_delta_str,
                    available_actions=formatted_actions
                )
            else:
                # ALF World 模板：需要 task, current_state, available_actions, next_state
                prompt = prompt_template.format(
                    task=current_task,
                    current_state=current_state_str,
                    available_actions=formatted_actions,
                    next_state=next_state_str
                )
            
            response = action
            if idx==0:
                print(f"轨迹 {idx} 的 prompt:\n{prompt}\nresponse:\n{response}\n{'-'*50}")
            sft_dataset.append({
                'prompt': prompt,
                'response': response,
                'episode_id': traj.get('episode_id', idx),
                'step': traj.get('step', 0),
            })
        
        self.logger.info(f"转换完成：{len(sft_dataset)} 条有效数据（共 {len(trajectories)} 条原始轨迹），环境: {env_name or '未知'}")
        return sft_dataset
    
    def _validate_sft_model(self, val_dataloader, val_sft_dataset):
        """
        在验证集上评估SFT模型的准确率
        
        Args:
            val_dataloader: 验证集的DataLoader（未使用，保留兼容性）
            val_sft_dataset: 验证集的SFT格式数据（字典列表，包含prompt和response字段）
                traj格式: {'prompt': '...', 'response': 'go to sinkbasin 1', 'episode_id': 30, 'step': 0}
            
        Returns:
            float: 验证集上的准确率
        """
        self.logger.info(f"[SFT Validation] 开始在验证集上评估模型...")
        
        if not self.traj_collector:
            self.logger.error("[SFT Validation] traj_collector 未初始化，无法进行验证")
            return 0.0
        
        correct_predictions = 0
        total_predictions = 0
        
        try:
            # 从SFT格式的验证数据中提取prompt和response
            prompts = []
            true_actions = []
            
            for idx, traj in enumerate(val_sft_dataset):
                # traj格式: {'prompt': '...', 'response': 'go to sinkbasin 1', 'episode_id': 30, 'step': 0}
                prompt = traj.get('prompt', '')
                response = traj.get('response', '')
                
                # 跳过无效数据
                if not prompt or not response:
                    self.logger.warning(f"[SFT Validation] 跳过无效数据 [{idx}]: prompt={bool(prompt)}, response={bool(response)}")
                    continue
                
                prompts.append(prompt)
                true_actions.append(response)
            
            if len(prompts) == 0:
                self.logger.warning("[SFT Validation] 没有有效的验证数据")
                return 0.0
            
            self.logger.info(f"[SFT Validation] 准备验证 {len(prompts)} 个样本")
            
            # 分批处理验证数据
            batch_size = self.envs.envs.num_processes # 验证时使用较小的batch size
            for batch_start in range(0, len(prompts), batch_size):
                batch_end = min(batch_start + batch_size, len(prompts))
                
                batch_prompts = prompts[batch_start:batch_end]
                batch_true_actions = true_actions[batch_start:batch_end]
                
                try:
                    # 预处理逆动力学batch（直接使用prompt字符串列表）
                    inverse_dynamics_batch = self.traj_collector.preprocess_inverse_dynamics_batch(batch_prompts)
                    
                    # 准备batch_keys和non_tensor_batch_keys（参考rollout_loop.py）
                    batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
                    non_tensor_batch_keys_to_pop = []
                    
                    batch_inverse_dynamics_input = inverse_dynamics_batch.pop(
                        batch_keys=batch_keys_to_pop,
                        non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                    )
                    
                    # 设置meta_info（参考rollout_loop.py）
                    batch_inverse_dynamics_input.meta_info = {
                        "adapter_name": "inverse",
                        "do_sample": False,  # 使用greedy decoding
                        "max_new_tokens": 64,
                        "temperature": 1.0,
                        "eos_token_id": self.tokenizer.eos_token_id,
                        "pad_token_id": self.tokenizer.pad_token_id,
                    }
                    
                    # 设置lora_int_id（如果存在）
                    lora_int_id = getattr(self.actor_rollout_wg, "lora_ids", {}).get("inverse", None)
                    if lora_int_id is not None:
                        batch_inverse_dynamics_input.meta_info["lora_int_id"] = lora_int_id
                    
                    # 注意：如果prompt中已经包含了admissible_actions信息，可能不需要额外传递
                    # 如果需要约束解码，可以从prompt中解析admissible_actions，这里暂时不传递
                    # batch_inverse_dynamics_input.meta_info['admissible_actions'] = batch_admissible_actions
                    
                    # pad to be divisible by dp_size
                    batch_inverse_dynamics_input_padded, pad_size = pad_dataproto_to_divisor(
                        batch_inverse_dynamics_input, 
                        self.actor_rollout_wg.world_size
                    )
                    
                    # 使用actor_rollout_wg通过inverse adapter预测action
                    batch_inverse_dynamics_output_padded = self.actor_rollout_wg.generate_sequences(batch_inverse_dynamics_input_padded)
                    
                    # unpad
                    batch_inverse_dynamics_output = unpad_dataproto(batch_inverse_dynamics_output_padded, pad_size=pad_size)
                    
                    # 解码生成的actions
                    generated_responses = batch_inverse_dynamics_output.batch['responses']
                    predicted_actions_text = self.tokenizer.batch_decode(generated_responses, skip_special_tokens=True)
                    
                    # 比较预测和真实值
                    for i in range(len(batch_true_actions)):
                        predicted_action = predicted_actions_text[i].strip()
                        true_action = batch_true_actions[i].strip()
                        
                        # 检查是否匹配
                        if predicted_action == true_action:
                            correct_predictions += 1
                        else:
                            self.logger.debug(f"预测错误 [{batch_start + i}]: predicted='{predicted_action}', true='{true_action}'")
                        
                        total_predictions += 1
                        
                except Exception as e:
                    self.logger.warning(f"[SFT Validation] Batch {batch_start//batch_size} 生成失败: {e}", exc_info=True)
                    import traceback
                    traceback.print_exc()
                    # 如果生成失败，跳过这个batch
                    continue
            
            # 计算准确率
            accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0.0
            
            self.logger.info(f"[SFT Validation] 验证完成:")
            self.logger.info(f"  - 正确预测: {correct_predictions}")
            self.logger.info(f"  - 总预测数: {total_predictions}")
            self.logger.info(f"  - 准确率: {accuracy:.4f}")
            
            return accuracy
            
        except Exception as e:
            self.logger.error(f"[SFT Validation] 验证过程出错: {e}", exc_info=True)
            import traceback
            traceback.print_exc()
            return 0.0
    
    def export_gen_batch_to_excel(
            self,
            gen_batch_output: DataProto,
            output_path: str,
    ):
        """
        将 gen_batch_output 中的指定字段导出到 Excel 文件

        Args:
            gen_batch_output: DataProto 对象，包含轨迹数据
            output_path: Excel 文件输出路径
        """
        import pandas as pd
        import numpy as np

        def safe_to_scalar(val, default=""):
            """
            安全地将numpy数组或列表转换为标量值
            
            Args:
                val: 要转换的值（可能是numpy数组、列表或其他类型）
                default: 如果无法转换时的默认值
                
            Returns:
                转换后的标量值
            """
            if val is None:
                return default
            
            # 如果是numpy数组
            if isinstance(val, np.ndarray):
                # 检查数组大小
                if val.size == 0:
                    return default
                elif val.size == 1:
                    # 大小为1的数组可以使用item()
                    return val.item()
                else:
                    # 大小大于1的数组，取第一个元素
                    return val.flat[0] if val.ndim > 0 else val.item()
            
            # 如果是列表
            if isinstance(val, list):
                if len(val) == 0:
                    return default
                elif len(val) == 1:
                    return val[0]
                else:
                    # 列表有多个元素，返回第一个
                    return val[0]
            
            # 其他类型直接返回
            return val

        # 获取 batch size
        batch_size = len(gen_batch_output)

        # 提取 non_tensor_batch 中的数据
        non_tensor = gen_batch_output.non_tensor_batch
        batch = gen_batch_output.batch

        # 解码 responses
        responses_text = self.tokenizer.batch_decode(
            batch['responses'],
            skip_special_tokens=True
        )

        # 准备数据列表
        data_rows = []

        for i in range(batch_size):
            row = {}

            # 提取各个字段
            # prompt
            if 'prompt' in non_tensor:
                prompt_val = non_tensor['prompt'][i]
                if isinstance(prompt_val, (np.ndarray, list)):
                    prompt_val = safe_to_scalar(prompt_val, default="")
                row['prompt'] = str(prompt_val) if prompt_val is not None else ""
            else:
                row['prompt'] = ""

            # # raw_prompt
            # if 'raw_prompt' in non_tensor:
            #     raw_prompt_val = non_tensor['raw_prompt'][i]
            #     # raw_prompt 可能是列表、字典或其他格式，需要转换为字符串
            #     if isinstance(raw_prompt_val, (np.ndarray, list)):
            #         # 如果是列表或数组，尝试转换为字符串
            #         if hasattr(raw_prompt_val, 'item'):
            #             raw_prompt_val = raw_prompt_val.item()
            #         elif isinstance(raw_prompt_val, list):
            #             # 如果列表包含字典（chat格式），转换为JSON字符串
            #             try:
            #                 raw_prompt_val = json.dumps(raw_prompt_val, ensure_ascii=False)
            #             except:
            #                 raw_prompt_val = str(raw_prompt_val)
            #         else:
            #             raw_prompt_val = str(raw_prompt_val)
            #     elif isinstance(raw_prompt_val, dict):
            #         # 如果是字典，转换为JSON字符串
            #         try:
            #             raw_prompt_val = json.dumps(raw_prompt_val, ensure_ascii=False)
            #         except:
            #             raw_prompt_val = str(raw_prompt_val)
            #     row['raw_prompt'] = str(raw_prompt_val) if raw_prompt_val is not None else ""
            # else:
            #     row['raw_prompt'] = ""

            # goal
            if 'goal' in non_tensor:
                goal_val = non_tensor['goal'][i]
                if isinstance(goal_val, (np.ndarray, list)):
                    goal_val = safe_to_scalar(goal_val, default="")
                row['goal'] = str(goal_val) if goal_val is not None else ""
            else:
                row['goal'] = ""

            # current_state
            if 'current_state' in non_tensor:
                current_state_val = non_tensor['current_state'][i]
                if isinstance(current_state_val, (np.ndarray, list)):
                    current_state_val = safe_to_scalar(current_state_val, default="")
                row['current_state'] = str(current_state_val) if current_state_val is not None else ""
            else:
                row['current_state'] = ""

            # admissible_actions
            if 'admissible_actions' in non_tensor:
                admissible_actions_val = non_tensor['admissible_actions'][i]
                if isinstance(admissible_actions_val, (np.ndarray, list)):
                    # 如果是数组或列表，转换为列表
                    if isinstance(admissible_actions_val, np.ndarray):
                        admissible_actions_val = admissible_actions_val.tolist()
                    # 如果是列表，转换为字符串表示
                    if isinstance(admissible_actions_val, list):
                        row['admissible_actions'] = ', '.join(str(a) for a in admissible_actions_val)
                    else:
                        row['admissible_actions'] = str(
                            admissible_actions_val) if admissible_actions_val is not None else ""
                else:
                    row['admissible_actions'] = str(admissible_actions_val) if admissible_actions_val is not None else ""
            else:
                row['admissible_actions'] = ""

            # next_state_gt
            if 'next_state_gt' in non_tensor:
                next_state_gt_val = non_tensor['next_state_gt'][i]
                if isinstance(next_state_gt_val, (np.ndarray, list)):
                    next_state_gt_val = safe_to_scalar(next_state_gt_val, default="")
                row['next_state_gt'] = str(next_state_gt_val) if next_state_gt_val is not None else ""
            else:
                row['next_state_gt'] = ""

            # action
            if 'action' in non_tensor:
                action_val = non_tensor['action'][i]
                if isinstance(action_val, (np.ndarray, list)):
                    action_val = safe_to_scalar(action_val, default="")
                row['action'] = str(action_val) if action_val is not None else ""
            else:
                row['action'] = ""
            
            #   predicted_action
            if 'predicted_action' in non_tensor:
                predicted_action_val = non_tensor['predicted_action'][i]
                if isinstance(predicted_action_val, (np.ndarray, list)):
                    predicted_action_val = safe_to_scalar(predicted_action_val, default="")
                row['predicted_action'] = str(predicted_action_val) if predicted_action_val is not None else ""
            else:
                row['predicted_action'] = ""

            # predicted_next_state
            if 'predicted_changed_next_states' in non_tensor:
                predicted_next_state_val = non_tensor['predicted_changed_next_states'][i]
                if isinstance(predicted_next_state_val, (np.ndarray, list)):
                    predicted_next_state_val = safe_to_scalar(predicted_next_state_val, default="")
                row['predicted_next_state'] = str(predicted_next_state_val) if predicted_next_state_val is not None else ""
            else:
                row['predicted_next_state'] = ""

            # responses_text (从 batch 中解码得到)
            if i < len(responses_text):
                row['responses_text'] = responses_text[i]
            else:
                row['responses_text'] = ""

            #success
            if 'success' in non_tensor:
                success_val = non_tensor['success'][i]
                if isinstance(success_val, (np.ndarray, list)):
                    success_val = safe_to_scalar(success_val, default="")
                row['success'] = str(success_val) if success_val is not None else ""
            else:
                row['success'] = ""

            # format_reward_flags
            if 'format_reward_flags' in non_tensor:
                format_reward_val = non_tensor['format_reward_flags'][i]
                if isinstance(format_reward_val, (np.ndarray, list)):
                    format_reward_val = safe_to_scalar(format_reward_val, default=None)
                try:
                    row['format_reward_flags'] = float(format_reward_val) if format_reward_val is not None else ""
                except (ValueError, TypeError):
                    row['format_reward_flags'] = str(format_reward_val) if format_reward_val is not None else ""
            else:
                row['format_reward_flags'] = ""

            # task_progress_rewards
            if 'task_progress_rewards' in non_tensor:
                task_progress_val = non_tensor['task_progress_rewards'][i]
                if isinstance(task_progress_val, (np.ndarray, list)):
                    task_progress_val = safe_to_scalar(task_progress_val, default=None)
                try:
                    row['task_progress_rewards'] = float(task_progress_val) if task_progress_val is not None else ""
                except (ValueError, TypeError):
                    row['task_progress_rewards'] = str(task_progress_val) if task_progress_val is not None else ""
            else:
                row['task_progress_rewards'] = ""

            # inverse_dynamics_confidence
            if 'inverse_dynamics_confidence' in non_tensor:
                inverse_confidence_val = non_tensor['inverse_dynamics_confidence'][i]
                if isinstance(inverse_confidence_val, (np.ndarray, list)):
                    inverse_confidence_val = safe_to_scalar(inverse_confidence_val, default=None)
                try:
                    row['inverse_dynamics_confidence'] = float(inverse_confidence_val) if inverse_confidence_val is not None else ""
                except (ValueError, TypeError):
                    row['inverse_dynamics_confidence'] = str(inverse_confidence_val) if inverse_confidence_val is not None else ""
            else:
                row['inverse_dynamics_confidence'] = ""

            # prediction_rewards
            if 'prediction_rewards' in non_tensor:
                prediction_reward_val = non_tensor['prediction_rewards'][i]
                if isinstance(prediction_reward_val, (np.ndarray, list)):
                    prediction_reward_val = safe_to_scalar(prediction_reward_val, default=None)
                try:
                    row['prediction_rewards'] = float(prediction_reward_val) if prediction_reward_val is not None else ""
                except (ValueError, TypeError):
                    row['prediction_rewards'] = str(prediction_reward_val) if prediction_reward_val is not None else ""
            else:
                row['prediction_rewards'] = ""

            # inverse_dynamics_prompts
            if 'inverse_dynamics_prompts' in non_tensor:
                inverse_dynamics_prompts_val = non_tensor['inverse_dynamics_prompts'][i]
                if isinstance(inverse_dynamics_prompts_val, (np.ndarray, list)):
                    inverse_dynamics_prompts_val = safe_to_scalar(inverse_dynamics_prompts_val, default="")
                row['inverse_dynamics_prompts'] = str(inverse_dynamics_prompts_val) if inverse_dynamics_prompts_val is not None else ""
            else:
                row['inverse_dynamics_prompts'] = ""

            # additional_advantages (从batch.batch中获取，维度是batch_size*response_length，只取第一个值)
            if 'additional_advantages' in batch:
                additional_advantages_tensor = batch['additional_advantages']
                if isinstance(additional_advantages_tensor, torch.Tensor):
                    # 取每个样本的第一个值 (additional_advantages[i, 0])
                    if i < additional_advantages_tensor.shape[0]:
                        additional_advantages_val = additional_advantages_tensor[i, 0].detach().cpu().item()
                        row['additional_advantages'] = float(additional_advantages_val)
                    else:
                        row['additional_advantages'] = ""
                else:
                    row['additional_advantages'] = ""
            else:
                row['additional_advantages'] = ""

            # episode_lengths (从non_tensor_batch中获取)
            if 'episode_lengths' in non_tensor:
                episode_lengths_val = non_tensor['episode_lengths'][i]
                if isinstance(episode_lengths_val, (np.ndarray, list)):
                    episode_lengths_val = safe_to_scalar(episode_lengths_val, default=None)
                try:
                    row['episode_lengths'] = float(episode_lengths_val) if episode_lengths_val is not None else ""
                except (ValueError, TypeError):
                    row['episode_lengths'] = str(episode_lengths_val) if episode_lengths_val is not None else ""
            else:
                row['episode_lengths'] = ""

            # uid (从non_tensor_batch中获取)
            if 'uid' in non_tensor:
                uid_val = non_tensor['uid'][i]
                if isinstance(uid_val, (np.ndarray, list)):
                    uid_val = safe_to_scalar(uid_val, default="")
                row['uid'] = str(uid_val) if uid_val is not None else ""
            else:
                row['uid'] = ""

            # traj_uid (从non_tensor_batch中获取)
            if 'traj_uid' in non_tensor:
                traj_uid_val = non_tensor['traj_uid'][i]
                if isinstance(traj_uid_val, (np.ndarray, list)):
                    traj_uid_val = safe_to_scalar(traj_uid_val, default="")
                row['traj_uid'] = str(traj_uid_val) if traj_uid_val is not None else ""
            else:
                row['traj_uid'] = ""

            # step_group_uids (从non_tensor_batch中获取)
            if 'step_group_uids' in non_tensor:
                step_group_uids_val = non_tensor['step_group_uids'][i]
                if isinstance(step_group_uids_val, (np.ndarray, list)):
                    step_group_uids_val = safe_to_scalar(step_group_uids_val, default="")
                row['step_group_uids'] = str(step_group_uids_val) if step_group_uids_val is not None else ""
            else:
                row['step_group_uids'] = ""

            # step_rewards (从batch.batch中获取，维度是batch_size，取第i个值)
            if 'step_rewards' in batch:
                step_rewards_tensor = batch['step_rewards']
                if isinstance(step_rewards_tensor, torch.Tensor):
                    # step_rewards 是一维 tensor，直接取第i个值
                    if i < step_rewards_tensor.shape[0]:
                        step_rewards_val = step_rewards_tensor[i].detach().cpu().item()
                        row['step_rewards'] = float(step_rewards_val)
                    else:
                        row['step_rewards'] = ""
                else:
                    row['step_rewards'] = ""
            else:
                row['step_rewards'] = ""

            # step_advantages (从batch.batch中获取，维度是batch_size*response_length，取第一个值)
            if 'step_advantages' in batch:
                step_advantages_tensor = batch['step_advantages']
                if isinstance(step_advantages_tensor, torch.Tensor):
                    # 取每个样本的第一个值 (step_advantages[i, 0])
                    if i < step_advantages_tensor.shape[0]:
                        step_advantages_val = step_advantages_tensor[i, 0].detach().cpu().item()
                        row['step_advantages'] = float(step_advantages_val)
                    else:
                        row['step_advantages'] = ""
                else:
                    row['step_advantages'] = ""
            else:
                row['step_advantages'] = ""

            data_rows.append(row)

        # 创建 DataFrame
        df = pd.DataFrame(data_rows)
        
        # 如果存在原始索引，根据原始索引恢复顺序
        if 'original_indices' in non_tensor:
            try:
                original_indices = non_tensor['original_indices']
                # 确保 original_indices 是 numpy 数组
                if isinstance(original_indices, np.ndarray):
                    # 创建排序索引：根据 original_indices 的值排序
                    # 这样可以将数据恢复到原始顺序
                    sort_indices = np.argsort(original_indices)
                    df = df.iloc[sort_indices].reset_index(drop=True)
                    self.logger.info(f"已根据原始索引恢复数据顺序（共 {len(df)} 行）")
            except Exception as e:
                self.logger.warning(f"恢复原始顺序时出错: {e}，将使用当前顺序")

        # 确保列的顺序
        columns_order = [
            'prompt',
            'goal',
            'inverse_dynamics_prompts',
            'current_state',
            'admissible_actions',
            'next_state_gt',
            'action',
            'predicted_action',
            'predicted_next_state',
            'responses_text',
            'success',
            'format_reward_flags',
            'task_progress_rewards',
            'prediction_rewards',
            'step_rewards',
            'step_advantages',
            'additional_advantages',
            'episode_lengths',
            'uid',
            'traj_uid',
            'step_group_uids',
            'inverse_dynamics_confidence'
        ]

        # 只保留存在的列
        existing_columns = [col for col in columns_order if col in df.columns]
        df = df[existing_columns]

        # 导出到 Excel
        df.to_excel(output_path, index=False, engine='openpyxl')
        self.logger.info(f"数据已导出到: {output_path}")
        self.logger.info(f"共导出 {len(df)} 行数据，{len(df.columns)} 列")

        return df


    # # 在 fit 方法中调用
    # self.export_gen_batch_to_excel(
    #     gen_batch_output=gen_batch_output,
    #     output_path=f"output_step_{self.global_steps}.xlsx"
    # )
