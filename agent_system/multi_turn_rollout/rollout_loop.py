# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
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

import torch
import numpy as np
import copy
from agent_system.environments.prompts.alfworld import INVERSE_DYNAMICS_TEMPLATE, SYSTEM_PROMPT
from agent_system.environments.prompts.babyai import INVERSE_DYNAMICS_PROMPT as BABYAI_INVERSE_DYNAMICS_PROMPT
from agent_system.environments.prompts.webshop import WEBSHOP_INVERSE_DYNAMICS_TEMPLATE
from verl import DataProto
from verl.utils.dataset.rl_dataset import collate_fn
from verl.utils.model import compute_position_id_with_mask
import verl.utils.torch_functional as verl_F
from transformers import PreTrainedTokenizer
import uuid
from verl.models.transformers.qwen2_vl import get_rope_index
from agent_system.multi_turn_rollout.utils import process_image, to_list_of_dict, torch_to_numpy, filter_group_data
from agent_system.environments import EnvironmentManagerBase
from typing import List, Dict, Optional
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
import json
import re
from difflib import SequenceMatcher
import logging
import time
from agent_system.multi_turn_rollout.logger_utils import setup_level_logger, get_logger

class TrajectoryCollector:
    def __init__(self, config, tokenizer: PreTrainedTokenizer, processor=None):
        """
        Initialize the TrajectoryProcessor class.
        
        Parameters:
            config: Configuration object containing data processing settings
            tokenizer (PreTrainedTokenizer): Tokenizer for text encoding and decoding
            processor: Image processor for multimodal inputs
        """
        self.config = config
        self.tokenizer = tokenizer
        self.processor = processor

        self.system_prompt: str = SYSTEM_PROMPT
        
        # 初始化日志记录器
        # 从config中获取日志配置，如果不存在则使用默认值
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
            logger_name='TrajectoryCollector',
            log_dir=log_dir,
            console_level=console_level,
            enable_console=enable_console
        )

    def preprocess_single_sample(
        self,
        item: int,
        gen_batch: DataProto,
        obs: Dict,
    ):
        """
        Process a single observation sample, organizing environment observations (text and/or images) 
        into a format processable by the model.
        
        Parameters:
            item (int): Sample index in the batch
            gen_batch (DataProto): Batch data containing original prompts
            obs (Dict): Environment observation, may contain 'text', 'image', 'anchor' keys
        
        Returns:
            dict: Contains processed input data such as input_ids, attention_mask, etc.
        """

        raw_prompt = gen_batch.non_tensor_batch['raw_prompt'][item]
        data_source = gen_batch.non_tensor_batch['data_source'][item]
        
        # Get observation components
        obs_texts = obs.get('text', None)
        obs_images = obs.get('image', None)
        obs_anchors = obs.get('anchor', None)
        obs_text = obs_texts[item] if obs_texts is not None else None
        obs_image = obs_images[item] if obs_images is not None else None
        obs_anchor = obs_anchors[item] if obs_anchors is not None else None
        is_multi_modal = obs_image is not None

        _obs_anchor = torch_to_numpy(obs_anchor, is_object=True) if isinstance(obs_anchor, torch.Tensor) else obs_anchor

        # Build chat structure
        # obs_content = raw_prompt[0]['content']
        # if '<image>' in obs_content: 
        #     obs_content = obs_content.replace('<image>', '')

        # Build chat structure
        obs_content = ''
        if obs_text is not None:
            obs_content += obs_text
        else:
            self.logger.warning(f"No text observation found!")

        
        chat_messages = []
        #if self.system_prompt:
        #    chat_messages.append({"role": "system", "content": self.system_prompt})
        chat_messages.append({"role": "user", "content": obs_content})
        chat = np.array(chat_messages, dtype=object)
        
        # Apply chat template
        prompt_with_chat_template = self.tokenizer.apply_chat_template(
            chat,
            add_generation_prompt=True,
            tokenize=False
        )
        
        # Initialize return dict
        row_dict = {}
        
        # Process multimodal data
        if is_multi_modal:
            # Replace image placeholder with vision tokens
            raw_prompt = prompt_with_chat_template.replace('<image>', '<|vision_start|><|image_pad|><|vision_end|>')
            row_dict['multi_modal_data'] = {'image': [process_image(obs_image)]}
            image_inputs = self.processor.image_processor(row_dict['multi_modal_data']['image'], return_tensors='pt')
            image_grid_thw = image_inputs['image_grid_thw']
            row_dict['multi_modal_inputs'] = {key: val for key, val in image_inputs.items()}
            if image_grid_thw is not None:
                merge_length = self.processor.image_processor.merge_size**2
                index = 0
                while '<image>' in prompt_with_chat_template:
                    prompt_with_chat_template = prompt_with_chat_template.replace(
                        '<image>',
                        '<|vision_start|>' + '<|placeholder|>' * (image_grid_thw[index].prod() // merge_length) +
                        '<|vision_end|>',
                        1,
                    )
                    index += 1

                prompt_with_chat_template = prompt_with_chat_template.replace('<|placeholder|>',
                                                                                self.processor.image_token)

        else:
            raw_prompt = prompt_with_chat_template

        max_pl = self.config.data.max_prompt_length
        effective_truncation = self.config.data.truncation
        if effective_truncation == "error":
            n_tok = len(self.tokenizer.encode(prompt_with_chat_template, add_special_tokens=False))
            if n_tok > max_pl:
                effective_truncation = "left"
                preview_len = 400
                head = prompt_with_chat_template[:preview_len]
                tail = prompt_with_chat_template[-preview_len:] if len(prompt_with_chat_template) > preview_len else ""
                self.logger.error(
                    "[prompt_truncated] item=%s data_source=%s token_len=%s max_prompt_length=%s; "
                    "config truncation was error, applied left truncation. "
                    "head=%r ... tail=%r",
                    item,
                    data_source,
                    n_tok,
                    max_pl,
                    head,
                    tail,
                )
        
        input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(prompt=prompt_with_chat_template,
                                                                            tokenizer=self.tokenizer,
                                                                            max_length=max_pl,
                                                                            pad_token_id=self.tokenizer.pad_token_id,
                                                                            left_pad=True,
                                                                            truncation=effective_truncation,)
        
        

        if is_multi_modal:

            position_ids = [
                get_rope_index(
                    self.processor,
                    input_ids=input_ids[0],
                    image_grid_thw=image_grid_thw,
                    attention_mask=attention_mask[0],
                )
              ]  # (1, 3, seq_len)
        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > max_pl:
            if effective_truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-max_pl:]
            elif effective_truncation == "right":
                raw_prompt_ids = raw_prompt_ids[:max_pl]
            elif effective_truncation == "middle":
                left_half = max_pl // 2
                right_half = max_pl - left_half
                raw_prompt_ids = raw_prompt_ids[:left_half] + raw_prompt_ids[-right_half:]
            elif effective_truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {max_pl}.")

        # Build final output dict
        row_dict.update({
            'input_ids': input_ids[0],
            'attention_mask': attention_mask[0],
            'position_ids': position_ids[0],
            'raw_prompt_ids': raw_prompt_ids,
            'anchor_obs': _obs_anchor,
            'index': item,
            'data_source': data_source
        })

        if self.config.data.get('return_raw_chat', False):
            row_dict['raw_prompt'] = chat.tolist()
        
        return row_dict

    def preprocess_batch(
        self,
        gen_batch: DataProto, 
        obs: Dict, 
    ) -> DataProto:
        """
        Process a batch of observation samples, converting environment observations into model-processable format.
        
        Parameters:
            gen_batch (DataProto): Batch data containing original prompts
            obs (Dict): Environment observation dictionary
                - 'text' (None or List[str]): Text observation data
                - 'image' (np.ndarray or torch.Tensor): Image observation data
                - 'anchor' (None or Any): Anchor observation without any histories or additional info. (for GiGPO only).
        
        Returns:
            DataProto: Contains processed batch data with preserved metadata
        """
        batch_size = len(gen_batch.batch['input_ids'])
        processed_samples = []
        
        # Process each sample in parallel
        for item in range(batch_size):
            # Extract per-sample observations
            processed = self.preprocess_single_sample(
                item=item,
                gen_batch=gen_batch,
                obs=obs,
            )
            processed_samples.append(processed)
        
        # Aggregate batch data
        batch = collate_fn(processed_samples)
        
        # Create DataProto with preserved metadata
        new_batch = DataProto.from_single_dict(
            data=batch,
            meta_info=gen_batch.meta_info
        )

        return new_batch

# 逆动力学相关的prompt
    def preprocess_inverse_dynamics_prompt(
        self,
        prompt_text: str,
        item: int = 0,
    ):
        """
        Process inverse dynamics prompt text into LLM input format.
        
        Parameters:
            prompt_text (str): Formatted inverse dynamics prompt string
            item (int): Sample index (for batch processing compatibility)
        
        Returns:
            dict: Contains processed input data such as input_ids, attention_mask, position_ids, etc.
        """
        # Build chat structure
        chat_messages = []
        #if self.system_prompt:
            #chat_messages.append({"role": "system", "content": self.system_prompt})
        chat_messages.append({"role": "user", "content": prompt_text})
        chat = np.array(chat_messages, dtype=object)
        
        # Apply chat template
        prompt_with_chat_template = self.tokenizer.apply_chat_template(
            chat,
            add_generation_prompt=True,
            tokenize=False
        )
        
        # Tokenize and postprocess
        # 对于逆动力学prompt，如果配置为error且长度超限，使用left截断（保留最近的状态信息）
        truncation_strategy = self.config.data.truncation
        if truncation_strategy == "error":
            # 先检查长度，如果超过限制，使用left截断策略
            # 编码以检查长度（不添加special tokens，因为tokenize_and_postprocess_data会处理）
            test_ids = self.tokenizer.encode(prompt_with_chat_template, add_special_tokens=False)
            if len(test_ids) > self.config.data.max_prompt_length:
                self.logger.error(
                    f"Inverse dynamics prompt length {len(test_ids)} exceeds max_length {self.config.data.max_prompt_length}, "
                    f"using left truncation to preserve recent state information. prompt_with_chat_template: {prompt_with_chat_template}"
                )
                truncation_strategy = "left"
        
        input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(
            prompt=prompt_with_chat_template,
            tokenizer=self.tokenizer,
            max_length=self.config.data.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=truncation_strategy,
        )
        
        # Compute position ids
        position_ids = compute_position_id_with_mask(attention_mask)
        
        # Encode raw prompt for reference
        raw_prompt_ids = self.tokenizer.encode(prompt_with_chat_template, add_special_tokens=False)
        if len(raw_prompt_ids) > self.config.data.max_prompt_length:
            if self.config.data.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.config.data.max_prompt_length :]
            elif self.config.data.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.config.data.max_prompt_length]
            elif self.config.data.truncation == "middle":
                left_half = self.config.data.max_prompt_length // 2
                right_half = self.config.data.max_prompt_length - left_half
                raw_prompt_ids = raw_prompt_ids[:left_half] + raw_prompt_ids[-right_half:]
            elif self.config.data.truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.config.data.max_prompt_length}.")
        
        # Build final output dict
        row_dict = {
            'input_ids': input_ids[0],
            'attention_mask': attention_mask[0],
            'position_ids': position_ids[0],
            'raw_prompt_ids': raw_prompt_ids,
            'index': item,
        }
        
        if self.config.data.get('return_raw_chat', False):
            row_dict['raw_prompt'] = chat.tolist()
        
        return row_dict

# 逆动力学相关的prompt批量处理
    def preprocess_inverse_dynamics_batch(
        self,
        prompt_texts: List[str],
    ) -> DataProto:
        """
        Process a batch of inverse dynamics prompts into LLM input format.
        
        Parameters:
            prompt_texts (List[str]): List of formatted inverse dynamics prompt strings
        
        Returns:
            DataProto: Contains processed batch data ready for LLM input
        """
        batch_size = len(prompt_texts)
        processed_samples = []
        
        # Process each prompt in the batch
        for item in range(batch_size):
            processed = self.preprocess_inverse_dynamics_prompt(
                prompt_text=prompt_texts[item],
                item=item,
            )
            processed_samples.append(processed)
        
        # Aggregate batch data
        batch = collate_fn(processed_samples)
        
        # Create DataProto
        new_batch = DataProto.from_single_dict(
            data=batch,
            meta_info={}
        )
        
        return new_batch


    def gather_rollout_data(
            self,
            total_batch_list: List[List[Dict]],
            episode_rewards: np.ndarray,
            episode_lengths: np.ndarray,
            success: Dict[str, np.ndarray],
            traj_uid: np.ndarray,
            tool_callings: np.ndarray,
            ) -> DataProto:
        """
        Collect and organize trajectory data, handling batch size adjustments to meet parallel training requirements.
        
        Parameters:
            total_batch_list (List[List[Dict]): List of trajectory data for each environment
            episode_rewards (np.ndarray): Total rewards for each environment
            episode_lengths (np.ndarray): Total steps for each environment
            success (Dict[str, np.ndarray]): Success samples for each environment
            traj_uid (np.ndarray): Trajectory unique identifiers
            tool_callings (np.ndarray): Number of tool callings for each environment
        Returns:
            DataProto: Collected and organized trajectory data
        """
        batch_size = len(total_batch_list)

        success_rate = {}
        for key, value in success.items():
            success_rate[key] = np.mean(value)
        
        effective_batch = []
        for bs in range(batch_size):
            # sum the rewards for each data in total_batch_list[bs]
            for data in total_batch_list[bs]:
                assert traj_uid[bs] == data['traj_uid'], "data is not from the same trajectory"
                if data['active_masks']:
                    # episode_rewards
                    data['episode_rewards'] = episode_rewards[bs]
                    # episode_lengths
                    data['episode_lengths'] = episode_lengths[bs]
                    # tool_callings
                    data['tool_callings'] = tool_callings[bs]
                    # success_rate
                    for key, value in success_rate.items():
                        data[key] = value
                    # success (每一步的具体值，类似traj_uid的存储方式)
                    # 优先使用success_rate，如果不存在则使用第一个key
                    if 'success_rate' in success:
                        data['success'] = success['success_rate'][bs]
                    elif len(success) > 0:
                        first_key = list(success.keys())[0]
                        data['success'] = success[first_key][bs]

                    effective_batch.append(data)
            
        # Convert trajectory data to DataProto format
        gen_batch_output = DataProto.from_single_dict(
            data=collate_fn(effective_batch)
        )
        return gen_batch_output

    def vanilla_multi_turn_loop(
            self,
            gen_batch: DataProto, 
            actor_rollout_wg, 
            envs: EnvironmentManagerBase,
            inverse_dynamics_wg=None,
            ) -> DataProto:
        """
        Collects trajectories through parallel agent-environment agent_loop.
        Parameters:
            gen_batch (DataProto): Initial batch with prompts to start the agent_loop
            actor_rollout_wg (WorkerGroup): Worker group containing the actor model for policy decisions
            envs (EnvironmentManagerBase): Environment manager containing parallel environment instances
            inverse_dynamics_wg (WorkerGroup, optional): Worker group for inverse dynamics model
        
        Returns:
            total_batch_list (List[Dict]): List of trajectory data for each environment
            episode_rewards (np.ndarray): Total rewards for each environment
            episode_lengths (np.ndarray): Total steps for each environment
            success (Dict[str, np.ndarray]): Success samples for each environment
            traj_uid (np.ndarray): Trajectory unique identifiers
        """
        # breakpoint()
        batch_size = len(gen_batch.batch)
        # Initial observations from the environment
        obs, infos = envs.reset(kwargs=gen_batch.non_tensor_batch.pop('env_kwargs', None))

        lenght_obs = len(obs['text']) if obs['text'] is not None else len(obs['image'])
        assert len(gen_batch.batch) == lenght_obs, f"gen_batch size {len(gen_batch.batch)} does not match obs size {lenght_obs}"

        # 状态预测的方式，一个是计算相似度，另外一个直接匹配：similarity或者 full_match，或者match，只匹配改变的的状态
        # 从配置文件中读取，如果不存在则使用默认值 "match"
        pred_state_reward_choose = getattr(self.config.algorithm, 'pred_state_reward_choose', 'match')
        self.logger.info(f"[reward_system] 奖励计算方式：pred_state_reward_choose={pred_state_reward_choose}")

        # 提取 goal 信息（从环境管理器或 infos 中）
        goals = []
        env_name_lower = self.config.env.env_name.lower()
        
        if hasattr(envs, 'tasks') and envs.tasks:
            # 从环境管理器的 tasks 属性获取（AlfWorld 和 BabyAI 都支持）
            goals = envs.tasks
        elif infos and len(infos) > 0:
            # 尝试从 infos 中获取 goal
            for info in infos:
                goal = info.get('goal', info.get('task', info.get('task_description', info.get('mission', None))))
                if goal is None:
                    # 如果 infos 中没有，尝试从观察文本中提取（对于 AlfWorld）
                    if "alfworld" in env_name_lower and 'text' in obs and obs['text'] is not None:
                        text_obs = obs['text'][len(goals)] if len(goals) < len(obs['text']) else ""
                        task_start = text_obs.find('Your task is to: ')
                        if task_start != -1:
                            goal = text_obs[task_start + len('Your task is to: '):].strip()
                goals.append(goal if goal is not None else "")
        else:
            # 如果没有找到 goal，使用空字符串
            goals = [""] * batch_size
        
        # 确保 goals 长度匹配 batch_size
        if len(goals) != batch_size:
            if len(goals) < batch_size:
                goals = goals + [""] * (batch_size - len(goals))
            else:
                goals = goals[:batch_size]
        
        if self.config.env.rollout.n > 0: # env grouping
            uid_batch = []
            for i in range(batch_size):
                if i % self.config.env.rollout.n == 0:
                    uid = str(uuid.uuid4())
                uid_batch.append(uid)
            uid_batch = np.array(uid_batch, dtype=object)
        else: # no env grouping, set all to the same uid
            uid = str(uuid.uuid4())
            uid_batch = np.array([uid for _ in range(len(gen_batch.batch))], dtype=object)
        is_done = np.zeros(batch_size, dtype=bool)
        traj_uid = np.array([str(uuid.uuid4()) for _ in range(batch_size)], dtype=object)
        total_batch_list = [[] for _ in range(batch_size)]
        total_infos = [[] for _ in range(batch_size)]
        episode_lengths = np.zeros(batch_size, dtype=np.float32)
        episode_rewards = np.zeros(batch_size, dtype=np.float32)
        tool_callings = np.zeros(batch_size, dtype=np.float32)
        env_name_lower = self.config.env.env_name.lower()
        self.logger.info(">>>>>>>>>>>>>> Trajectory collection loop <<<<<<<<<<<<<<")
        for _step in range(self.config.env.max_steps):
            step_start_time = time.time()  # 记录整个step的开始时间
            state_prediction_time = 0.0  # 初始化状态预测时间
            action_prediction_time = 0.0  # 初始化动作预测时间
            active_masks = np.logical_not(is_done)
            # tokenize the prompt
            batch = self.preprocess_batch(gen_batch=gen_batch, obs=obs)
            
            batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
            if "multi_modal_data" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("multi_modal_data")
            if "raw_prompt" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("raw_prompt")
            if "tools_kwargs" in batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("tools_kwargs")
            batch_input = batch.pop(
                batch_keys=batch_keys_to_pop,
                non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
            )

            batch_input.meta_info = gen_batch.meta_info

            
            # pad to be divisible by dp_size
            batch_input_padded, pad_size = pad_dataproto_to_divisor(batch_input, actor_rollout_wg.world_size)
            state_prediction_start_time = time.time()  # 记录状态预测开始时间state_prediction_start_time = time.time()  # 记录状态预测开始时间
            batch_output_padded = actor_rollout_wg.generate_sequences(batch_input_padded)
            state_prediction_time = time.time() - state_prediction_start_time  # 计算状态预测耗时
            # # unpad
            batch_output = unpad_dataproto(batch_output_padded, pad_size=pad_size)

            batch.non_tensor_batch['uid'] = uid_batch
            batch.non_tensor_batch['traj_uid'] = traj_uid

            batch = batch.union(batch_output)
            
            # ========== 状态预测处理 ==========
            # 如果启用状态预测，提取预测的下一个状态
            if self.config.algorithm.get("state_prediction_enable", False):          
                # 解码 responses 为文本
                responses_text = self.tokenizer.batch_decode(batch.batch['responses'], skip_special_tokens=True)

                def parse_next_state_response(answer_content: str) -> Optional[dict]:
                    """解析 Next State Proposer 的输出"""
                    try:
                        parsed = json.loads(answer_content)
                        # 如果解析结果是 None（例如 "null"），返回空字典
                        if parsed is None:
                            return {}
                        return parsed
                    except json.JSONDecodeError:
                        pass
                    
                    json_pattern = r'\{[\s\S]*\}'
                    match = re.search(json_pattern, answer_content)
                    if match:
                        try:
                            parsed = json.loads(match.group())
                            # 如果解析结果是 None，返回空字典
                            if parsed is None:
                                return {}
                            return parsed
                        except json.JSONDecodeError:
                            pass
                    return {}
                predicted_changed_next_states = []
                # 根据环境类型提取预测状态字段
                for i, response_text_all in enumerate(responses_text):
                    response_text=""
                    if responses_text[i] is not None and isinstance(responses_text[i], str):
                        # 使用正则表达式提取<answer>标签内的内容
                        answer_pattern = r'<answer>(.*?)</answer>'
                        match = re.search(answer_pattern, response_text_all, re.DOTALL | re.IGNORECASE)
                        
                        if match:
                            response_text = match.group(1).strip()
                    try:
                        changed_dict=parse_next_state_response(response_text)
                        if changed_dict is None or len(changed_dict) == 0:
                            self.logger.debug(f"[reward_system] step={_step+1} total_dict is None,responses_text[i]={responses_text[i]}")
                    except Exception as e:
                        self.logger.error(f"[reward_system] step={_step+1} Error extracting predicted next state,responses_text[i]={responses_text[i]},报错信息： {e}", exc_info=True)
                        changed_dict = {}
                    predicted_changed_next_states.append(changed_dict)
                # 存储预测的下一个状态到 non_tensor_batch
                # 根据环境类型选择不同的 current_state 获取方式
                if "alfworld" in env_name_lower:
                    # ALFworld 环境：使用 state_managers 获取状态
                    batch.non_tensor_batch['current_state'] = np.array([envs.state_managers[i].get_state() for i in range(batch_size)], dtype=object)
                elif "babyai" in env_name_lower:
                    # BabyAI 环境：从 infos 列表中提取 agent_state
                    # infos 是一个列表，每个元素是一个字典，包含 'current_state' 字段
                    current_state = [info.get('current_state', {}) for info in infos]
                    batch.non_tensor_batch['current_state'] = np.array(current_state, dtype=object)
                elif "webshop" in env_name_lower:
                    # Webshop: 当前 step 执行动作前的状态 = 上一步执行完后的状态
                    # 因此应该优先使用 `state_json`（动作后），而不是 `prev_state_json`（动作前）。
                    current_state = [info.get('state_json', info.get('prev_state_json', {})) for info in infos]
                    batch.non_tensor_batch['current_state'] = np.array(current_state, dtype=object)
                else:
                    # 默认方式
                    batch.non_tensor_batch['current_state'] = obs['anchor']
                batch.non_tensor_batch['predicted_next_state'] = responses_text
                batch.non_tensor_batch['predicted_changed_next_states'] = np.array(predicted_changed_next_states, dtype=object)

            # ========== 逆动力学处理 ==========
            self.use_inverse_dynamics = self.config.algorithm.get("use_inverse_dynamics", False)
            # 任务进度奖励开关：默认开启，可通过配置关闭
            # self.enable_task_progress_reward = self.config.algorithm.get("enable_task_progress_reward", True)
            self.enable_task_progress_reward = False
            
            if self.config.algorithm.state_prediction_enable and self.use_inverse_dynamics: 
                # 获取合法动作列表
                if "webshop" in env_name_lower:
                    admissible_actions = [
                        envs.format_avail_actions(info.get("available_actions", {}))
                        for info in infos
                    ]
                else:
                    admissible_actions = envs.envs.get_admissible_commands
                batch.non_tensor_batch['admissible_actions'] = np.array(admissible_actions, dtype=object)  
                current_states = batch.non_tensor_batch['current_state'] 
                full_pred_next_states = []
                format_reward_flags = []  # 格式奖励标记：是否成功提取changed_fields
                task_progress_rewards = []  # 任务进度奖励
                
                for i in range(batch_size):
                    # 从responses_text中提取<answer>标签内的JSON，
                    try:
                        changed_fields = predicted_changed_next_states[i]
                        # 判断是否成功提取到有效的changed_fields（格式奖励）,如果changed_fields不为空且包含目标字段，则认为提取成功
                        has_valid_format = bool(changed_fields)
                        format_reward = 0 if has_valid_format else -1.0
                        if format_reward < 0:
                            answer_content=""
                            if responses_text[i] is not None and isinstance(responses_text[i], str):
                                # 使用正则表达式提取<answer>标签内的内容
                                answer_pattern = r'<answer>(.*?)</answer>'
                                match = re.search(answer_pattern, responses_text[i], re.DOTALL | re.IGNORECASE)
                                if match:
                                    answer_content = match.group(1).strip()
                            self.logger.debug(f"[reward_system] step={_step+1} format_reward={format_reward}, changed_fields={changed_fields},answer_content={answer_content}")
                        format_reward_flags.append(format_reward)
                        # 根据预测的变化部分，计算预测的下一个状态 current_state_copy
                        current_state_copy = copy.deepcopy(current_states[i])
                        pred_next_state = self.apply_delta_to_state(current_state_copy, changed_fields)  
                        if "babyai" in env_name_lower:
                            # 修正 pos 坐标：如果 next_state 中的 pos 发生了变化，根据 facing 方向验证并修正
                            # 这确保 forward 动作后的坐标计算是正确的
                            self.correct_pos_for_forward(pred_next_state, current_state_copy)

                        # 计算任务进度奖励：如果格式奖励为-1.0（格式不对），任务进度奖励为0
                        # 如果开关关闭，则不计算任务进度奖励，直接给0
                        if not self.enable_task_progress_reward:
                            task_progress_rewards.append(0.0)
                        elif format_reward < 0:
                            task_progress_rewards.append(0.0)
                        else:
                            # 格式正确，计算任务进度奖励
                            try:
                                if hasattr(envs, 'reward_systems') and envs.reward_systems is not None and i < len(envs.reward_systems):
                                    reward_result = envs.reward_systems[i].calculate_reward(current_state, pred_next_state)
                                    task_progress_reward = reward_result.get("reward", 0.0)
                                    if task_progress_reward<0: 
                                        self.logger.debug(f"[reward_system] step={_step+1} reward_result={reward_result},current_state={current_state},full_next_state={pred_next_state}")  
                                    task_progress_rewards.append(float(task_progress_reward))
                                else:
                                    task_progress_rewards.append(0.0)  # 如果没有reward_system，给0奖励
                            except Exception as e:
                                self.logger.error(f"[reward_system] Error calculating task progress reward for sample {i}, error: {e}", exc_info=True)
                                task_progress_rewards.append(0.0)
                    except Exception as e:
                        self.logger.error(f"[reward_system] Error merging next state,responses_text[i]={responses_text[i]},报错信息： {e}", exc_info=True)
                        format_reward_flags.append(-1.0)  # 提取失败，给负奖励
                        task_progress_rewards.append(0.0)  # 格式不对，任务进度奖励为0
                        pred_next_state = current_state_copy
                    full_pred_next_states.append(pred_next_state)
                
                # 存储格式奖励标记到non_tensor_batch
                batch.non_tensor_batch['format_reward_flags'] = np.array(format_reward_flags, dtype=np.float32)
                # 存储任务进度奖励到non_tensor_batch
                batch.non_tensor_batch['task_progress_rewards'] = np.array(task_progress_rewards, dtype=np.float32)
                # 存储full_pred_next_states以便后续使用
                batch.non_tensor_batch['full_pred_next_states'] = np.array([json.dumps(state) if isinstance(state, dict) else str(state) for state in full_pred_next_states], dtype=object)
                
                # 构建逆动力学 prompt：仅 WebShop 使用 state_delta，其它环境保持使用完整 next_state
                inverse_targets = batch.non_tensor_batch['predicted_changed_next_states'] if "webshop" in env_name_lower else full_pred_next_states
                inverse_dynamics_prompts = self.build_inverse_dynamics_prompt(
                    current_states, 
                    inverse_targets,
                    admissible_actions, 
                    envs.tasks,
                    env_name=env_name_lower
                )
                batch.non_tensor_batch['inverse_dynamics_prompts'] = np.array(inverse_dynamics_prompts, dtype=object)
                
                inverse_dynamics_batch=self.preprocess_inverse_dynamics_batch(inverse_dynamics_prompts)
                batch_inverse_dynamics_input = inverse_dynamics_batch.pop(
                    batch_keys=batch_keys_to_pop,
                    non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                )

                batch_inverse_dynamics_input.meta_info = {**gen_batch.meta_info, "adapter_name": "inverse"}

                lora_int_id = getattr(actor_rollout_wg, "lora_ids", {}).get("inverse", None)
                if lora_int_id is not None:
                    batch_inverse_dynamics_input.meta_info["lora_int_id"] = lora_int_id

                # 将 admissible_actions 传递到 meta_info 中用于约束解码
                # admissible_actions 是 List[List[str]]，每个 batch item 有自己的 action 列表
                # normalize_admissible_actions 会过滤掉 help，所以直接传递即可
                batch_inverse_dynamics_input.meta_info['admissible_actions'] = admissible_actions

                # pad to be divisible by dp_size
                batch_inverse_dynamics_input_padded, pad_size = pad_dataproto_to_divisor(batch_inverse_dynamics_input, actor_rollout_wg.world_size)
                
                # 对 padded 数据也需要扩展 admissible_actions（如果 pad_size > 0，需要重复最后一个）
                if pad_size > 0:
                    padded_admissible_actions = list(admissible_actions) + [admissible_actions[-1]] * pad_size
                    batch_inverse_dynamics_input_padded.meta_info['admissible_actions'] = padded_admissible_actions
                
                # 使用 actor_rollout_wg 通过 inverse adapter 预测action
                # 设置 adapter_name 到 meta_info，然后调用 generate_sequences（它有装饰器支持分发）
                # generate_sequences 方法会从 self.lora_ids 中获取对应的 lora_int_id
                batch_inverse_dynamics_input_padded.meta_info["adapter_name"] = "inverse"
                action_prediction_start_time = time.time()  # 记录动作预测开始时间
                batch_inverse_dynamics_output_padded = actor_rollout_wg.generate_sequences(batch_inverse_dynamics_input_padded)                
                action_prediction_time = time.time() - action_prediction_start_time  # 计算动作预测耗时
                # # unpad
                batch_inverse_dynamics_output = unpad_dataproto(batch_inverse_dynamics_output_padded, pad_size=pad_size)
                inverse_dynamics_batch=inverse_dynamics_batch.union(batch_inverse_dynamics_output)
                text_actions = self.tokenizer.batch_decode(inverse_dynamics_batch.batch['responses'], skip_special_tokens=True)
                
                # 计算逆动力学预测的置信度（用于预测奖励阈值判断）
                if 'rollout_log_probs' in inverse_dynamics_batch.batch:
                    rollout_log_probs = inverse_dynamics_batch.batch['rollout_log_probs']  # (B, R)
                    responses = inverse_dynamics_batch.batch['responses']  # (B, R)
                    
                    # 创建response mask（去除padding tokens）
                    pad_token_id = gen_batch.meta_info.get("pad_token_id", self.tokenizer.pad_token_id)
                    response_mask = (responses != pad_token_id).to(dtype=rollout_log_probs.dtype)  # (B, R)
                    
                    # 计算每个样本的平均logprob（只对有效token）
                    # 先计算sum，然后除以有效token数量
                    masked_log_probs = rollout_log_probs * response_mask  # (B, R)
                    sum_log_probs = masked_log_probs.sum(dim=-1)  # (B,)
                    num_valid_tokens = response_mask.sum(dim=-1).clamp(min=1.0)  # (B,)
                    avg_log_probs = sum_log_probs / num_valid_tokens  # (B,)
                    
                    # 将平均logprob转换为平均概率（exp然后平均，或直接exp平均logprob）
                    # 使用几何平均：exp(mean(log_prob)) = mean(prob)的几何平均
                    # 这里使用算术平均的概率近似：exp(avg_logprob) ≈ mean(exp(logprob))
                    avg_probs = torch.exp(avg_log_probs).detach().cpu().numpy()  # (B,)
                    batch.non_tensor_batch['inverse_dynamics_confidence'] = avg_probs
                else:
                    # 如果没有rollout_log_probs，设置置信度为1.0（不进行阈值过滤）
                    batch.non_tensor_batch['inverse_dynamics_confidence'] = np.ones(len(text_actions), dtype=np.float32)

                # 计算π2对action的log概率 (用于importance sampling)
                # 如果使用概率权重，则准备计算log_prob所需的数据
                if self.config.inverse_dynamics.use_inverse_weight:
                    log_prob_dict = {
                        'input_ids': inverse_dynamics_batch.batch['input_ids'],
                        'attention_mask': inverse_dynamics_batch.batch['attention_mask'],
                        'position_ids': inverse_dynamics_batch.batch['position_ids'],
                        'responses': inverse_dynamics_batch.batch['responses'],
                    }
                    # 如果有generation_log_probs（生成时计算的），也传递过去以避免重复计算
                    if 'rollout_log_probs' in inverse_dynamics_batch.batch:
                        log_prob_dict['generation_log_probs'] = inverse_dynamics_batch.batch['rollout_log_probs']
                    
                    log_prob_data = DataProto.from_single_dict(log_prob_dict)
                    log_prob_data.meta_info = {
                        'micro_batch_size': gen_batch.meta_info.get('micro_batch_size', 8),
                        'temperature': gen_batch.meta_info.get('temperature', 1.0),
                        'use_dynamic_bsz': False,
                    }
                    
                    # pad to be divisible by dp_size
                    log_prob_data_padded, log_prob_pad_size = pad_dataproto_to_divisor(log_prob_data, actor_rollout_wg.world_size)
                    
                    # 调用逆动力学模型计算log_prob
                    log_prob_output_padded = actor_rollout_wg.compute_log_prob_inverse(log_prob_data_padded)
                    
                    # unpad
                    log_prob_output = unpad_dataproto(log_prob_output_padded, pad_size=log_prob_pad_size)
                    
                    # 存储到batch中供后续使用
                    inverse_dynamics_batch.batch['inv_dyn_log_probs'] = log_prob_output.batch['inv_dyn_log_probs']
                    if 'inv_dyn_entropy' in log_prob_output.batch:
                        inverse_dynamics_batch.batch['inv_dyn_entropy'] = log_prob_output.batch['inv_dyn_entropy']

                    # 计算并保存序列级 logprob（mask 掉 padding / eos 之后的无效 token）
                    if "inv_dyn_log_probs" in inverse_dynamics_batch.batch:
                        inv_dyn_log_probs = inverse_dynamics_batch.batch["inv_dyn_log_probs"]  # (B, R)
                        resp_len = inv_dyn_log_probs.size(1)
                        if "attention_mask" in inverse_dynamics_batch.batch:
                            # attention_mask 是 prompt+response 的 mask，response 部分在最后 resp_len 个位置
                            response_mask = inverse_dynamics_batch.batch["attention_mask"][:, -resp_len:]
                            response_mask = response_mask.to(dtype=inv_dyn_log_probs.dtype)
                        else:
                            # 兜底：如果没有 attention_mask，就用 pad_token_id 做近似 mask
                            pad_token_id = gen_batch.meta_info.get("pad_token_id", self.tokenizer.pad_token_id)
                            response_mask = (inverse_dynamics_batch.batch["responses"] != pad_token_id).to(dtype=inv_dyn_log_probs.dtype)

                        # 序列级 logprob = sum_t log p(token_t | prefix)，只对 mask==1 的 token 求和
                        inverse_dynamics_batch.batch["inv_dyn_seq_logprob"] = (inv_dyn_log_probs * response_mask).sum(dim=-1)  # (B,)

                    inv_dyn_seq_logprob = inverse_dynamics_batch.batch["inv_dyn_seq_logprob"].detach().cpu().tolist()
                    
                    # 将action sequence log概率存入batch便于后续计算权重
                    batch.non_tensor_batch["inv_dyn_seq_logprob"] = inv_dyn_seq_logprob
                
                # 使用 constrained decoding 后，生成的 action 已经保证在合法动作列表中
                # 不再需要后处理的字符串匹配 fallback 逻辑
                # 只需要进行基本的格式清理（去除可能的引号和空白）
                cleaned_text_actions = []
                for predicted_action in text_actions:
                    # 基本的格式清理
                    action_clean = (predicted_action or "").strip()
                    # 去除可能的引号
                    if action_clean.startswith("'") and action_clean.endswith("'") and len(action_clean) >= 2:
                        action_clean = action_clean[1:-1].strip()
                    if action_clean.startswith('"') and action_clean.endswith('"') and len(action_clean) >= 2:
                        action_clean = action_clean[1:-1].strip()
                    # 合并空白
                    action_clean = " ".join(action_clean.split())
                    cleaned_text_actions.append(action_clean)
                batch.non_tensor_batch['predicted_action'] = np.array(text_actions, dtype=object)
                # print(self.tokenizer.batch_decode(unpad_dataproto(actor_rollout_wg.generate_sequences(batch_inverse_dynamics_input_padded),pad_size=pad_size).batch['responses'], skip_special_tokens=True))
                # 替换原来的 text_actions
                text_actions = cleaned_text_actions

            else:
                text_actions = self.tokenizer.batch_decode(batch.batch['responses'], skip_special_tokens=True)
            next_obs, rewards, dones, infos = envs.step(text_actions)

            
            if len(rewards.shape) == 2:
                rewards = rewards.squeeze(1)
            if len(dones.shape) == 2:
                # dones is numpy, delete a dimension
                dones = dones.squeeze(1)

            if 'is_action_valid' in infos[0]:
                batch.non_tensor_batch['is_action_valid'] = np.array([info['is_action_valid'] for info in infos], dtype=bool)
            else:
                batch.non_tensor_batch['is_action_valid'] = np.ones(batch_size, dtype=bool)

            if 'tool_calling' in infos[0]:
                tool_callings[active_masks] += np.array([info['tool_calling'] for info in infos], dtype=np.float32)[active_masks]
            # Create reward tensor, only assign rewards for active environments
            # episode_rewards += torch_to_numpy(rewards) * torch_to_numpy(active_masks)
            episode_rewards[active_masks] += torch_to_numpy(rewards)[active_masks]
            episode_lengths[active_masks] += 1

            assert len(rewards) == batch_size, f"env should return rewards for all environments, got {len(rewards)} rewards for {batch_size} environments"
            batch.non_tensor_batch['rewards'] = torch_to_numpy(rewards, is_object=True)
            batch.non_tensor_batch['active_masks'] = torch_to_numpy(active_masks, is_object=True)
            # 增加action到batch中
            batch.non_tensor_batch['action'] = np.array(text_actions, dtype=object)
            
            # 解码 prompt 文本并存储到 batch 中
            if 'prompts' in batch.batch:
                prompts_text = self.tokenizer.batch_decode(batch.batch['prompts'], skip_special_tokens=True)
                batch.non_tensor_batch['prompt'] = np.array(prompts_text, dtype=object)
            
            # 添加 goal 到 batch 中（每个步骤都保存，因为 goal 在整个轨迹中保持不变）
            batch.non_tensor_batch['goal'] = np.array(goals, dtype=object)
            
            # ========== 状态预测奖励计算 ==========
            # 添加真实的下一个状态到 batch 中（用于状态预测 loss）
            # next_obs 是执行 action 后环境返回的下一个状态
            if self.config.algorithm.get("state_prediction_enable", False):
                # 获取下一个状态的文本（优先使用 anchor，如果没有则使用 text）
                next_state_texts = []
                if 'anchor' in next_obs and next_obs['anchor'] is not None:
                    next_state_texts = next_obs['anchor']
                elif 'text' in next_obs and next_obs['text'] is not None:
                    next_state_texts = next_obs['text']
                else:
                    next_state_texts = [""] * batch_size
                
                # 确保长度匹配
                if len(next_state_texts) != batch_size:
                    if len(next_state_texts) < batch_size:
                        next_state_texts = next_state_texts + [""] * (batch_size - len(next_state_texts))
                    else:
                        next_state_texts = next_state_texts[:batch_size]
                
                # 存储到 non_tensor_batch 中，gt是ground truth的意思
                next_state_gt_list = []
                # WebShop 专用：存储 ground-truth state delta，供后续 SFT 构建逆动力学样本使用
                state_delta_gt_list = []
                # 存储预测状态一致性奖励（预测s'奖励）
                prediction_rewards = []   
                # 获取predicted_changed_next_states用于比较
                predicted_changed_next_states = batch.non_tensor_batch.get('predicted_changed_next_states', None)
                
                # 获取逆动力学预测的置信度（用于阈值判断）
                inverse_dynamics_confidence = batch.non_tensor_batch.get('inverse_dynamics_confidence', None)
                
                # 预测奖励置信度阈值：只有当逆动力学预测的置信度大于此阈值时，才计算预测奖励
                # 取值范围: 0.0-1.0，设置为0.0表示不进行阈值过滤
                PREDICTION_REWARD_CONFIDENCE_THRESHOLD = 0.0


                def calculate_match_reward(curent_state_compare,gt_state, changed_fields,env_name_lower):
                    """
                    Args:
                        gt_state: 真实状态字典
                        pred_state: 预测状态字典
                        env_type: 'alfworld' 或 'babyai'
                    """
                    #过滤规则
                    try:
                        if len(changed_fields) == 0:
                            return 0
                    
                        if "alfworld" in env_name_lower:
                            if 'current_position' in changed_fields:
                                # 安全获取current_position字典，如果为None则使用空字典
                                current_position_cur = curent_state_compare.get('current_position') or {}
                                current_position_pred = changed_fields.get('current_position') or {}
                                current_position_gt = gt_state.get('current_position') or {}
                                
                                location_name_cur = current_position_cur.get('location_name', None)
                                status_cur = current_position_cur.get('status', None)

                                location_name_pred = current_position_pred.get('location_name', None)
                                status_pred = current_position_pred.get('status', None)

                                location_name_gt = current_position_gt.get('location_name', None)
                                status_gt = current_position_gt.get('status', None)
                                
                                # 判断规则，如果location_name_cur和location_name_pred不一致，就根据location_name_gt和location_name_pred的相似度计算奖励，只有相似度为1才返回1，否则返回0
                                if location_name_cur != location_name_pred:
                                    if location_name_pred != location_name_gt:
                                        return 0
                                # 如果location_name_cur和location_name_pred一致，就根据status_gt和status_pred的相似度计算奖励，只有相似度为1才返回1，否则返回0
                                else:
                                    if status_pred != status_gt:
                                        return 0
                                # 所有字段都匹配，返回1
                                return 1
                                
                            elif 'item_in_hand' in changed_fields:
                                # 安全获取item_in_hand字典，如果为None则使用空字典
                                item_in_hand_cur = curent_state_compare.get('item_in_hand') or {}
                                item_in_hand_pred = changed_fields.get('item_in_hand') or {}
                                item_in_hand_gt = gt_state.get('item_in_hand') or {}
                                
                                item_name_cur = item_in_hand_cur.get('item_name', None)
                                status_cur = item_in_hand_cur.get('status', None)

                                item_name_pred = item_in_hand_pred.get('item_name', None)
                                status_pred = item_in_hand_pred.get('status', None)

                                item_name_gt = item_in_hand_gt.get('item_name', None)
                                status_gt = item_in_hand_gt.get('status', None)
                                
                                # 判断规则，如果item_name_cur和item_name_pred不一致，就根据item_name_gt和item_name_pred的相似度计算奖励，只有相似度为1才返回1，否则返回0
                                if item_name_cur != item_name_pred:
                                    if item_name_pred != item_name_gt:
                                        return 0
                                # 如果item_name_cur和item_name_pred一致，就根据status_gt和status_pred的相似度计算奖励，只有相似度为1才返回1，否则返回0
                                else:
                                    if status_pred != status_gt:
                                        return 0
                                # 所有字段都匹配，返回1
                                return 1
                            else:
                                # 如果changed_fields中没有current_position或item_in_hand，返回0
                                return 0

                        elif "babyai" in env_name_lower:

                            if 'agent_state' not in changed_fields and 'front_cell' not in changed_fields:
                                return 0
                            # BabyAI 环境：处理 agent_state (pos, facing, item_carry) 和 front_cell (type)
                            if 'agent_state' in changed_fields:
                                agent_state_pred = changed_fields.get('agent_state', {})
                                agent_state_gt = gt_state.get('agent_state', {})
                                
                                # 检查预测中包含的字段，只要预测中有这个字段，就检查它是否和真实值匹配
                                # 检查 pos 字段（pos 是坐标数组，需要比较数组元素）
                                if 'pos' in agent_state_pred:
                                    pos_pred = agent_state_pred.get('pos', None)
                                    pos_gt = agent_state_gt.get('pos', None)
                                    
                                    # 处理数组/列表比较
                                    if pos_pred is None or pos_gt is None:
                                        if pos_pred != pos_gt:  # 如果一个是 None，另一个不是，则不匹配
                                            return 0
                                    else:
                                        # 转换为列表进行比较（处理 numpy 数组、元组等情况）
                                        try:
                                            pos_pred_list = list(pos_pred) if not isinstance(pos_pred, list) else pos_pred
                                            pos_gt_list = list(pos_gt) if not isinstance(pos_gt, list) else pos_gt
                                            if pos_pred_list != pos_gt_list:
                                                return 0
                                        except (TypeError, ValueError):
                                            # 如果无法转换为列表，使用原始比较
                                            if pos_pred != pos_gt:
                                                return 0
                                
                                # 检查 facing 字段
                                if 'facing' in agent_state_pred:
                                    facing_pred = agent_state_pred.get('facing', None)
                                    facing_gt = agent_state_gt.get('facing', None)
                                    if facing_pred != facing_gt:
                                        return 0
                                
                                # 检查 item_carry 字段
                                if 'item_carry' in agent_state_pred:
                                    item_carry_pred = agent_state_pred.get('item_carry', None)
                                    item_carry_gt = agent_state_gt.get('item_carry', None)
                                    if item_carry_pred != item_carry_gt:
                                        return 0
                                
                            if 'front_cell' in changed_fields:
                                front_cell_pred = changed_fields.get('front_cell', {})
                                front_cell_gt = gt_state.get('front_cell', {})
                                
                                # 检查预测中包含的字段，只要预测中有这个字段，就检查它是否和真实值匹配
                                # 检查 status 字段
                                if 'status' in front_cell_pred:
                                    status_pred = front_cell_pred.get('status', None)
                                    status_gt = front_cell_gt.get('status', None)
                                    if status_pred != status_gt:
                                        return 0
                                
                            # 所有预测的字段都匹配，返回1
                            return 1
                        elif "webshop" in env_name_lower:
                            if len(changed_fields) != 1 or len(gt_state) != 1:
                                return 0
                            pred_key = next(iter(changed_fields.keys()))
                            gt_key = next(iter(gt_state.keys()))
                            if pred_key != gt_key:
                                return 0
                            return 1 if changed_fields.get(pred_key) == gt_state.get(gt_key) else 0

                    except Exception as e:
                        # 异常处理：记录错误信息
                        try:
                            # 尝试将状态转换为字符串用于日志记录
                            gt_str = json.dumps(gt_state) if gt_state else "None"
                            pred_str = json.dumps(changed_fields) if changed_fields else "None"
                            self.logger.error(f"Error in similarity_reward calculation: {e}, gt_state={gt_str}, changed_fields={pred_str}", exc_info=True)
                        except:
                            # 如果转换失败，只记录基本错误信息
                            self.logger.error(f"Error in similarity_reward calculation: {e}", exc_info=True)
                        return 0.0
                
                def calculate_full_match_reward(gt_state,curent_state_compare, pred_state, changed_fields,env_name_lower):
                    """
                    Args:
                        gt_state: 真实状态字典
                        pred_state: 预测状态字典
                        env_type: 'alfworld' 或 'babyai'
                    """
                    #过滤规则
                    try:
                        if "alfworld" in env_name_lower:
                            # 如果预测了两个字段，就直接返回0
                            if len(changed_fields) > 1:
                                return 0.0
                            if "current_position" not in changed_fields and "item_in_hand" not in changed_fields:
                                return 0.0
                            if "current_position" in changed_fields:
                                current_position_val = changed_fields.get("current_position") or {}
                                if len(current_position_val) > 1:
                                    return 0.0
                            if "item_in_hand" in changed_fields:
                                item_in_hand_val = changed_fields.get("item_in_hand") or {}
                                if len(item_in_hand_val) > 1:
                                    return 0.0
                            #开始判断
                            if 'current_position' in changed_fields:
                                # 安全获取current_position字典，如果为None则使用空字典
                                current_position_pred = changed_fields.get('current_position') or {}
                                current_position_gt = gt_state.get('current_position') or {}
                                current_position_cur = curent_state_compare.get('current_position') or {}
                                
                                location_name_pred = current_position_pred.get('location_name', None)
                                status_pred = current_position_pred.get('status', None)
                                

                                location_name_gt = current_position_gt.get('location_name', None)
                                status_gt = current_position_gt.get('status', None)

                                location_name_cur = current_position_cur.get('location_name', None)
                                status_cur = current_position_cur.get('status', None)
                                

                                if location_name_pred is not None:
                                    return 1.0 if location_name_cur != location_name_pred and location_name_pred == location_name_gt else 0.0
                                
                                if status_pred is not None:
                                    return 1.0 if status_cur != status_pred and status_pred == status_gt else 0.0
                                return 0.0
                            
                            # 开始判断
                            if 'item_in_hand' in changed_fields:
                                # 安全获取item_in_hand字典，如果为None则使用空字典（修复注释错误）
                                item_in_hand_pred = changed_fields.get('item_in_hand') or {}
                                item_in_hand_gt = gt_state.get('item_in_hand') or {}
                                item_in_hand_cur = curent_state_compare.get('item_in_hand') or {}


                                item_name_pred = item_in_hand_pred.get('item_name', None)
                                status_pred = item_in_hand_pred.get('status', None)

                                item_name_gt = item_in_hand_gt.get('item_name', None)
                                status_gt = item_in_hand_gt.get('status', None)

                                item_name_cur = item_in_hand_cur.get('item_name', None)
                                status_cur = item_in_hand_cur.get('status', None)
                            
                                if item_name_pred is not None:
                                    return 1.0 if item_name_pred != item_name_cur and item_name_pred == item_name_gt else 0.0
                                
                                if status_pred is not None:
                                    return 1.0 if status_pred != status_cur and status_pred == status_gt else 0.0
                                
                                # 如果item_in_hand在changed_fields中但没有提取出任何字段，返回0
                                return 0.0
                            
                            # 如果既没有current_position也没有item_in_hand，返回0
                            return 0.0
                            
                        elif "babyai" in env_name_lower:
                            # 如果预测了两个字段，就直接返回0
                            if len(changed_fields) > 1:
                                return 0.0
                            if 'agent_state' not in changed_fields and 'front_cell' not in changed_fields:
                                return 0.0
                            if 'agent_state' in changed_fields:
                                agent_state_val = changed_fields.get('agent_state') or {}
                                if len(agent_state_val) > 1:
                                    return 0.0
                            if 'front_cell' in changed_fields:
                                front_cell_val = changed_fields.get('front_cell') or {}
                                if len(front_cell_val) > 1:
                                    return 0.0
                            
                            # 开始判断 agent_state
                            if 'agent_state' in changed_fields:
                                # 安全获取agent_state字典，如果为None则使用空字典
                                agent_state_pred = changed_fields.get('agent_state') or {}
                                agent_state_gt = gt_state.get('agent_state') or {}
                                agent_state_cur = curent_state_compare.get('agent_state') or {}
                                
                                # 检查 pos 字段（pos 是坐标数组，需要比较数组元素）
                                if 'pos' in agent_state_pred:
                                    pos_pred = agent_state_pred.get('pos', None)
                                    pos_gt = agent_state_gt.get('pos', None)
                                    pos_cur = agent_state_cur.get('pos', None)
                                    
                                    # 处理数组/列表比较
                                    if pos_pred is not None:
                                        # 转换为列表进行比较（处理 numpy 数组、元组等情况）
                                        try:
                                            pos_pred_list = list(pos_pred) if not isinstance(pos_pred, list) else pos_pred
                                            pos_cur_list = list(pos_cur) if pos_cur is not None and not isinstance(pos_cur, list) else (pos_cur if pos_cur is not None else None)
                                            pos_gt_list = list(pos_gt) if pos_gt is not None and not isinstance(pos_gt, list) else (pos_gt if pos_gt is not None else None)
                                            
                                            # 判断：如果预测值 != 当前值 且 预测值 == 真实值 -> 返回1，否则返回0
                                            if pos_cur_list != pos_pred_list and pos_pred_list == pos_gt_list:
                                                return 1.0
                                            else:
                                                return 0.0
                                        except (TypeError, ValueError):
                                            # 如果无法转换为列表，使用原始比较
                                            if pos_cur != pos_pred and pos_pred == pos_gt:
                                                return 1.0
                                            else:
                                                return 0.0
                                
                                # 检查 facing 字段
                                if 'facing' in agent_state_pred:
                                    facing_pred = agent_state_pred.get('facing', None)
                                    facing_gt = agent_state_gt.get('facing', None)
                                    facing_cur = agent_state_cur.get('facing', None)
                                    
                                    if facing_pred is not None:
                                        # 判断：如果预测值 != 当前值 且 预测值 == 真实值 -> 返回1，否则返回0
                                        return 1.0 if facing_cur != facing_pred and facing_pred == facing_gt else 0.0
                                
                                # 检查 item_carry 字段
                                if 'item_carry' in agent_state_pred:
                                    item_carry_pred = agent_state_pred.get('item_carry', None)
                                    item_carry_gt = agent_state_gt.get('item_carry', None)
                                    item_carry_cur = agent_state_cur.get('item_carry', None)
                                    
                                    if item_carry_pred is not None:
                                        # 判断：如果预测值 != 当前值 且 预测值 == 真实值 -> 返回1，否则返回0
                                        return 1.0 if item_carry_cur != item_carry_pred and item_carry_pred == item_carry_gt else 0.0
                                
                                # 如果agent_state在changed_fields中但没有提取出任何字段，返回0
                                return 0.0
                            
                            # 开始判断 front_cell
                            if 'front_cell' in changed_fields:
                                # 安全获取front_cell字典，如果为None则使用空字典
                                front_cell_pred = changed_fields.get('front_cell') or {}
                                front_cell_gt = gt_state.get('front_cell') or {}
                                front_cell_cur = curent_state_compare.get('front_cell') or {}
                                
                                # 检查 status 字段
                                if 'status' in front_cell_pred:
                                    status_pred = front_cell_pred.get('status', None)
                                    status_gt = front_cell_gt.get('status', None)
                                    status_cur = front_cell_cur.get('status', None)
                                    
                                    if status_pred is not None:
                                        # 判断：如果预测值 != 当前值 且 预测值 == 真实值 -> 返回1，否则返回0
                                        return 1.0 if status_cur != status_pred and status_pred == status_gt else 0.0
                                
                                # 如果front_cell在changed_fields中但没有提取出任何字段，返回0
                                return 0.0
                            
                            # 如果既没有agent_state也没有front_cell，返回0
                            return 0.0
                        elif "webshop" in env_name_lower:
                            if len(changed_fields) != 1 or len(gt_state) != 1:
                                return 0.0
                            pred_key = next(iter(changed_fields.keys()))
                            gt_key = next(iter(gt_state.keys()))
                            if pred_key != gt_key:
                                return 0.0
                            pred_value = changed_fields.get(pred_key)
                            gt_value = gt_state.get(gt_key)
                            cur_value = curent_state_compare.get(pred_key, None)
                            return 1.0 if (pred_value != cur_value and pred_value == gt_value) else 0.0

                    except Exception as e:
                        # 异常处理：记录错误信息
                        try:
                            # 尝试将状态转换为字符串用于日志记录
                            self.logger.error(f"完全匹配奖励计算错误:  gt_state={gt_state}, pred_state={pred_state}, changed_fields={changed_fields}, env_name_lower={env_name_lower},{e}")
                        except:
                            # 如果转换失败，只记录基本错误信息
                            self.logger.error(f"Error in similarity_reward calculation: {e}", exc_info=True)
                        return 0.0
                
                def calculate_similarity_reward(gt_state, pred_state, changed_fields,env_name_lower):
                    """
                    计算相似度奖励：通过比较 gt_state 和 pred_state 来判断预测是否正确
                    
                    Args:
                        curent_state_compare: 当前状态（用于比较，但此函数主要比较 gt_state 和 pred_state）
                        gt_state: 真实状态字典
                        pred_state: 预测状态字典
                        changed_fields: 变化的字段（用于过滤，但此函数主要比较完整状态）
                        env_name_lower: 环境名称（小写）
                    
                    Returns:
                        float: 如果 gt_state 和 pred_state 匹配返回 1.0，否则返回 0.0
                    """
                    try:
                        # 如果 changed_fields 为空，返回 0
                        if len(changed_fields) == 0:
                            return 0.0
                        
                        # 将 dict 转换为 JSON 字符串进行比较
                        # 使用 sort_keys=True 确保键的顺序一致，便于比较
                        try:
                            gt_json = json.dumps(gt_state, sort_keys=True, ensure_ascii=False)
                            pred_json = json.dumps(pred_state, sort_keys=True, ensure_ascii=False)
                        except Exception as e:
                            self.logger.error(f"Failed to convert dict to JSON: {e}, gt_state={gt_state}, pred_state={pred_state}")
                            return 0.0
                        
                        # 计算两个 JSON 字符串的相似度分数
                        # 使用 SequenceMatcher 计算相似度，返回 0.0 到 1.0 之间的分数
                        similarity_score = SequenceMatcher(None, gt_json, pred_json).ratio()
                        if similarity_score < 0.8:
                            self.logger.debug(f"[reward_system] similarity_score={similarity_score}, \n  gt_json={gt_json}, \npred_json={pred_json}")
                        return float(similarity_score)

                    except Exception as e:
                        # 异常处理：记录错误信息
                        try:
                            # 尝试将状态转换为字符串用于日志记录
                            gt_str = json.dumps(gt_state, sort_keys=True) if isinstance(gt_state, dict) else str(gt_state)
                            pred_str = json.dumps(pred_state, sort_keys=True) if isinstance(pred_state, dict) else str(pred_state)
                            changed_str = json.dumps(changed_fields, sort_keys=True) if isinstance(changed_fields, dict) else str(changed_fields)
                            self.logger.error(f"Error in similarity_reward calculation: {e}, gt_state={gt_str}, pred_state={pred_str}, changed_fields={changed_str}", exc_info=True)
                        except:
                            # 如果转换失败，只记录基本错误信息
                            self.logger.error(f"Error in similarity_reward calculation: {e}", exc_info=True)
                        return 0.0


                # ========== 根据环境类型提取 ground truth 状态 ==========
                for i in range(batch_size):
                    # 计算预测状态一致性奖励：比较next_state_gt和predicted_changed_next_states中的current_position和item_in_hand
                    try:
                        changed_fields = predicted_changed_next_states[i]
                        if "alfworld" in env_name_lower:

                            curent_state_compare={
                                "current_position": current_states[i].get('current_position', {}),
                                "item_in_hand": current_states[i].get('item_in_hand', {})
                            }                        

                            # AlfWorld 环境：从 state_managers 获取状态，提取 current_position 和 item_in_hand
                            full_state = envs.state_managers[i].get_state()
                            # todo
                            gt_state={
                                "current_position": full_state.get('current_position', {}),
                                "item_in_hand": full_state.get('item_in_hand', {})
                            }
                            state_delta_gt_list.append({})
                            next_state_gt_list.append(json.dumps(full_state))
                            pred_state ={
                                "current_position": full_pred_next_states[i].get('current_position', {}),
                                "item_in_hand": full_pred_next_states[i].get('item_in_hand', {})
                            }

                        elif "babyai" in env_name_lower:
                            # BabyAI 环境：从 infos 列表中提取 agent_state，然后提取 pos, facing, item_carry
                            # infos 是一个列表，每个元素是一个字典，包含 'agent_state' 字段
                            # 注意：current_states[i] 本身就已经是 current_state 字典了（从第619行可以看到）
                            # 所以不需要再访问 ['current_state'] 键

                            curent_state_compare = {
                                "agent_state": current_states[i].get('agent_state', {}),
                                "front_cell": {"status": current_states[i].get('front_cell', {}).get("status", None)}
                            }
                            current_state_next = infos[i]['current_state']
                            gt_state={
                                "agent_state": current_state_next.get('agent_state', {}),
                                "front_cell": {"status": current_state_next.get('front_cell', {}).get("status", None)}
                            }
                            pred_state={
                                "agent_state": full_pred_next_states[i].get('agent_state', {}),
                                "front_cell": {"status": full_pred_next_states[i].get('front_cell', {}).get("status", None)}
                            }
                            state_delta_gt_list.append({})
                            next_state_gt_list.append(json.dumps(gt_state))
                        elif "webshop" in env_name_lower:
                            curent_state_compare = current_states[i] if isinstance(current_states[i], dict) else {}
                            gt_state = infos[i].get("state_delta", {}) or {}
                            pred_state = full_pred_next_states[i] if isinstance(full_pred_next_states[i], dict) else {}
                            state_delta_gt_list.append(gt_state)
                            next_state_gt_list.append(json.dumps(infos[i].get("state_json", {}), ensure_ascii=False))

                            # Hard gate: illegal pagination prediction should always get zero reward.
                            if isinstance(changed_fields, dict) and "page_number" in changed_fields:
                                action_text = str(text_actions[i] if i < len(text_actions) else "").strip().lower()
                                avail = infos[i].get("available_actions", {}) if isinstance(infos[i], dict) else {}
                                clickables = []
                                if isinstance(avail, dict):
                                    clickables = [str(x).strip().lower() for x in avail.get("clickables", [])]

                                pred_page = changed_fields.get("page_number")
                                gt_page = gt_state.get("page_number") if isinstance(gt_state, dict) else None
                                cur_page = curent_state_compare.get("page_number") if isinstance(curent_state_compare, dict) else None

                                legal = True
                                if action_text not in {"click[next >]", "click[< prev]"}:
                                    legal = False
                                if action_text == "click[next >]" and "next >" not in clickables:
                                    legal = False
                                if action_text == "click[< prev]" and "< prev" not in clickables:
                                    legal = False

                                try:
                                    pred_page = int(pred_page)
                                    gt_page = int(gt_page)
                                    cur_page = int(cur_page)
                                except (TypeError, ValueError):
                                    legal = False

                                if legal:
                                    pred_delta = pred_page - cur_page
                                    gt_delta = gt_page - cur_page
                                    if pred_delta not in {-1, 1} or gt_delta not in {-1, 1}:
                                        legal = False
                                    elif action_text == "click[next >]" and (pred_delta != 1 or gt_delta != 1):
                                        legal = False
                                    elif action_text == "click[< prev]" and (pred_delta != -1 or gt_delta != -1):
                                        legal = False

                                if not legal:
                                    prediction_rewards.append(0.0)
                                    continue

                        # # 检查置信度阈值：如果置信度低于阈值，直接返回0奖励
                        # if inverse_dynamics_confidence is not None and i < len(inverse_dynamics_confidence):
                        #     confidence = float(inverse_dynamics_confidence[i])
                        #     if confidence < PREDICTION_REWARD_CONFIDENCE_THRESHOLD:
                        #         # 置信度低于阈值，不计算预测奖励，直接设为0
                        #         self.logger.debug(f"[reward_system] step={_step+1} confidence={confidence}, i={i},predicted_changed_next_states[i]={predicted_changed_next_states[i]}")
                        #         prediction_rewards.append(0.0)
                        #         continue
                        if pred_state_reward_choose == "similarity":
                            if "webshop" in env_name_lower:
                                pred_state = changed_fields
                            score = calculate_similarity_reward(gt_state,pred_state, changed_fields,env_name_lower)-1
                        elif pred_state_reward_choose == "match":
                            score = calculate_match_reward(curent_state_compare,gt_state, changed_fields,env_name_lower)
                            if score < 1:
                                self.logger.debug(f"[reward_system] step={_step+1} score={score},curent_state_compare={curent_state_compare},action={text_actions[i]},\n gt_state={gt_state}, changed_fields={changed_fields}, pred_state={pred_state}")
                        elif pred_state_reward_choose == "full_match":
                            score = calculate_full_match_reward(gt_state,curent_state_compare,pred_state, changed_fields,env_name_lower)
                        prediction_rewards.append(score)

                    except Exception as e:
                        # 如果解析失败，给0奖励
                        self.logger.info(f"[reward_system] step={_step+1} Error calculating prediction reward for sample {i}, error: {e}")
                        prediction_rewards.append(0.0)
                        # 修复：确保 next_state_gt_list 和 prediction_rewards 长度一致
                        if "alfworld" in env_name_lower:
                            try:
                                full_state = envs.state_managers[i].get_state()
                                state_delta_gt_list.append({})
                                next_state_gt_list.append(json.dumps(full_state))
                            except:
                                state_delta_gt_list.append({})
                                next_state_gt_list.append("")
                        elif "babyai" in env_name_lower:
                            try:
                                current_state_next = infos[i].get('current_state', {})
                                gt_state = {
                                    "agent_state": current_state_next.get('agent_state', {}),
                                    "front_cell": {"status": current_state_next.get('front_cell', {}).get("status", None)}
                                }
                                state_delta_gt_list.append({})
                                next_state_gt_list.append(json.dumps(gt_state))
                            except:
                                state_delta_gt_list.append({})
                                next_state_gt_list.append("")
                        elif "webshop" in env_name_lower:
                            try:
                                state_delta_gt_list.append(infos[i].get("state_delta", {}) or {})
                                next_state_gt_list.append(json.dumps(infos[i].get("state_json", {}), ensure_ascii=False))
                            except:
                                state_delta_gt_list.append({})
                                next_state_gt_list.append("")
                        else:
                            state_delta_gt_list.append({})
                            next_state_gt_list.append("")
                
                batch.non_tensor_batch['next_state_gt'] = next_state_gt_list
                batch.non_tensor_batch['state_delta_gt'] = np.array(state_delta_gt_list, dtype=object)
                batch.non_tensor_batch['prediction_rewards'] = np.array(prediction_rewards, dtype=np.float32)
            # Update episode lengths for active environments
            batch_list: list[dict] = to_list_of_dict(batch)

            for i in range(batch_size):
                total_batch_list[i].append(batch_list[i])
                total_infos[i].append(infos[i])

            # Update done states
            is_done = np.logical_or(is_done, dones)
                
            # Update observations for next step
            obs = next_obs

            # Break if all environments are done
            if is_done.all():
                break
            
            # 计算整个step的耗时
            step_time = time.time() - step_start_time
            
            #打印当前步数，活跃环境数，成功率，以及时间统计信息
            self.logger.info(f"[Trajectory Collection] Step {_step + 1}/{self.config.env.max_steps}, Active episodes: {np.sum(np.logical_not(is_done))}/{batch_size},success_rate: {(1-np.sum(np.logical_not(is_done))/batch_size):.2f}, step_time: {step_time:.3f}s, state_pred: {state_prediction_time:.3f}s, action_pred: {action_prediction_time:.3f}s")
        
        success: Dict[str, np.ndarray] = envs.success_evaluator(
                    total_infos=total_infos,
                    total_batch_list=total_batch_list,
                    episode_rewards=episode_rewards, 
                    episode_lengths=episode_lengths,
                    )
        
        # 打印所有任务的 goal（按 goal 分组显示，包括全部成功的任务）
        try:
            if 'success_rate' in success:
                success_rate = success['success_rate']
                failed_indices = np.where(success_rate < 1.0)[0]
                
                # 获取任务分组大小（每个任务重复的次数）
                group_size = self.config.env.rollout.n if hasattr(self.config.env.rollout, 'n') and self.config.env.rollout.n > 0 else 1
                
                # 按 goal 分组统计所有任务（包括成功和失败的）
                goal_groups = {}  # {goal: {'failed_indices': [...], 'total_count': int, 'failed_count': int, 'indices': [...]}}
                
                # 统计所有任务按 goal 分组
                for idx in range(batch_size):
                    goal = goals[idx] if idx < len(goals) else "N/A"
                    
                    if goal not in goal_groups:
                        goal_groups[goal] = {
                            'failed_indices': [],
                            'total_count': 0,
                            'failed_count': 0,
                            'indices': []  # 记录该goal的所有任务索引
                        }
                    
                    goal_groups[goal]['indices'].append(idx)
                    goal_groups[goal]['total_count'] += 1
                    
                    if idx in failed_indices:
                        goal_groups[goal]['failed_indices'].append(idx)
                        goal_groups[goal]['failed_count'] += 1
                
                # 显示所有任务组（包括全部成功的）
                self.logger.info("=" * 80)
                self.logger.info(f"[Rollout Summary] 共有 {len(failed_indices)}/{batch_size} 个任务未成功,成功率: {(1-len(failed_indices)/batch_size):.3f}")
                if group_size > 1:
                    self.logger.info(f"[Rollout Summary] 任务分组大小: {group_size} ")
                self.logger.info("=" * 80)
                
                # 按 goal 分组显示所有任务
                for goal, info in goal_groups.items():
                    failed_count = info['failed_count']
                    total_count = info['total_count']
                    
                    # 计算平均 episode_length 和 episode_reward
                    # 如果有失败的任务，统计所有任务的平均值；如果全部成功，也统计所有任务的平均值
                    avg_length = 0.0
                    avg_reward = 0.0
                    if len(info['indices']) > 0:
                        lengths = [int(episode_lengths[idx]) for idx in info['indices'] if idx < len(episode_lengths)]
                        rewards = [float(episode_rewards[idx]) for idx in info['indices'] if idx < len(episode_rewards)]
                        avg_length = sum(lengths) / len(lengths) if lengths else 0.0
                        avg_reward = sum(rewards) / len(rewards) if rewards else 0.0
                    # 显示 goal（截断到100字符）和统计信息
                    goal_display = goal[:100] + "..." if len(goal) > 100 else goal
                    self.logger.info(f"avg_episode_length={avg_length:.1f}, avg_episode_reward={avg_reward:.2f}, goal: '{goal_display}' ({failed_count}/{total_count})")

                self.logger.info("=" * 80)

                # ========== BabyAI 环境下按任务类型分组统计成功率 ==========
                if "babyai" in env_name_lower:
                    def classify_babyai_task_type(goal: str) -> str:
                        """
                        根据 goal 内容识别 BabyAI 任务类型。
                        
                        Args:
                            goal: 任务目标描述字符串
                            
                        Returns:
                            任务类型: "go_to", "open_and_open", "pick", "open", "other"
                        """
                        if not goal:
                            return "other"
                        
                        goal_lower = goal.lower().strip()
                        
                        # 1. 检查 "open xxxx and open xxxx" 类型（包含 "and" 的 open 任务）
                        if "open" in goal_lower and " and " in goal_lower:
                            # 检查是否包含两个 open 操作
                            open_parts = goal_lower.split(" and ")
                            open_count = sum(1 for part in open_parts if "open" in part)
                            if open_count >= 2:
                                return "open_and_open"
                        
                        # 2. 检查 "go to xxxx" 类型
                        if goal_lower.startswith("go to ") or goal_lower.startswith("goto "):
                            return "go_to"
                        
                        # 3. 检查 "pick xxxx" 类型
                        if goal_lower.startswith("pick ") or goal_lower.startswith("pickup "):
                            return "pick"
                        
                        # 4. 检查 "open xxxx" 类型（单独的 open 任务，不包含 "and"）
                        if goal_lower.startswith("open "):
                            return "open"
                        
                        # 5. 其他类型
                        return "other"
                    
                    # 按任务类型分组统计
                    task_type_groups = {}  # {task_type: {'indices': [...], 'total_count': int, 'success_count': int, 'failed_count': int}}
                    
                    for idx in range(batch_size):
                        goal = goals[idx] if idx < len(goals) else "N/A"
                        task_type = classify_babyai_task_type(goal)
                        
                        if task_type not in task_type_groups:
                            task_type_groups[task_type] = {
                                'indices': [],
                                'total_count': 0,
                                'success_count': 0,
                                'failed_count': 0
                            }
                        
                        task_type_groups[task_type]['indices'].append(idx)
                        task_type_groups[task_type]['total_count'] += 1
                        
                        # 判断是否成功
                        if idx < len(success_rate) and success_rate[idx] >= 1.0:
                            task_type_groups[task_type]['success_count'] += 1
                        else:
                            task_type_groups[task_type]['failed_count'] += 1
                    
                    # 打印按任务类型分组的统计信息
                    self.logger.info("=" * 80)
                    self.logger.info("[BabyAI Task Type Summary] 按任务类型分组的成功率统计:")
                    self.logger.info("=" * 80)
                    
                    # 按固定顺序显示任务类型
                    task_type_order = ["go_to", "open_and_open", "pick", "open", "other"]
                    for task_type in task_type_order:
                        if task_type in task_type_groups:
                            info = task_type_groups[task_type]
                            total = info['total_count']
                            task_success_count = info['success_count']
                            task_failed_count = info['failed_count']
                            task_success_rate = (task_success_count / total * 100) if total > 0 else 0.0
                            
                            # 计算平均 episode_length 和 episode_reward
                            avg_length = 0.0
                            avg_reward = 0.0
                            if len(info['indices']) > 0:
                                lengths = [int(episode_lengths[idx]) for idx in info['indices'] if idx < len(episode_lengths)]
                                rewards = [float(episode_rewards[idx]) for idx in info['indices'] if idx < len(episode_rewards)]
                                avg_length = sum(lengths) / len(lengths) if lengths else 0.0
                                avg_reward = sum(rewards) / len(rewards) if rewards else 0.0
                            
                            # 显示任务类型名称（中文）
                            type_name_map = {
                                "go_to": "Go To",
                                "open_and_open": "Open And Open",
                                "pick": "Pick",
                                "open": "Open",
                                "other": "Other"
                            }
                            type_name = type_name_map.get(task_type, task_type)
                            
                            self.logger.info(
                                f"  [{type_name}] 成功率: {task_success_rate:.1f}% ({task_success_count}/{total}), "
                                f"失败: {task_failed_count}, 平均步数: {avg_length:.1f}, 平均奖励: {avg_reward:.2f}"
                            )
                    
                    self.logger.info("=" * 80)

                
        except Exception as e:
            # 异常处理：如果打印任务摘要时出错，记录错误但不影响主流程
            self.logger.error(f"[Rollout Summary] 打印任务摘要时出错: {e}", exc_info=True)
        
        return total_batch_list, episode_rewards, episode_lengths, success, traj_uid, tool_callings
            
    # 构建逆动力学prompt
    def build_inverse_dynamics_prompt(
        self, 
        current_states: List[Dict], 
        transition_targets: List[Dict], 
        admissible_actions: List[List[str]], 
        tasks: List[str] = None,
        env_name: str = None
    ) -> List[str]:
        """
        Build inverse dynamics prompts for training the inverse dynamics model.
        
        Args:
            current_states: List of current state dictionaries
            transition_targets: Transition targets for inverse dynamics.
                - WebShop: state delta dictionaries (预测的状态变化)
                - Other envs: full predicted next-state dictionaries
            admissible_actions: List of lists of admissible actions for each state
            tasks: List of task descriptions. If None, will use self.tasks
            env_name: Environment name to determine which template to use. If None, will use self.config.env.env_name
        
        Returns:
            List[str]: List of formatted prompts using appropriate template based on environment
        """
        if tasks is None:
            tasks = self.tasks
        if env_name is None:
            env_name = self.config.env.env_name.lower()
        else:
            env_name = env_name.lower()
        
        # 根据环境类型选择模板
        is_babyai = "babyai" in env_name
        is_alfworld = "alfworld" in env_name
        is_webshop = "webshop" in env_name
        
        postprocess_prompts = []
        for i in range(len(current_states)):
            # 将状态字典转换为JSON字符串
            current_state_str = json.dumps(current_states[i], indent=2, ensure_ascii=False) if isinstance(current_states[i], dict) else str(current_states[i])
            transition_target_str = json.dumps(transition_targets[i], indent=2, ensure_ascii=False) if isinstance(transition_targets[i], dict) else str(transition_targets[i])

            if is_babyai:
                # BabyAI 环境：使用 BabyAI 的逆动力学模板
                # BabyAI 模板不需要 task 和 available_actions 参数（动作列表已硬编码在模板中）
                prompt = BABYAI_INVERSE_DYNAMICS_PROMPT.format(
                    current_state=current_state_str,
                    next_state=transition_target_str
                )
            elif is_alfworld:
                # AlfWorld 环境：使用 AlfWorld 的逆动力学模板
                # Format admissible actions (exclude 'help' if needed)
                reformatted_admissible_actions ="\n ".join(f"'{s}'" for s in admissible_actions[i] if s != 'help')
                prompt = INVERSE_DYNAMICS_TEMPLATE.format(
                    task=tasks[i] if i < len(tasks) else "",
                    current_state=current_state_str,
                    available_actions=reformatted_admissible_actions,
                    next_state=transition_target_str
                )
            elif is_webshop:
                reformatted_admissible_actions = "\n".join(f"'{s}'" for s in admissible_actions[i])
                prompt = WEBSHOP_INVERSE_DYNAMICS_TEMPLATE.format(
                    current_state=current_state_str,
                    available_actions=reformatted_admissible_actions,
                    state_delta=transition_target_str,
                )
            else:
                # 默认使用 AlfWorld 模板
                print(f"Warning: Unknown environment type: {env_name}")
                break   
            postprocess_prompts.append(prompt)
        
        return postprocess_prompts
    def apply_delta_to_state(self,current_state: dict, delta: dict) -> dict:
        """将预测的变化部分应用到当前状态"""
        next_state = copy.deepcopy(current_state)
        
        # 如果 delta 为 None 或空字典，直接返回当前状态的副本
        if delta is None or not isinstance(delta, dict) or len(delta) == 0:
            return next_state
        
        def apply_delta(target: dict, source: dict):
            for key, value in source.items():
                if isinstance(value, dict) and key in target and isinstance(target[key], dict):
                    apply_delta(target[key], value)
                else:
                    target[key] = value
        
        apply_delta(next_state, delta) 
        return next_state


    def correct_pos_for_forward(self,next_state: dict, current_state: dict):
        """
        根据 facing 方向修正 forward 后的 pos 坐标
        
        规则：
        - facing north: forward 应该是 y 减 1
        - facing south: forward 应该是 y 加 1
        - facing east: forward 应该是 x 加 1
        - facing west: forward 应该是 x 减 1
        """
        current_pos = current_state.get('agent_state', {}).get('pos', None)
        current_facing = current_state.get('agent_state', {}).get('facing', None)
        next_pos = next_state.get('agent_state', {}).get('pos', None)
        
        if current_pos is None or current_facing is None or next_pos is None:
            return
        
        # 检查是否是 forward 动作（pos 发生了变化）
        if current_pos == next_pos:
            return  # pos 没有变化，不需要修正
        
        # 方向到坐标变化的映射
        facing_to_delta = {
            'north': (0, -1),   # y 减 1
            'south': (0, 1),    # y 加 1
            'east': (1, 0),      # x 加 1
            'west': (-1, 0),    # x 减 1
        }
        
        if current_facing not in facing_to_delta:
            return  # 无效的 facing 方向
        
        # 计算正确的 forward 后的坐标
        dx, dy = facing_to_delta[current_facing]
        expected_pos = [current_pos[0] + dx, current_pos[1] + dy]
        
        # 如果预测的坐标不正确，修正它
        if next_pos != expected_pos:
            next_state['agent_state']['pos'] = expected_pos
        return next_state
  
    def dynamic_multi_turn_loop(
            self,
            gen_batch: DataProto, 
            actor_rollout_wg, 
            envs: EnvironmentManagerBase,
            inverse_dynamics_wg=None,
            ) -> DataProto:
        """
        Conduct dynamic rollouts until a target batch size is met. 
        Keeps sampling until the desired number of effective trajectories is collected.
        Adopted from DAPO (https://arxiv.org/abs/2503.14476)

        Args:
            gen_batch (DataProto): Initial batch for rollout.
            actor_rollout_wg: Actor model workers for generating responses.
            envs (EnvironmentManagerBase): Environment manager instance.
            inverse_dynamics_wg (WorkerGroup, optional): Worker group for inverse dynamics model.

        Returns:
            total_batch_list (List[Dict]): Complete set of rollout steps.
            total_episode_rewards (np.ndarray): Accumulated rewards.
            total_episode_lengths (np.ndarray): Lengths per episode.
            total_success (Dict[str, np.ndarray]): Success metrics.
            total_traj_uid (np.ndarray): Trajectory IDs.
        """
        total_batch_list = []
        total_episode_rewards = []
        total_episode_lengths = []
        total_success = []
        total_traj_uid = []
        total_tool_callings = []
        try_count: int = 0
        max_try_count = self.config.algorithm.filter_groups.max_num_gen_batches

        while len(total_batch_list) < self.config.data.train_batch_size * self.config.env.rollout.n and try_count < max_try_count:

            if len(total_batch_list) > 0:
                self.logger.info(f"valid num={len(total_batch_list)} < target num={self.config.data.train_batch_size * self.config.env.rollout.n}. Keep generating... ({try_count}/{max_try_count})")
            try_count += 1

            batch_list, episode_rewards, episode_lengths, success, traj_uid, tool_callings = self.vanilla_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
                inverse_dynamics_wg=inverse_dynamics_wg,
            )
            batch_list, episode_rewards, episode_lengths, success, traj_uid, tool_callings = filter_group_data(batch_list=batch_list, 
                                                                                                episode_rewards=episode_rewards, 
                                                                                                episode_lengths=episode_lengths, 
                                                                                                success=success, 
                                                                                                traj_uid=traj_uid, 
                                                                                                tool_callings=tool_callings, 
                                                                                                config=self.config,
                                                                                                last_try=(try_count == max_try_count),
                                                                                                )
            
            total_batch_list += batch_list
            self.logger.info(f">>>>>>>>第 {try_count} 次尝试， total_batch_list: {len(total_batch_list)},batch_list: {len(batch_list)}")
            total_episode_rewards.append(episode_rewards)
            total_episode_lengths.append(episode_lengths)
            total_success.append(success)
            total_traj_uid.append(traj_uid)
            total_tool_callings.append(tool_callings)

        total_episode_rewards = np.concatenate(total_episode_rewards, axis=0)
        total_episode_lengths = np.concatenate(total_episode_lengths, axis=0)
        total_success = {key: np.concatenate([success[key] for success in total_success], axis=0) for key in total_success[0].keys()}
        total_traj_uid = np.concatenate(total_traj_uid, axis=0)
        total_tool_callings = np.concatenate(total_tool_callings, axis=0)

        return total_batch_list, total_episode_rewards, total_episode_lengths, total_success, total_traj_uid, total_tool_callings

    def multi_turn_loop(
            self,
            gen_batch: DataProto, 
            actor_rollout_wg, 
            envs: EnvironmentManagerBase,
            is_train: bool = True,
            inverse_dynamics_wg=None,
            ) -> DataProto:
        """
        Select and run the appropriate rollout loop (dynamic or vanilla).

        Args:
            gen_batch (DataProto): Initial prompt batch.
            actor_rollout_wg: Actor model workers.
            envs (EnvironmentManagerBase): Environment manager for interaction.
            is_train (bool): Whether in training mode (affects dynamic sampling).
            inverse_dynamics_wg (WorkerGroup, optional): Worker group for inverse dynamics model.

        Returns:
            DataProto: Final collected trajectory data with metadata.
        """
        if is_train:
            gen_batch = gen_batch.repeat(repeat_times=self.config.env.rollout.n, interleave=True)
            
        # Initial observations from the environment
        if self.config.algorithm.filter_groups.enable and is_train:
            # Dynamic Sampling (for DAPO and Dynamic GiGPO)
            total_batch_list, total_episode_rewards, total_episode_lengths, total_success, total_traj_uid, totoal_tool_callings = \
                self.dynamic_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
                inverse_dynamics_wg=inverse_dynamics_wg,
            )
        else:
            # Vanilla Sampling   
            total_batch_list, total_episode_rewards, total_episode_lengths, total_success, total_traj_uid, totoal_tool_callings = \
                self.vanilla_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
                inverse_dynamics_wg=inverse_dynamics_wg,
            )
        assert len(total_batch_list) == len(total_episode_rewards)
        assert len(total_batch_list) == len(total_episode_lengths)
        assert len(total_batch_list) == len(total_traj_uid)
        assert len(total_batch_list) == len(totoal_tool_callings)
        

        # Create trajectory data
        gen_batch_output: DataProto = self.gather_rollout_data(
            total_batch_list=total_batch_list,
            episode_rewards=total_episode_rewards,
            episode_lengths=total_episode_lengths,
            success=total_success,
            traj_uid=total_traj_uid,
            tool_callings=totoal_tool_callings,
        )
        
        return gen_batch_output