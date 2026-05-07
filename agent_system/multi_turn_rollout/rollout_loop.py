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
import os
from verl import DataProto
from verl.utils.dataset.rl_dataset import collate_fn
from verl.utils.model import compute_position_id_with_mask
import verl.utils.torch_functional as verl_F
from transformers import PreTrainedTokenizer
import uuid
from agent_system.multi_turn_rollout.utils import process_image, to_list_of_dict, torch_to_numpy, filter_group_data
from agent_system.environments import EnvironmentManagerBase
from agent_system.credit_assignment import assign_credit_by_planner_executor_groups, compute_correlation_filter
from typing import List, Dict
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto

# Environment variable to control credit assignment
ENABLE_CREDIT_ASSIGNMENT = os.environ.get('ENABLE_CREDIT_ASSIGNMENT', 'false').lower() == 'true'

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
        apply_chat_template_kwargs = self.config.data.get("apply_chat_template_kwargs", {})
        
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
            print(f"Warning: No text observation found!")

        
        chat = np.array([{
            "content": obs_content,
            "role": "user",
        }])
        
        # Apply chat template
        prompt_with_chat_template = self.tokenizer.apply_chat_template(
            chat,
            add_generation_prompt=True,
            tokenize=False,
            **apply_chat_template_kwargs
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
        
        input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(prompt=prompt_with_chat_template,
                                                                            tokenizer=self.tokenizer,
                                                                            max_length=self.config.data.max_prompt_length,
                                                                            pad_token_id=self.tokenizer.pad_token_id,
                                                                            left_pad=True,
                                                                            truncation=self.config.data.truncation,)
        
        

        if is_multi_modal:

            if "Qwen3VLProcessor" in self.processor.__class__.__name__:
                from verl.models.transformers.qwen3_vl import get_rope_index
            else:
                from verl.models.transformers.qwen2_vl import get_rope_index

            vision_position_ids = get_rope_index(
                self.processor,
                input_ids=input_ids[0],
                image_grid_thw=image_grid_thw,
                attention_mask=attention_mask[0],
            )  # (3, seq_length)
            valid_mask = attention_mask[0].bool()
            text_position_ids = torch.ones((1, len(input_ids[0])), dtype=torch.long)
            text_position_ids[0, valid_mask] = torch.arange(valid_mask.sum().item())
            position_ids = [torch.cat((text_position_ids, vision_position_ids), dim=0)]  # (1, 4, seq_length)
        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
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


    def gather_rollout_data(
            self,
            total_batch_list: List[List[Dict]],
            episode_rewards: np.ndarray,
            episode_lengths: np.ndarray,
            success: Dict[str, np.ndarray],
            traj_uid: np.ndarray,
            tool_callings: np.ndarray,
            actor_rollout_wg=None,
            ablation_results: Dict = None,
            envs: EnvironmentManagerBase = None,
            ) -> DataProto:
        """
        Collect and organize trajectory data, handling batch size adjustments to meet parallel training requirements.
        
        New logic:
        - Planner: Only gets counterfactual reward from ablation study (no PMI reward)
        - Executor: Gets result reward + PMI reward (filtered by correlation with success)
        
        Parameters:
            total_batch_list (List[List[Dict]): List of trajectory data for each environment
            episode_rewards (np.ndarray): Total rewards for each environment
            episode_lengths (np.ndarray): Total steps for each environment
            success (Dict[str, np.ndarray]): Success samples for each environment
            traj_uid (np.ndarray): Trajectory unique identifiers
            tool_callings (np.ndarray): Number of tool callings for each environment
            actor_rollout_wg: Actor rollout worker group for computing credit assignment
            ablation_results (Dict): Results from ablation study (with_plan vs without_plan)
            envs: Environment manager for logging credit assignment
        Returns:
            DataProto: Collected and organized trajectory data
        """
        batch_size = len(total_batch_list)

        success_rate = {}
        for key, value in success.items():
            success_rate[key] = np.mean(value)
        
        # Get ablation results if available
        with_plan_success = ablation_results.get('with_plan_success') if ablation_results else None
        without_plan_success = ablation_results.get('without_plan_success') if ablation_results else None
        
        # First pass: collect all PMI values and success labels for correlation computation
        all_pmi_values = []  # List of lists, each inner list contains pmi_diff for each step in a trajectory
        all_success_labels = []  # List of success labels for each trajectory
        all_credit_details = []  # Store credit details temporarily
        
        for bs in range(batch_size):
            trajectory = total_batch_list[bs]
            
            # Compute PMI values for all steps
            should_apply_pmi_credit = ENABLE_CREDIT_ASSIGNMENT
            
            if should_apply_pmi_credit:
                pmi_values, credit_details = assign_credit_by_planner_executor_groups(
                    trajectory,
                    actor_rollout_wg=actor_rollout_wg,
                    tokenizer=self.tokenizer,
                )
                all_credit_details.append((pmi_values, credit_details))
                # Extract pmi_diff for executor steps only
                executor_pmi_values = []
                for step_idx, data in enumerate(trajectory):
                    agent_type = data.get('agent_type', 'executor')
                    if agent_type != 'planner':
                        executor_pmi_values.append(pmi_values[step_idx])
                all_pmi_values.append(executor_pmi_values)
                # Success label for this trajectory
                success_label = 1.0 if episode_rewards[bs] > 0 else 0.0
                all_success_labels.append(success_label)
            else:
                all_credit_details.append((None, []))
                all_pmi_values.append([])
                all_success_labels.append(0.0)
        
        # Second pass: compute correlation and assign filtered credits
        # Find max number of executor steps across all trajectories
        max_steps = max(len(pmi_list) for pmi_list in all_pmi_values) if all_pmi_values else 0
        
        # Build pmi_diff matrix [batch_size, max_steps]
        pmi_diff_matrix = np.zeros((batch_size, max_steps))
        for bs, pmi_list in enumerate(all_pmi_values):
            for step_idx, pmi in enumerate(pmi_list):
                pmi_diff_matrix[bs, step_idx] = pmi
        
        # Compute correlation filter
        success_labels_array = np.array(all_success_labels)
        correlation_mask, correlations = compute_correlation_filter(
            pmi_diff_matrix,
            success_labels_array,
            correlation_threshold=0.1
        )
        
        # Print correlation for each executor step
        print("[Credit] Correlation between pmi_diff and success by executor step:")
        for step_idx in range(len(correlations)):
            corr = correlations[step_idx]
            is_pos_corr = corr >= 0.1  # 只考虑正相关
            if corr >= 0.1:
                status = "✓ POSITIVE (will get bonus)"
            elif corr <= -0.1:
                status = "✗ NEGATIVE (no bonus)"
            else:
                status = "✗ not correlated (no bonus)"
            print(f"  Executor Step {step_idx}: correlation={corr:+.4f} -> {status}")
        print(f"[Credit] Max correlation: {np.max(correlations):+.4f}, Min correlation: {np.min(correlations):+.4f}")
        
        # Log correlation stats to file if logger is available
        if envs is not None and hasattr(envs, 'logger') and hasattr(envs, 'batch_id'):
            envs.logger.log_correlation_stats(
                batch_id=envs.batch_id,
                correlations=correlations,
                correlation_mask=correlation_mask,
                success_labels=success_labels_array,
                threshold=0.1
            )
        
        # Third pass: assign rewards based on correlation filter
        effective_batch = []
        credit_details_list = []  # Store credit details for logging
        
        for bs in range(batch_size):
            trajectory = total_batch_list[bs]
            pmi_values, credit_details = all_credit_details[bs]
            
            # Determine planner reward based on ablation study results
            # Planner gets reward only if: with_plan=True AND without_plan=False
            # Planner gets penalty (-10) if: with_plan=False AND without_plan=True
            planner_deserves_reward = False
            planner_deserves_penalty = False
            if with_plan_success is not None and without_plan_success is not None:
                planner_deserves_reward = with_plan_success[bs] and not without_plan_success[bs]
                planner_deserves_penalty = not with_plan_success[bs] and without_plan_success[bs]
            
            # Track executor step index for correlation mask
            executor_step_idx = 0
            updated_credit_details = []
            
            for step_idx, data in enumerate(trajectory):
                assert traj_uid[bs] == data['traj_uid'], "data is not from the same trajectory"
                if data['active_masks']:
                    # Check if this step is from planner
                    agent_type = data.get('agent_type', 'executor')
                    is_planner = agent_type == 'planner'
                    
                    # Store original reward separately for wandb logging
                    data['original_episode_rewards'] = episode_rewards[bs]
                    
                    if is_planner:
                        # Planner: Only gets counterfactual reward from ablation study
                        if planner_deserves_reward:
                            data['episode_rewards'] = np.float32(episode_rewards[bs])
                        elif planner_deserves_penalty:
                            data['episode_rewards'] = np.float32(-10.0)
                        else:
                            data['episode_rewards'] = np.float32(0.0)
                        credit_bonus = 0.0
                        is_correlated = False
                    else:
                        # Executor: Gets result reward + PMI reward (filtered by correlation)
                        if pmi_values is not None and executor_step_idx < max_steps:
                            raw_pmi_diff = pmi_values[step_idx]
                            # Apply correlation filter
                            if correlation_mask[bs, executor_step_idx]:
                                # This step's pmi_diff is correlated with success, give bonus
                                credit_bonus = np.clip(raw_pmi_diff * 10, -2.0, 2.0)
                                is_correlated = True
                            else:
                                # Not correlated, no bonus
                                credit_bonus = 0.0
                                is_correlated = False
                        else:
                            credit_bonus = 0.0
                            is_correlated = False
                        
                        # Executor gets result reward + filtered PMI bonus
                        final_reward = episode_rewards[bs] + credit_bonus
                        data['episode_rewards'] = np.float32(final_reward)
                        executor_step_idx += 1
                    
                    data['credit_bonus'] = credit_bonus
                    data['pmi_correlated'] = is_correlated
                    # Store ablation info for logging
                    data['planner_deserves_reward'] = planner_deserves_reward
                    data['planner_deserves_penalty'] = planner_deserves_penalty
                    data['with_plan_success'] = with_plan_success[bs] if with_plan_success is not None else False
                    data['without_plan_success'] = without_plan_success[bs] if without_plan_success is not None else False
                    # episode_lengths
                    data['episode_lengths'] = episode_lengths[bs]
                    # tool_callings
                    data['tool_callings'] = tool_callings[bs]
                    # success_rate
                    for key, value in success_rate.items():
                        data[key] = value

                    effective_batch.append(data)
                    
                    # Update credit details for logging
                    if credit_details and step_idx < len(credit_details):
                        detail = credit_details[step_idx].copy()
                        detail['credit_bonus'] = credit_bonus
                        detail['pmi_correlated'] = is_correlated
                        updated_credit_details.append(detail)
            
            credit_details_list.append(updated_credit_details)
            
        # Log credit assignment details if logger is available
        if envs is not None and hasattr(envs, 'logger') and hasattr(envs, 'batch_id'):
            batch_id = envs.batch_id
            for bs in range(batch_size):
                if bs < len(credit_details_list) and credit_details_list[bs]:
                    envs.logger.log_credit_assignment(
                        batch_id=batch_id,
                        env_id=bs,
                        credit_details=credit_details_list[bs],
                        episode_reward=float(episode_rewards[bs])
                    )
        
        # Convert trajectory data to DataProto format
        gen_batch_output = DataProto.from_single_dict(
            data=collate_fn(effective_batch)
        )
        return gen_batch_output, credit_details_list

    def _single_rollout(
            self,
            gen_batch: DataProto,
            actor_rollout_wg,
            envs: EnvironmentManagerBase,
            use_planner_plan: bool = True,
            ablation_info: Dict = None,
            fixed_tasks: list = None,
            fixed_goal_indices: list = None,
        ) -> tuple:
        """
        Perform a single rollout (either with or without planner plan).

        Parameters:
            gen_batch (DataProto): Initial batch with prompts
            actor_rollout_wg: Actor model workers
            envs: Environment manager
            use_planner_plan (bool): Whether to use planner plan in executor
            ablation_info (Dict): Information from the first rollout (for ablation study)
            fixed_tasks (list): Fixed tasks to use for this rollout (for ablation study)
            fixed_goal_indices (list): Fixed goal indices for WebShop success evaluation (for ablation study)

        Returns:
            total_batch_list, episode_rewards, episode_lengths, success, traj_uid, tool_callings, tasks, goal_indices
        """
        batch_size = len(gen_batch.batch)

        # Generate unique batch ID for logging
        batch_id = str(uuid.uuid4())

        # Set batch_id for environments if they support logging
        if hasattr(envs, 'batch_id'):
            envs.batch_id = batch_id
        if hasattr(envs, 'logger'):
            envs.logger.start_new_batch(batch_id, use_planner_plan=use_planner_plan)

        # Set use_planner_plan flag for environments that support it
        if hasattr(envs, 'use_planner_plan'):
            envs.use_planner_plan = use_planner_plan

        # Initial observations from the environment
        # Pass fixed_tasks and fixed_goal_indices to ensure same tasks for ablation study
        env_kwargs = gen_batch.non_tensor_batch.pop('env_kwargs', None) or {}
        if fixed_tasks is not None:
            env_kwargs['fixed_tasks'] = fixed_tasks
        if fixed_goal_indices is not None:
            env_kwargs['fixed_goal_indices'] = fixed_goal_indices
        obs, infos = envs.reset(kwargs=env_kwargs)

        lenght_obs = len(obs['text']) if obs['text'] is not None else len(obs['image'])
        assert len(gen_batch.batch) == lenght_obs, f"gen_batch size {len(gen_batch.batch)} does not match obs size {lenght_obs}"
        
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
        # Trajectory collection loop
        for _step in range(self.config.env.max_steps):
            active_masks = np.logical_not(is_done)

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
            batch_output_padded = actor_rollout_wg.generate_sequences(batch_input_padded)
            # # unpad
            batch_output = unpad_dataproto(batch_output_padded, pad_size=pad_size)

            batch.non_tensor_batch['uid'] = uid_batch
            batch.non_tensor_batch['traj_uid'] = traj_uid

            batch = batch.union(batch_output)
            
            text_actions = self.tokenizer.batch_decode(batch.batch['responses'], skip_special_tokens=True)
            
            # Store text_actions and input_texts for credit assignment (only if enabled)
            if ENABLE_CREDIT_ASSIGNMENT:
                batch.non_tensor_batch['text_actions'] = np.array(text_actions, dtype=object)
                input_texts = obs.get('text', [''] * batch_size)
                batch.non_tensor_batch['input_texts'] = np.array(input_texts, dtype=object)
            
            # Use appropriate step method based on agent type and step number
            # New paradigm: Planner only runs once at the beginning (step 0), then Executor handles all subsequent steps
            # IMPORTANT: Get the agent type BEFORE calling step, as step() changes the current_agent_type
            executed_agent_type = "executor"  # default
            if hasattr(envs, 'step_planner') and hasattr(envs, 'step_executor') and hasattr(envs, 'get_current_agent_type'):
                current_agent = envs.get_current_agent_type()
                if _step == 0 and current_agent == "planner":
                    # First step: Planner creates the overall plan
                    executed_agent_type = "planner"
                    next_obs, rewards, dones, infos = envs.step_planner(text_actions, active_masks.tolist())
                else:
                    # All subsequent steps: Executor executes actions based on the overall plan
                    executed_agent_type = "executor"
                    next_obs, rewards, dones, infos = envs.step_executor(text_actions, active_masks.tolist())
            else:
                next_obs, rewards, dones, infos = envs.step(text_actions)

            # Store the agent type that just executed (not the next one to execute)
            # This is crucial for credit assignment to identify planner vs executor steps
            if hasattr(envs, 'get_current_agent_type'):
                batch.non_tensor_batch['agent_type'] = np.array([executed_agent_type] * batch_size, dtype=object)

            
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
            
            # Ensure agent_type is properly stored for trajectory collection
            if 'agent_type' not in batch.non_tensor_batch:
                # If agent_type not in current batch, get it from environment
                if hasattr(envs, 'get_current_agent_type'):
                    agent_type = envs.get_current_agent_type()
                    batch.non_tensor_batch['agent_type'] = np.array([agent_type] * batch_size, dtype=object)
            
            # Update episode lengths for active environments
            batch_list: list[dict] = to_list_of_dict(batch)

            for i in range(batch_size):
                # Only collect data for active environments (not done yet)
                # This prevents collecting data from environments that were auto-reset
                if active_masks[i]:
                    total_batch_list[i].append(batch_list[i])
                    total_infos[i].append(infos[i])

            # Update done states
            is_done = np.logical_or(is_done, dones)

            # Update observations for next step
            # For environments that were already done (not active), keep the old observation
            # to prevent using the auto-reset new task's observation from WebShop
            if isinstance(next_obs, dict) and 'text' in next_obs:
                # Handle dict observation format
                for i in range(batch_size):
                    if not active_masks[i]:
                        # Environment was already done before this step
                        # WebShop auto-reset returns a new task's observation
                        # We should keep the old observation to avoid mixing tasks
                        if isinstance(next_obs['text'], list):
                            next_obs['text'][i] = obs['text'][i]
                        if 'anchor' in next_obs and isinstance(next_obs['anchor'], list):
                            next_obs['anchor'][i] = obs['anchor'][i]
            obs = next_obs

            # Break if all environments are done
            if is_done.all():
                break
        
        success: Dict[str, np.ndarray] = envs.success_evaluator(
                    total_infos=total_infos,
                    total_batch_list=total_batch_list,
                    episode_rewards=episode_rewards, 
                    episode_lengths=episode_lengths,
                    )
        
        # Save batch summary if logging is enabled
        if hasattr(envs, 'logger') and batch_id:
            summary_info = {
                'completion_rate': float(success.get('success_rate', np.array([0])).mean()) if 'success_rate' in success and len(success['success_rate']) > 0 else 0.0,
                'batch_size': batch_size,
                'total_steps': episode_lengths.tolist(),
                'total_rewards': episode_rewards.tolist(),
                'success_metrics': {k: v.tolist() for k, v in success.items()},
                'traj_uids': traj_uid.tolist(),
                'tool_callings': tool_callings.tolist()
            }
            envs.logger.save_batch_summary(batch_id, summary_info)

        # Get tasks and goal indices from environment for ablation study
        tasks = envs.tasks if hasattr(envs, 'tasks') else None
        goal_indices = envs.goal_indices if hasattr(envs, 'goal_indices') else None

        return total_batch_list, episode_rewards, episode_lengths, success, traj_uid, tool_callings, tasks, goal_indices
    
    def vanilla_multi_turn_loop(
            self,
            gen_batch: DataProto,
            actor_rollout_wg,
            envs: EnvironmentManagerBase,
            ) -> tuple:
        """
        Collects trajectories through parallel agent-environment agent_loop.
        Performs two rollouts for ablation study (only for dual-agent environments):
        1. First rollout: normal flow with planner plan
        2. Second rollout: executor without planner plan

        For single-agent environments, only performs one rollout.

        Parameters:
            gen_batch (DataProto): Initial batch with prompts to start the agent_loop
            actor_rollout_wg (WorkerGroup): Worker group containing the actor model for policy decisions
            envs (EnvironmentManagerBase): Environment manager containing parallel environment instances

        Returns:
            total_batch_list (List[Dict]): List of trajectory data for each environment
            episode_rewards (np.ndarray): Total rewards for each environment
            episode_lengths (np.ndarray): Total steps for each environment
            success (Dict[str, np.ndarray]): Success samples for each environment
            traj_uid (np.ndarray): Trajectory unique identifiers
            tool_callings (np.ndarray): Number of tool callings for each environment
            ablation_results (Dict or None): Results from ablation study (with_plan vs without_plan), None for single-agent
        """
        batch_size = len(gen_batch.batch)

        # Check if this is a dual-agent environment (has step_planner method)
        is_dual_agent = hasattr(envs, 'step_planner') and hasattr(envs, 'step_executor')

        # First rollout: with planner plan (for dual-agent) or normal rollout (for single-agent)
        if is_dual_agent:
            print("[Ablation] Starting first rollout: WITH planner plan")
        else:
            print("[Single Agent] Starting rollout")
        batch_list_with_plan, rewards_with_plan, lengths_with_plan, success_with_plan, traj_uid_with_plan, tool_callings_with_plan, tasks_with_plan, goal_indices_with_plan = self._single_rollout(
            gen_batch=gen_batch,
            actor_rollout_wg=actor_rollout_wg,
            envs=envs,
            use_planner_plan=True,
        )

        # For single-agent environments, skip the second rollout and ablation study
        if not is_dual_agent:
            print("[Single Agent] Rollout completed")
            return batch_list_with_plan, rewards_with_plan, lengths_with_plan, success_with_plan, traj_uid_with_plan, tool_callings_with_plan, None

        # Second rollout: without planner plan (for ablation study, dual-agent only)
        # Use the same tasks AND goal indices as the first rollout to ensure fair comparison
        print("[Ablation] Starting second rollout: WITHOUT planner plan")
        # print(f"[Ablation] Using fixed tasks from first rollout: {tasks_with_plan}")
        # print(f"[Ablation] Using fixed goal indices from first rollout: {goal_indices_with_plan}")
        batch_list_without_plan, rewards_without_plan, lengths_without_plan, success_without_plan, traj_uid_without_plan, tool_callings_without_plan, _, _ = self._single_rollout(
            gen_batch=gen_batch,
            actor_rollout_wg=actor_rollout_wg,
            envs=envs,
            use_planner_plan=False,
            fixed_tasks=tasks_with_plan,
            fixed_goal_indices=goal_indices_with_plan,
        )

        # Store ablation results for credit assignment
        # Determine success for each environment (using success_rate or won metric)
        with_plan_success = np.array(success_with_plan.get('success_rate', [0] * batch_size), dtype=bool)
        without_plan_success = np.array(success_without_plan.get('success_rate', [0] * batch_size), dtype=bool)

        ablation_results = {
            'with_plan_success': with_plan_success,
            'without_plan_success': without_plan_success,
            'with_plan_rewards': rewards_with_plan,
            'without_plan_rewards': rewards_without_plan,
        }

        # Print ablation summary
        print("\n" + "="*80)
        print("[Ablation Summary]")
        for i in range(batch_size):
            planner_should_get_reward = with_plan_success[i] and not without_plan_success[i]
            status = "✓ PLANNER REWARD" if planner_should_get_reward else "✗ NO REWARD"
            print(f"  Env {i}: with_plan={with_plan_success[i]}, without_plan={without_plan_success[i]} "
                  f"-> {status}")
        print("="*80 + "\n")

        # Return the first rollout's data (with plan) as the main trajectory
        # The ablation results will be used in gather_rollout_data for credit assignment
        return batch_list_with_plan, rewards_with_plan, lengths_with_plan, success_with_plan, traj_uid_with_plan, tool_callings_with_plan, ablation_results
    
    def dynamic_multi_turn_loop(
            self,
            gen_batch: DataProto, 
            actor_rollout_wg, 
            envs: EnvironmentManagerBase,
            ) -> DataProto:
        """
        Conduct dynamic rollouts until a target batch size is met. 
        Keeps sampling until the desired number of effective trajectories is collected.
        Adopted from DAPO (https://arxiv.org/abs/2503.14476)

        Args:
            gen_batch (DataProto): Initial batch for rollout.
            actor_rollout_wg: Actor model workers for generating responses.
            envs (EnvironmentManagerBase): Environment manager instance.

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
                print(f"valid num={len(total_batch_list)} < target num={self.config.data.train_batch_size * self.config.env.rollout.n}. Keep generating... ({try_count}/{max_try_count})")
            try_count += 1

            batch_list, episode_rewards, episode_lengths, success, traj_uid, tool_callings, ablation_results = self.vanilla_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
            )
            # For dynamic sampling, we use the ablation results from the first rollout
            # and apply them to the filtered data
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
            ) -> DataProto:
        """
        Select and run the appropriate rollout loop (dynamic or vanilla).

        Args:
            gen_batch (DataProto): Initial prompt batch.
            actor_rollout_wg: Actor model workers.
            envs (EnvironmentManagerBase): Environment manager for interaction.
            is_train (bool): Whether in training mode (affects dynamic sampling).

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
            )
        else:
            # Vanilla Sampling with ablation study
            total_batch_list, total_episode_rewards, total_episode_lengths, total_success, total_traj_uid, totoal_tool_callings, ablation_results = \
                self.vanilla_multi_turn_loop(
                gen_batch=gen_batch,
                actor_rollout_wg=actor_rollout_wg,
                envs=envs,
            )
        assert len(total_batch_list) == len(total_episode_rewards)
        assert len(total_batch_list) == len(total_episode_lengths)
        assert len(total_batch_list) == len(total_traj_uid)
        assert len(total_batch_list) == len(totoal_tool_callings)
        

        # Create trajectory data
        gen_batch_output, credit_details_list = self.gather_rollout_data(
            total_batch_list=total_batch_list,
            episode_rewards=total_episode_rewards,
            episode_lengths=total_episode_lengths,
            success=total_success,
            traj_uid=total_traj_uid,
            tool_callings=totoal_tool_callings,
            actor_rollout_wg=actor_rollout_wg,
            ablation_results=ablation_results if 'ablation_results' in locals() else None,
            envs=envs,
        )
        
        return gen_batch_output
