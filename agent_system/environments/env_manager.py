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

import json
from typing import List, Tuple, Dict, Union, Any
from collections import defaultdict
import torch
import numpy as np
from functools import partial
import os
from agent_system.environments.prompts import *
from agent_system.environments.base import EnvironmentManagerBase, to_numpy
from agent_system.memory import SimpleMemory, SearchMemory
from omegaconf import OmegaConf
from cold_start.incremental_state_manager import IncrementalStateManager
from cold_start.task_spec_parser import create_reward_system

def parse_gamefile(infos):
    gamefile = []
    for info in infos:
        if 'extra.gamefile' in info:
            gamefile.append(info['extra.gamefile'])
        else:
            gamefile.append(None)
    return gamefile

def set_gamefile(infos, gamefile):
    for i in range(len(infos)):
        if 'extra.gamefile' in infos[i]:
            infos[i]['extra.gamefile'] = gamefile[i]
        else:
            infos[i]['extra.gamefile'] = None
    return infos


class SearchEnvironmentManager(EnvironmentManagerBase):
    """
    EnvironmentManager for SearchEnv.
    """
    def __init__(self, envs, projection_f, config):
        self.memory = SearchMemory()
        super().__init__(envs, projection_f, config)

    def reset(self, kwargs) -> Tuple[Dict[str, Any], List[Dict]]:
        obs, infos = self.envs.reset(kwargs=kwargs)
        self.tasks = obs

        self.memory.reset(batch_size=len(obs))

        observations = {
            "text": self.build_text_obs(obs, init=True),
            "image": None,
            "anchor": obs.copy()
        }
        
        return observations, infos

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)
        next_obs, rewards, dones, infos = self.envs.step(actions)
        self.memory.store({
            "search": actions,
            "information": next_obs,
        })

        next_observations = {
            "text": self.build_text_obs(next_obs),
            "image": None,
            "anchor": next_obs.copy()
        }
        
        for i, info in enumerate(infos):
            info["is_action_valid"] = to_numpy(valids[i])

        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos

    def build_text_obs(
        self,
        text_obs: List[str],
        init: bool = False
    ) -> List[str]:
        postprocess_text_obs: List[str] = []

        if not init and self.config.env.history_length > 0:
            memory_ctx, _ = self.memory.fetch(
                self.config.env.history_length,
                obs_key="information",
                action_key="search"
            )

        for i in range(len(text_obs)):
            if init or self.config.env.history_length <= 0:
                obs_i = SEARCH_TEMPLATE_NO_HIS.format(
                    task_description=self.tasks[i]
                )
            else:
                obs_i = SEARCH_TEMPLATE.format(
                    task_description=self.tasks[i],
                    memory_context=memory_ctx[i],
                    step_count=len(self.memory[i]),
                )
            postprocess_text_obs.append(obs_i)

        return postprocess_text_obs


    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        # Find the last entry with active masks
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item['active_masks']:
                info = total_infos[batch_idx][i]
                won_value = float(info['won'])
                success['success_rate'].append(won_value)
                
                data_source = info.get("data_source")
                success[f"{data_source}_success_rate"].append(won_value)
                return  # Exit after finding the first active mask
            

class AlfWorldEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)
        
    
    def reset(self, kwargs):
        text_obs, image_obs, infos = self.envs.reset()
        self.gamefile = parse_gamefile(infos)
        # initialize the history buffer
        self.memory.reset(batch_size = len(text_obs))
        #初始化一个state_manager的list
        print(f">>>>> 初始化一个 state_manager 的list，长度为 {len(text_obs)}")
        self.state_managers = [IncrementalStateManager() for _ in range(len(text_obs))]
        for i, one_obs in enumerate(text_obs):
            self.state_managers[i].initialize_from_observation(one_obs)

        # 初始化一个 reward_system 的list
        print(f">>>>> 初始化一个 reward_system 的list，长度为 {len(text_obs)}")
        self.reward_systems = [create_reward_system(max_visited_locations=5) for _ in range(len(text_obs))]
        for i, one_obs in enumerate(text_obs):
            self.reward_systems[i].initialize(one_obs)
        self.tasks = []
        self.pre_text_obs = text_obs
        self.extract_task(text_obs)

        full_text_obs = self.build_text_obs(text_obs, self.envs.get_admissible_commands, init=True)
        return {'text': full_text_obs, 'image': image_obs, 'anchor': text_obs}, infos
    
    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions, self.envs.get_admissible_commands)
        text_obs, image_obs, rewards, dones, infos = self.envs.step(actions)
        self.memory.store({'text_obs': self.pre_text_obs, 'action': actions})
        for i in range(len(text_obs)):
            self.state_managers[i].update_from_interaction(actions[i], text_obs[i])
        self.pre_text_obs = text_obs

        full_text_obs = self.build_text_obs(text_obs, self.envs.get_admissible_commands)
        if infos[0].get("extra.gamefile") is None:
            infos = set_gamefile(infos, self.gamefile)

        # add action_valid to infos
        for i, info in enumerate(infos):
            info['is_action_valid'] = to_numpy(valids[i])

        next_observations = {'text': full_text_obs, 'image': image_obs, 'anchor': text_obs}
        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos
    
    def extract_task(self, text_obs: List[str]):
        for obs in text_obs:
            task_start = obs.find('Your task is to: ')
            
            if task_start != -1:
                self.tasks.append(obs[task_start + len('Your task is to: '):].strip())
            else:
                raise ValueError("Task description not found in text observation.")
        

    def build_text_obs(self, text_obs: List[str], admissible_actions: List[List[str]], init: bool = False) -> List[str]:
        """
        This function builds the text observation for the agent.
        """
        postprocess_text_obs = []
        memory_contexts = None
        valid_lens = None
        if not init and self.config.env.history_length > 0:
            memory_contexts, valid_lens = self.memory.fetch(
                    self.config.env.history_length,
                    obs_key="text_obs",
                    action_key="action")
            
        state_prediction_enable=self.config.algorithm.get("state_prediction_enable", False)
        for i in range(len(text_obs)):
            # exclude 'help' in admissible_actions[i]
            reformatted_admissible_actions = "\n ".join(f"'{s}'" for s in admissible_actions[i] if s != 'help')
            # 调用预测state的LLM prompt
            if state_prediction_enable:
                if init or self.config.env.history_length <= 0:
                    # obs = ALFWORLD_TEMPLATE_STATE_NO_HIS.format(
                    #     current_observation=text_obs[i],
                    #     task_description=self.tasks[i]
                    # )
                    obs = LONG_PREDICT_STATE_PROMPT_WITH_EXAMPLE.format(
                        task_goal=self.tasks[i],
                        reachable_locations=self.state_managers[i].get_reachable_locations(),
                        step_id=len(self.memory[i]) + 1,
                        action_history="",
                        items_in_locations=self.state_managers[i].get_items_in_locations(),
                        current_state=self.state_managers[i].get_state(),
                        task_description=self.tasks[i]
                    )
                else:
                    # obs = ALFWORLD_TEMPLATE_STATE.format(
                    #     task_description=self.tasks[i],
                    #     step_count=len(self.memory[i]),
                    #     history_length=valid_lens[i],
                    #     action_history=memory_contexts[i],
                    #     current_step=len(self.memory[i]) + 1,
                    #     current_observation=text_obs[i]
                    # )
                    obs = LONG_PREDICT_STATE_PROMPT_WITH_EXAMPLE.format(
                        task_goal=self.tasks[i],
                        reachable_locations=self.state_managers[i].get_reachable_locations(),
                        step_id=len(self.memory[i]) + 1,
                        action_history=memory_contexts[i],
                        items_in_locations=self.state_managers[i].get_items_in_locations(),
                        current_state=self.state_managers[i].get_state(),
                        task_description=self.tasks[i]
                    )
            else:# 调用预测action的LLM prompt
                if init or self.config.env.history_length <= 0:
                    obs = ALFWORLD_TEMPLATE_NO_HIS.format(
                        current_observation=text_obs[i],
                        admissible_actions=reformatted_admissible_actions
                    )
                else:
                    obs = ALFWORLD_TEMPLATE.format(
                        task_description=self.tasks[i],
                        step_count=len(self.memory[i]),
                        history_length=valid_lens[i],
                        action_history=memory_contexts[i],
                        current_step=len(self.memory[i]) + 1,
                        current_observation=text_obs[i],
                        admissible_actions=reformatted_admissible_actions
                    )
            postprocess_text_obs.append(obs)
        return postprocess_text_obs

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        # Find the last entry with active masks
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item['active_masks']:
                info = total_infos[batch_idx][i]
                won_value = float(info['won'])
                success['success_rate'].append(won_value)
                
                # Process game file if it exists
                gamefile = info.get("extra.gamefile")
                if gamefile:
                    self._process_gamefile(gamefile, won_value, success)
                return  # Exit after finding the first active mask

    def _process_gamefile(self, gamefile, won_value, success):
        tasks = [
            "pick_and_place",
            "pick_two_obj_and_place",
            "look_at_obj_in_light",
            "pick_heat_then_place_in_recep",
            "pick_cool_then_place_in_recep",
            "pick_clean_then_place_in_recep",
        ]
        
        for task in tasks:
            if task in gamefile:
                success[f"{task}_success_rate"].append(won_value)
                break


class SokobanEnvironmentManager(EnvironmentManagerBase):
    ACTION_LOOKUP = {
        0: "Still",
        1: "Up",
        2: "Down",
        3: "Left",
        4: "Right",
    }
    def __init__(self, envs, projection_f, config):
        self.is_multi_modal = envs.mode == 'rgb_array'
        self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)

    def reset(self, kwargs):
        obs, infos = self.envs.reset()
        if self.is_multi_modal:
            obs = np.array(obs, obs[0].dtype)
            self.pre_text_obs = self.envs.render(mode='tiny_rgb_array')
            observations = {
                'text': self.build_text_obs(infos, init=True), 
                'image': obs,   
                'anchor': obs
            }
        else:
            self.pre_text_obs = obs
            observations = {
                'text': self.build_text_obs(infos, obs, init=True),
                'image': None,
                'anchor': obs
            }
        self.memory.reset(batch_size = len(infos))
        return observations, infos

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)

        next_obs, rewards, dones, infos = self.envs.step(actions)

        for i, info in enumerate(infos):
            info['is_action_valid'] = to_numpy(valids[i])

        self.memory.store({'text_obs': self.pre_text_obs, 'action': [self.ACTION_LOOKUP[act] for act in actions]})
        if self.is_multi_modal:
            next_obs = np.array(next_obs, next_obs[0].dtype)
            self.pre_text_obs = self.envs.render(mode='tiny_rgb_array')
            next_observations = {
                'text': self.build_text_obs(infos),  
                'image': next_obs,
                'anchor': next_obs 
            }
        else:
            self.pre_text_obs = next_obs
            next_observations = {
                'text': self.build_text_obs(infos, next_obs),  
                'image': None, 
                'anchor': next_obs 
            }

        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos

    def build_text_obs(self, infos, text_obs: List[str]=None, init: bool = False) -> List[str]:
        """
        This function builds the text observation for the agent.
        """
        postprocess_text_obs = []

        if not init and self.config.env.history_length > 0:
            memory_contexts, valid_lens = self.memory.fetch(
                    self.config.env.history_length,
                    obs_key="text_obs",
                    action_key="action")
            
        for i in range(len(infos)):
            if init or self.config.env.history_length <= 0:
                obs = SOKOBAN_VISUAL_TEMPLATE if self.is_multi_modal \
                 else SOKOBAN_TEMPLATE_NO_HIS.format(
                    current_observation=text_obs[i],
                )
            else:
                if self.is_multi_modal:
                    obs = SOKOBAN_VISUAL_TEMPLATE
                else:
                    obs = SOKOBAN_TEMPLATE.format(
                        step_count=len(self.memory[i]),
                        history_length=valid_lens[i],
                        action_history=memory_contexts[i],
                        current_step=len(self.memory[i]) + 1,
                        current_observation=text_obs[i],
                    )
            postprocess_text_obs.append(obs)

        return postprocess_text_obs


class GymCardEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, config):
        super().__init__(envs, projection_f, config)
    
    def reset(self, kwargs) -> Dict[str, Any]:
        obs, infos = self.envs.reset()
        # infos = [None] * self.envs.num_envs
        observations = {'text': self.build_text_obs(infos), 'image': obs, 'anchor': obs.copy()}
        
        return observations, infos

    def step(self, text_actions: List[str]):
        next_observations, rewards, dones, infos = super().step(text_actions)
        
        # add text observation to next_observations
        next_observations['text'] = self.build_text_obs(infos)
        next_observations['anchor'] = next_observations['image'].copy()

        return next_observations, rewards, dones, infos


    def build_text_obs(self, infos: Tuple[Dict]=None) -> List[str]:
        """
        This function builds the text observation for the agent.
        """
        postprocess_text_obs = []
        for i in range(len(infos)):
            if 'ezpoints' in self.config.env.env_name.lower():
                text_formula = ''.join(str(element) for element in infos[i]['Formula']) if infos[i] is not None else ''
                obs = GYM_CARDS_EZPOINTS_TEMPLATE.format(text_formula=text_formula)
            elif 'points24' in self.config.env.env_name.lower():
                text_formula = ''.join(str(element) for element in infos[i]['Formula']) if infos[i] is not None else ''
                obs = GYM_CARDS_POINTS24_TEMPLATE.format(text_formula=text_formula)
            elif 'numberline' in self.config.env.env_name.lower():
                obs = GYM_CARDS_NUMBERLINE_TEMPLATE
            elif "blackjack" in self.config.env.env_name.lower():
                obs = GYM_CARDS_BLACKJACK_TEMPLATE
            else:
                raise ValueError(f"Unsupported environment: {self.config.env.env_name}")
            postprocess_text_obs.append(obs)
        return postprocess_text_obs


class WebshopEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)
    
    def reset(self, kwargs) -> Dict[str, Any]:
        obs, infos = self.envs.reset()
        self.tasks = self.extract_task(obs)
        state_obs = [info.get('state_json', {}) for info in infos]
        anchor_obs = [json.dumps(s, ensure_ascii=False) for s in state_obs]
        # infos = [None] * self.envs.num_envs
        observations = {'text': self.build_text_obs(state_obs, infos, init=True), 
                        'image': None, 
                        'anchor': np.array(anchor_obs, dtype=object)
                        }
        self.pre_text_obs = state_obs
        self.memory.reset(batch_size = len(infos))
        return observations, infos

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)
        next_obs, rewards, dones, infos = self.envs.step(actions)

        state_obs = [info.get('state_json', {}) for info in infos]
        anchor_obs = [json.dumps(s, ensure_ascii=False) for s in state_obs]

        self.memory.store({'text_obs': self.pre_text_obs, 'action': actions})
        self.pre_text_obs = state_obs

        next_observations = {
            'text': self.build_text_obs(state_obs, infos),
            'image': None,
            'anchor': np.array(anchor_obs, dtype=object)
        }
        # add action_valid to infos
        for i, info in enumerate(infos):
            info['is_action_valid'] = to_numpy(valids[i])

        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos

    def extract_task(self, text_obs: List[str]):
        tasks = []
        for obs in text_obs:
            parts = obs.split(" [SEP] ")
            assert parts[1]=='Instruction:'
            tasks.append(parts[2])
        return tasks
    
    def format_obs(self, text_obs):
        postprocess_text_obs = []
        for i in range(len(text_obs)):
            parts = text_obs[i].split(" [SEP] ")
            # the index of self.tasks[i] in parts
            try:
                index = parts.index(self.tasks[i])
                reformatted_obs = " [SEP] ".join(f"'{p}'" for p in parts[index+1:])
            except:
                reformatted_obs = text_obs[i]

            postprocess_text_obs.append(reformatted_obs)

        return postprocess_text_obs
    
    def format_avail_actions(self, avail):
        actions = []

        for key in avail.keys():
            if key not in ["has_search_bar", "clickables"]:
                raise ValueError(f"Unknown key in available actions: {key}")

        if avail["has_search_bar"]:
            actions.append("search[<your query>]")

        for txt in avail["clickables"]:
            actions.append(f"click[{txt}]")

        return actions
            
    def build_text_obs(self, state_obs: List[Dict], infos: List[List[str]], init: bool = False) -> List[str]:
        """
        This function builds the text observation for the agent.
        """
        postprocess_text_obs = []
        if not init and self.config.env.history_length > 0:
            memory_contexts, valid_lens = self.memory.fetch(
                    self.config.env.history_length,
                    obs_key="text_obs",
                    action_key="action")
            
        state_prediction_enable = self.config.algorithm.get("state_prediction_enable", False)
        for i in range(len(state_obs)):
            
            available_actions = self.format_avail_actions(infos[i]['available_actions'])
            reformatted_available_actions = "\n".join(f"'{s}'," for s in available_actions)
            current_state = json.dumps(state_obs[i], ensure_ascii=False, indent=2)

            if state_prediction_enable:
                if init or self.config.env.history_length <= 0:
                    obs = WEBSHOP_TEMPLATE_STATE_NO_HIS.format(
                        task_description=self.tasks[i],
                        current_state=current_state,
                        available_actions=reformatted_available_actions,
                    )
                else:
                    obs = WEBSHOP_TEMPLATE_STATE.format(
                        task_description=self.tasks[i],
                        step_count=len(self.memory[i]),
                        history_length=valid_lens[i],
                        action_history=memory_contexts[i],
                        current_step=len(self.memory[i]) + 1,
                        current_state=current_state,
                        available_actions=reformatted_available_actions,
                    )
            else:
                if init or self.config.env.history_length <= 0:
                    obs = WEBSHOP_TEMPLATE_NO_HIS.format(
                        task_description=self.tasks[i],
                        current_observation=current_state,
                        available_actions=reformatted_available_actions
                    )
                else:
                    obs = WEBSHOP_TEMPLATE.format(
                        task_description=self.tasks[i],
                        step_count=len(self.memory[i]),
                        history_length=valid_lens[i],
                        action_history=memory_contexts[i],
                        current_step=len(self.memory[i]) + 1,
                        current_observation=current_state,
                        available_actions=reformatted_available_actions
                    )
                    if len(obs) > 13000:
                        print(f"Warning len(obs)={len(obs)} is too long")
                        obs = WEBSHOP_TEMPLATE_NO_HIS.format(
                            task_description=self.tasks[i],
                            current_observation=current_state,
                            available_actions=reformatted_available_actions
                        )

            postprocess_text_obs.append(obs)

        return postprocess_text_obs

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item['active_masks']:
                info = total_infos[batch_idx][i]
                won_value = float(info['won'])
                score_value = float(info['task_score'])
                success['success_rate'].append(won_value)
                success['webshop_task_score (not success_rate)'].append(score_value)
                return


class BabyAIEnvironmentManager(EnvironmentManagerBase):
    """
    EnvironmentManager for BabyAI environments.
    
    BabyAI is a platform for studying language-grounded instruction following.
    The agent navigates a gridworld and must complete tasks described in natural language.
    
    Official BabyAI Specifications:
    - Action Space: Discrete(7) - left, right, forward, pickup, drop, toggle, done
    - Observation Space: Dict('direction': Discrete(4), 'image': Box(0,255,(7,7,3)), 'mission': str)
    - Reward Range: (0, 1) - Success: 1 - 0.9 * (step_count / max_steps)
    - Grid Encoding: (OBJECT_IDX, COLOR_IDX, STATE)
    
    Task Types:
    - GoTo tasks (e.g., GoToRedBall, GoToRedBallGrey): Only use left, right, forward
    - Pickup tasks: Use left, right, forward, pickup
    - Door tasks: May use toggle for doors
    - Full tasks: May use all 7 actions
    """
    
    # Task type detection patterns
    GOTO_PATTERNS = ['goto', 'go to', 'gotoredball', 'gotolocal']
    PICKUP_PATTERNS = ['pickup', 'pick up', 'pickuploc']
    DOOR_PATTERNS = ['open', 'unlock', 'door', 'key']
    
    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()
        self.is_visual = config.env.get('babyai', {}).get('visual', False)
        
        # Determine task type from environment name
        env_name_lower = config.env.env_name.lower()
        self.task_type = self._detect_task_type(env_name_lower)
        
        super().__init__(envs, projection_f, config)
    
    def _detect_task_type(self, env_name: str) -> str:
        """Detect the task type from environment name.
        
        Args:
            env_name: Lowercase environment name
            
        Returns:
            Task type: 'goto', 'pickup', 'door', or 'full'
        """
        # Remove common prefixes and convert to check patterns
        name_clean = env_name.replace('-', '').replace('_', '').replace('babyai', '')
        
        for pattern in self.GOTO_PATTERNS:
            if pattern.replace(' ', '') in name_clean:
                return 'goto'
        
        for pattern in self.PICKUP_PATTERNS:
            if pattern.replace(' ', '') in name_clean:
                return 'pickup'
        
        for pattern in self.DOOR_PATTERNS:
            if pattern in name_clean:
                return 'door'
        
        return 'full'
    
    def reset(self, kwargs) -> Tuple[Dict[str, Any], List[Dict]]:
        text_obs, infos = self.envs.reset()
        
        # Extract missions from infos
        self.tasks = [info.get('mission', 'Complete the task.') for info in infos]
        
        # Initialize memory
        self.memory.reset(batch_size=len(text_obs))
        self.pre_text_obs = text_obs
        
        # Initialize state managers (required by rollout loop)
        # self.state_managers = [BabyAIStateManager() for _ in range(len(text_obs))]
        # for i, (obs, mission) in enumerate(zip(text_obs, self.missions)):
        #     self.state_managers[i].initialize_from_observation(obs, mission)
        
        # Build observations
        if self.is_visual:
            image_obs = self.envs.render(mode='rgb_array')
            observations = {
                'text': self.build_text_obs(text_obs, init=True),
                'image': image_obs,
                'anchor': text_obs
            }
        else:
            observations = {
                'text': self.build_text_obs(text_obs, init=True),
                'image': None,
                'anchor': text_obs
            }
        
        return observations, infos
    
    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)
        text_obs, rewards, dones, infos = self.envs.step(actions)
        
        # Store action history
        # Convert action indices to action names for history
        action_names = ['left', 'right', 'forward', 'pickup', 'drop', 'toggle', 'done']
        action_strs = [action_names[a] if 0 <= a < len(action_names) else 'forward' for a in actions]
        current_states = [info.get('current_state', {}) for info in infos]
        self.memory.store({'text_obs': current_states, 'action': action_strs})
        
        # # Update state managers
        # for i in range(len(text_obs)):
        #     self.state_managers[i].update_from_interaction(action_strs[i], text_obs[i])
        
        self.pre_text_obs = text_obs
        
        # Add action validity to infos
        for i, info in enumerate(infos):
            info['is_action_valid'] = to_numpy(valids[i])
        
        # Build observations
        if self.is_visual:
            image_obs = self.envs.render(mode='rgb_array')
            next_observations = {
                'text': self.build_text_obs(text_obs),
                'image': image_obs,
                'anchor': text_obs
            }
        else:
            next_observations = {
                'text': self.build_text_obs(text_obs),
                'image': None,
                'anchor': text_obs
            }
        
        rewards = to_numpy(rewards)
        dones = to_numpy(dones)
        
        return next_observations, rewards, dones, infos
    
    def build_text_obs(self, text_obs: List[str], init: bool = False) -> List[str]:
        """
        Build the text observation for the agent.
        
        Uses task-specific templates based on the environment type:
        - GoTo tasks: BABYAI_GOTO_TEMPLATE (navigation actions only)
        - Pickup tasks: BABYAI_PICKUP_TEMPLATE (navigation + pickup)
        - Door tasks: BABYAI_DOOR_TEMPLATE (navigation + pickup + toggle)
        - Full tasks: BABYAI_TEMPLATE (all actions)
        """
        postprocess_text_obs = []
        
        memory_contexts = None
        valid_lens = None
        if not init and self.config.env.history_length > 0:
            memory_contexts, valid_lens = self.memory.fetch(
                self.config.env.history_length,
                obs_key="text_obs",
                action_key="action"
            )
        
        for i in range(len(text_obs)):
            # 处理 memory_contexts 为 None 的情况
            action_history = ""
            if memory_contexts is not None and i < len(memory_contexts):
                action_history = memory_contexts[i]
            
            if self.is_visual:
                # Visual mode templates
                if init or self.config.env.history_length <= 0:
                    obs = BABYAI_VISUAL_TEMPLATE_NO_HIS.format(
                        mission=self.tasks[i]
                    )
                else:
                    obs = BABYAI_VISUAL_TEMPLATE.format(
                        mission=self.tasks[i],
                        step_count=len(self.memory[i]),
                        history_length=valid_lens[i] if valid_lens is not None and i < len(valid_lens) else 0,
                        action_history=action_history,
                        current_step=len(self.memory[i]) + 1
                    )
            else:
                # Text mode templates - use unified template for all task types
                if init or self.config.env.history_length <= 0:
                    obs = NEXT_STATE_PROPOSER_PROMPT.format(
                        task_goal=self.tasks[i],
                        step_id=len(self.memory[i]) + 1,
                        action_history=action_history,
                        current_state=text_obs[i]
                    )
                else:
                    obs = NEXT_STATE_PROPOSER_PROMPT.format(
                        task_goal=self.tasks[i],
                        step_id=len(self.memory[i]) + 1,
                        action_history=action_history,
                        current_state=text_obs[i]
                    )
            
            postprocess_text_obs.append(obs)
        
        return postprocess_text_obs
    
    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        """Process batch for success evaluation.
        
        BabyAI success is determined by:
        - info['won'] = True if task completed successfully
        - Original reward: 1 - 0.9 * (step_count / max_steps)
        """
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item['active_masks']:
                info = total_infos[batch_idx][i]
                won_value = float(info.get('won', 0))
                success['success_rate'].append(won_value)
                
                # Optionally track original reward for analysis
                if 'original_reward' in info:
                    success['babyai_original_reward'].append(float(info['original_reward']))
                
                return


class AppWorldEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)
    
    def reset(self, kwargs):
        text_obs, infos = self.envs.reset()
        
        self.supervisors = [info['supervisor'] for info in infos]
        self.memory.reset(batch_size = len(text_obs))
        self.tasks = text_obs.copy()
        self.pre_text_obs = text_obs

        full_text_obs = self.build_text_obs(text_obs, init=True)
        return {'text': full_text_obs, 'image': None, 'anchor': text_obs}, infos
    
    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)

        text_obs, rewards, dones, infos = self.envs.step(actions)

        self.memory.store({'text_obs': text_obs, 'action': actions})
        self.pre_text_obs = text_obs

        full_text_obs = self.build_text_obs(text_obs)

        # add action_valid to infos
        for i, info in enumerate(infos):
            info['is_action_valid'] = to_numpy(valids[i])

        next_observations = {'text': full_text_obs, 'image': None, 'anchor': text_obs}
        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos
    

    def build_text_obs(self, text_obs: List[str], init: bool = False) -> List[str]:
        """
        This function builds the text observation for the agent.
        """
        postprocess_text_obs = []
        if init and self.supervisors is not None:
            for i in range(len(text_obs)):
                obs = APPWORLD_TEMPLATE_NO_HIS.format(
                        supervisor_first_name=self.supervisors[i]['first_name'],
                        supervisor_last_name=self.supervisors[i]['last_name'],
                        supervisor_email=self.supervisors[i]['email'],
                        supervisor_phone_number=self.supervisors[i]['phone_number'],
                        task_description=self.tasks[i],
                    )
                postprocess_text_obs.append(obs)
        else:
            for i in range(len(text_obs)):
                # Get last `history_length` steps
                recent_history = self.memory[i][-self.config.env.history_length:]
                valid_history_length = len(recent_history)
                start_index = len(self.memory[i]) - valid_history_length
                action_history = ""
                for j, record in enumerate(recent_history):
                    step_number = start_index + j + 1
                    action = record["action"]
                    env_obs = record["text_obs"]
                    action_history += f"\nCode {step_number}: \n{action}\n\nResult {step_number}: \n{env_obs}\n"
                
                if len(action_history) > 10000:
                    action_history = "... " + action_history[-10000:]

                obs = APPWORLD_TEMPLATE.format(
                        supervisor_first_name=self.supervisors[i]['first_name'],
                        supervisor_last_name=self.supervisors[i]['last_name'],
                        supervisor_email=self.supervisors[i]['email'],
                        supervisor_phone_number=self.supervisors[i]['phone_number'],
                        task_description=self.tasks[i],
                        step_count=len(self.memory[i]),
                        history_length=valid_history_length,
                        action_history=action_history.strip(),
                        current_step=len(self.memory[i]) + 1,
                        current_observation=text_obs[i],
                    )
                postprocess_text_obs.append(obs)
        return postprocess_text_obs

def make_envs(config):
    """
    Create enviroments 
    """ 
    # check if config.env.rollout.n is an integer
    if not isinstance(config.env.rollout.n, int):
        raise ValueError("config.env.rollout.n should be an integer")
    group_n = config.env.rollout.n if config.env.rollout.n > 0 else 1
    resources_per_worker = OmegaConf.to_container(config.env.resources_per_worker, resolve=True)

    if "search" in config.env.env_name.lower():
        from agent_system.environments.env_package.search import build_search_envs, search_projection
        _envs = build_search_envs(seed=config.env.seed, env_num=config.data.train_batch_size, group_n=group_n, is_train=True, env_config=config.env)
        _val_envs = build_search_envs(seed=config.env.seed + 1000, env_num=config.data.val_batch_size, group_n=1, is_train=False, env_config=config.env)

        projection_f = partial(search_projection)
        envs = SearchEnvironmentManager(_envs, projection_f, config)
        val_envs = SearchEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs
    elif "gym_cards" in config.env.env_name.lower():
        from agent_system.environments.env_package.gym_cards import build_gymcards_envs, gym_projection
        _envs = build_gymcards_envs(env_name=config.env.env_name, seed=config.env.seed, env_num=config.data.train_batch_size, group_n=group_n, is_train=True, resources_per_worker=resources_per_worker)
        _val_envs = build_gymcards_envs(env_name=config.env.env_name, seed=config.env.seed + 1000, env_num=config.data.val_batch_size, group_n=1, is_train=False, resources_per_worker=resources_per_worker)
        
        projection_f = partial(gym_projection, env_name=config.env.env_name)
        envs = GymCardEnvironmentManager(_envs, projection_f, config)
        val_envs = GymCardEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs
    elif "alfworld" in config.env.env_name.lower():
        from agent_system.environments.env_package.alfworld import build_alfworld_envs, alfworld_projection
        if config.env.env_name == 'alfworld/AlfredThorEnv':
            alf_config_path = os.path.join(os.path.dirname(__file__), 'env_package/alfworld/configs/config_tw.yaml')
        elif config.env.env_name == 'alfworld/AlfredTWEnv':
            alf_config_path = os.path.join(os.path.dirname(__file__), 'env_package/alfworld/configs/config_tw.yaml')
        else:
            raise ValueError(f"Unsupported environment: {config.env.env_name}")

        env_kwargs = {
            'eval_dataset': config.env.alfworld.eval_dataset, # 'eval_in_distribution' or 'eval_out_of_distribution'
        }
        _envs = build_alfworld_envs(alf_config_path, config.env.seed, config.data.train_batch_size, group_n, is_train=True, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)
        _val_envs = build_alfworld_envs(alf_config_path, config.env.seed + 1000, config.data.val_batch_size, 1, is_train=False, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)
        
        # 判断是否启用 state_prediction，选择不同的 projection 函数
        state_prediction_enable = config.algorithm.get("state_prediction_enable", False)
        if state_prediction_enable:
            print(">>>>> 预测状态采用 alfworld_projection_state_prediction 方法")
            from agent_system.environments.env_package.alfworld.projection import alfworld_projection_state_prediction
            projection_f = partial(alfworld_projection_state_prediction)
        else:
            projection_f = partial(alfworld_projection)
        envs = AlfWorldEnvironmentManager(_envs, projection_f, config)
        val_envs = AlfWorldEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs
    elif "sokoban" in config.env.env_name.lower():
        from agent_system.environments.env_package.sokoban import build_sokoban_envs, sokoban_projection
        env_kwargs = {
            'dim_room': config.env.sokoban.dim_room,
            'num_boxes': config.env.sokoban.num_boxes,
            'max_steps': config.env.max_steps,
            'search_depth': config.env.sokoban.search_depth
        }
        _envs = build_sokoban_envs(config.env.seed, config.data.train_batch_size, group_n, mode=config.env.sokoban.mode, is_train=True, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)
        _val_envs = build_sokoban_envs(config.env.seed + 1000, config.data.val_batch_size, 1, mode=config.env.sokoban.mode, is_train=False, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)
        
        projection_f = partial(sokoban_projection)
        envs = SokobanEnvironmentManager(_envs, projection_f, config)
        val_envs = SokobanEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs
    elif "webshop" in config.env.env_name.lower():
        from agent_system.environments.env_package.webshop import build_webshop_envs, webshop_projection
        if config.env.webshop.use_small:
            file_path = os.path.join(os.path.dirname(__file__), 'env_package/webshop/webshop/data/items_shuffle_1000.json')
            attr_path = os.path.join(os.path.dirname(__file__), 'env_package/webshop/webshop/data/items_ins_v2_1000.json')
        else:
            file_path = os.path.join(os.path.dirname(__file__), 'env_package/webshop/webshop/data/items_shuffle.json')
            attr_path = os.path.join(os.path.dirname(__file__), 'env_package/webshop/webshop/data/items_ins_v2.json')
        env_kwargs = {
                    'observation_mode': 'text', 
                    'num_products': None, 
                    'human_goals': config.env.webshop.human_goals,
                    'file_path': file_path,
                    'attr_path': attr_path
                    }
        _envs = build_webshop_envs(seed=config.env.seed, env_num=config.data.train_batch_size, group_n=group_n, is_train=True, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)
        _val_envs = build_webshop_envs(seed=config.env.seed + 1000, env_num=config.data.val_batch_size, group_n=1, is_train=False, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)

        projection_f = partial(webshop_projection)
        envs = WebshopEnvironmentManager(_envs, projection_f, config)
        val_envs = WebshopEnvironmentManager(_val_envs, projection_f, config)
        import time
        time.sleep((config.data.train_batch_size * group_n + config.data.val_batch_size) * 0.1) # wait for the envs to be ready
        return envs, val_envs
    elif "appworld" in config.env.env_name.lower():
        from agent_system.environments.env_package.appworld import build_appworld_envs, appworld_projection
        _envs = build_appworld_envs(dataset_name='train', seed=config.env.seed, env_num=config.data.train_batch_size, group_n=group_n, start_server_id=0, resources_per_worker=resources_per_worker)
        _val_envs = build_appworld_envs(dataset_name='test_normal', seed=config.env.seed + 1000, env_num=config.data.val_batch_size, group_n=1, start_server_id=config.data.train_batch_size*group_n, resources_per_worker=resources_per_worker)
        
        projection_f = partial(appworld_projection)
        envs = AppWorldEnvironmentManager(_envs, projection_f, config)
        val_envs = AppWorldEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs
    elif "babyai" in config.env.env_name.lower():
        from agent_system.environments.env_package.babyai import build_babyai_envs, babyai_projection
        
        # Get BabyAI-specific configuration
        babyai_config = config.env.get('babyai', {})
        render_mode = 'rgb_array' if babyai_config.get('visual', False) else 'text'
        
        # Check if we should auto-select environments (when env_name is just "babyai")
        auto_select_env = (config.env.env_name.lower() == "babyai")
        
        if auto_select_env:
            print(f"[BabyAI] Auto-selecting environments based on seed {config.env.seed}")
            print(f"[BabyAI] Each worker will get a different BabyAI environment")
        
        _envs = build_babyai_envs(
            env_name=config.env.env_name,
            seed=config.env.seed,
            env_num=config.data.train_batch_size,
            group_n=group_n,
            resources_per_worker=resources_per_worker,
            is_train=True,
            render_mode=render_mode,
            auto_select_env=auto_select_env
        )
        _val_envs = build_babyai_envs(
            env_name=config.env.env_name,
            seed=config.env.seed + 1000,
            env_num=config.data.val_batch_size,
            group_n=1,
            resources_per_worker=resources_per_worker,
            is_train=False,
            render_mode=render_mode,
            auto_select_env=auto_select_env
        )
        
        projection_f = partial(babyai_projection)
        envs = BabyAIEnvironmentManager(_envs, projection_f, config)
        val_envs = BabyAIEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs
    else:
        print("Environment not supported")
        exit(1)