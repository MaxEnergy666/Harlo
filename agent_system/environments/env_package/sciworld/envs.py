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

import random
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import ray


class SciworldWorker:
    """
    Ray remote actor that wraps a ScienceWorld environment.
    Each actor holds one ScienceWorldEnv instance.
    """
    
    def __init__(self, task_idx, seed, jar_path, simplification_str, env_step_limit):
        # Lazy import to avoid initialization issues
        from scienceworld import ScienceWorldEnv
        
        self.env = ScienceWorldEnv("", jar_path, envStepLimit=env_step_limit)
        
        # Get task names
        task_names = self.env.get_task_names()
        
        # task_idx 可以是单个任务索引，也可以是任务索引列表（多任务训练）
        if isinstance(task_idx, list):
            self.task_indices = task_idx  # 多任务模式
            self.task_name = None  # 将在 reset 时动态选择
            self.max_variations = None
        else:
            self.task_indices = [task_idx]  # 单任务模式，统一为列表
            self.task_name = task_names[task_idx]
            # Load task to get max variations
            self.env.load(self.task_name, 0, "")
            self.max_variations = self.env.get_max_variations(self.task_name)
        
        self.task_names = task_names
        self.simplification_str = simplification_str
        self.seed = seed
        random.seed(seed)
        
    def reset(self, variation_idx=None, task_idx=None):
        """Reset the environment with a specific or random variation and task"""
        # 如果指定了 task_idx，使用指定任务；否则从任务列表中随机选择
        if task_idx is not None:
            current_task_name = self.task_names[task_idx]
        elif self.task_name is not None:
            current_task_name = self.task_name
        else:
            # 多任务模式：随机选择一个任务
            task_idx = random.choice(self.task_indices)
            current_task_name = self.task_names[task_idx]
        
        # 获取该任务的最大变体数
        self.env.load(current_task_name, 0, "")
        max_variations = self.env.get_max_variations(current_task_name)
        
        if variation_idx is None:
            variation_idx = random.randint(0, max_variations - 1)
        
        # Load the task with specific variation
        self.env.load(current_task_name, variation_idx, self.simplification_str)
        
        # Reset environment
        obs, info = self.env.reset()
        
        # Get valid actions
        valid_actions = self.env.get_valid_action_object_combinations_with_templates()
        admissible_commands = [act["action"] for act in valid_actions]
        
        info['admissible_commands'] = admissible_commands
        info['task_description'] = self.env.get_task_description()
        info['variation_idx'] = variation_idx
        info['max_variations'] = max_variations
        info['task_idx'] = task_idx if task_idx is not None else self.task_indices[0] if len(self.task_indices) == 1 else None
        info['task_name'] = current_task_name
        
        return obs, info
    
    def step(self, action):
        """Execute a step in the environment"""
        observation, reward, done, info = self.env.step(action)

        # Get valid actions for next step
        valid_actions = self.env.get_valid_action_object_combinations_with_templates()
        admissible_commands = [act["action"] for act in valid_actions]

        info['admissible_commands'] = admissible_commands
        info['score'] = info.get('score', 0.0)
        # isCompleted=True means task ended; score==100 means fully correct
        info['won'] = done and info['score'] >= 100

        # Only give reward at terminal step to avoid accumulation across steps
        # Only give reward=10 when fully successful (score>=100), otherwise 0
        reward = 10.0 if done and info['score'] >= 100 else 0.0

        return observation, reward, done, info
    
    def get_task_names(self):
        """Get available task names"""
        return self.env.get_task_names()
    
    def close(self):
        """Close the environment"""
        self.env.close()


class SciworldEnvs(gym.Env):
    """
    A vectorised, Ray-based wrapper around ScienceWorldEnv.
    """
    
    def __init__(self, task_idx, seed, env_num, group_n, resources_per_worker, 
                 is_train=True, env_kwargs=None):
        super().__init__()
        
        # Initialize Ray if not already initialized
        if not ray.is_initialized():
            ray.init()
        
        # task_idx 可以是单个任务索引，也可以是任务索引列表（多任务训练）
        if isinstance(task_idx, list):
            self.task_idx = task_idx
            self.is_multi_task = True
        else:
            self.task_idx = task_idx
            self.is_multi_task = False
        
        self.env_num = env_num
        self.group_n = group_n
        self.num_processes = env_num * group_n
        self.is_train = is_train
        
        # Environment kwargs
        env_kwargs = env_kwargs or {}
        self.jar_path = env_kwargs.get('jar_path', None)
        self.simplification_str = env_kwargs.get('simplification_str', '')
        self.env_step_limit = env_kwargs.get('env_step_limit', 100)
        
        # Create Ray remote actors
        env_worker = ray.remote(**resources_per_worker)(SciworldWorker)
        self.workers = []
        for i in range(self.num_processes):
            worker = env_worker.remote(
                task_idx=task_idx,  # 传递列表或单个索引
                seed=seed + (i // self.group_n),
                jar_path=self.jar_path,
                simplification_str=self.simplification_str,
                env_step_limit=self.env_step_limit
            )
            self.workers.append(worker)
        
        # Store previous admissible commands
        self.prev_admissible_commands = [None for _ in range(self.num_processes)]
        
    def reset(self, fixed_indices=None):
        """
        Reset all environments.
        
        Args:
            fixed_indices: Optional list of variation indices to use.
        """
        text_obs_list = []
        info_list = []
        
        # Send reset commands to all workers
        futures = []
        for i, worker in enumerate(self.workers):
            variation_idx = fixed_indices[i] if fixed_indices is not None else None
            future = worker.reset.remote(variation_idx)
            futures.append(future)
        
        # Collect results
        results = ray.get(futures)
        for i, (obs, info) in enumerate(results):
            text_obs_list.append(obs)
            self.prev_admissible_commands[i] = info['admissible_commands']
            info_list.append(info)
        
        return text_obs_list, info_list
    
    def step(self, actions):
        """
        Execute actions in all environments.
        
        Args:
            actions: List of actions for each environment.
        """
        assert len(actions) == self.num_processes, \
            f"Expected {self.num_processes} actions, got {len(actions)}"
        
        # Send step commands to all workers
        futures = []
        for i, worker in enumerate(self.workers):
            future = worker.step.remote(actions[i])
            futures.append(future)
        
        # Collect results
        text_obs_list = []
        rewards_list = []
        dones_list = []
        info_list = []
        
        results = ray.get(futures)
        for i, (obs, reward, done, info) in enumerate(results):
            text_obs_list.append(obs)
            rewards_list.append(reward)
            dones_list.append(done)
            self.prev_admissible_commands[i] = info['admissible_commands']
            info_list.append(info)
        
        return text_obs_list, rewards_list, dones_list, info_list
    
    @property
    def get_admissible_commands(self):
        """Get admissible commands from the last step."""
        return self.prev_admissible_commands
    
    def close(self):
        """Close all workers."""
        close_futures = []
        for worker in self.workers:
            future = worker.close.remote()
            close_futures.append(future)
        
        # Wait for all workers to close
        ray.get(close_futures)
        
        # Kill all Ray actors
        for worker in self.workers:
            ray.kill(worker)


def build_sciworld_envs(task_idx, seed, env_num, group_n, resources_per_worker,
                        is_train=True, env_kwargs=None):
    """
    Factory function to build ScienceWorld environments.

    Args:
        task_idx: Index of the task to run (0-29 for ScienceWorld), or list of indices for multi-task training.
                  Use list(range(30)) to train on all 30 tasks.
        seed: Random seed
        env_num: Number of parallel environments
        group_n: Group size for each environment
        resources_per_worker: Ray resources per worker
        is_train: Whether this is for training or evaluation
        env_kwargs: Additional environment arguments

    Returns:
        SciworldEnvs instance
    """
    return SciworldEnvs(
        task_idx=task_idx,
        seed=seed,
        env_num=env_num,
        group_n=group_n,
        resources_per_worker=resources_per_worker,
        is_train=is_train,
        env_kwargs=env_kwargs
    )
