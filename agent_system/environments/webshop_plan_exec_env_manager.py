import re
from typing import List, Tuple, Dict, Union, Any
from agent_system.environments.prompts import *
from agent_system.environments.base import EnvironmentManagerBase, to_numpy
from agent_system.environments.prompts.webshop_plan_exec import *
from agent_system.memory import SimpleMemory, SearchMemory
from agent_system.utils.plan_exec_logger import get_plan_exec_logger
from omegaconf import OmegaConf

class WebshopPlanExecEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()
        self.plan_exec_memory = []  # Store planner-executor interactions
        self.current_agent_type = "planner"  # Track current agent: "planner" or "executor"
        self.logger = get_plan_exec_logger()  # Initialize logger
        self.batch_id = None  # Track current batch ID
        self.num_envs = None  # Will be set in reset
        self._just_reset_envs = []  # Track which environments were just reset
        self.overall_plans = []  # Store the overall plan from planner for each environment
        self.planner_done = []  # Track whether planner has completed for each environment
        self.use_planner_plan = True  # Flag to control whether to use planner plan in executor
        super().__init__(envs, projection_f, config)
    
    def reset(self, kwargs) -> Dict[str, Any]:
        # Check if fixed tasks and goal indices are provided (for ablation study)
        fixed_tasks = kwargs.get('fixed_tasks', None) if kwargs else None
        fixed_goal_indices = kwargs.get('fixed_goal_indices', None) if kwargs else None

        # Check if use_planner_plan is specified in kwargs (for ablation study logging)
        if kwargs and 'use_planner_plan' in kwargs:
            self.use_planner_plan = kwargs['use_planner_plan']

        # Pass fixed_goal_indices to envs.reset() if provided
        reset_result = self.envs.reset(fixed_indices=fixed_goal_indices)
        obs, infos = reset_result[0], reset_result[1]

        # Save the goal indices used for this reset (for ablation study)
        self.goal_indices = reset_result[2] if len(reset_result) > 2 else None

        self.tasks = self.extract_task(obs)

        # If fixed tasks are provided, override the extracted tasks
        if fixed_tasks is not None:
            self.tasks = fixed_tasks
            # print(f"[EnvManager] Using fixed tasks for ablation study: {self.tasks}")
        
        self.num_envs = len(infos)
        obs = self.format_obs(obs)
        # IMPORTANT: Reset agent type to planner BEFORE building observations
        self.current_agent_type = "planner"  # Start with planner
        # Reset plan-exec memory for dual-agent system - now a list of lists, one per environment
        self.plan_exec_memory = [[] for _ in range(self.num_envs)]
        # Reset overall plans and planner_done flags
        self.overall_plans = ["" for _ in range(self.num_envs)]
        self.planner_done = [False for _ in range(self.num_envs)]
        # Build initial observations with planner template (init=True)
        formatted_text_obs = self.build_text_obs(obs, infos, init=True)
        observations = {'text': formatted_text_obs,
                        'image': None,
                        'anchor': obs.copy()
                        }
        # Store formatted text obs for logging in the first step
        self._current_formatted_text_obs = formatted_text_obs
        self._current_infos = infos
        self.pre_text_obs = obs
        self.memory.reset(batch_size = len(infos))
        return observations, infos

    def step(self, text_actions: List[str], store_to_memory: bool = True):
        actions, valids = self.projection_f(text_actions)
        next_obs, rewards, dones, infos = self.envs.step(actions)

        next_obs = self.format_obs(next_obs)

        # Only store to memory if store_to_memory is True (False for planner steps)
        # Planner's actions should not appear in the history interaction records
        if store_to_memory:
            self.memory.store({'text_obs': self.pre_text_obs, 'action': actions})
        self.pre_text_obs = next_obs

        # add action_valid to infos
        for i, info in enumerate(infos):
            info['is_action_valid'] = to_numpy(valids[i])

        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        # Track which environments were just reset (for build_text_obs to know)
        # This must be set BEFORE calling build_text_obs
        self._just_reset_envs = [i for i, done in enumerate(dones) if done]

        formatted_text_obs = self.build_text_obs(next_obs, infos)
        next_observations = {
            'text': formatted_text_obs,
            'image': None,
            'anchor': next_obs.copy()
        }
        # Store formatted text obs for logging
        self._current_formatted_text_obs = formatted_text_obs
        self._current_infos = infos

        # Reset plan_exec_memory and memory for environments that have completed (done=True)
        # This handles the case where WebShop auto-resets after episode completion
        for i, done in enumerate(dones):
            if done:
                self.plan_exec_memory[i] = []
                self.overall_plans[i] = ""
                self.planner_done[i] = False
                # Also reset the SimpleMemory for this environment
                if hasattr(self.memory, 'reset_env'):
                    self.memory.reset_env(i)
                elif hasattr(self.memory, 'reset'):
                    # If no per-env reset, reset entire memory (less ideal but necessary)
                    self.memory.reset(batch_size=self.num_envs)

        return next_observations, rewards, dones, infos
    
    def step_planner(self, planner_actions: List[str], active_masks: List[bool] = None):
        """Handle planner step - planner creates the overall plan (only called once at the beginning)"""
        # Store planner action and extract overall plan for each environment
        for i, action in enumerate(planner_actions):
            # Skip logging and memory storage for inactive environments
            if active_masks is not None and not active_masks[i]:
                continue

            self.plan_exec_memory[i].append({
                'step': len(self.plan_exec_memory[i]),
                'agent_type': 'planner',
                'action': action,
                'timestamp': None
            })

            # Extract and store the overall plan
            overall_plan = self.extract_plan_from_planner_output(action)
            self.overall_plans[i] = overall_plan
            self.planner_done[i] = True  # Mark planner as done for this environment

            # Log to file if batch_id is set
            if self.batch_id is not None:
                step_info = {'step': len(self.plan_exec_memory[i])}
                # Use stored formatted text observation for logging
                # At this point, _current_formatted_text_obs should contain planner-format observation
                if hasattr(self, '_current_formatted_text_obs') and i < len(self._current_formatted_text_obs):
                    input_text = self._current_formatted_text_obs[i]
                else:
                    input_text = ""
                self.logger.log_planner_step(
                    batch_id=self.batch_id,
                    env_id=i,
                    action=action,
                    step_info=step_info,
                    input_text=input_text
                )

        # Only print log for first environment to avoid mixing
        if len(planner_actions) > 0:
            action = planner_actions[0]
            # Remove newlines from action for cleaner logging
            action_clean = action.replace('\n', ' ').replace('\r', ' ')
            print(f"🔵 [PLANNER PLAN]: {action_clean[:100]}{'...' if len(action_clean) > 100 else ''}")

        # IMPORTANT: Set current_agent_type to "executor" BEFORE calling step()
        # so that build_text_obs generates executor-format observation for the next turn.
        # Pass store_to_memory=False to ensure planner actions are NOT stored to memory.
        self.current_agent_type = "executor"
        result = self.step(planner_actions, store_to_memory=False)
        return result
    
    def step_executor(self, executor_actions: List[str], active_masks: List[bool] = None):
        """Handle executor step - executor executes actions based on the overall plan"""
        # Store executor action for each environment separately
        for i, action in enumerate(executor_actions):
            # Skip logging and memory storage for inactive environments
            if active_masks is not None and not active_masks[i]:
                continue

            self.plan_exec_memory[i].append({
                'step': len(self.plan_exec_memory[i]),
                'agent_type': 'executor',
                'action': action,
                'timestamp': None
            })

            # Log to file if batch_id is set
            if self.batch_id is not None:
                step_info = {'step': len(self.plan_exec_memory[i])}
                # Use stored formatted text observation for logging
                # At this point, _current_formatted_text_obs should contain executor-format observation
                if hasattr(self, '_current_formatted_text_obs') and i < len(self._current_formatted_text_obs):
                    input_text = self._current_formatted_text_obs[i]
                else:
                    input_text = ""
                self.logger.log_executor_step(
                    batch_id=self.batch_id,
                    env_id=i,
                    action=action,
                    step_info=step_info,
                    input_text=input_text
                )

        # Only print log for first environment to avoid mixing
        if len(executor_actions) > 0:
            action = executor_actions[0]
            # Remove newlines from action for cleaner logging
            action_clean = action.replace('\n', ' ').replace('\r', ' ')
            print(f"🟢 [EXECUTOR STEP]: {action_clean[:100]}{'...' if len(action_clean) > 100 else ''}")

        # Keep current_agent_type as "executor" since planner only runs once at the beginning
        # All subsequent steps are handled by the executor
        self.current_agent_type = "executor"
        result = self.step(executor_actions)
        return result
    
    def get_current_agent_type(self) -> str:
        """Get the current agent type for trajectory collection"""
        return self.current_agent_type
    
    def get_plan_exec_memory(self) -> List[Dict]:
        """Get the planner-executor interaction memory"""
        return self.plan_exec_memory

    @staticmethod
    def extract_plan_from_planner_output(planner_output: str) -> str:
        plan_pattern = r'<plan>(.*?)</plan>'
        match = re.search(plan_pattern, planner_output, re.DOTALL)
        
        if match:
            return match.group(1).strip()
        else:
            return ""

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
            
    def build_text_obs(self, text_obs: List[str], infos: List[List[str]], init: bool = False) -> List[str]:
        """
        This function builds the text observation for the agent based on current agent type.
        For dual-agent system: uses PLANNER or EXECUTOR templates based on self.current_agent_type
        New paradigm: Planner only runs once at the beginning to create an overall plan,
        then Executor handles all subsequent steps using that overall plan.
        """
        postprocess_text_obs = []

        # Check if any environments were just reset (done=True in previous step)
        # If so, treat them as init (no history) for this step only
        just_reset_set = getattr(self, '_just_reset_envs', [])

        if not init and self.config.env.history_length > 0:
            memory_contexts, valid_lens = self.memory.fetch(
                    self.config.env.history_length,
                    obs_key="text_obs",
                    action_key="action")

        for i in range(len(text_obs)):

            available_actions = self.format_avail_actions(infos[i]['available_actions'])
            reformatted_available_actions = "\n".join(f"'{s}'," for s in available_actions)

            # Check if this environment was just reset - if so, don't show history
            is_fresh_reset = i in just_reset_set

            if self.current_agent_type == "planner":
                # Planner only runs once at the beginning to create an overall plan
                obs = PLANNER_TEMPLATE.format(
                    task_description=self.tasks[i],
                    current_observation=text_obs[i]
                )
            elif self.current_agent_type == "executor":
                # Executor uses the overall plan from planner for all steps
                # If use_planner_plan is False, pass empty plan (for ablation study)
                if self.use_planner_plan:
                    overall_plan = self.overall_plans[i] if i < len(self.overall_plans) else ""
                else:
                    overall_plan = ""  # No plan for ablation study

                if init or self.config.env.history_length <= 0 or is_fresh_reset:
                    obs = EXECUTOR_NO_HISTORY_TEMPLATE.format(
                        task_description=self.tasks[i],
                        planner_plan=overall_plan,
                        current_observation=text_obs[i],
                        available_actions=reformatted_available_actions
                    )
                else:
                    obs = EXECUTOR_TEMPLATE.format(
                        task_description=self.tasks[i],
                        planner_plan=overall_plan,
                        step_count=len(self.memory[i]),
                        history_length=valid_lens[i],
                        environment_interaction_history=memory_contexts[i],
                        current_step=len(self.memory[i]) + 1,
                        current_observation=text_obs[i],
                        available_actions=reformatted_available_actions
                    )
            else:
                # 警告：未识别的 agent 类型，无法生成对应的观测模板
                print(f"[Warning] Unknown agent Type {self.current_agent_type}")
                exit(1)
                obs = ""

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
