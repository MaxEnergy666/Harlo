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

"""
BabyAI Environment Package

BabyAI is a platform for studying language learning with a human in the loop.
It uses a gridworld environment where agents must follow natural language instructions.

Official BabyAI Specification:
- Action Space: Discrete(7)
  - 0: left (Turn left)
  - 1: right (Turn right)
  - 2: forward (Move forward)
  - 3: pickup (Pick up an object)
  - 4: drop (Drop an object - unused in some envs)
  - 5: toggle (Toggle/interact - unused in some envs)
  - 6: done (Declare complete - unused in some envs)

- Observation Space: Dict
  - 'direction': Discrete(4) - Agent facing direction (0=east, 1=south, 2=west, 3=north)
  - 'image': Box(0, 255, (7, 7, 3), uint8) - Partial observation grid
  - 'mission': MissionSpace - Natural language instruction

- Reward Range: (0, 1)
  - Success: 1 - 0.9 * (step_count / max_steps)
  - Failure: 0

- Grid Encoding: Each tile is (OBJECT_IDX, COLOR_IDX, STATE)
  - STATE: 0=open, 1=closed, 2=locked (for doors)

Reference: https://minigrid.farama.org/environments/babyai/
"""
import base64
import io
from PIL import Image
import minigrid
import ray
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import json
import re
# Try gymnasium first, fall back to gym
try:
    import gymnasium as gym
    USE_GYMNASIUM = True
except ImportError:
    import gym
    USE_GYMNASIUM = False


# =============================================================================
# Constants from MiniGrid/BabyAI
# =============================================================================

# Object type indices (from minigrid/core/constants.py)
OBJECT_TO_IDX = {
    "unseen": 0,
    "empty": 1,
    "wall": 2,
    "floor": 3,
    "door": 4,
    "key": 5,
    "ball": 6,
    "box": 7,
    "goal": 8,
    "lava": 9,
    "agent": 10,
}

IDX_TO_OBJECT = {v: k for k, v in OBJECT_TO_IDX.items()}

# Color indices (from minigrid/core/constants.py)
COLOR_TO_IDX = {
    "red": 0,
    "green": 1,
    "blue": 2,
    "purple": 3,
    "yellow": 4,
    "grey": 5,
}

IDX_TO_COLOR = {v: k for k, v in COLOR_TO_IDX.items()}

# State indices for doors
STATE_TO_IDX = {
    "open": 0,
    "closed": 1,
    "locked": 2,
}

IDX_TO_STATE = {v: k for k, v in STATE_TO_IDX.items()}

# Direction vectors
# 0: East (right, +x), 1: South (down, +y), 2: West (left, -x), 3: North (up, -y)
DIR_TO_VEC = [
    np.array((1, 0)),   # East: Pointing right (positive X)
    np.array((0, 1)),   # South: Down (positive Y)
    np.array((-1, 0)),  # West: Pointing left (negative X)
    np.array((0, -1)),  # North: Up (negative Y)
]

DIR_TO_NAME = {
    0: "east (facing right)",
    1: "south (facing down)",
    2: "west (facing left)",
    3: "north (facing up)",
}

# Direction to simple name mapping (north, south, west, east)
DIR_TO_SIMPLE_NAME = {
    0: "east",    # east
    1: "south",   # south
    2: "west",    # west
    3: "north",   # north
}


# =============================================================================
# Ray remote worker actor
# =============================================================================

class BabyAIWorker:
    """Ray remote actor that hosts a BabyAI environment instance.
    
    BabyAI environments are based on MiniGrid and support:
    - Natural language instructions (mission)
    - Grid-based observations: (7, 7, 3) partial view
    - Discrete action space with 7 actions
    
    This worker converts the grid observation into natural language description
    similar to the reference implementation.
    """
    
    # Action mapping for BabyAI/MiniGrid environments
    ACTION_MAP = {
        'left': 0,       # Turn left
        'right': 1,      # Turn right
        'forward': 2,    # Move forward
        'pickup': 3,     # Pick up an object
        'drop': 4,       # Drop an object (unused in some envs)
        'toggle': 5,     # Toggle/interact with an object (unused in some envs)
        'done': 6,       # Declare task complete (unused in some envs)
    }
    
    ACTION_NAMES = ['left', 'right', 'forward', 'pickup', 'drop', 'toggle', 'done']
    
    # Low-level action descriptions
    ACTION_DESCRIPTIONS = {
        'left': 'Turn left (rotate 90 degrees counter-clockwise)',
        'right': 'Turn right (rotate 90 degrees clockwise)',
        'forward': 'Move forward one cell in the facing direction',
        'pickup': 'Pick up the object in the cell you are facing',
        'drop': 'Drop the carried object in the cell you are facing',
        'toggle': 'Toggle/interact with the object in front (e.g., open/close door)',
        'done': 'Declare the task as complete',
    }
    
    def __init__(self, env_name: str, seed: int, render_mode: str = 'text', max_steps: int = 64):
        """Initialize the BabyAI worker.
        
        Args:
            env_name: Name of the BabyAI environment (e.g., 'BabyAI-GoToRedBallGrey-v0')
            seed: Random seed for reproducibility
            render_mode: 'text' for text-based observation, 'rgb_array' for image
            max_steps: Maximum steps per episode (for reward calculation)
        """
        # Try importing babyai (registers BabyAI environments)
        try:
            import babyai
        except ImportError:
            pass
        
        # Try importing minigrid
        try:
            import minigrid
        except ImportError:
            try:
                import gym_minigrid
            except ImportError:
                raise ImportError("Please install minigrid: pip install minigrid babyai")
        
        self.env_name = env_name
        self.render_mode = render_mode
        self.seed = seed
        
        # Create the environment
        if USE_GYMNASIUM:
            self.env = gym.make(env_name, render_mode='rgb_array' if render_mode == 'rgb_array' else None)
        else:
            self.env = gym.make(env_name)
        
        # Get max_steps from environment or use provided value
        self.max_steps = getattr(self.env.unwrapped, 'max_steps', max_steps)
        
        self.env.reset(seed=seed)
        self.mission = ""
        self.step_count = 0
        self.direction = 0
        self.image_obs = None
        self.obs_2d = None  # Keep 2D observation for state tracking
    
    def _get_env_unwrapped(self):
        """Get the unwrapped environment."""
        return self.env.unwrapped if hasattr(self.env, 'unwrapped') else self.env
    
    def _decode_observation(self, obs: Dict) -> Dict:
        """Decode the observation dictionary from the environment.
        
        Args:
            obs: Raw observation from environment with 'direction', 'image', 'mission'
            
        Returns:
            Decoded observation dictionary
        """
        decoded = {}
        
        # Direction: Discrete(4) - 0=east, 1=south, 2=west, 3=north
        if 'direction' in obs:
            decoded['direction'] = int(obs['direction'])
            self.direction = decoded['direction']
        else:
            decoded['direction'] = self.direction
        
        # Image: Box(0, 255, (7, 7, 3), uint8) - Grid observation
        if 'image' in obs:
            decoded['image'] = obs['image']
            self.image_obs = obs['image']
            self.obs_2d = obs['image']
        else:
            decoded['image'] = self.image_obs
        
        # Mission: Natural language instruction
        if 'mission' in obs:
            decoded['mission'] = obs['mission']
            self.mission = obs['mission']
        else:
            decoded['mission'] = self.mission
        
        return decoded
    
    # def _get_text_observation(self, obs: Dict = None) -> str:
    #     """Generate a natural language description of the current state.
        
    #     This converts the grid observation into detailed text description,
    #     including visible objects, their positions, barriers, and carrying status.
        
    #     Args:
    #         obs: Observation dictionary with 'image', 'direction'
            
    #     Returns:
    #         Natural language description of the environment state
    #     """
    #     env = self._get_env_unwrapped()
        
    #     if obs is None:
    #         obs = {'image': self.obs_2d, 'direction': self.direction}
        
    #     grid = obs.get('image', self.obs_2d)
    #     direction = obs.get('direction', self.direction)
        
    #     if grid is None:
    #         return f"Mission: {self.mission}\nNo observation available."
        
    #     # Get agent position and direction
    #     agent_pos = getattr(env, 'agent_pos', None)
    #     if agent_pos is None:
    #         agent_pos = np.array([0, 0])
        
    #     # Get view parameters
    #     view_size = getattr(env, 'agent_view_size', 7)
    #     f_vec = DIR_TO_VEC[direction]  # Forward vector
    #     r_vec = DIR_TO_VEC[(direction + 1) % 4]  # Right vector
        
    #     # Compute top-left corner of agent's view
    #     top_left = agent_pos + f_vec * (view_size - 1) - r_vec * (view_size // 2)
        
    #     # Collect visible objects
    #     all_objs = []
    #     all_barriers = []

    #     # Sort objects by distance
    #     all_objs.sort(key=lambda x: x["distance"])
    #     all_barriers.sort(key=lambda x: x["distance"])
        
    #     # Build object description
    #     if all_objs:
    #         obj_counts = {}
    #         obj_descriptions = []
            
    #         for obj in all_objs:
    #             if 'wall' in obj["name"]:
    #                 continue
                
    #             # Calculate relative position (matching reference implementation)
    #             obj_temp_pos = obj["abs_pos"]
    #             obj_temp_relative = (obj_temp_pos[0] - int(agent_pos[0]), 
    #                                 obj_temp_pos[1] - int(agent_pos[1]))
    #             obj_relative_array = np.array(obj_temp_relative)
                
    #             # Calculate distances along forward and right directions
    #             front_dist = int(np.dot(f_vec, obj_relative_array))
    #             right_dist = int(np.dot(DIR_TO_VEC[(direction + 1) % 4], obj_relative_array))
                
    #             # Build position description
    #             if right_dist == 0 and front_dist > 0:
    #                 pos_desc = f"right in front of you {front_dist} step(s) away"
    #             elif right_dist > 0 and front_dist > 0:
    #                 pos_desc = f"{front_dist} step(s) in front and {right_dist} step(s) to your right"
    #             elif right_dist < 0 and front_dist > 0:
    #                 pos_desc = f"{front_dist} step(s) in front and {-right_dist} step(s) to your left"
    #             elif front_dist <= 0:
    #                 if right_dist > 0:
    #                     pos_desc = f"to your right"
    #                 elif right_dist < 0:
    #                     pos_desc = f"to your left"
    #                 else:
    #                     pos_desc = "nearby"
    #             else:
    #                 pos_desc = f"at distance {obj['distance']}"
                
    #             # Count duplicate objects
    #             obj_name = obj["name"]
    #             if obj_name not in obj_counts:
    #                 obj_counts[obj_name] = 0
    #             obj_counts[obj_name] += 1
                
    #             obj_descriptions.append(f"a {obj_name} ({pos_desc})")
            
    #         if obj_descriptions:
    #             obj_description = "Visible objects: " + "; ".join(obj_descriptions[:5]) + "."
    #         else:
    #             obj_description = "No objects visible in your field of view."
    #     else:
    #         obj_description = "No objects visible in your field of view."
        
    #     # Build barrier description
    #     if all_barriers:
    #         nearest_barrier = all_barriers[0]
    #         barrier_description = f"There is a {nearest_barrier['name']} {nearest_barrier['distance']} step(s) directly ahead."
    #     else:
    #         barrier_description = "The path ahead is clear."
        
    #     # Build carrying description
    #     carrying = getattr(env, 'carrying', None)
    #     if carrying is not None:
    #         carry_type = getattr(carrying, 'type', 'object')
    #         carry_color = getattr(carrying, 'color', '')
    #         carry_description = f"You are carrying a {carry_color} {carry_type}.".strip()
    #     else:
    #         carry_description = "You are not carrying anything."
        
    #     # Direction description
    #     dir_name = DIR_TO_NAME.get(direction, "unknown")
        
    #     # Combine all descriptions
    #     text_obs = (
    #         f"Mission: {self.mission}\n"
    #         f"Position: ({int(agent_pos[0])}, {int(agent_pos[1])}), Facing: {dir_name}\n"
    #         f"{obj_description}\n"
    #         f"{barrier_description}\n"
    #         f"{carry_description}"
    #     )
        
    #     return text_obs
    
    
    
    def _get_text_observation(self, obs: Dict = None): # postprocess the observation, translate the observation into description and possible actions
        if obs is None:
          obs = {'image': self.obs_2d, 'direction': self.direction}
        _, vis_mask = self.env.unwrapped.gen_obs_grid()
        view_size = self.env.unwrapped.agent_view_size
        pos = self.env.unwrapped.agent_pos
        f_vec = self.env.unwrapped.dir_vec
        r_vec = self.env.unwrapped.right_vec
        agent_pos = getattr(self.env.unwrapped, 'agent_pos', None)
        
        # Compute the absolute coordinates of the top-left corner
        # of the agent's view area
        top_left = pos + f_vec * (view_size - 1) - r_vec * (view_size // 2)
        
        # calculate the range of the absolute coordinates
        vecs = - f_vec + r_vec
        boarders = top_left + view_size*vecs
    
        xboarder = boarders[0]
        if xboarder < top_left[0]:
            xrange = range(xboarder, top_left[0]+1)
        else:
            xrange = range(top_left[0], xboarder)
            
        yboarder = boarders[1]
        if yboarder < top_left[1]:
            yrange = range(yboarder, top_left[1]+1)
        else:
            yrange = range(top_left[1], yboarder)
        
        grid = obs["image"]
        dir = obs["direction"]
        all_objs = []
        
        # identify distance to walls and barriers (box) in four directions
        left_dis = 0
        all_barriers = []
        
        for vis_j in range(0, view_size):
            for vis_i in range(0, view_size):
                abs_i, abs_j = top_left - (f_vec * vis_j) + (r_vec * vis_i)
                distance = abs(pos[0]-abs_i) + abs(pos[1]-abs_j)
                
                if abs_i < 0 or abs_j < 0:
                    continue
                
                if distance == 0: # in case the agent counts the carrying object as an additional object
                    continue
                
                obj_type = IDX_TO_OBJECT[grid[vis_i, vis_j, 0]]
                obj_color = IDX_TO_COLOR[grid[vis_i, vis_j, 1]]
                obj_state = IDX_TO_STATE[grid[vis_i, vis_j, 2]]
                
                # identify object of interest
                if obj_type in ["door", "key", "ball", "box", "goal", "lava", "wall"]:
                    if obj_type == "door":
                        obj_name = obj_color + " " + obj_state + " " + obj_type
                    else:
                        obj_name = obj_color + " " + obj_type
                    
                    all_objs.append({"name": obj_name, "abs_pos":(abs_i, abs_j), "dis":distance})
                    
                if obj_type in ["box", "wall"]:
                    self_dir = DIR_TO_VEC[dir] # get the direction of the agent
                    obj_relative_pos = (abs_i - pos[0], abs_j - pos[1]) # get the relative position of the object   
                    # check if the object is in front of the agent
                    if np.cross(self_dir, obj_relative_pos) == 0:
                        all_barriers.append({"name": obj_type, "abs_pos":(abs_i, abs_j), "dis":np.dot(self_dir, obj_relative_pos)})
                
        # sort by distance, from near to far
        all_objs.sort(key=lambda x: x["dis"])
        if len(all_objs) > 0:
            cnt_observe = dict()
            obj_description = "In front of you in this room, you can see several objects: "
            for obj_temp in all_objs:
                if 'wall' in obj_temp["name"]:
                    continue
                obj_temp_pos = obj_temp["abs_pos"]
                obj_temp_relative = (obj_temp_pos[0] - pos[0], obj_temp_pos[1] - pos[1])
                self_dir = DIR_TO_VEC[dir]
                front_dis = np.dot(self_dir, obj_temp_relative) 
                right_dis = np.dot(DIR_TO_VEC[(dir+1)%4], obj_temp_relative)
                pos_desc_temp = ""
                
                if right_dis == 0:
                    pos_desc_temp = "right in front of you " + str(int(front_dis)) + " steps away. "
                elif right_dis > 0:
                    pos_desc_temp = str(int(front_dis)) + " steps in front of you and " + str(int(right_dis)) + " steps to your right. "
                else:
                    pos_desc_temp = str(int(front_dis)) + " steps in front of you and " + str(int(-right_dis)) + " steps to your left. "
                
                if obj_temp["name"] not in cnt_observe:
                    cnt_observe[obj_temp["name"]] = 1
                else:
                    cnt_observe[obj_temp["name"]] += 1
                obj_description += "There is a " + obj_temp["name"] + " " + str(cnt_observe[obj_temp["name"]]) + " "+ pos_desc_temp + " "
        else:
            obj_description = "You cannot see any objects within sight."
        
        barrier_description = "The room has walls around you. "
        if len(all_barriers) > 0:
            all_barriers.sort(key=lambda x: x["dis"])
            barrier_dis_pos = all_barriers[0]["dis"]
            
            barrier_description += "You are facing a " + all_barriers[0]["name"] + " " + str(barrier_dis_pos) + " steps away. "
            
        carry_description = ""
        carrying = self.env.unwrapped.carrying
        if carrying is not None:
            carrying_type = carrying.type
            carrying_color = carrying.color
            carry_description = "You are carrying a " + carrying_color + " " + carrying_type + "."
        else:
            carry_description = "You are not carrying anything."
         
        
        dir_name = DIR_TO_NAME.get(self.direction, "unknown")
        text_obs = (
            f"Mission: {self.mission}\n"
            f"Position: ({int(agent_pos[0])}, {int(agent_pos[1])}), Facing: {dir_name}\n"
            f"{obj_description}\n"
            f"{barrier_description}\n"
            f"{carry_description}"
        )
        return text_obs

    def _get_json_observation(self, obs: dict = None) -> dict:
        """
        生成 JSON 格式的 observation，用于状态预测任务。
        
        返回格式:
        {
            "agent_state": {
                "pos": [x, y],
                "facing": "north" | "south" | "west" | "east",
                "item_carry": null | "color type"
            },
            "front_cell": {
                "type": null | "wall" | "object_name"
            },
            "visible_objects": {
                "grey ball 1": {
                    "pos": [x, y],
                    "relation_pos": {
                        "ahead": int,
                        "side": "north" | "south" | "west" | "east" | "front",
                        "side_steps": int
                    }
                },
                ...
            }
        }
        """
        import json
        
        if obs is None:
            obs = {'image': self.obs_2d, 'direction': self.direction}
        
        env = self._get_env_unwrapped()
        
        # 获取环境参数
        _, vis_mask = env.gen_obs_grid()
        view_size = env.agent_view_size
        pos = env.agent_pos
        f_vec = env.dir_vec
        r_vec = env.right_vec
        
        grid = obs["image"]
        direction = obs["direction"]
        
        # ============ 1. Agent State ============
        carrying = env.carrying
        item_carry = None
        if carrying is not None:
            item_carry = f"{carrying.color} {carrying.type}"
        
        agent_state = {
            "pos": [int(pos[0]), int(pos[1])],
            "facing": DIR_TO_SIMPLE_NAME.get(direction, "unknown"),
            "item_carry": item_carry
        }
        
        # ============ 2. Front Cell Detection ============
        # 计算前面一格的坐标
        front_pos = pos + DIR_TO_VEC[direction]
        front_pos_tuple = (int(front_pos[0]), int(front_pos[1]))
        
        # 获取前面格子的内容
        front_cell_type = None
        
        # 计算 top_left 用于坐标映射
        top_left = pos + f_vec * (view_size - 1) - r_vec * (view_size // 2)
        
        # 遍历 grid 找到前面格子的内容
        for vis_j in range(0, view_size):
            for vis_i in range(0, view_size):
                abs_i, abs_j = top_left - (f_vec * vis_j) + (r_vec * vis_i)
                abs_i, abs_j = int(abs_i), int(abs_j)
                
                if (abs_i, abs_j) == front_pos_tuple:
                    obj_type = IDX_TO_OBJECT[grid[vis_i, vis_j, 0]]
                    obj_color = IDX_TO_COLOR[grid[vis_i, vis_j, 1]]
                    obj_state = IDX_TO_STATE[grid[vis_i, vis_j, 2]]
                    
                    if obj_type == "empty" or obj_type == "floor":
                        front_cell_type = None
                    elif obj_type == "wall":
                        front_cell_type = "wall"
                    elif obj_type == "door":
                        front_cell_type = f"{obj_state} {obj_color} door"  # 状态作为修饰词，如 "open red door"
                    elif obj_type in ["key", "ball", "box", "goal", "lava"]:
                        front_cell_type = f"{obj_color} {obj_type}"
                    else:
                        front_cell_type = obj_type
                    break
        
        front_cell = {
            "type": front_cell_type
        }
        
        # ============ 3. Visible Objects ============
        visible_objects = {}
        all_objs = []
        
        # 收集可见对象
        for vis_j in range(0, view_size):
            for vis_i in range(0, view_size):
                abs_i, abs_j = top_left - (f_vec * vis_j) + (r_vec * vis_i)
                abs_i, abs_j = int(abs_i), int(abs_j)
                distance = abs(pos[0] - abs_i) + abs(pos[1] - abs_j)
                
                if abs_i < 0 or abs_j < 0:
                    continue
                
                if distance == 0:  # 跳过 agent 自身位置
                    continue
                
                obj_type = IDX_TO_OBJECT[grid[vis_i, vis_j, 0]]
                obj_color = IDX_TO_COLOR[grid[vis_i, vis_j, 1]]
                obj_state = IDX_TO_STATE[grid[vis_i, vis_j, 2]]
                
                # 只记录有意义的对象
                if obj_type in ["door", "key", "ball", "box", "goal", "lava"]:
                    if obj_type == "door":
                        obj_name = f"{obj_state} {obj_color} {obj_type}"  # 状态作为修饰词，如 "open red door"
                    else:
                        obj_name = f"{obj_color} {obj_type}"
                    
                    all_objs.append({
                        "name": obj_name,
                        "abs_pos": (abs_i, abs_j),
                        "dis": distance
                    })
        
        # 按距离排序
        all_objs.sort(key=lambda x: x["dis"])
        
        # 构建 visible_objects 字典
        obj_counts = {}
        for obj in all_objs:
            obj_name = obj["name"]
            obj_pos = obj["abs_pos"]
            
            # 计算相对位置
            obj_relative = (obj_pos[0] - int(pos[0]), obj_pos[1] - int(pos[1]))
            self_dir = DIR_TO_VEC[direction]
            
            # ahead: 沿着面朝方向的步数
            ahead_steps = int(np.dot(self_dir, obj_relative))
            
            # side: 垂直于面朝方向的步数 (正数=右边，负数=左边)
            right_dir = DIR_TO_VEC[(direction + 1) % 4]
            side_steps = int(np.dot(right_dir, obj_relative))
            
            # 确定 side 方向（转换为绝对方向 north/south/west/east）
            if side_steps > 0:
                # 右边：绝对方向是 (direction + 1) % 4
                side = DIR_TO_SIMPLE_NAME[(direction + 1) % 4]
            elif side_steps < 0:
                # 左边：绝对方向是 (direction - 1) % 4
                side = DIR_TO_SIMPLE_NAME[(direction - 1) % 4]
                side_steps = abs(side_steps)
            else:
                side = "front"
                side_steps = 0
            
            # 生成唯一的对象名称（带编号）
            if obj_name not in obj_counts:
                obj_counts[obj_name] = 1
            else:
                obj_counts[obj_name] += 1
            
            obj_key = f"{obj_name} {obj_counts[obj_name]}"
            
            visible_objects[obj_key] = {
                "pos": [obj_pos[0], obj_pos[1]],
                "relation_pos": {
                    "ahead": ahead_steps,
                    "side": side,
                    "side_steps": side_steps
                }
            }
        
        # 组装最终 JSON
        json_observation = {
            "agent_state": agent_state,
            "front_cell": front_cell,
            "visible_objects": visible_objects
        }

        # 处理 front_cell，添加 status 字段
        front_cell = json_observation.get('front_cell', {})
        front_cell_type = front_cell.get('type', None)
        
        # 如果 front_cell.type 包含门的信息，提取状态并分离
        if front_cell_type and 'door' in front_cell_type.lower():
            # 解析门的状态和颜色
            # 格式可能是 "open red door", "closed blue door", "locked green door" 等
            parts = front_cell_type.lower().split()
            status = None
            color = None
            
            # 查找状态（open, closed, locked）- 通常在开头
            status_keywords = ['open', 'closed']
            for keyword in status_keywords:
                if keyword in parts:
                    status = keyword
                    break
            
            # 查找颜色
            colors = ['red', 'green', 'blue', 'purple', 'yellow', 'grey']
            for part in parts:
                if part in colors:
                    color = part
                    break
            
            # 重构 type 为 "color door" 格式（不带状态）
            if color:
                front_cell['type'] = f"{color} door"
            else:
                front_cell['type'] = "door"
            
            # 设置 status（如果找到了状态，使用它；否则默认为 None）
            front_cell['status'] = status if status else None
        else:
            # 对于非门物品，status 为 null
            front_cell['status'] = 'null'
        
        json_observation['front_cell'] = front_cell
        
        return json_observation

    def _get_json_observation_str(self, obs: dict = None) -> str:
        """
        获取 JSON 格式的 observation 字符串。
        pos 数组会显示在一行，例如 [5, 3] 而不是多行格式。
        """

        json_str = json.dumps(self._get_json_observation(obs), indent=2, ensure_ascii=False)
        # 将 pos 数组格式化为一行：将多行的 [\n  x,\n  y\n] 替换为 [x, y]
        json_str = re.sub(r'"pos":\s*\[\s*\n\s*(\d+),\s*\n\s*(\d+)\s*\n\s*\]', r'"pos": [\1, \2]', json_str)
        return json_str
    def get_agent_state_str(self, obs: dict = None) -> dict:
        """
        获取当前状态。
        """
        return json.dumps(self.get_agent_state(obs), indent=2, ensure_ascii=False)
    def get_agent_state(self, obs: dict = None) -> dict:
        """
        获取当前状态。
        """
        return self._get_json_observation(obs).get("agent_state", {})     
     
    def step(self, action: int):
        """Execute a step in the environment.
        
        Args:
            action: Integer action (0-6)
            
        Returns:
            Tuple of (observation, reward, done, info)
            
        Official reward calculation:
            - Success: 1 - 0.9 * (step_count / max_steps)
            - Failure: 0
        """
        obs, reward, terminated, truncated, info = self.env.step(action)
        done = terminated or truncated
        self.step_count += 1
        
        # Decode observation
        decoded_obs = self._decode_observation(obs)
        
        # Generate text observation
        # text_obs = self._get_text_observation(decoded_obs)
        text_obs = self._get_json_observation_str(decoded_obs)
        
        # Build info dict
        info = dict(info) if info else {}
        info['step_count'] = self.step_count
        info['max_steps'] = self.max_steps
        info['mission'] = self.mission
        info['direction'] = self.direction
        info['admissible_actions'] = self.ACTION_NAMES.copy()
        info['original_reward'] = reward  # Keep original reward for reference

        info['agent_state'] = self.get_agent_state(decoded_obs)
        info['agent_state_str'] = self.get_agent_state_str(decoded_obs)
        info['current_state'] = self._get_json_observation(decoded_obs)
        # Determine if task was completed successfully
        # Official BabyAI reward: success gives 1 - 0.9 * (step_count / max_steps)
        if done and reward > 0:
            info['won'] = True
            # Scale reward to 10.0 for consistency with other environments
            # Original range: (0.1, 1.0) -> Scaled range: (1.0, 10.0)
            reward = 10.0
        else:
            info['won'] = False
            reward = 0.0
        
        return text_obs, reward, done, info
    
    def reset(self, seed: Optional[int] = None):
        """Reset the environment.
        
        Args:
            seed: Optional seed for reset
            
        Returns:
            Tuple of (observation, info)
        """
        if seed is not None:
            obs, info = self.env.reset(seed=seed)
        else:
            obs, info = self.env.reset()
        # breakpoint()
        self.step_count = 0
        
        # Decode observation
        decoded_obs = self._decode_observation(obs)
        
        # Get the mission/instruction
        env = self._get_env_unwrapped()
        self.mission = decoded_obs.get('mission', getattr(env, 'mission', 'Complete the task.'))
        
        # Clean up mission text
        if "then" in self.mission:
            self.mission = self.mission.replace("then", "and")
        if "after you" in self.mission:
            self.mission = self.mission.replace("after you", "and")
        
        # Generate text observation
        # text_obs = self._get_text_observation(decoded_obs)
        text_obs = self._get_json_observation_str(decoded_obs)
        
        # Build info dict
        info = dict(info) if info else {}
        info['mission'] = self.mission
        info['direction'] = self.direction
        info['max_steps'] = self.max_steps
        info['admissible_actions'] = self.ACTION_NAMES.copy()
        info['won'] = False
        info['agent_state'] = self.get_agent_state(decoded_obs)
        info['agent_state_str'] = self.get_agent_state_str(decoded_obs)
        info['current_state'] = self._get_json_observation(decoded_obs)
        return text_obs, info
    
    def render(self, mode='human'):
        try:
            rgb_img = self.env.unwrapped.get_frame(
                highlight=self.env.unwrapped.highlight, 
                tile_size=self.env.unwrapped.tile_size
            )
            return rgb_img
        except Exception as e:
            return {"error": str(e)}
    
    def get_admissible_actions(self) -> List[str]:
        """Get list of admissible action names."""
        return self.ACTION_NAMES.copy()
    
    def get_action_descriptions(self) -> Dict[str, str]:
        """Get action descriptions for prompts."""
        return self.ACTION_DESCRIPTIONS.copy()
    
    def close(self):
        """Close the environment."""
        self.env.close()


# =============================================================================
# Vectorised Ray environment
# =============================================================================

class BabyAIMultiProcessEnv:
    """A vectorised, Ray-based wrapper for BabyAI environments.
    
    This wrapper manages multiple BabyAI environment instances using Ray actors,
    enabling parallel rollouts for efficient RL training.
    
    Official BabyAI specs:
    - Action Space: Discrete(7)
    - Observation Space: Dict('direction', 'image', 'mission')
    - Reward Range: (0, 1) -> scaled to (0, 10) for consistency
    
    Attributes:
        env_num: Number of unique environment instances
        group_n: Number of copies per environment (for group-based RL like GRPO)
        num_processes: Total number of parallel environments (env_num * group_n)
    """
    
    def __init__(
        self,
        env_name: str,
        seed: int,
        env_num: int,
        group_n: int,
        resources_per_worker: dict,
        is_train: bool = True,
        render_mode: str = 'text',
        max_steps: int = 64,
        auto_select_env: bool = False,
    ) -> None:
        """Initialize the multi-process BabyAI environment.
        
        Args:
            env_name: Name of the BabyAI environment. If "babyai" and auto_select_env=True,
                      each worker will get a different environment based on seed.
            seed: Base random seed
            env_num: Number of unique environments
            group_n: Number of copies per environment for group-based RL
            resources_per_worker: Ray resource allocation per worker
            is_train: Whether this is for training (affects seed handling)
            render_mode: 'text' or 'rgb_array'
            max_steps: Maximum steps per episode
            auto_select_env: If True and env_name="babyai", auto-select environments
        """
        # Initialize Ray if needed
        if not ray.is_initialized():
            ray.init()
        
        self.env_name = env_name
        self.group_n = group_n
        self.env_num = env_num
        self.num_processes = env_num * group_n
        self.is_train = is_train
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.auto_select_env = auto_select_env
        
        if not is_train:
            assert group_n == 1, "Validation environments should have group_n=1"
        
        self._rng = np.random.RandomState(seed)
        
        # Determine if we should auto-select environments
        should_auto_select = auto_select_env and env_name.lower() == "babyai"
        selected_env_list = BABYAI_ENV_LIST if self.is_train else BABYAI_ENV_VAL_LIST
        # Create Ray workers
        env_worker = ray.remote(**resources_per_worker)(BabyAIWorker)
        self._workers = []
        self._worker_env_names = []  # Track which env each worker uses
        print(f"[babyai] 是否训练模式：{self.is_train}，环境有 {len(selected_env_list)}个，其中详细为： {selected_env_list}")
        for i in range(self.num_processes):
            # Use same seed for environments in the same group
            worker_seed = seed + (i // self.group_n)
            
            # Auto-select environment if enabled
            if should_auto_select:
                # Each unique environment (group) gets a different BabyAI env
                unique_env_idx = i // self.group_n
                worker_env_name = get_babyai_env_for_worker(unique_env_idx, seed, env_list=selected_env_list)
                self._worker_env_names.append(worker_env_name)
            else:
                worker_env_name = env_name
                self._worker_env_names.append(worker_env_name)
            
            worker = env_worker.remote(worker_env_name, worker_seed, render_mode, max_steps)
            self._workers.append(worker)
        
        self._closed = False
    
    def step(self, actions: List[int]):
        """Execute actions in all environments.
        
        Args:
            actions: List of integer actions for each environment
            
        Returns:
            Tuple of (observations, rewards, dones, infos)
        """
        if len(actions) != self.num_processes:
            raise ValueError(
                f'Expected {self.num_processes} actions, got {len(actions)}'
            )
        
        # Send step commands to all workers in parallel
        futures = [
            worker.step.remote(action)
            for worker, action in zip(self._workers, actions)
        ]
        
        # Collect results
        results = ray.get(futures)
        obs_list, reward_list, done_list, info_list = [], [], [], []
        for obs, reward, done, info in results:
            obs_list.append(obs)
            reward_list.append(reward)
            done_list.append(done)
            info_list.append(info)
        
        return obs_list, reward_list, done_list, info_list
    
    def reset(self, kwargs: Optional[Dict] = None):
        """Reset all environments.
        
        Args:
            kwargs: Optional keyword arguments (for API compatibility)
            
        Returns:
            Tuple of (observations, infos)
        """
        # Generate seeds for each group
        seeds = self._rng.randint(0, 100000, size=self.env_num)
        seeds = np.repeat(seeds, self.group_n).tolist()
        
        # Send reset commands to all workers
        futures = [
            worker.reset.remote(seed)
            for worker, seed in zip(self._workers, seeds)
        ]
        
        # Collect results
        results = ray.get(futures)
        obs_list, info_list = [], []
        for obs, info in results:
            obs_list.append(obs)
            info_list.append(info)
        
        return obs_list, info_list
    
    @property
    def get_admissible_commands(self) -> List[List[str]]:
        """Get admissible actions for all environments.
        
        Returns:
            List of action lists for each environment
        """
        futures = [worker.get_admissible_actions.remote() for worker in self._workers]
        return ray.get(futures)
    
    def render(self, mode: str = 'rgb_array', env_idx: Optional[int] = None):
        """Render environment(s).
        
        Args:
            mode: Render mode ('text' or 'rgb_array')
            env_idx: Specific environment index to render, or None for all
        """
        if env_idx is not None:
            future = self._workers[env_idx].render.remote(mode)
            return ray.get(future)
        
        futures = [worker.render.remote(mode) for worker in self._workers]
        return ray.get(futures)
    
    def close(self):
        """Close all environments and clean up Ray actors."""
        if self._closed:
            return
        
        # Close all workers
        close_futures = [worker.close.remote() for worker in self._workers]
        ray.get(close_futures)
        
        # Kill Ray actors
        for worker in self._workers:
            ray.kill(worker)
        
        self._closed = True
    
    def __del__(self):
        self.close()


# =============================================================================
# BabyAI Environment List and Auto-Selection
# =============================================================================

# List of available BabyAI environments, ordered by difficulty (Level 1-40)
# This list is used when env_name="babyai" to auto-select based on seed
# Based on official BabyAI curriculum levels
# BABYAI_ENV_LIST = [
#     'BabyAI-GoToRedBallGrey-v0',          # Level 1
#     'BabyAI-GoToRedBall-v0',              # Level 2
#     'BabyAI-GoToRedBallNoDists-v0',       # Level 3
#     'BabyAI-GoToLocalS8N7-v0',            # Level 5
#     'BabyAI-GoToObjMazeS7-v0',            # Level 6
#     'BabyAI-GoToImpUnlock-v0',            # Level 7
#     'BabyAI-GoToSeqS5R2-v0',             # Level 8
#     'BabyAI-GoToRedBlueBall-v0',          # Level 9
#     'BabyAI-GoToDoor-v0',                  # Level 10
#     'BabyAI-GoToObjDoor-v0',              # Level 11
#     'BabyAI-Open-v0',                     # Level 12
#     'BabyAI-OpenRedDoor-v0',              # Level 13
#     'BabyAI-OpenDoorLoc-v0',              # Level 14
#     'BabyAI-OpenRedBlueDoorsDebug-v0',    # Level 15
#     'BabyAI-OpenDoorsOrderN4Debug-v0',    # Level 16
#     'BabyAI-Pickup-v0',                   # Level 17
#     'BabyAI-UnblockPickup-v0',            # Level 18
#     'BabyAI-PickupLoc-v0',                # Level 19
#     'BabyAI-PickupDistDebug-v0',          # Level 20
#     'BabyAI-PickupAbove-v0',              # Level 21
#     'BabyAI-PutNextLocalS6N4-v0',         # Level 22
#     'BabyAI-PutNextS7N4Carrying-v0',      # Level 23
#     'BabyAI-Unlock-v0',                   # Level 24
#     'BabyAI-UnlockLocalDist-v0',          # Level 25
#     'BabyAI-KeyInBox-v0',                 # Level 26
#     'BabyAI-UnlockPickupDist-v0',         # Level 27
#     'BabyAI-BlockedUnlockPickup-v0',       # Level 28
#     'BabyAI-UnlockToUnlock-v0',           # Level 29
#     'BabyAI-ActionObjDoor-v0',            # Level 30
#     'BabyAI-FindObjS7-v0',                # Level 31
#     'BabyAI-KeyCorridorS6R3-v0',          # Level 32
#     'BabyAI-OneRoomS20-v0',               # Level 33
#     'BabyAI-MoveTwoAcrossS8N9-v0',       # Level 34
#     'BabyAI-SynthLoc-v0',                 # Level 36
#     'BabyAI-SynthSeq-v0',                 # Level 37
#     'BabyAI-MiniBossLevel-v0',            # Level 38
#     'BabyAI-BossLevel-v0',                # Level 39
#     'BabyAI-BossLevelNoUnlock-v0',         # Level 40
# ]

# 所有 BabyAI 环境（注释中的数字为原始关卡序号）
BABYAI_ENV_LIST = [
    'BabyAI-GoToRedBallGrey-v0',
    'BabyAI-GoToRedBall-v0',
    'BabyAI-GoToRedBallNoDists-v0',
    'BabyAI-GoToObjS6-v1',
    'BabyAI-GoToLocalS8N7-v0',
    'BabyAI-GoToSeqS5R2-v0', 
    'BabyAI-GoToRedBlueBall-v0',
    'BabyAI-GoToDoor-v0',
    'BabyAI-GoToObjDoor-v0',
    'BabyAI-OpenRedDoor-v0',
    'BabyAI-OpenDoorLoc-v0',
    'BabyAI-OpenRedBlueDoorsDebug-v0',    # Level 15
    'BabyAI-OpenDoorsOrderN4Debug-v0',    # Level 16
    'BabyAI-PickupLoc-v0',
    'BabyAI-PickupDistDebug-v0',
    'BabyAI-PickupAbove-v0',              # Level 21
    'BabyAI-PutNextLocalS6N4-v0',         # Level 22
    'BabyAI-PutNextS7N4Carrying-v0',      # Level 23
    'BabyAI-UnlockToUnlock-v0',           # Level 29
    'BabyAI-ActionObjDoor-v0',
    'BabyAI-KeyCorridorS6R3-v0',          # Level 32
    'BabyAI-OneRoomS20-v0',               # Level 33
    'BabyAI-MiniBossLevel-v0',            # Level 38
]
BABYAI_ENV_VAL_LIST = [
    "BabyAI-ActionObjDoor-v0",
    "BabyAI-GoToDoor-v0",
    "BabyAI-GoToObjS6-v1",
    "BabyAI-GoToRedBallGrey-v0",
    "BabyAI-GoToRedBallNoDists-v0",
    "BabyAI-KeyCorridorS6R3-v0",
    "BabyAI-OpenDoorsOrderN4Debug-v0",
    "BabyAI-OpenRedBlueDoorsDebug-v0",
    "BabyAI-OpenRedDoor-v0",
    "BabyAI-PickupAbove-v0",
    "BabyAI-PickupLoc-v0",
]

def get_babyai_env_by_seed(seed: int, env_list: List[str] = None) -> str:
    """Select a BabyAI environment based on random seed.
    
    This function uses the seed to deterministically select an environment
    from the available list, similar to how ALFWorld selects environments.
    
    Args:
        seed: Random seed used to select environment
        env_list: Optional list of environments (defaults to BABYAI_ENV_LIST)
        
    Returns:
        Selected BabyAI environment name
        
    Example:
        >>> get_babyai_env_by_seed(42)
        'BabyAI-GoToRedBallGrey-v0'
        >>> get_babyai_env_by_seed(42)  # Same seed = same environment
        'BabyAI-GoToRedBallGrey-v0'
        >>> get_babyai_env_by_seed(43)  # Different seed = different environment
        'BabyAI-GoToRedBall-v0'
    """
    if env_list is None:
        env_list = BABYAI_ENV_LIST
    
    if len(env_list) == 0:
        raise ValueError("BabyAI environment list is empty")
    
    # Use seed to deterministically select environment
    rng = np.random.RandomState(seed)
    selected_idx = rng.randint(0, len(env_list))
    return env_list[selected_idx]


def get_babyai_env_for_worker(worker_idx: int, base_seed: int, env_list: List[str] = None) -> str:
    """Get BabyAI environment name for a specific worker.
    
    Each worker gets a different environment based on its index and base seed.
    This ensures diversity across parallel workers while maintaining determinism.
    
    Args:
        worker_idx: Index of the worker (0-based)
        base_seed: Base random seed
        env_list: Optional list of environments (defaults to BABYAI_ENV_LIST)
        
    Returns:
        Selected BabyAI environment name for this worker
    """
    # Use worker index to create unique seed for environment selection
    # This ensures different workers get different environments
    selection_seed = base_seed + worker_idx * 1000
    return get_babyai_env_by_seed(selection_seed, env_list)


# =============================================================================
# Factory helper
# =============================================================================

def build_babyai_envs(
    env_name: str,
    seed: int,
    env_num: int,
    group_n: int,
    resources_per_worker: dict,
    is_train: bool = True,
    render_mode: str = 'text',
    max_steps: int = 64,
    auto_select_env: bool = False,
):
    """Build a multi-process BabyAI environment.
    
    Args:
        env_name: Name of the BabyAI environment. If "babyai" and auto_select_env=True,
                  environments will be auto-selected based on seed for each worker.
        seed: Random seed for reproducibility
        env_num: Number of unique environments
        group_n: Number of copies per environment for group-based RL
        resources_per_worker: Ray resource allocation per worker
        is_train: Whether this is for training
        render_mode: 'text' or 'rgb_array'
        max_steps: Maximum steps per episode
        auto_select_env: If True and env_name="babyai", auto-select environments
        
    Returns:
        BabyAIMultiProcessEnv instance
        
    Example environments:
        - BabyAI-GoToRedBallGrey-v0: Go to red ball, grey distractors
        - BabyAI-GoToRedBall-v0: Go to red ball
        - BabyAI-GoToLocal-v0: Go to nearby object
        - BabyAI-PickupLoc-v0: Pick up object at location
        - BabyAI-PutNextLocal-v0: Put object next to another
    """
    return BabyAIMultiProcessEnv(
        env_name=env_name,
        seed=seed,
        env_num=env_num,
        group_n=group_n,
        resources_per_worker=resources_per_worker,
        is_train=is_train,
        render_mode=render_mode,
        max_steps=max_steps,
        auto_select_env=auto_select_env,
    )


# =============================================================================
# Main function for testing and validation
# =============================================================================

def _convert_to_python_types(obj):
    """Convert numpy types to Python native types for JSON serialization.
    
    Args:
        obj: Object that may contain numpy types
        
    Returns:
        Object with numpy types converted to Python types
    """
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: _convert_to_python_types(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_convert_to_python_types(item) for item in obj]
    else:
        return obj


def main():
    """
    Main function to test BabyAIWorker and validate coordinate-to-text conversion.
    
    This function:
    1. Creates a BabyAIWorker instance
    2. Generates a trajectory (text and image observations)
    3. Validates coordinate-to-text conversion correctness
    4. Saves trajectory data for inspection
    """
    import argparse
    import json
    import os
    from datetime import datetime
    
    parser = argparse.ArgumentParser(description='Test BabyAIWorker and validate coordinate-to-text conversion')
    parser.add_argument('--env-name', type=str, default='BabyAI-GoToRedBallGrey-v0',
                       help='BabyAI environment name')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--max-steps', type=int, default=20,
                       help='Maximum steps in trajectory')
    parser.add_argument('--output-dir', type=str, default='./babyai_trajectory_test',
                       help='Output directory for trajectory data')
    parser.add_argument('--save-images', action='store_true',
                       help='Save rendered images')
    save_images = True
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print("="*80)
    print("BabyAIWorker Trajectory Generation and Validation")
    print("="*80)
    print(f"Environment: {args.env_name}")
    print(f"Seed: {args.seed}")
    print(f"Max steps: {args.max_steps}")
    print(f"Output directory: {args.output_dir}")
    print("="*80)
    
    try:
        # Create worker
        worker = BabyAIWorker(
            env_name=args.env_name,
            seed=args.seed,
            render_mode='text',
            max_steps=64
        )
        print(f"✓ BabyAIWorker created successfully")
        
        # Reset environment
        text_obs, info = worker.reset(seed=args.seed)
        print(f"✓ Environment reset")
        print(f"  Mission: {info['mission']}")
        print(f"  Initial direction: {info['direction']}")
        
        # Extract initial position from text observation
        initial_pos = _extract_position_from_text(text_obs)
        print(f"  Initial position from text: {initial_pos}")
        
        # Get actual position from environment
        env = worker._get_env_unwrapped()
        actual_pos = getattr(env, 'agent_pos', None)
        if actual_pos is not None:
            actual_pos = (int(actual_pos[0]), int(actual_pos[1]))
            print(f"  Actual position from env: {actual_pos}")
            
            # Validate position match
            if initial_pos and initial_pos == actual_pos:
                print(f"  ✓ Position match: {actual_pos}")
            else:
                print(f"  ⚠ Position mismatch: text={initial_pos}, env={actual_pos}")
        
        # Store trajectory data
        trajectory = {
            'env_name': args.env_name,
            'seed': args.seed,
            'mission': info['mission'],
            'steps': []
        }
        
        # Generate trajectory
        print(f"\n{'='*80}")
        print("Generating trajectory...")
        print(f"{'='*80}")
        
        for step in range(args.max_steps):
            # Get current state from environment
            env = worker._get_env_unwrapped()
            agent_pos = getattr(env, 'agent_pos', None)
            agent_dir = getattr(env, 'agent_dir', None)
            carrying = getattr(env, 'carrying', None)
            
            # Get text observation
            text_obs = worker._get_text_observation()
            
            # Extract position from text
            text_pos = _extract_position_from_text(text_obs)
            text_dir = _extract_direction_from_text(text_obs)
            
            # Validate coordinate-to-text conversion
            # Convert numpy types to Python int
            actual_pos_tuple = None
            if agent_pos is not None:
                actual_pos_tuple = (int(agent_pos[0]), int(agent_pos[1]))
            
            actual_dir_int = None
            if agent_dir is not None:
                actual_dir_int = int(agent_dir)
            
            validation_result = {
                'step': step,
                'actual_pos': actual_pos_tuple,
                'text_pos': text_pos,
                'actual_dir': actual_dir_int,
                'text_dir': text_dir,
                'position_match': text_pos == actual_pos_tuple if agent_pos is not None and text_pos is not None else False,
                'direction_match': text_dir == actual_dir_int if agent_dir is not None and text_dir is not None else False,
                'text_observation': text_obs,
                'carrying': f"{carrying.color} {carrying.type}" if carrying is not None else None
            }
            
            # Print step info
            print(f"\nStep {step + 1}:")
            print(f"  Actual: pos={validation_result['actual_pos']}, dir={validation_result['actual_dir']}")
            print(f"  Text:   pos={validation_result['text_pos']}, dir={validation_result['text_dir']}")
            print(f"  Position match: {validation_result['position_match']}")
            print(f"  Direction match: {validation_result['direction_match']}")
            
            if not validation_result['position_match']:
                print(f"  ⚠ WARNING: Position mismatch!")
            if not validation_result['direction_match']:
                print(f"  ⚠ WARNING: Direction mismatch!")
            
            # Print observation preview
            print(f"  Observation preview: {text_obs[:150]}...")
            
            # Store step data (ensure all values are JSON serializable)
            step_data = {
                'step': int(step),
                'text_observation': str(text_obs),
                'actual_position': validation_result['actual_pos'],
                'text_position': validation_result['text_pos'],
                'actual_direction': validation_result['actual_dir'],
                'text_direction': validation_result['text_dir'],
                'position_match': bool(validation_result['position_match']),
                'direction_match': bool(validation_result['direction_match']),
                'carrying': validation_result['carrying']
            }
            
            # Save image if requested
            if save_images:
                try:
                    img = worker.render(mode='rgb_array')
                    if isinstance(img, np.ndarray):
                        from PIL import Image
                        img_path = os.path.join(args.output_dir, f"step_{step:03d}.png")
                        Image.fromarray(img.astype('uint8')).save(img_path)
                        step_data['image_path'] = img_path
                except Exception as e:
                    print(f"  ⚠ Could not save image: {e}")
            
            trajectory['steps'].append(step_data)
            
            # Choose action (simple policy: try to move forward, turn if blocked)
            if step < args.max_steps - 1:
                # Simple random action for testing
                import random
                action = random.choice([0, 1, 2])  # left, right, forward
                action_name = ['left', 'right', 'forward'][action]
                
                text_obs, reward, done, info = worker.step(action)
                step_data['action'] = str(action_name)
                step_data['action_idx'] = int(action)
                step_data['reward'] = float(reward) if reward is not None else 0.0
                step_data['done'] = bool(done)
                
                print(f"  Action: {action_name} (idx={action}), Reward: {reward}, Done: {done}")
                
                if done:
                    print(f"  Episode completed at step {step + 1}")
                    break
        
        # Convert numpy types to Python types for JSON serialization
        trajectory_serializable = _convert_to_python_types(trajectory)
        
        # Save trajectory to JSON
        json_path = os.path.join(args.output_dir, f"trajectory_{timestamp}.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(trajectory_serializable, f, indent=2, ensure_ascii=False)
        print(f"\n✓ Trajectory saved to: {json_path}")
        
        # Validation summary
        print(f"\n{'='*80}")
        print("Validation Summary")
        print(f"{'='*80}")
        
        position_matches = sum(1 for s in trajectory['steps'] if s.get('position_match', False))
        direction_matches = sum(1 for s in trajectory['steps'] if s.get('direction_match', False))
        total_steps = len(trajectory['steps'])
        
        print(f"Position matches: {position_matches}/{total_steps} ({100*position_matches/total_steps:.1f}%)")
        print(f"Direction matches: {direction_matches}/{total_steps} ({100*direction_matches/total_steps:.1f}%)")
        
        if position_matches == total_steps and direction_matches == total_steps:
            print("✓ All coordinate-to-text conversions are correct!")
        else:
            print("⚠ Some coordinate-to-text conversions have mismatches")
            print("\nMismatch details:")
            for step_data in trajectory['steps']:
                if not step_data.get('position_match', True) or not step_data.get('direction_match', True):
                    print(f"  Step {step_data['step']}:")
                    if not step_data.get('position_match', True):
                        print(f"    Position: actual={step_data['actual_position']}, text={step_data['text_position']}")
                    if not step_data.get('direction_match', True):
                        print(f"    Direction: actual={step_data['actual_direction']}, text={step_data['text_direction']}")
        
        # Print sample observations
        print(f"\n{'='*80}")
        print("Sample Observations")
        print(f"{'='*80}")
        for i, step_data in enumerate(trajectory['steps'][:3]):
            print(f"\nStep {step_data['step']}:")
            print(f"{step_data['text_observation']}")
        
        worker.close()
        print(f"\n✓ Test completed successfully")
        return 0
        
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

# def main():
#     for i in BABYAI_ENV_LIST:
#         print(f"----------------{i}----------------")
#         env = gym.make(i)
#         env.reset()
#         print(f"Mission: {env.mission}")



def _extract_position_from_text(text_obs: str) -> Optional[Tuple[int, int]]:
    """Extract position from text observation.
    
    Args:
        text_obs: Text observation string
        
    Returns:
        Tuple of (x, y) position or None if not found
    """
    import re
    
    # Look for "Position: (x, y)" pattern
    pattern = r'Position:\s*\((\d+),\s*(\d+)\)'
    match = re.search(pattern, text_obs)
    
    if match:
        x, y = int(match.group(1)), int(match.group(2))
        return (x, y)
    
    return None


def _extract_direction_from_text(text_obs: str) -> Optional[int]:
    """Extract direction from text observation.
    
    Args:
        text_obs: Text observation string
        
    Returns:
        Direction integer (0-3) or None if not found
    """
    import re
    
    # Look for "Facing: east/south/west/north" pattern
    dir_map = {
        'east': 0,
        'south': 1,
        'west': 2,
        'north': 3
    }
    
    pattern = r'Facing:\s*(\w+)'
    match = re.search(pattern, text_obs, re.IGNORECASE)
    
    if match:
        dir_name = match.group(1).lower()
        # Extract direction name (e.g., "east (facing right)" -> "east")
        dir_name = dir_name.split()[0]
        return dir_map.get(dir_name)
    
    return None


if __name__ == '__main__':
    main()
