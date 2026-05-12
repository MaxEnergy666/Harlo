"""
增量状态管理器
用于在线交互时维护和更新状态JSON

新的数据格式设计：
1. 文字说明部分（通过接口提供给 prompt）：
   - task_goal: 任务目标描述
   - reachable_locations: 可达位置列表 
   - items_in_locations: 已访问位置及发现的物品 

2. current_state JSON：
   - current_position: 当前位置信息
   - visible_item_in_current_location: 当前位置可见的物品
   - item_in_hand: 手中物品信息
"""
import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple


class IncrementalStateManager:
    """
    增量状态管理器，用于在线交互时维护状态JSON
    
    提供两类数据：
    1. 用于 prompt 文字说明的字段（通过各接口获取）
    2. current_state JSON（通过 get_state() 获取）
    """
    
    def __init__(self):
        """初始化状态管理器"""
        # ========== 用于 prompt 文字说明的字段 ==========
        self.task_goal = None  # 完整的任务目标描述（如 "heat some egg and put it in diningtable"）
        self.target_item = None  # 目标物品名称（如 "egg"）
        self.reachable_locations = []  # 可达位置列表
        self.items_in_locations = {}  # 已访问位置及发现的物品
        
        # ========== current_state JSON 的字段 ==========
        self.state = {
            'current_position': {
                'location_name': None,
                'status': None
            },
            'visible_item_in_current_location': [],  # 当前位置可见的物品
            'item_in_hand': {
                'item_name': None,
                'status': None
            }
        }
        self._initialized = False
    
    def initialize_from_observation(self, initial_observation: str) -> Dict:
        """
        从初始观察初始化状态
        
        Args:
            initial_observation: 初始观察文本，例如：
                "You are in the middle of a room. Looking quickly around you, you see a cabinet 1, a countertop 1..."
                "Your task is to: heat some egg and put it in diningtable."
        
        Returns:
            初始化后的 current_state 字典
        """
        lines = initial_observation.strip().split('\n')
        
        # 物品列表（用于提取目标物品）
        item_list = ["alarmclock","butterknife","box","fork","statue","book","dishsponge","handtowel","plunger","laptop",
                   "tennisracket","baseballbat","remotecontrol","bowl","cd","mug","pencil","wateringcan","glassbottle",
                   "peppershaker","saltshaker","soapbar","soapbottle","vase","watch","cloth","egg","knife","pot",
                   "pan","plate","spatula","bread","lettuce","potato","tomato","apple","cup","keychain","pillow",
                   "toiletpaper","winebottle","tissuebox","spraybottle","cellphone","candle","creditcard","newspaper","ladle","desklamp"]
        
        # 提取任务目标
        for line in lines:
            if line.startswith("Your task is to:") or "Your task is to:" in line:
                # 提取完整任务描述
                task_start = line.find("Your task is to:")
                task_string = line[task_start + len("Your task is to:"):].strip()
                # 去除末尾的句号
                if task_string.endswith('.'):
                    task_string = task_string[:-1]
                self.task_goal = task_string  # 保存完整任务描述
                
                # 提取目标物品名称
                words = task_string.split()
                for word in words:
                    if word in item_list:
                        self.target_item = word
                        break
        
        # 提取可达位置（搜索包含 "you see" 的行）
        # 初始观察格式："-= Welcome to TextWorld, ALFRED! =-\n\nYou are in the middle of a room. Looking quickly around you, you see a armchair 1, ..."
        full_text = initial_observation
        
        # 查找包含 "you see" 的内容
        if "you see" in full_text.lower():
            # 提取 "you see" 后面的部分
            see_idx = full_text.lower().find("you see")
            see_text = full_text[see_idx:]
            # 找到任务描述开始的位置（如果有）
            task_idx = see_text.find("Your task is to:")
            if task_idx > 0:
                see_text = see_text[:task_idx]
            # 提取所有 "名词 数字" 格式的位置
            self.reachable_locations = re.findall(r"(?:a\s+)?(\w+\s+\d+)", see_text)
        
        # 初始化已访问位置物品字典
        self.items_in_locations = {}
        
        self._initialized = True
        return self.get_state()
    
    def update_from_interaction(self, action: str, observation: str) -> Dict:
        """
        根据动作和观察更新状态
        
        Args:
            action: 动作字符串，例如 "> open fridge 1" 或 "open fridge 1"
            observation: 观察结果，例如 "You open the fridge 1. The fridge 1 is open. In it, you see a lettuce 2, a mug 2, and a potato 3."
        
        Returns:
            更新后的 current_state 字典
        """
        if not self._initialized:
            raise ValueError("State manager not initialized. Call initialize_from_observation first.")
        
        # 规范化动作格式（确保以 "> " 开头）
        if not action.startswith("> "):
            action = "> " + action
        
        # 更新手中物品
        self._update_item_in_hand(action, observation)
        
        # 更新当前位置和当前位置可见物品
        self._update_current_position(action, observation)
        
        # 更新已访问位置中的物品（用于 prompt 文字说明）
        self._update_items_in_locations(action, observation)
        
        return self.get_state()
    
    def _update_item_in_hand(self, action: str, observation: str):
        """更新手中物品状态"""
        # 处理 'take' 操作
        if action.startswith("> take"):
            if "Nothing happens" not in observation:
                match = re.search(r"take (\w+\s\d+) from", action)
                if match:
                    self.state['item_in_hand']['item_name'] = match.group(1)
                    self.state['item_in_hand']['status'] = None  # 初始状态为 null，处理后变为 heated/cooled/cleaned
        
        # 处理 'put', 'move' 操作
        elif action.startswith("> move"):
            if "Nothing happens" not in observation:
                self.state['item_in_hand']['item_name'] = None
                self.state['item_in_hand']['status'] = None
        
        # 处理状态改变操作
        elif any(action.startswith(f"> {op}") for op in ["cool", "heat", "clean"]):
            if "Nothing happens" not in observation and self.state['item_in_hand']['item_name'] is not None:
                if action.startswith("> cool"):
                    self.state['item_in_hand']['status'] = "cooled"
                elif action.startswith("> heat"):
                    self.state['item_in_hand']['status'] = "heated"
                elif action.startswith("> clean"):
                    self.state['item_in_hand']['status'] = "cleaned"
    
    def _update_current_position(self, action: str, observation: str):
        """更新当前位置和当前位置可见物品"""
        # 处理 'go to' 操作
        if action.startswith("> go to"):
            if "Nothing happens" not in observation:
                match = re.search(r"go to (\w+\s\d+)", action)
                if match:
                    location = match.group(1)
                    self.state['current_position']['location_name'] = location
                    if "closed" in observation:
                        self.state['current_position']['status'] = "closed"
                        # 容器关闭时看不到内部物品
                        self.state['visible_item_in_current_location'] = []
                    else:
                        self.state['current_position']['status'] = None
                        # 更新当前位置可见物品
                        self._extract_visible_items(observation)
        
        # 处理 'open' 操作
        elif action.startswith("> open"):
            if "Nothing happens" not in observation:
                match = re.search(r"open (\w+\s\d+)", action)
                if match and match.group(1) in observation:
                    self.state['current_position']['location_name'] = match.group(1)
                    self.state['current_position']['status'] = "open"
                    # 打开后更新可见物品
                    self._extract_visible_items(observation)
    
    def _extract_visible_items(self, observation: str):
        """从观察中提取当前位置可见的物品"""
        visible_items = []
        
        if "you see" in observation.lower():
            see_idx = observation.lower().find("you see")
            see_text = observation[see_idx + len("you see"):]
            
            # 检查是否是 "you see nothing"
            if "nothing" in see_text.lower().split()[0:2]:
                visible_items = []
            else:
                # 提取所有 "名词 数字" 格式的物品
                visible_items = re.findall(r"(?:a\s+)?(\w+\s+\d+)", see_text)
        
        self.state['visible_item_in_current_location'] = visible_items
    
    def _update_items_in_locations(self, action: str, observation: str):
        """更新已访问位置的物品（用于 prompt 文字说明）"""
        # 从观察中提取物品信息
        if "you see" in observation.lower():
            # 从 observation 中直接提取位置名称（格式：You arrive at XXX / On the XXX / The XXX is open. In it, you see）
            mentioned_location = None
            
            # 尝试多种模式匹配位置
            patterns = [
                r"You arrive at (\w+\s+\d+)",
                r"On the (\w+\s+\d+)",
                r"The (\w+\s+\d+) is open",
                r"You open the (\w+\s+\d+)",
            ]
            
            for pattern in patterns:
                match = re.search(pattern, observation)
                if match:
                    mentioned_location = match.group(1)
                    break
            
            # 如果没有找到，尝试从 reachable_locations 中匹配
            if not mentioned_location:
                for location in self.reachable_locations:
                    if location in observation:
                        mentioned_location = location
                        break
            
            if mentioned_location:
                # 提取 "you see" 后面的物品
                see_idx = observation.lower().find("you see")
                if see_idx >= 0:
                    see_text = observation[see_idx + len("you see"):]
                    # 提取所有 "名词 数字" 格式的物品
                    items = re.findall(r"(?:a\s+)?(\w+\s+\d+)", see_text)
                else:
                    items = []
                
                # 更新该位置的物品列表（存储到类属性，而非 state）
                if "nothing" in observation.lower() and "you see nothing" in observation.lower():
                    self.items_in_locations[mentioned_location] = []
                else:
                    # 设置物品列表（覆盖而不是合并，因为观察到的是当前状态）
                    self.items_in_locations[mentioned_location] = items
        
        # 处理 'take' 操作 - 从位置移除物品，同时更新当前位置可见物品
        if action.startswith("> take"):
            if "Nothing happens" not in observation:
                match = re.search(r"take (\w+\s\d+) from (\w+\s\d+)", action)
                if match:
                    item = match.group(1)
                    location = match.group(2)
                    # 更新已访问位置的物品
                    if location in self.items_in_locations:
                        if item in self.items_in_locations[location]:
                            self.items_in_locations[location].remove(item)
                    # 更新当前位置可见物品
                    if item in self.state['visible_item_in_current_location']:
                        self.state['visible_item_in_current_location'].remove(item)
        
        # # 处理 'put in' 操作 - 将装满的容器放到另一个位置
        # if action.startswith("> put"):
        #     if "Nothing happens" not in observation:
        #         match = re.search(r"put (\w+\s\d+) in (\w+\s\d+)", action)
        #         if match:
        #             item = match.group(1)
        #             location = match.group(2)
        #             # 如果位置还没查看过，先添加
        #             if location not in self.items_in_locations:
        #                 self.items_in_locations[location] = []
        #             if item not in self.items_in_locations[location]:
        #                 self.items_in_locations[location].append(item)
        #             # 如果放到当前位置，更新可见物品
        #             if location == self.state['current_position']['location_name']:
        #                 if item not in self.state['visible_item_in_current_location']:
        #                     self.state['visible_item_in_current_location'].append(item)
        
        # # 处理 'put into' 操作 - 向容器中添加物品 put egg into a bowl
        # if action.startswith("> put"):
        #     if "Nothing happens" not in observation:
        #         match = re.search(r"put (\w+\s\d+) into (\w+\s\d+)", action)
        #         if match:
        #             item1 = match.group(1)
        #             item2 = match.group(2)
                
        #             # 如果放到当前位置，更新可见物品
        #             if location == self.state['current_position']['location_name']:
        #                 if item2 not in self.state['visible_item_in_current_location']:
        #                     self.state['visible_item_in_current_location'].append(item)
        
        # 处理 'move' 操作 - 移动物品到另一个位置
        if action.startswith("> move"):
            if "Nothing happens" not in observation:
                match = re.search(r"move (\w+\s\d+) to (\w+\s\d+)", action)
                if match:
                    item = match.group(1)
                    location = match.group(2)
                    # 如果位置还没查看过，先添加
                    if location not in self.items_in_locations:
                        self.items_in_locations[location] = []
                    if item not in self.items_in_locations[location]:
                        self.items_in_locations[location].append(item)
                    # 如果放到当前位置，更新可见物品
                    if location == self.state['current_position']['location_name']:
                        if item not in self.state['visible_item_in_current_location']:
                            self.state['visible_item_in_current_location'].append(item)
    
    def get_state(self) -> Dict:
        """
        获取 current_state JSON
        
        Returns:
            current_state 字典的深拷贝，包含：
            - current_position: 当前位置
            - visible_item_in_current_location: 当前位置可见物品
            - item_in_hand: 手中物品
        """
        import copy
        return copy.deepcopy(self.state)
    
    # ========== 提供给 prompt 文字说明的接口 ==========
    
    def get_task_goal(self) -> str:
        """
        获取任务目标描述
        
        Returns:
            任务目标字符串，如 "heat some egg and put it in diningtable"
        """
        return self.task_goal
    
    def get_target_item(self) -> str:
        """
        获取目标物品名称
        
        Returns:
            目标物品名称，如 "egg"
        """
        return self.target_item
    
    def get_reachable_locations(self) -> List[str]:
        """
        获取可达位置列表
        
        Returns:
            可达位置列表的深拷贝
        """
        import copy
        return copy.deepcopy(self.reachable_locations)
    
    def get_items_in_locations(self) -> Dict[str, List[str]]:
        """
        获取已访问位置及发现的物品
        
        Returns:
            字典的深拷贝，键为位置名，值为该位置发现的物品列表
        """
        import copy
        return copy.deepcopy(self.items_in_locations)
    
    def get_full_data_for_prompt(self) -> Dict:
        """
        获取用于构建 prompt 的完整数据
        
        Returns:
            包含所有数据的字典：
            - task_goal: 任务目标
            - reachable_locations: 可达位置
            - items_in_locations: 已访问位置及物品
            - current_state: current_state JSON
        """
        return {
            'task_goal': self.get_task_goal(),
            'reachable_locations': self.get_reachable_locations(),
            'items_in_locations': self.get_items_in_locations(),
            'current_state': self.get_state()
        }
    
    def reset(self):
        """重置状态管理器"""
        self.__init__()


# 便捷函数
def create_state_manager() -> IncrementalStateManager:
    """创建并返回一个新的状态管理器实例"""
    return IncrementalStateManager()
