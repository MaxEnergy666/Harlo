"""
任务规格解析器 & 基于规则的奖励系统 (TaskSpec Parser & Rule-based Reward)

=== 核心设计 ===

1. TaskSpec（任务规格）：从初始观测中解析
   - target_item: 目标物品（如 "egg"）
   - reachable_locations: 可达位置列表
   - use_lamp: 是否需要使用灯
   - use_tool: 是否需要使用工具（加热/冷却/清洁）
   - target_location: 目标放置位置
   - needs_status: 物品需要的状态 ("cool"|"heat"|"clean"|"light"|null)
   - tool_location: 工具位置 ("fridge"|"microwave"|"sinkbasin"|null)

2. State（当前状态）：前4个是可修改的字段（每次只能改1个），最后一个字段是不可修改的字段
   - current_position.location_name
   - current_position.status (closed/open)
   - item_in_hand.item_name
   - item_in_hand.status (cool/heat/clean/light)
   - visible_item_in_current_location: 当前位置可见的物品

3. Intent（意图）：根据 state + task_spec 确定当前应该做什么
   - OPEN_CONTAINER: 打开容器
   - FIND_TARGET_ITEM: 探索寻找目标物品
   - FIND_LAMP: 探索寻找灯
   - PICK_UP_TARGET: 拾取目标物品
   - GO_TO: 前往指定位置
   - PLACE_ITEM: 放置物品
   - USE_TOOL: 使用工具（加热/冷却/清洁）
   - USE_LAMP: 使用灯检查物品

4. Reward：基于 Intent 判断 predicted_next_state 是否正确
   - 正确：+1
   - 错误：-1
"""
import re
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field, asdict
from collections import deque
from enum import Enum


# ============ 意图枚举 ============

class Intent(Enum):
    """动作意图枚举"""
    OPEN_CONTAINER = "open_container"           # 打开容器
    FIND_TARGET_ITEM = "find_target_item"       # 探索寻找目标物品
    FIND_LAMP = "find_lamp"                     # 探索寻找灯
    PICK_UP_TARGET = "pick_up_target"           # 拾取目标物品
    GO_TO_TOOL = "go_to_tool"                   # 前往工具位置
    GO_TO_TARGET = "go_to_target"               # 前往目标位置
    PLACE_ITEM = "place_item"                   # 放置物品
    USE_TOOL = "use_tool"                       # 使用工具
    USE_LAMP = "use_lamp"                       # 使用灯
    UNKNOWN = "unknown"                         # 未知意图


# ============ TaskSpec 数据类 ============

@dataclass
class TaskSpec:
    """
    任务规格数据类
    
    Attributes:
        target_item: 目标物品名称（如 "egg", "apple"）
        reachable_locations: 可达位置列表
        use_lamp: 是否需要使用灯（用于 Examine in Light 任务）
        use_tool: 是否需要使用工具（用于加热/冷却/清洁任务）
        target_location: 目标放置位置（可为 None）
        needs_status: 物品需要的状态 ("cool"|"heat"|"clean"|"light"|None)
        tool_location: 工具位置 ("fridge"|"microwave"|"sinkbasin"|None)
        task_type: 任务类型（内部使用）
        pick_count: 需要拾取的物品数量（用于 Pick Two & Place）
    """
    target_item: str = None
    reachable_locations: List[str] = field(default_factory=list)
    use_lamp: bool = False
    use_tool: bool = False
    target_location: Optional[str] = None
    needs_status: Optional[str] = None  # "cool" | "heat" | "clean" | "light" | None
    tool_location: Optional[str] = None  # "fridge" | "microwave" | "sinkbasin" | None
    task_type: Optional[str] = None  # 任务类型标识
    pick_count: int = 1  # 需要拾取的物品数量
    
    def to_dict(self) -> Dict:
        """转换为字典（用于JSON序列化）"""
        return {
            "target_item": self.target_item,
            "reachable_locations": self.reachable_locations,
            "use_lamp": self.use_lamp,
            "use_tool": self.use_tool,
            "target_location": self.target_location,
            "needs_status": self.needs_status,
            "tool_location": self.tool_location,
        }
    
    def to_full_dict(self) -> Dict:
        """转换为完整字典（包含所有字段）"""
        return asdict(self)


# ============ TaskSpec 解析器 ============

class TaskSpecParser:
    """
    任务规格解析器
    
    从初始观测中解析任务描述，提取 TaskSpec
    """
    
    # 物品列表
    ITEM_LIST = [
        "alarmclock","butterknife","box","fork","statue","book","dishsponge","handtowel","plunger","laptop",
        "tennisracket","baseballbat","remotecontrol","bowl","cd","mug","pencil","wateringcan","glassbottle",
        "peppershaker","saltshaker","soapbar","soapbottle","vase","watch","cloth","egg","knife","pot",
        "pan","plate","spatula","bread","lettuce","potato","tomato","apple","cup","keychain","pillow",
        "toiletpaper","winebottle","tissuebox","spraybottle","cellphone","candle","creditcard","newspaper","ladle","desklamp"
    ]
    
    # 灯具类型
    LAMP_TYPES = ["desklamp"]
    
    # 工具映射：状态 -> 工具位置
    TOOL_MAPPING = {
        "cool": "fridge",
        "heat": "microwave", 
        "clean": "sinkbasin"
    }
    
    def __init__(self):
        """初始化解析器"""
        self._compile_patterns()
    
    def _compile_patterns(self):
        """编译任务匹配的正则表达式模式"""
        # 任务模式：按照优先级排序（更具体的模式在前）
        self.patterns = [
            # 1. Examine in Light
            {
                "type": "examine_in_light",
                "patterns": [
                    re.compile(r"look at (?:a |some )?(\w+) under (?:the )?(\w+)", re.IGNORECASE),
                    re.compile(r"examine (?:a |the |some )?(\w+) with (?:the )?(\w+)", re.IGNORECASE),
                    re.compile(r"examine (?:a |the |some )?(\w+) under (?:the )?(\w+)", re.IGNORECASE),
                ],
                "needs_status": "light",
                "use_lamp": True,
                "use_tool": False,
            },
            # 2. Cool & Place
            {
                "type": "cool_and_place",
                "patterns": [
                    re.compile(r"put (?:a |some )?cool (\w+) (?:in|on) (?:a |the )?(\w+)", re.IGNORECASE),
                    re.compile(r"cool (?:a |some )?(\w+) and put (?:it )?(?:in|on) (?:a |the )?(\w+)", re.IGNORECASE),
                ],
                "needs_status": "cool",
                "use_lamp": False,
                "use_tool": True,
                "tool_location": "fridge",
            },
            # 3. Heat & Place
            {
                "type": "heat_and_place",
                "patterns": [
                    re.compile(r"put (?:a |some )?hot (\w+) (?:in|on) (?:a |the )?(\w+)", re.IGNORECASE),
                    re.compile(r"heat (?:a |some )?(\w+) and put (?:it )?(?:in|on) (?:a |the )?(\w+)", re.IGNORECASE),
                ],
                "needs_status": "heat",
                "use_lamp": False,
                "use_tool": True,
                "tool_location": "microwave",
            },
            # 4. Clean & Place
            {
                "type": "clean_and_place",
                "patterns": [
                    re.compile(r"put (?:a |some )?clean (\w+) (?:in|on) (?:a |the )?(\w+)", re.IGNORECASE),
                    re.compile(r"clean (?:a |some )?(\w+) and put (?:it )?(?:in|on) (?:a |the )?(\w+)", re.IGNORECASE),
                ],
                "needs_status": "clean",
                "use_lamp": False,
                "use_tool": True,
                "tool_location": "sinkbasin",
            },
            # 5. Pick Two & Place
            {
                "type": "pick_two_and_place",
                "patterns": [
                    re.compile(r"put two (\w+)s? (?:in|on) (?:a |the )?(\w+)", re.IGNORECASE),
                    re.compile(r"find two (\w+)s? and put them (?:in|on) (?:a |the )?(\w+)", re.IGNORECASE),
                    re.compile(r"put 2 (\w+)s? (?:in|on) (?:a |the )?(\w+)", re.IGNORECASE),
                ],
                "needs_status": None,
                "use_lamp": False,
                "use_tool": False,
                "pick_count": 2,
            },
            # 6. Pick & Place (最基础的，放在最后)
            {
                "type": "pick_and_place",
                "patterns": [
                    re.compile(r"put (?:a |some |the )?(\w+) (?:in|on) (?:a |the )?(\w+)", re.IGNORECASE),
                ],
                "needs_status": None,
                "use_lamp": False,
                "use_tool": False,
            },
        ]
    
    def parse_from_initial_observation(self, initial_observation: str) -> TaskSpec:
        """
        从初始观测中解析任务规格
        
        Args:
            initial_observation: 初始观测文本，包含场景描述和任务目标
                例如："-= Welcome to TextWorld, ALFRED! =-
                       You are in the middle of a room. Looking quickly around you, 
                       you see a cabinet 1, a countertop 1, a fridge 1...
                       Your task is to: heat some egg and put it in diningtable."
        
        Returns:
            TaskSpec 对象
        """
        task_spec = TaskSpec()
        
        # 1. 提取任务描述
        task_description = self._extract_task_description(initial_observation)
        if task_description:
            self._parse_task_description(task_description, task_spec)
        
        # 2. 提取可达位置
        task_spec.reachable_locations = self._extract_reachable_locations(initial_observation)
        
        return task_spec
    
    def _extract_task_description(self, observation: str) -> Optional[str]:
        """从观测中提取任务描述"""
        # 查找 "Your task is to:" 后的内容
        patterns = [
            r"Your task is to:\s*(.+?)(?:\.|$)",
            r"Your task is to\s*(.+?)(?:\.|$)",
        ]
        
        for pattern in patterns:
            match = re.search(pattern, observation, re.IGNORECASE | re.DOTALL)
            if match:
                task = match.group(1).strip()
                # 去除末尾的句号
                if task.endswith('.'):
                    task = task[:-1]
                return task
        
        return None
    
    def _parse_task_description(self, task_description: str, task_spec: TaskSpec):
        """解析任务描述并填充 TaskSpec"""
        # 尝试匹配各种任务模式
        for pattern_info in self.patterns:
            for pattern in pattern_info["patterns"]:
                match = pattern.search(task_description)
                if match:
                    groups = match.groups()
                    
                    if pattern_info["type"] == "examine_in_light":
                        # 检查任务：第一个是物品，第二个是灯
                        task_spec.target_item = self._normalize_item(groups[0])
                        task_spec.target_location = None  # 灯任务没有目标放置位置
                    else:
                        # 其他任务：第一个是物品，第二个是目标位置
                        task_spec.target_item = self._normalize_item(groups[0])
                        if len(groups) > 1:
                            task_spec.target_location = self._normalize_location(groups[1])
                    
                    # 设置任务属性
                    task_spec.task_type = pattern_info["type"]
                    task_spec.needs_status = pattern_info.get("needs_status")
                    task_spec.use_lamp = pattern_info.get("use_lamp", False)
                    task_spec.use_tool = pattern_info.get("use_tool", False)
                    task_spec.tool_location = pattern_info.get("tool_location")
                    task_spec.pick_count = pattern_info.get("pick_count", 1)
                    
                    return
        
        # 如果没有匹配到，尝试基本的物品提取
        task_spec.target_item = self._extract_item_from_text(task_description)
        task_spec.task_type = "unknown"
    
    def _normalize_item(self, item: str) -> str:
        """规范化物品名称"""
        item = item.lower().strip()
        if item.endswith('s') and item[:-1] in self.ITEM_LIST:
            item = item[:-1]
        return item
    
    def _normalize_location(self, location: str) -> str:
        """规范化位置名称（去除数字保留类型）"""
        location = location.lower().strip()
        # 去除数字后缀
        match = re.match(r"(\w+)\s*\d*", location)
        if match:
            return match.group(1)
        return location
    
    def _extract_item_from_text(self, text: str) -> Optional[str]:
        """从文本中提取物品名称"""
        text_lower = text.lower()
        for item in self.ITEM_LIST:
            if item in text_lower:
                return item
        return None
    
    def _extract_reachable_locations(self, observation: str) -> List[str]:
        """从观测文本中提取可达位置"""
        locations = []
        
        # 查找包含 "you see" 的内容
        if "you see" in observation.lower():
            see_idx = observation.lower().find("you see")
            see_text = observation[see_idx:]
            
            # 找到任务描述开始的位置（如果有）
            task_idx = see_text.find("Your task is to:")
            if task_idx > 0:
                see_text = see_text[:task_idx]
            
            # 提取所有 "名词 数字" 格式的位置
            locations = re.findall(r"(?:a\s+)?(\w+\s+\d+)", see_text)
        
        return locations


# ============ 意图推断器 ============

class IntentInferrer:
    """
    意图推断器
    
    根据当前 state + task_spec 确定应该执行的 Intent
    """
    
    # 灯具类型关键词
    LAMP_KEYWORDS = ["lamp", "desklamp", "floorlamp"]
    
    def __init__(self, task_spec: TaskSpec):
        """
        初始化意图推断器
        
        Args:
            task_spec: 任务规格
        """
        self.task_spec = task_spec
    
    def infer_intent(self, current_state: Dict) -> Tuple[Intent, Dict]:
        """
        根据当前状态推断应该执行的意图
        
        Args:
            current_state: 当前状态字典，包含：
                - current_position: {"location_name": str, "status": str}
                - visible_item_in_current_location: List[str]
                - item_in_hand: {"item_name": str, "status": str}
        
        Returns:
            (Intent, details) 元组，details 包含意图的详细信息
        """
        # 提取状态信息
        current_position = current_state.get("current_position", {})
        location_name = current_position.get("location_name")
        location_status = current_position.get("status")
        
        visible_items = current_state.get("visible_item_in_current_location", [])
        
        item_in_hand = current_state.get("item_in_hand", {})
        hand_item_name = item_in_hand.get("item_name")
        hand_item_status = item_in_hand.get("status")
        
        # 计算辅助变量
        holding_target = self._is_holding_target(hand_item_name)
        target_visible_here = self._is_target_visible(visible_items)
        lamp_visible_here = self._is_lamp_visible(visible_items)
        
        # ===== Step 0: 是否需要先打开容器 =====
        if location_status == "closed":
            return Intent.OPEN_CONTAINER, {
                "reason": "容器关闭，需要先打开",
                "allowed_field": "current_position.status",
                "expected_value": "open"
            }
        
        # ===== Step 1: 是否还没拿到目标物品 =====
        if not holding_target:
            # 1.1 目标在当前可见 → 拾取
            if target_visible_here:
                return Intent.PICK_UP_TARGET, {
                    "reason": "目标物品可见，应该拾取",
                    "allowed_field": "item_in_hand.item_name",
                    "expected_value": self.task_spec.target_item
                }
            # 1.2 目标不在当前可见 → 探索寻找
            else:
                return Intent.FIND_TARGET_ITEM, {
                    "reason": "目标物品不可见，需要探索",
                    "allowed_field": "current_position.location_name",
                    "expected_value": None  # 任意未访问的可达位置
                }
        
        # ===== Step 2: 已经拿到目标物品 =====
        # 根据任务类型分支
        
        # 2.1 普通 Pick & Place (use_tool=false 且 use_lamp=false)
        if not self.task_spec.use_tool and not self.task_spec.use_lamp:
            # 检查是否在目标位置
            if not self._is_at_target_location(location_name):
                return Intent.GO_TO_TARGET, {
                    "reason": "需要前往目标位置放置物品",
                    "allowed_field": "current_position.location_name",
                    "expected_value": self.task_spec.target_location
                }
            else:
                return Intent.PLACE_ITEM, {
                    "reason": "已在目标位置，应该放置物品",
                    "allowed_field": "item_in_hand.item_name",
                    "expected_value": None  # 手中物品变为空
                }
        
        # 2.2 需要工具 (use_tool=true: cool/heat/clean)
        if self.task_spec.use_tool:
            # 检查是否已完成工具处理
            status_done = self._is_status_done(hand_item_status)
            
            if not status_done:
                # 还没用工具
                # 2.2.1 检查是否在工具位置
                if not self._is_at_tool_location(location_name):
                    return Intent.GO_TO_TOOL, {
                        "reason": f"需要前往工具位置 {self.task_spec.tool_location}",
                        "allowed_field": "current_position.location_name",
                        "expected_value": self.task_spec.tool_location
                    }
                # 2.2.2 在工具位置但容器关闭
                elif location_status == "closed":
                    return Intent.OPEN_CONTAINER, {
                        "reason": "工具容器关闭，需要先打开",
                        "allowed_field": "current_position.status",
                        "expected_value": "open"
                    }
                # 2.2.3 在工具位置且容器打开，使用工具
                else:
                    return Intent.USE_TOOL, {
                        "reason": f"使用工具进行 {self.task_spec.needs_status}",
                        "allowed_field": "item_in_hand.status",
                        "expected_value": self.task_spec.needs_status
                    }
            else:
                # 已完成工具处理，前往目标位置放置
                if not self._is_at_target_location(location_name):
                    return Intent.GO_TO_TARGET, {
                        "reason": "工具处理完成，前往目标位置",
                        "allowed_field": "current_position.location_name",
                        "expected_value": self.task_spec.target_location
                    }
                else:
                    return Intent.PLACE_ITEM, {
                        "reason": "已在目标位置，放置物品",
                        "allowed_field": "item_in_hand.item_name",
                        "expected_value": None
                    }
        
        # 2.3 需要 lamp (use_lamp=true)
        if self.task_spec.use_lamp:
            lit_done = (hand_item_status == "light")
            
            if not lit_done:
                # 还没用灯检查
                if not lamp_visible_here:
                    return Intent.FIND_LAMP, {
                        "reason": "需要寻找灯",
                        "allowed_field": "current_position.location_name",
                        "expected_value": None  # 任意未访问的可达位置
                    }
                else:
                    return Intent.USE_LAMP, {
                        "reason": "灯可见，使用灯检查物品",
                        "allowed_field": "item_in_hand.status",
                        "expected_value": "light"
                    }
            else:
                # 灯任务完成后，检查是否需要放置（某些灯任务可能不需要放置）
                if self.task_spec.target_location:
                    if not self._is_at_target_location(location_name):
                        return Intent.GO_TO_TARGET, {
                            "reason": "检查完成，前往目标位置",
                            "allowed_field": "current_position.location_name",
                            "expected_value": self.task_spec.target_location
                        }
                    else:
                        return Intent.PLACE_ITEM, {
                            "reason": "放置物品",
                            "allowed_field": "item_in_hand.item_name",
                            "expected_value": None
                        }
                # 灯任务通常到 status="light" 就完成了
                return Intent.UNKNOWN, {
                    "reason": "灯任务已完成",
                    "allowed_field": None,
                    "expected_value": None
                }
        
        # 未知情况
        return Intent.UNKNOWN, {
            "reason": "无法确定意图",
            "allowed_field": None,
            "expected_value": None
        }
    
    def _is_holding_target(self, hand_item_name: Optional[str]) -> bool:
        """检查是否手持目标物品"""
        if not hand_item_name or not self.task_spec.target_item:
            return False
        # 提取物品名称（去除数字）
        item_base = hand_item_name.split()[0].lower() if hand_item_name else None
        return item_base == self.task_spec.target_item
    
    def _is_target_visible(self, visible_items: List[str]) -> bool:
        """检查目标物品是否在当前位置可见"""
        if not self.task_spec.target_item:
            return False
        for item in visible_items:
            item_base = item.split()[0].lower() if item else ""
            if item_base == self.task_spec.target_item:
                return True
        return False
    
    def _is_lamp_visible(self, visible_items: List[str]) -> bool:
        """检查灯是否在当前位置可见"""
        for item in visible_items:
            item_lower = item.lower()
            for lamp_keyword in self.LAMP_KEYWORDS:
                if lamp_keyword in item_lower:
                    return True
        return False
    
    def _is_at_target_location(self, current_location: Optional[str]) -> bool:
        """检查是否在目标位置"""
        if not current_location or not self.task_spec.target_location:
            return False
        # 提取位置类型（去除数字）
        loc_base = current_location.split()[0].lower() if current_location else None
        return loc_base == self.task_spec.target_location
    
    def _is_at_tool_location(self, current_location: Optional[str]) -> bool:
        """检查是否在工具位置"""
        if not current_location or not self.task_spec.tool_location:
            return False
        loc_base = current_location.split()[0].lower() if current_location else None
        return loc_base == self.task_spec.tool_location
    
    def _is_status_done(self, hand_item_status: Optional[str]) -> bool:
        """检查物品是否已完成状态处理"""
        if not self.task_spec.needs_status:
            return True
        # 状态映射：needs_status -> 实际状态
        status_mapping = {
            "cool": "cooled",
            "heat": "heated",
            "clean": "cleaned",
            "light": "light"
        }
        expected_status = status_mapping.get(self.task_spec.needs_status)
        return hand_item_status == expected_status


# ============ 奖励计算器 ============

class RuleBasedRewardCalculator:
    """
    基于规则的奖励计算器
    
    根据 Intent 和 predicted_next_state 计算奖励
    奖励规则：
    - 预测正确（符合 Intent 期望）：+1
    - 预测错误（不符合 Intent 期望）：-1
    """
    
    def __init__(self, task_spec: TaskSpec, max_visited_locations: int = 5):
        """
        初始化奖励计算器
        
        Args:
            task_spec: 任务规格
            max_visited_locations: 最近访问位置队列的最大长度
        """
        self.task_spec = task_spec
        self.intent_inferrer = IntentInferrer(task_spec)
        self.visited_locations = deque(maxlen=max_visited_locations)
    
    def update_visited(self, location: str):
        """更新访问过的位置"""
        if location and location not in self.visited_locations:
            self.visited_locations.append(location)
    
    def clear_visited(self):
        """清空访问记录（拿到目标物品后调用）"""
        self.visited_locations.clear()
    
    def calculate_reward(
        self, 
        current_state: Dict, 
        predicted_next_state: Dict
    ) -> Dict:
        """
        计算预测状态的奖励
        
        Args:
            current_state: 当前状态
            predicted_next_state: 预测的下一状态
        
        Returns:
            包含奖励和详细信息的字典：
            {
                "reward": float,  # +1 或 -1
                "intent": str,    # 当前意图
                "intent_details": Dict,  # 意图详情
                "is_valid": bool,  # 预测是否有效
                "reason": str,     # 奖励原因说明
            }
        """
        # 1. 推断当前意图
        intent, intent_details = self.intent_inferrer.infer_intent(current_state)
        
        # 2. 根据意图验证预测状态
        reward, is_valid, reason = self._validate_prediction(
            intent, intent_details, current_state, predicted_next_state
        )
        
        return {
            "reward": reward,
            "intent": intent.value,
            "intent_details": intent_details,
            "is_valid": is_valid,
            "reason": reason
        }
    
    def _validate_prediction(
        self, 
        intent: Intent, 
        intent_details: Dict,
        current_state: Dict, 
        predicted_state: Dict
    ) -> Tuple[float, bool, str]:
        """
        根据意图验证预测状态
        
        Returns:
            (reward, is_valid, reason) 元组
        """
        allowed_field = intent_details.get("allowed_field")
        expected_value = intent_details.get("expected_value")
        
        # 提取当前和预测状态的相关字段
        current_position = current_state.get("current_position", {})
        predicted_position = predicted_state.get("current_position", {})
        current_item = current_state.get("item_in_hand", {})
        predicted_item = predicted_state.get("item_in_hand", {})
        
        # 根据不同意图进行验证
        if intent == Intent.OPEN_CONTAINER:
            # 验证：current_position.status 从 closed → open
            current_status = current_position.get("status")
            predicted_status = predicted_position.get("status")
            
            if current_status == "closed" and predicted_status in ["open", None]:
                return 1.0, True, "正确打开容器"
            else:
                return -1.0, False, f"应该打开容器，但状态变为 {predicted_status}"
        
        elif intent == Intent.FIND_TARGET_ITEM or intent == Intent.FIND_LAMP:
            # 验证：current_position.location_name 变为新的可达位置，且不在最近访问列表
            predicted_location = predicted_position.get("location_name")
            
            if not predicted_location:
                return -1.0, False, "探索时位置不应为空"
            
            # 检查是否在可达位置列表中
            is_reachable = self._is_in_reachable(predicted_location)
            # 检查是否在最近访问过
            is_recently_visited = predicted_location in self.visited_locations
            
            if is_reachable and not is_recently_visited:
                return 1.0, True, f"正确探索到新位置 {predicted_location}"
            elif not is_reachable:
                return -1.0, False, f"位置 {predicted_location} 不在可达列表中"
            else:
                return -1.0, False, f"位置 {predicted_location} 最近已访问过"
        
        elif intent == Intent.PICK_UP_TARGET:
            # 验证：item_in_hand.item_name 变为目标物品
            predicted_item_name = predicted_item.get("item_name")
            
            if not predicted_item_name:
                return -1.0, False, "拾取后手中应有物品"
            
            # 检查是否是目标物品
            item_base = predicted_item_name.split()[0].lower() if predicted_item_name else None
            if item_base == self.task_spec.target_item:
                return 1.0, True, f"正确拾取目标物品 {predicted_item_name}"
            else:
                return -1.0, False, f"应该拾取 {self.task_spec.target_item}，但拾取了 {predicted_item_name}"
        
        elif intent == Intent.GO_TO_TOOL:
            # 验证：current_position.location_name 变为工具位置
            predicted_location = predicted_position.get("location_name")
            
            if not predicted_location:
                return -1.0, False, "前往工具位置时位置不应为空"
            
            loc_base = predicted_location.split()[0].lower() if predicted_location else None
            if loc_base == self.task_spec.tool_location:
                return 1.0, True, f"正确前往工具位置 {predicted_location}"
            else:
                return -1.0, False, f"应该前往 {self.task_spec.tool_location}，但去了 {predicted_location}"
        
        elif intent == Intent.GO_TO_TARGET:
            # 验证：current_position.location_name 变为目标位置
            predicted_location = predicted_position.get("location_name")
            
            if not predicted_location:
                return -1.0, False, "前往目标位置时位置不应为空"
            
            loc_base = predicted_location.split()[0].lower() if predicted_location else None
            if loc_base == self.task_spec.target_location:
                return 1.0, True, f"正确前往目标位置 {predicted_location}"
            else:
                return -1.0, False, f"应该前往 {self.task_spec.target_location}，但去了 {predicted_location}"
        
        elif intent == Intent.PLACE_ITEM:
            # 验证：item_in_hand.item_name 从非空 → null
            current_item_name = current_item.get("item_name")
            predicted_item_name = predicted_item.get("item_name")
            
            if current_item_name and predicted_item_name is None:
                return 1.0, True, "正确放置物品"
            else:
                return -1.0, False, f"放置物品后手中应为空，但为 {predicted_item_name}"
        
        elif intent == Intent.USE_TOOL:
            # 验证：item_in_hand.status 变为需要的状态
            predicted_status = predicted_item.get("status")
            needs_status = self.task_spec.needs_status
            
            # 状态映射
            status_mapping = {
                "cool": "cooled",
                "heat": "heated",
                "clean": "cleaned"
            }
            expected_status = status_mapping.get(needs_status)
            
            if predicted_status == expected_status:
                return 1.0, True, f"正确使用工具，物品状态变为 {predicted_status}"
            else:
                return -1.0, False, f"应该变为 {expected_status}，但为 {predicted_status}"
        
        elif intent == Intent.USE_LAMP:
            # 验证：item_in_hand.status 变为 "light"
            predicted_status = predicted_item.get("status")
            
            if predicted_status == "light":
                return 1.0, True, "正确使用灯检查物品"
            else:
                return -1.0, False, f"使用灯后状态应为 light，但为 {predicted_status}"
        
        else:
            # UNKNOWN 意图
            return 0.0, True, "未知意图，不计分"
    
    def _is_in_reachable(self, location: str) -> bool:
        """检查位置是否在可达列表中"""
        if not location:
            return False
        location_lower = location.lower()
        for reachable in self.task_spec.reachable_locations:
            if location_lower in reachable.lower() or reachable.lower() in location_lower:
                return True
        return False


# ============ 主要接口类 ============

class NextStateRewardSystem:
    """
    下一状态奖励系统
    
    整合 TaskSpec 解析、Intent 推断和 Reward 计算
    """
    
    def __init__(self, max_visited_locations: int = 5):
        """
        初始化奖励系统
        
        Args:
            max_visited_locations: 最近访问位置队列的最大长度
        """
        self.max_visited_locations = max_visited_locations
        self.task_parser = TaskSpecParser()
        self.task_spec: Optional[TaskSpec] = None
        self.reward_calculator: Optional[RuleBasedRewardCalculator] = None
        self._initialized = False
    
    def initialize(self, initial_observation: str):
        """
        从初始观测初始化系统
        
        Args:
            initial_observation: 初始观测文本
        """
        # 解析任务规格
        self.task_spec = self.task_parser.parse_from_initial_observation(initial_observation)
        
        # 创建奖励计算器
        self.reward_calculator = RuleBasedRewardCalculator(
            self.task_spec, 
            self.max_visited_locations
        )
        
        self._initialized = True
    
    def get_task_spec(self) -> Dict:
        """获取任务规格"""
        if self.task_spec:
            return self.task_spec.to_dict()
        return None
    
    def get_intent(self, current_state: Dict) -> Tuple[str, Dict]:
        """
        获取当前应该执行的意图
        
        Args:
            current_state: 当前状态
        
        Returns:
            (intent_name, intent_details) 元组
        """
        if not self._initialized:
            raise ValueError("System not initialized. Call initialize() first.")
        
        inferrer = IntentInferrer(self.task_spec)
        intent, details = inferrer.infer_intent(current_state)
        return intent.value, details
    
    def calculate_reward(
        self, 
        current_state: Dict, 
        predicted_next_state: Dict
    ) -> Dict:
        """
        计算预测状态的奖励
        
        Args:
            current_state: 当前状态
            predicted_next_state: 预测的下一状态
        
        Returns:
            奖励结果字典
        """
        if not self._initialized:
            raise ValueError("System not initialized. Call initialize() first.")
        
        return self.reward_calculator.calculate_reward(current_state, predicted_next_state)
    
    def update_visited(self, location: str):
        """更新访问过的位置"""
        if self.reward_calculator:
            self.reward_calculator.update_visited(location)
    
    def clear_visited(self):
        """清空访问记录（拿到目标物品后调用）"""
        if self.reward_calculator:
            self.reward_calculator.clear_visited()
    
    def reset(self):
        """重置系统"""
        self.task_spec = None
        self.reward_calculator = None
        self._initialized = False


# ============ 便捷函数 ============

def parse_task_from_observation(initial_observation: str) -> Dict:
    """
    便捷函数：从初始观测解析任务规格
    
    Args:
        initial_observation: 初始观测文本
    
    Returns:
        TaskSpec 字典
    """
    parser = TaskSpecParser()
    task_spec = parser.parse_from_initial_observation(initial_observation)
    return task_spec.to_dict()


def create_reward_system(max_visited_locations: int = 5) -> NextStateRewardSystem:
    """
    便捷函数：创建奖励系统
    
    Args:
        max_visited_locations: 最近访问位置队列的最大长度
    
    Returns:
        NextStateRewardSystem 实例
    """
    return NextStateRewardSystem(max_visited_locations)


# ============ 测试 ============

if __name__ == "__main__":
    # 测试用的初始观测
    test_observation = """
-= Welcome to TextWorld, ALFRED! =-

You are in the middle of a room. Looking quickly around you, you see a cabinet 1, a countertop 1, a diningtable 1, a fridge 1, a microwave 1, a sinkbasin 1, a stoveburner 1.

Your task is to: heat some egg and put it in diningtable.
"""
    
    print("=" * 60)
    print("测试 1: 从初始观测解析任务规格")
    print("=" * 60)
    
    # 创建奖励系统
    reward_system = create_reward_system(max_visited_locations=5)
    reward_system.initialize(test_observation)
    
    task_spec = reward_system.get_task_spec()
    print(f"\n任务规格: {task_spec}")
    
    print("\n" + "=" * 60)
    print("测试 2: 意图推断")
    print("=" * 60)
    
    # 测试不同状态下的意图推断
    test_states = [
        # 状态1：初始状态，手中无物品
        {
            "current_position": {"location_name": "countertop 1", "status": None},
            "visible_item_in_current_location": ["mug 1", "pan 1"],
            "item_in_hand": {"item_name": None, "status": None}
        },
        # 状态2：在有egg的位置
        {
            "current_position": {"location_name": "fridge 1", "status": "open"},
            "visible_item_in_current_location": ["egg 1", "lettuce 1"],
            "item_in_hand": {"item_name": None, "status": None}
        },
        # 状态3：手持egg，需要去microwave
        {
            "current_position": {"location_name": "fridge 1", "status": "open"},
            "visible_item_in_current_location": ["lettuce 1"],
            "item_in_hand": {"item_name": "egg 1", "status": None}
        },
        # 状态4：在microwave，手持egg，需要加热
        {
            "current_position": {"location_name": "microwave 1", "status": "open"},
            "visible_item_in_current_location": [],
            "item_in_hand": {"item_name": "egg 1", "status": None}
        },
        # 状态5：egg已加热，需要去diningtable
        {
            "current_position": {"location_name": "microwave 1", "status": "open"},
            "visible_item_in_current_location": [],
            "item_in_hand": {"item_name": "egg 1", "status": "heated"}
        },
        # 状态6：在diningtable，需要放置
        {
            "current_position": {"location_name": "diningtable 1", "status": None},
            "visible_item_in_current_location": ["bowl 1"],
            "item_in_hand": {"item_name": "egg 1", "status": "heated"}
        },
    ]
    
    for i, state in enumerate(test_states):
        intent, details = reward_system.get_intent(state)
        print(f"\n状态 {i+1}: {state['item_in_hand']}, 位置: {state['current_position']['location_name']}")
        print(f"  意图: {intent}")
        print(f"  详情: {details}")
    
    print("\n" + "=" * 60)
    print("测试 3: 奖励计算")
    print("=" * 60)
    
    # 当前状态：手持egg，需要加热
    current_state = {
        "current_position": {"location_name": "microwave 1", "status": "open"},
        "visible_item_in_current_location": [],
        "item_in_hand": {"item_name": "egg 1", "status": None}
    }
    
    # 预测状态1：正确 - egg被加热
    predicted_correct = {
        "current_position": {"location_name": "microwave 1", "status": "open"},
        "visible_item_in_current_location": [],
        "item_in_hand": {"item_name": "egg 1", "status": "heated"}
    }
    
    # 预测状态2：错误 - 去了别的地方
    predicted_wrong = {
        "current_position": {"location_name": "countertop 1", "status": None},
        "visible_item_in_current_location": [],
        "item_in_hand": {"item_name": "egg 1", "status": None}
    }
    
    print(f"\n当前状态: 在 microwave 1，手持 egg 1（未加热）")
    
    result1 = reward_system.calculate_reward(current_state, predicted_correct)
    print(f"\n预测1（正确加热）:")
    print(f"  奖励: {result1['reward']}")
    print(f"  意图: {result1['intent']}")
    print(f"  原因: {result1['reason']}")
    
    result2 = reward_system.calculate_reward(current_state, predicted_wrong)
    print(f"\n预测2（错误，去了别的地方）:")
    print(f"  奖励: {result2['reward']}")
    print(f"  意图: {result2['intent']}")
    print(f"  原因: {result2['reason']}")
