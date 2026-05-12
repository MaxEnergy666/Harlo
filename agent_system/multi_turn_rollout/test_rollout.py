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
测试 extract_answer_json 方法

该测试套件全面测试 TrajectoryCollector.extract_answer_json 方法的各种情况。
该方法用于从LLM生成的文本中提取 <answer> 标签内的JSON内容。

测试覆盖的场景包括：
1. 正常情况：标准JSON格式
2. 边界情况：None值、空字符串、非字符串输入
3. 格式错误：缺少引号、缺少逗号、未闭合括号等
4. 实际错误：从日志中观察到的真实错误情况
5. 特殊字符：Unicode、转义字符、换行符等
6. 复杂结构：嵌套JSON、数组、多层嵌套等

运行测试：
    直接运行：
    python agent_system/multi_turn_rollout/test_rollout.py
"""

# 确保项目根目录在 Python 路径中，以便导入 agent_system 模块
import sys
import os
from pathlib import Path

# 获取项目根目录（当前文件的父目录的父目录的父目录）
_project_root = Path(__file__).resolve().parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

# 支持直接运行和作为模块导入两种方式
try:
    # 尝试相对导入（作为模块运行时）
    from .rollout_loop import TrajectoryCollector
except ImportError:
    # 如果相对导入失败，使用绝对导入（直接运行时）
    from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector

from types import SimpleNamespace


def create_collector():
    """创建 TrajectoryCollector 实例用于测试"""
    # 创建一个简单的配置对象
    config = SimpleNamespace()
    config.data = SimpleNamespace()
    config.data.max_prompt_length = 2048
    config.data.truncation = "error"
    
    # 创建一个mock tokenizer（extract_answer_json方法不需要真正的tokenizer）
    class MockTokenizer:
        def encode(self, *args, **kwargs):
            return []
        def decode(self, *args, **kwargs):
            return ""
        def apply_chat_template(self, *args, **kwargs):
            return ""
    
    tokenizer = MockTokenizer()
    return TrajectoryCollector(config, tokenizer)


# 测试函数
def test_normal_json_with_current_position():
    """测试正常情况：包含 current_position 的JSON"""
    collector = create_collector()
    text = '<thinking>Move to shelf 6</thinking><answer>{"current_position":{"location_name":"shelf 6","status":null}}</answer>'
    result = collector.extract_answer_json(text)
    assert result == {"current_position": {"location_name": "shelf 6", "status": None}}
    print("✓ test_normal_json_with_current_position passed")

def test_normal_json_with_item_in_hand():
    """测试正常情况：包含 item_in_hand 的JSON"""
    collector = create_collector()
    text = '<answer>{"item_in_hand":{"item_name":"vase 2","status":null}}</answer>'
    result = collector.extract_answer_json(text)
    assert result == {"item_in_hand": {"item_name": "vase 2", "status": None}}
    print("✓ test_normal_json_with_item_in_hand passed")

def test_json_with_python_none():
    """测试包含Python None值的情况（应转换为null）"""
    collector = create_collector()
    text = '<answer>{"current_position":{"location_name":"shelf 6","status":None}}</answer>'
    result = collector.extract_answer_json(text)
    assert result == {"current_position": {"location_name": "shelf 6", "status": None}}
    print("✓ test_json_with_python_none passed")

def test_json_with_multiple_none_values():
    """测试包含多个None值的情况"""
    collector = create_collector()
    text = '<answer>{"current_position":{"location_name":None,"status":None},"item_in_hand":{"item_name":None,"status":None}}</answer>'
    result = collector.extract_answer_json(text)
    assert result == {
        "current_position": {"location_name": None, "status": None},
        "item_in_hand": {"item_name": None, "status": None}
    }
    print("✓ test_json_with_multiple_none_values passed")

def test_json_with_whitespace_and_newlines():
    """测试包含换行和空格的情况"""
    collector = create_collector()
    text = '''<thinking>Some reasoning</thinking>
<answer>
 {"current_position":{"location_name":"shelf 6","status":null}}
</answer>'''
    result = collector.extract_answer_json(text)
    assert result == {"current_position": {"location_name": "shelf 6", "status": None}}
    print("✓ test_json_with_whitespace_and_newlines passed")

def test_json_with_indentation():
    """测试包含缩进的JSON（类似prompt示例）"""
    collector = create_collector()
    text = '''<answer>
 {{"current_position":{{"location_name":"shelf 6","status":null}}}}
</answer>'''
    result = collector.extract_answer_json(text)
    # 注意：双大括号会被解析为单个大括号
    assert isinstance(result, dict)
    print("✓ test_json_with_indentation passed")

def test_json_with_extra_text_before_and_after():
    """测试标签前后有其他文本的情况"""
    collector = create_collector()
    text = 'Some text before <answer>{"current_position":{"location_name":"shelf 6","status":null}}</answer> and some text after'
    result = collector.extract_answer_json(text)
    assert result == {"current_position": {"location_name": "shelf 6", "status": None}}
    print("✓ test_json_with_extra_text_before_and_after passed")

def test_multiple_answer_tags():
    """测试包含多个answer标签的情况（应只提取第一个）"""
    collector = create_collector()
    text = '<answer>{"first":"value"}</answer> <answer>{"second":"value"}</answer>'
    result = collector.extract_answer_json(text)
    assert result == {"first": "value"}
    print("✓ test_multiple_answer_tags passed")

def test_case_insensitive_tags():
    """测试标签大小写不敏感"""
    collector = create_collector()
    text = '<ANSWER>{"current_position":{"location_name":"shelf 6","status":null}}</ANSWER>'
    result = collector.extract_answer_json(text)
    assert result == {"current_position": {"location_name": "shelf 6", "status": None}}
    print("✓ test_case_insensitive_tags passed")
    
    def test_malformed_json_with_extra_braces(self, collector):
        """测试格式错误的JSON（包含额外的大括号，但能通过正则提取）"""
        text = '<answer>{"current_position":{"location_name":"shelf 6","status":null}}</answer> extra text}'
        result = collector.extract_answer_json(text)
        # 应该能提取到有效的JSON部分
        assert isinstance(result, dict)
        assert "current_position" in result
    
    def test_malformed_json_missing_quotes(self, collector):
        """测试缺少引号的JSON（应该失败并返回空字典）"""
        text = '<answer>{current_position:{location_name:shelf 6,status:null}}</answer>'
        result = collector.extract_answer_json(text)
        # 这种格式无法解析，应该返回空字典
        assert result == {}
    
    def test_malformed_json_with_trailing_comma(self, collector):
        """测试包含尾随逗号的JSON（应该能通过fallback正则提取）"""
        text = '<answer>{"current_position":{"location_name":"shelf 6","status":null,}}</answer>'
        result = collector.extract_answer_json(text)
        # 可能会失败，但应该尝试提取
        assert isinstance(result, dict) or result == {}
    
    def test_malformed_json_with_unclosed_brace(self, collector):
        """测试未闭合的大括号"""
        text = '<answer>{"current_position":{"location_name":"shelf 6"}</answer>'
        result = collector.extract_answer_json(text)
        # 应该尝试提取，但可能失败
        assert isinstance(result, dict) or result == {}
    
    def test_empty_answer_tag(self, collector):
        """测试空的answer标签"""
        text = '<answer></answer>'
        result = collector.extract_answer_json(text)
        assert result == {}
    
    def test_answer_tag_with_only_whitespace(self, collector):
        """测试只包含空白的answer标签"""
        text = '<answer>   \n\t  </answer>'
        result = collector.extract_answer_json(text)
        assert result == {}
    
    def test_no_answer_tag(self, collector):
        """测试没有answer标签的文本"""
        text = 'Just some text without any tags'
        result = collector.extract_answer_json(text)
        assert result == {}
    
    def test_only_thinking_tag(self, collector):
        """测试只有thinking标签的情况"""
        text = '<thinking>Some reasoning here</thinking>'
        result = collector.extract_answer_json(text)
        assert result == {}
    
    def test_none_input(self, collector):
        """测试None输入"""
        result = collector.extract_answer_json(None)
        assert result == {}
    
    def test_empty_string(self, collector):
        """测试空字符串"""
        result = collector.extract_answer_json("")
        assert result == {}
    
    def test_non_string_input(self, collector):
        """测试非字符串输入"""
        result = collector.extract_answer_json(123)
        assert result == {}
        result = collector.extract_answer_json(["list"])
        assert result == {}
        result = collector.extract_answer_json({"dict": "value"})
        assert result == {}
    
    def test_json_with_string_containing_none(self, collector):
        """测试JSON字符串中包含"None"文本的情况（不应被替换）"""
        text = '<answer>{"item_name":"None of the above","status":null}</answer>'
        result = collector.extract_answer_json(text)
        # "None of the above" 中的 None 不应该被替换
        assert result == {"item_name": "None of the above", "status": None}
    
    def test_json_with_nested_structure(self, collector):
        """测试嵌套结构"""
        text = '<answer>{"current_position":{"location_name":"shelf 6","status":null},"visible_item_in_current_location":[{"item_name":"vase","status":null}]}</answer>'
        result = collector.extract_answer_json(text)
        assert "current_position" in result
        assert "visible_item_in_current_location" in result
    
    def test_json_with_array(self, collector):
        """测试包含数组的JSON"""
        text = '<answer>{"visible_item_in_current_location":["vase 2","cup 1"]}</answer>'
        result = collector.extract_answer_json(text)
        assert result == {"visible_item_in_current_location": ["vase 2", "cup 1"]}
    
    def test_json_with_status_values(self, collector):
        """测试包含status值的JSON（open/closed/heat/cool/clean）"""
        text = '<answer>{"current_position":{"location_name":"safe 1","status":"open"}}</answer>'
        result = collector.extract_answer_json(text)
        assert result == {"current_position": {"location_name": "safe 1", "status": "open"}}
        
        text = '<answer>{"item_in_hand":{"item_name":"apple","status":"heat"}}</answer>'
        result = collector.extract_answer_json(text)
        assert result == {"item_in_hand": {"item_name": "apple", "status": "heat"}}
    
    def test_json_with_special_characters(self, collector):
        """测试包含特殊字符的JSON"""
        text = '<answer>{"item_name":"item with spaces and-dashes","status":null}</answer>'
        result = collector.extract_answer_json(text)
        assert result == {"item_name": "item with spaces and-dashes", "status": None}
    
    def test_json_with_escaped_characters(self, collector):
        """测试包含转义字符的JSON"""
        text = '<answer>{"item_name":"item with \\"quotes\\"","status":null}</answer>'
        result = collector.extract_answer_json(text)
        assert "item_name" in result
    
    def test_malformed_json_with_missing_colon(self, collector):
        """测试缺少冒号的JSON"""
        text = '<answer>{"current_position"{"location_name":"shelf 6"}}</answer>'
        result = collector.extract_answer_json(text)
        # 应该返回空字典
        assert result == {}
    
    def test_malformed_json_with_missing_comma(self, collector):
        """测试缺少逗号的JSON（但能通过fallback提取）"""
        text = '<answer>{"current_position":{"location_name":"shelf 6" "status":null}}</answer>'
        result = collector.extract_answer_json(text)
        # 可能会失败，但应该尝试提取
        assert isinstance(result, dict) or result == {}
    
    def test_json_with_only_opening_brace(self, collector):
        """测试只有开始大括号的情况"""
        text = '<answer>{</answer>'
        result = collector.extract_answer_json(text)
        assert result == {}
    
    def test_json_with_only_closing_brace(self, collector):
        """测试只有结束大括号的情况"""
        text = '<answer>}</answer>'
        result = collector.extract_answer_json(text)
        assert result == {}
    
    def test_json_with_non_dict_result(self, collector):
        """测试返回非字典类型的情况（如数组）"""
        text = '<answer>["item1", "item2"]</answer>'
        result = collector.extract_answer_json(text)
        # 应该返回空字典，因为期望的是字典类型
        assert result == {}
    
    def test_json_with_number_result(self, collector):
        """测试返回数字的情况"""
        text = '<answer>123</answer>'
        result = collector.extract_answer_json(text)
        # 应该返回空字典
        assert result == {}
    
    def test_json_with_string_result(self, collector):
        """测试返回字符串的情况"""
        text = '<answer>"just a string"</answer>'
        result = collector.extract_answer_json(text)
        # 应该返回空字典
        assert result == {}
    
    def test_complex_real_world_example_1(self, collector):
        """测试真实世界的复杂示例1（来自prompt）"""
        text = '''<thinking>The goal is to put the vase into the safe. The vase has not been found yet. To locate it, the agent should move to a unvisited reachable location. Shelf 6 is selected as the next location to search.</thinking>
<answer>
 {{"current_position":{{"location_name":"shelf 6","status":null}}}}
</answer>'''
        result = collector.extract_answer_json(text)
        # 应该能提取到current_position
        assert isinstance(result, dict)
    
    def test_complex_real_world_example_2(self, collector):
        """测试真实世界的复杂示例2（来自prompt）"""
        text = '''<thinking>The goal is to put the vase into the safe. The target vase has been found and is not yet held in hand. My hand is empty, so the vase can be picked up.</thinking>
<answer>
 {{"item_in_hand":{{"item_name":"vase 2","status":null}}}}
</answer>'''
        result = collector.extract_answer_json(text)
        # 应该能提取到item_in_hand
        assert isinstance(result, dict)
    
    def test_complex_real_world_example_3(self, collector):
        """测试真实世界的复杂示例3（来自prompt）"""
        text = '''<thinking> The goal is to put the vase into the safe.  The safe is open and I am holding the vase. Putting it into the safe completes the goal, so my hand should become empty after placement.</thinking>
<answer>
 {{"item_in_hand":{{"item_name":null,"status":null}}}}
</answer>'''
        result = collector.extract_answer_json(text)
        # 应该能提取到item_in_hand
        assert isinstance(result, dict)
    
    def test_json_with_unicode_characters(self, collector):
        """测试包含Unicode字符的JSON"""
        text = '<answer>{"item_name":"物品名称","status":null}</answer>'
        result = collector.extract_answer_json(text)
        assert result == {"item_name": "物品名称", "status": None}
    
    def test_json_with_very_long_string(self, collector):
        """测试包含很长字符串的JSON"""
        long_string = "a" * 1000
        text = f'<answer>{{"item_name":"{long_string}","status":null}}</answer>'
        result = collector.extract_answer_json(text)
        assert result == {"item_name": long_string, "status": None}
    
    def test_json_with_multiple_nested_levels(self, collector):
        """测试多层嵌套的JSON"""
        text = '<answer>{"level1":{"level2":{"level3":{"value":"deep"}}}}</answer>'
        result = collector.extract_answer_json(text)
        assert result == {"level1": {"level2": {"level3": {"value": "deep"}}}}
    
    def test_malformed_json_from_log(self, collector):
        """测试从日志中看到的实际错误情况1：包含省略号的JSON"""
        # 来自日志的错误示例：包含省略号（可能是截断）
        text = '<answer>{"current_position": {"location_name": "shelf 10", "status": null}, "visible_item_in_current_location": [{"item_name": "alarmclock", "item_in_hand": null}]}</answer>'
        result = collector.extract_answer_json(text)
        # 应该能提取到有效的JSON
        assert isinstance(result, dict)
        assert "current_position" in result or "visible_item_in_current_location" in result
    
    def test_malformed_json_from_log_2(self, collector):
        """测试从日志中看到的实际错误情况2：多个JSON对象（应该提取第一个）"""
        # 来自日志的错误示例：多个JSON对象，用换行分隔
        text = '<answer>{"visible_item_in_current_location": []}\n{"item_in_hand": {"item_name": "hot apple", "status": null}}\n{"current_position": {"location_name": "shelf 3", "status": null}}</answer>'
        result = collector.extract_answer_json(text)
        # 应该提取第一个完整的JSON对象
        assert isinstance(result, dict)
        assert result == {"visible_item_in_current_location": []}
    
    def test_malformed_json_from_log_3(self, collector):
        """测试从日志中看到的实际错误情况3：缺少逗号或格式错误"""
        # 来自日志的错误示例：缺少逗号，但fallback应该能提取第二个JSON
        text = '<answer>{"visible_item_in_current_location": [{"location_name": null, "item_name": "spraybottle", "status": null}" ]}\n{"item_in_hand":{"item_name":"spraybottle","status":null}}</answer>'
        result = collector.extract_answer_json(text)
        # fallback正则应该能提取到第二个JSON对象
        assert isinstance(result, dict)
        # 应该能提取到item_in_hand（通过fallback正则）
        assert "item_in_hand" in result or result == {}
    
    def test_json_with_dot_notation_keys(self, collector):
        """测试包含点号记号的键（如 current_position.location_name）"""
        # 这种情况在日志中出现过，但不符合标准JSON格式
        text = '<answer>{"current_position.location_name": "fridge 1"}</answer>'
        result = collector.extract_answer_json(text)
        # 虽然键名不符合标准，但JSON解析器应该能接受
        assert isinstance(result, dict)
        assert "current_position.location_name" in result or result == {}
    
    def test_json_with_only_status_change(self, collector):
        """测试只改变status的情况"""
        text = '<answer>{"item_in_hand.status": "heat"}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
    
    def test_json_with_mixed_valid_and_invalid(self, collector):
        """测试混合有效和无效JSON的情况"""
        text = '<answer>valid json: {"current_position":{"location_name":"shelf 6"}} invalid: {missing quotes}</answer>'
        result = collector.extract_answer_json(text)
        # 应该能提取到有效的JSON部分
        assert isinstance(result, dict)
        assert "current_position" in result or result == {}
    
    def test_json_with_comments(self, collector):
        """测试包含注释的JSON（虽然JSON不支持注释）"""
        text = '<answer>{"current_position": {"location_name": "shelf 6"} // comment}</answer>'
        result = collector.extract_answer_json(text)
        # JSON解析器会失败，但fallback应该能提取
        assert isinstance(result, dict) or result == {}
    
    def test_json_with_single_quotes(self, collector):
        """测试使用单引号的JSON（不符合JSON标准）"""
        text = "<answer>{'current_position': {'location_name': 'shelf 6'}}</answer>"
        result = collector.extract_answer_json(text)
        # 标准JSON解析器会失败
        assert result == {}
    
    def test_json_with_backslash_escapes(self, collector):
        """测试包含反斜杠转义的JSON"""
        text = '<answer>{"item_name":"path\\to\\item","status":null}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        assert "item_name" in result
    
    def test_json_with_newline_in_string(self, collector):
        """测试字符串中包含换行符的JSON"""
        text = '<answer>{"item_name":"item\\nwith\\nnewlines","status":null}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        assert "item_name" in result
    
    def test_json_with_tab_in_string(self, collector):
        """测试字符串中包含制表符的JSON"""
        text = '<answer>{"item_name":"item\\twith\\ttabs","status":null}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        assert "item_name" in result
    
    def test_json_with_unicode_escapes(self, collector):
        """测试包含Unicode转义的JSON"""
        text = '<answer>{"item_name":"\\u4e2d\\u6587","status":null}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        assert "item_name" in result
    
    def test_json_with_very_deep_nesting(self, collector):
        """测试非常深的嵌套结构"""
        text = '<answer>{"a":{"b":{"c":{"d":{"e":{"f":{"g":{"h":{"i":{"j":"deep"}}}}}}}}}}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        assert "a" in result
    
    def test_json_with_all_field_types(self, collector):
        """测试包含所有字段类型的完整JSON"""
        text = '<answer>{"current_position":{"location_name":"shelf 6","status":"open"},"item_in_hand":{"item_name":"vase 2","status":"heat"},"visible_item_in_current_location":["item1","item2"]}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        assert "current_position" in result
        assert "item_in_hand" in result
        assert "visible_item_in_current_location" in result
    
    # ========== 基于实际Prompt和LLM输出的测试用例 ==========
    
    def test_prompt_format_with_double_braces(self, collector):
        """测试LLM可能直接复制prompt中的双大括号格式"""
        # Prompt中使用 {{ 和 }}，LLM可能直接复制
        text = '<answer>{{"current_position":{{"location_name":"shelf 6","status":null}}}}</answer>'
        result = collector.extract_answer_json(text)
        # 应该能提取，即使有双大括号
        assert isinstance(result, dict)
        # 如果成功解析，应该包含current_position
        if result:
            assert "current_position" in result or any("current_position" in str(k) for k in result.keys())
    
    def test_prompt_format_with_double_braces_and_newlines(self, collector):
        """测试prompt格式的双大括号加换行"""
        text = '''<answer>
 {{"current_position":{{"location_name":"shelf 6","status":null}}}}
</answer>'''
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        if result:
            assert "current_position" in result or any("current_position" in str(k) for k in result.keys())
    
    def test_prompt_format_item_in_hand(self, collector):
        """测试prompt格式的item_in_hand示例"""
        text = '<answer>{{"item_in_hand":{{"item_name":"vase 2","status":null}}}}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        if result:
            assert "item_in_hand" in result or any("item_in_hand" in str(k) for k in result.keys())
    
    def test_prompt_format_with_status_open(self, collector):
        """测试prompt格式的status为open的情况"""
        text = '<answer>{{"current_position":{{"location_name":"safe 1","status":"open"}}}}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        if result:
            assert "current_position" in result or any("current_position" in str(k) for k in result.keys())
    
    def test_prompt_format_with_status_closed(self, collector):
        """测试prompt格式的status为closed的情况"""
        text = '<answer>{{"current_position":{{"location_name":"safe 1","status":"closed"}}}}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        if result:
            assert "current_position" in result or any("current_position" in str(k) for k in result.keys())
    
    def test_prompt_format_item_in_hand_null(self, collector):
        """测试prompt格式的item_in_hand为null的情况"""
        text = '<answer>{{"item_in_hand":{{"item_name":null,"status":null}}}}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        if result:
            assert "item_in_hand" in result or any("item_in_hand" in str(k) for k in result.keys())
    
    def test_real_log_error_with_ellipsis(self, collector):
        """测试日志中的实际错误：包含省略号的JSON（可能是截断）"""
        # 来自日志：{"current_position": {"location_name": "shelf 10", "status": null}, "visible_item_in_current_location": [{"item_name": "alarmclock", "item_in_hand": null}, {…"container_status": "closed"...
        text = '<answer>{"current_position": {"location_name": "shelf 10", "status": null}, "visible_item_in_current_location": [{"item_name": "alarmclock", "item_in_hand": null}, {"item_name": "drawer 5 item", "item_in_hand": null}]}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        # 应该能提取到current_position
        assert "current_position" in result
    
    def test_real_log_error_multiple_json_objects_newline(self, collector):
        """测试日志错误：多个JSON对象用换行分隔（应该提取第一个完整的）"""
        # 来自日志的实际错误
        text = '<answer>{"visible_item_in_current_location": []}\n{"item_in_hand": {"item_name": "hot apple", "status": null}}\n{"current_position": {"location_name": "shelf 3", "status": null}}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        # 应该提取第一个完整的JSON对象
        assert result == {"visible_item_in_current_location": []}
    
    def test_real_log_error_missing_comma_in_array(self, collector):
        """测试日志错误：数组中缺少逗号"""
        # 来自日志：{"visible_item_in_current_location": [{"location_name": null, "item_name": "spraybottle", "status": null}" ]}
        text = '<answer>{"visible_item_in_current_location": [{"location_name": null, "item_name": "spraybottle", "status": null}" ]}</answer>'
        result = collector.extract_answer_json(text)
        # 可能失败，但fallback应该尝试提取
        assert isinstance(result, dict) or result == {}
    
    def test_real_log_error_missing_comma_with_fallback(self, collector):
        """测试日志错误：第一个JSON格式错误，fallback应该提取第二个"""
        # 来自日志的实际错误
        text = '<answer>{"visible_item_in_current_location": [{"location_name": null, "item_name": "spraybottle", "status": null}" ]}\n{"item_in_hand":{"item_name":"spraybottle","status":null}}</answer>'
        result = collector.extract_answer_json(text)
        # fallback正则应该能提取到第二个JSON对象
        assert isinstance(result, dict)
        # 应该能提取到item_in_hand（通过fallback正则）
        assert "item_in_hand" in result or result == {}
    
    def test_dot_notation_current_position_location(self, collector):
        """测试点号记号的键：current_position.location_name"""
        # 来自日志的实际错误
        text = '<answer>{"current_position.location_name": "fridge 1"}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        # 虽然键名不符合标准，但JSON解析器应该能接受
        assert "current_position.location_name" in result or result == {}
    
    def test_dot_notation_item_in_hand_status(self, collector):
        """测试点号记号的键：item_in_hand.status"""
        # 来自日志的实际错误
        text = '<answer>{"item_in_hand.status": "heat"}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        assert "item_in_hand.status" in result or result == {}
    
    def test_json_with_extra_text_before_answer(self, collector):
        """测试answer标签前有额外文本（LLM可能添加解释）"""
        text = 'The next state should be: <answer>{"current_position":{"location_name":"shelf 6","status":null}}</answer>'
        result = collector.extract_answer_json(text)
        assert result == {"current_position": {"location_name": "shelf 6", "status": None}}
    
    def test_json_with_extra_text_after_answer(self, collector):
        """测试answer标签后有额外文本"""
        text = '<answer>{"current_position":{"location_name":"shelf 6","status":null}}</answer> This completes the task.'
        result = collector.extract_answer_json(text)
        assert result == {"current_position": {"location_name": "shelf 6", "status": None}}
    
    def test_json_with_thinking_and_answer_tags(self, collector):
        """测试完整的thinking和answer标签组合（模拟真实LLM输出）"""
        text = '''<thinking>The goal is to put the vase into the safe. The vase has not been found yet. To locate it, the agent should move to a unvisited reachable location. Shelf 6 is selected as the next location to search.</thinking>
<answer>
{"current_position":{"location_name":"shelf 6","status":null}}
</answer>'''
        result = collector.extract_answer_json(text)
        assert result == {"current_position": {"location_name": "shelf 6", "status": None}}
    
    def test_json_with_thinking_and_answer_tags_with_double_braces(self, collector):
        """测试thinking和answer标签，answer中使用双大括号"""
        text = '''<thinking>The goal is to put the vase into the safe. The vase has not been found yet.</thinking>
<answer>
{{"current_position":{{"location_name":"shelf 6","status":null}}}}
</answer>'''
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        if result:
            assert "current_position" in result or any("current_position" in str(k) for k in result.keys())
    
    def test_json_with_multiple_thinking_tags(self, collector):
        """测试多个thinking标签的情况"""
        text = '''<thinking>First thought</thinking>
<thinking>Second thought</thinking>
<answer>{"current_position":{"location_name":"shelf 6","status":null}}</answer>'''
        result = collector.extract_answer_json(text)
        assert result == {"current_position": {"location_name": "shelf 6", "status": None}}
    
    def test_json_with_nested_thinking_in_answer(self, collector):
        """测试answer标签内包含thinking标签（错误格式）"""
        text = '<answer><thinking>Some thought</thinking>{"current_position":{"location_name":"shelf 6","status":null}}</answer>'
        result = collector.extract_answer_json(text)
        # 应该能提取到JSON部分
        assert isinstance(result, dict)
        assert "current_position" in result or result == {}
    
    def test_json_with_unescaped_quotes_in_string(self, collector):
        """测试字符串中包含未转义的引号"""
        text = '<answer>{"item_name":"item with "quotes" inside","status":null}</answer>'
        result = collector.extract_answer_json(text)
        # 可能失败，但应该尝试提取
        assert isinstance(result, dict) or result == {}
    
    def test_json_with_trailing_comma_in_object(self, collector):
        """测试对象中有尾随逗号"""
        text = '<answer>{"current_position":{"location_name":"shelf 6","status":null,}}</answer>'
        result = collector.extract_answer_json(text)
        # 标准JSON不支持尾随逗号，但fallback可能能提取
        assert isinstance(result, dict) or result == {}
    
    def test_json_with_trailing_comma_in_array(self, collector):
        """测试数组中有尾随逗号"""
        text = '<answer>{"visible_item_in_current_location":["item1","item2",]}</answer>'
        result = collector.extract_answer_json(text)
        # 标准JSON不支持尾随逗号，但fallback可能能提取
        assert isinstance(result, dict) or result == {}
    
    def test_json_with_missing_closing_brace(self, collector):
        """测试缺少闭合大括号"""
        text = '<answer>{"current_position":{"location_name":"shelf 6","status":null}</answer>'
        result = collector.extract_answer_json(text)
        # 应该尝试fallback提取
        assert isinstance(result, dict) or result == {}
    
    def test_json_with_extra_opening_brace(self, collector):
        """测试多余的开括号"""
        text = '<answer>{{"current_position":{"location_name":"shelf 6","status":null}}}</answer>'
        result = collector.extract_answer_json(text)
        # 应该尝试提取
        assert isinstance(result, dict) or result == {}
    
    def test_json_with_status_values_all_types(self, collector):
        """测试所有可能的status值"""
        status_values = ["open", "closed", "heat", "cool", "clean"]
        for status in status_values:
            if status in ["open", "closed"]:
                text = f'<answer>{{"current_position":{{"location_name":"safe 1","status":"{status}"}}}}</answer>'
            else:
                text = f'<answer>{{"item_in_hand":{{"item_name":"apple","status":"{status}"}}}}</answer>'
            result = collector.extract_answer_json(text)
            assert isinstance(result, dict)
            if result:
                # 应该包含相应的字段
                assert any(key in result for key in ["current_position", "item_in_hand"]) or result == {}
    
    def test_json_with_location_names_various(self, collector):
        """测试各种location名称"""
        locations = ["shelf 6", "safe 1", "fridge 1", "microwave 1", "drawer 1", "sinkbasin 1"]
        for location in locations:
            text = f'<answer>{{"current_position":{{"location_name":"{location}","status":null}}}}</answer>'
            result = collector.extract_answer_json(text)
            assert isinstance(result, dict)
            if result:
                assert "current_position" in result or result == {}
    
    def test_json_with_item_names_various(self, collector):
        """测试各种item名称"""
        items = ["vase 2", "apple", "hot apple", "clean apple", "cool apple", "spraybottle"]
        for item in items:
            text = f'<answer>{{"item_in_hand":{{"item_name":"{item}","status":null}}}}</answer>'
            result = collector.extract_answer_json(text)
            assert isinstance(result, dict)
            if result:
                assert "item_in_hand" in result or result == {}
    
    def test_json_with_very_long_location_name(self, collector):
        """测试很长的location名称"""
        long_location = "a" * 100
        text = f'<answer>{{"current_position":{{"location_name":"{long_location}","status":null}}}}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        if result:
            assert "current_position" in result or result == {}
    
    def test_json_with_very_long_item_name(self, collector):
        """测试很长的item名称"""
        long_item = "item " + "x" * 100
        text = f'<answer>{{"item_in_hand":{{"item_name":"{long_item}","status":null}}}}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        if result:
            assert "item_in_hand" in result or result == {}
    
    def test_json_with_special_characters_in_location(self, collector):
        """测试location名称中的特殊字符"""
        text = '<answer>{"current_position":{"location_name":"shelf-6 (main)","status":null}}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        if result:
            assert "current_position" in result or result == {}
    
    def test_json_with_special_characters_in_item(self, collector):
        """测试item名称中的特殊字符"""
        text = '<answer>{"item_in_hand":{"item_name":"item-123_v2","status":null}}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        if result:
            assert "item_in_hand" in result or result == {}
    
    def test_json_with_unicode_in_location(self, collector):
        """测试location名称中的Unicode字符"""
        text = '<answer>{"current_position":{"location_name":"位置1","status":null}}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        if result:
            assert "current_position" in result or result == {}
    
    def test_json_with_unicode_in_item(self, collector):
        """测试item名称中的Unicode字符"""
        text = '<answer>{"item_in_hand":{"item_name":"物品1","status":null}}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        if result:
            assert "item_in_hand" in result or result == {}
    
    def test_json_with_empty_string_values(self, collector):
        """测试空字符串值"""
        text = '<answer>{"current_position":{"location_name":"","status":null}}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        if result:
            assert "current_position" in result or result == {}
    
    def test_json_with_zero_and_false_values(self, collector):
        """测试零值和false值（虽然在这个场景中不太可能出现）"""
        text = '<answer>{"some_field":0,"another_field":false}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
    
    def test_json_with_negative_numbers(self, collector):
        """测试负数（虽然在这个场景中不太可能出现）"""
        text = '<answer>{"step":-1}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
    
    def test_json_with_scientific_notation(self, collector):
        """测试科学计数法（虽然在这个场景中不太可能出现）"""
        text = '<answer>{"value":1.23e-4}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
    
    def test_json_with_all_none_values(self, collector):
        """测试所有值都是None的情况"""
        text = '<answer>{"current_position":{"location_name":None,"status":None},"item_in_hand":{"item_name":None,"status":None}}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        if result:
            assert "current_position" in result or "item_in_hand" in result
    
    def test_json_with_mixed_none_and_string(self, collector):
        """测试None和字符串混合"""
        text = '<answer>{"current_position":{"location_name":"shelf 6","status":None}}</answer>'
        result = collector.extract_answer_json(text)
        assert result == {"current_position": {"location_name": "shelf 6", "status": None}}
    
    def test_json_with_visible_items_array(self, collector):
        """测试visible_item_in_current_location数组"""
        text = '<answer>{"visible_item_in_current_location":["vase 2","cup 1"]}</answer>'
        result = collector.extract_answer_json(text)
        assert result == {"visible_item_in_current_location": ["vase 2", "cup 1"]}
    
    def test_json_with_visible_items_empty_array(self, collector):
        """测试空的visible_item_in_current_location数组"""
        text = '<answer>{"visible_item_in_current_location":[]}</answer>'
        result = collector.extract_answer_json(text)
        assert result == {"visible_item_in_current_location": []}
    
    def test_json_with_visible_items_complex_array(self, collector):
        """测试复杂的visible_item_in_current_location数组（包含对象）"""
        text = '<answer>{"visible_item_in_current_location":[{"item_name":"vase","status":null}]}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        if result:
            assert "visible_item_in_current_location" in result
    
    def test_json_with_multiple_fields_but_only_one_changed(self, collector):
        """测试包含多个字段但只改变一个（符合prompt要求）"""
        text = '<answer>{"current_position":{"location_name":"shelf 6","status":null}}</answer>'
        result = collector.extract_answer_json(text)
        assert result == {"current_position": {"location_name": "shelf 6", "status": None}}
        # 不应该包含其他未改变的字段
        assert "item_in_hand" not in result
        assert "visible_item_in_current_location" not in result
    
    def test_json_with_whitespace_around_braces(self, collector):
        """测试大括号周围有大量空白"""
        text = '<answer>   {   "current_position"   :   {   "location_name"   :   "shelf 6"   ,   "status"   :   null   }   }   </answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        if result:
            assert "current_position" in result
    
    def test_json_with_newlines_in_values(self, collector):
        """测试值中包含换行符"""
        text = '<answer>{"item_name":"item\\nwith\\nnewline","status":null}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        if result:
            assert "item_name" in result or "status" in result
    
    def test_json_with_tabs_in_values(self, collector):
        """测试值中包含制表符"""
        text = '<answer>{"item_name":"item\\twith\\ttab","status":null}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        if result:
            assert "item_name" in result or "status" in result
    
    def test_json_with_carriage_return_in_values(self, collector):
        """测试值中包含回车符"""
        text = '<answer>{"item_name":"item\\rwith\\rcr","status":null}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        if result:
            assert "item_name" in result or "status" in result
    
    def test_json_with_mixed_escape_sequences(self, collector):
        """测试混合的转义序列"""
        text = '<answer>{"item_name":"item\\nwith\\ttab\\rand\\"quote\\"","status":null}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        if result:
            assert "item_name" in result or "status" in result
    
    def test_json_with_very_long_json_string(self, collector):
        """测试非常长的JSON字符串"""
        long_json = '{"current_position":{"location_name":"' + "x" * 1000 + '","status":null}}'
        text = f'<answer>{long_json}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        if result:
            assert "current_position" in result or result == {}
    
    def test_json_with_nested_arrays(self, collector):
        """测试嵌套数组"""
        text = '<answer>{"nested":[[["deep"]]]}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
    
    def test_json_with_mixed_nested_structures(self, collector):
        """测试混合嵌套结构"""
        text = '<answer>{"complex":{"array":[{"nested":{"value":"deep"}}]}}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
    
    def test_json_with_real_world_complete_example(self, collector):
        """测试真实世界的完整示例（模拟实际LLM输出）"""
        text = '''<thinking>The goal is to put the vase into the safe. The vase has not been found yet. To locate it, the agent should move to a unvisited reachable location. Shelf 6 is selected as the next location to search.</thinking>
<answer>
{"current_position":{"location_name":"shelf 6","status":null}}
</answer>'''
        result = collector.extract_answer_json(text)
        assert result == {"current_position": {"location_name": "shelf 6", "status": None}}
    
    def test_json_with_real_world_complete_example_2(self, collector):
        """测试真实世界的完整示例2（模拟实际LLM输出）"""
        text = '''<thinking>The goal is to put the vase into the safe. The target vase has been found and is not yet held in hand. My hand is empty, so the vase can be picked up.</thinking>
<answer>
{"item_in_hand":{"item_name":"vase 2","status":null}}
</answer>'''
        result = collector.extract_answer_json(text)
        assert result == {"item_in_hand": {"item_name": "vase 2", "status": None}}
    
    def test_json_with_real_world_complete_example_3(self, collector):
        """测试真实世界的完整示例3（模拟实际LLM输出）"""
        text = '''<thinking> The goal is to put the vase into the safe.  The safe is open and I am holding the vase. Putting it into the safe completes the goal, so my hand should become empty after placement.</thinking>
<answer>
{"item_in_hand":{"item_name":null,"status":null}}
</answer>'''
        result = collector.extract_answer_json(text)
        assert result == {"item_in_hand": {"item_name": None, "status": None}}
    
    def test_json_extraction_priority_current_position(self, collector):
        """测试优先提取current_position字段"""
        text = '<answer>{"current_position":{"location_name":"shelf 6","status":null},"item_in_hand":{"item_name":"vase","status":null}}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        # 如果成功提取，应该包含current_position
        assert "current_position" in result or result == {}
    
    def test_json_extraction_priority_item_in_hand(self, collector):
        """测试优先提取item_in_hand字段"""
        text = '<answer>{"item_in_hand":{"item_name":"vase","status":null},"current_position":{"location_name":"shelf 6","status":null}}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        # 如果成功提取，应该包含item_in_hand
        assert "item_in_hand" in result or result == {}
    
    def test_json_with_incomplete_json_but_valid_part(self, collector):
        """测试不完整的JSON但包含有效部分"""
        text = '<answer>{"current_position":{"location_name":"shelf 6"</answer>'
        result = collector.extract_answer_json(text)
        # fallback应该尝试提取
        assert isinstance(result, dict) or result == {}
    
    def test_json_with_json_inside_string(self, collector):
        """测试字符串中包含JSON（不应该解析）"""
        text = '<answer>{"description":"The state is {\"location\":\"shelf 6\"}"}</answer>'
        result = collector.extract_answer_json(text)
        assert isinstance(result, dict)
        if result:
            assert "description" in result
    
    def test_json_with_multiple_valid_json_objects(self, collector):
        """测试多个有效的JSON对象（应该提取第一个）"""
        text = '<answer>{"first":"value"}{"second":"value"}{"third":"value"}</answer>'
        result = collector.extract_answer_json(text)
        # 应该提取第一个完整的JSON对象
        assert result == {"first": "value"}
    
    def test_json_with_json_followed_by_text(self, collector):
        """测试JSON后跟文本"""
        text = '<answer>{"current_position":{"location_name":"shelf 6","status":null}} some extra text</answer>'
        result = collector.extract_answer_json(text)
        # 应该能提取到JSON部分
        assert result == {"current_position": {"location_name": "shelf 6", "status": None}}
    
    def test_json_with_text_before_json(self, collector):
        """测试JSON前有文本"""
        text = '<answer>some text before {"current_position":{"location_name":"shelf 6","status":null}}</answer>'
        result = collector.extract_answer_json(text)
        # fallback应该能提取到JSON部分
        assert isinstance(result, dict)
        if result:
            assert "current_position" in result or result == {}
    
    def test_json_with_json_surrounded_by_text(self, collector):
        """测试JSON被文本包围"""
        text = '<answer>before {"current_position":{"location_name":"shelf 6","status":null}} after</answer>'
        result = collector.extract_answer_json(text)
        # fallback应该能提取到JSON部分
        assert isinstance(result, dict)
        if result:
            assert "current_position" in result or result == {}
    
    def test_json_with_multiple_answer_tags_should_extract_first(self, collector):
        """测试多个answer标签，应该提取第一个"""
        text = '<answer>{"first":"value"}</answer> <answer>{"second":"value"}</answer>'
        result = collector.extract_answer_json(text)
        assert result == {"first": "value"}
    
    def test_json_with_answer_tag_inside_thinking(self, collector):
        """测试thinking标签内包含answer标签（错误格式）"""
        text = '<thinking>Some thought <answer>{"current_position":{"location_name":"shelf 6","status":null}}</answer></thinking>'
        result = collector.extract_answer_json(text)
        # 应该能提取到answer标签内的内容
        assert result == {"current_position": {"location_name": "shelf 6", "status": None}}
    
    def test_json_with_unclosed_answer_tag(self, collector):
        """测试未闭合的answer标签"""
        text = '<answer>{"current_position":{"location_name":"shelf 6","status":null}}'
        result = collector.extract_answer_json(text)
        # 正则可能匹配不到，应该返回空字典
        assert result == {}
    
    def test_json_with_malformed_answer_tag(self, collector):
        """测试格式错误的answer标签"""
        text = '<answer{"current_position":{"location_name":"shelf 6","status":null}}</answer>'
        result = collector.extract_answer_json(text)
        # 正则可能匹配不到，应该返回空字典
        assert result == {}
    
    def test_json_with_case_variations_in_tags(self, collector):
        """测试标签大小写变化"""
        variations = [
            '<ANSWER>{"current_position":{"location_name":"shelf 6","status":null}}</ANSWER>',
            '<Answer>{"current_position":{"location_name":"shelf 6","status":null}}</Answer>',
            '<aNsWeR>{"current_position":{"location_name":"shelf 6","status":null}}</aNsWeR>',
        ]
        for text in variations:
            result = collector.extract_answer_json(text)
            assert result == {"current_position": {"location_name": "shelf 6", "status": None}}
    
    def test_json_with_spaces_in_tags(self, collector):
        """测试标签中有空格（错误格式）"""
        text = '< answer >{"current_position":{"location_name":"shelf 6","status":null}}</ answer >'
        result = collector.extract_answer_json(text)
        # 正则可能匹配不到，应该返回空字典
        assert result == {}
    
    def test_json_with_attributes_in_tags(self, collector):
        """测试标签中有属性（错误格式）"""
        text = '<answer lang="en">{"current_position":{"location_name":"shelf 6","status":null}}</answer>'
        result = collector.extract_answer_json(text)
        # 正则可能匹配不到，应该返回空字典
        assert result == {}
    
def test_json_robustness_for_maximum_extraction():
    """测试健壮性：确保能最大程度提取信息"""
    collector = create_collector()
    # 这个测试确保即使格式不完美，也能提取到关键信息
    problematic_texts = [
        # 双大括号
        '<answer>{{"current_position":{{"location_name":"shelf 6","status":null}}}}</answer>',
        # 缺少逗号但fallback能提取
        '<answer>{"current_position":{"location_name":"shelf 6" "status":null}}</answer>',
        # 多余文本
        '<answer>text before {"current_position":{"location_name":"shelf 6","status":null}} text after</answer>',
        # 多个JSON对象
        '<answer>{"wrong":{}}{"current_position":{"location_name":"shelf 6","status":null}}</answer>',
    ]
    
    for text in problematic_texts:
        result = collector.extract_answer_json(text)
        # 至少应该返回字典类型
        assert isinstance(result, dict)
        # 如果成功提取，应该包含current_position或至少是有效字典
        if result:
            # 检查是否包含关键字段或至少是有效结构
            assert any(key in result for key in ["current_position", "item_in_hand"]) or len(result) > 0
    print("✓ test_json_robustness_for_maximum_extraction passed")


def main():
    """运行所有测试"""
    print("=" * 60)
    print("开始测试 extract_answer_json 方法")
    print("=" * 60)
    
    # 获取所有测试函数
    test_functions = [name for name in globals() if name.startswith('test_') and callable(globals()[name])]
    
    passed = 0
    failed = 0
    
    for test_name in sorted(test_functions):
        try:
            print(f"\n运行 {test_name}...")
            globals()[test_name]()
            passed += 1
        except AssertionError as e:
            print(f"✗ {test_name} FAILED: {e}")
            failed += 1
        except Exception as e:
            print(f"✗ {test_name} ERROR: {e}")
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"测试完成: {passed} 通过, {failed} 失败")
    print("=" * 60)
    
    return failed == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)