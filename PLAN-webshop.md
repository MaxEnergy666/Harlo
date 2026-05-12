# WebShop Structured JSON State + Single-Field SRP/ARP Prompt Plan

## Summary
把 full WebShop 的对外状态从“网页文本 observation”切到“canonical JSON state”，并在环境内部维护真实完整状态；SRP 只预测一个主字段的增量，环境执行后再用真实转移更新完整 JSON。  
这次实现不裁剪 WebShop 流程，只增加一层结构化状态抽取、增量提取和新 prompt 构造，供你们后续做 next-state prediction 和 inverse dynamics。

## Key Changes

### 1. 新增 canonical WebShop JSON state
在 [web_agent_text_env.py](/root/autodl-tmp/liuxc/verl-agent/agent_system/environments/env_package/webshop/webshop/web_agent_site/envs/web_agent_text_env.py) 内新增结构化状态构造接口，基于 `session + current_url + 当前页面可见商品/当前商品` 生成固定 schema：

```json
{
  "page_type": "search | results | item | description | features | reviews | done",
  "query": null,
  "page_number": null,
  "selected_item": null,
  "option_color": null,
  "option_size": null,
  "option_material": null,
  "option_style": null,
  "option_extra_1_name": null,
  "option_extra_1_value": null,
  "option_extra_2_name": null,
  "option_extra_2_value": null,
  "item": null
}
```

字段规则：
- `page_type`
  由 `current_url` 和 `item_sub_page` 的 `clickable_name` 判定；`item_sub_page` 细分成 `description/features/reviews`。
- `query`
  来自 `session["keywords"]`，序列化为原始查询字符串；无搜索时为 `null`。
- `page_number`
  仅 `results` 页有效；其他页为 `null`。
- `selected_item`
  来自 `session["asin"]`；无当前商品时为 `null`。
- 固定 option 字段
  从 `session["options"]` 映射到 `color/size/material/style`。
- 溢出 option 槽
  其余 option key 按 key 排序后稳定映射到 `extra_1/extra_2`。
- `item`
  按你的选择做成“各页都带商品摘要”：
  - `search` 页：`null`
  - `results` 页：当前页可见商品列表，元素固定为 `{"asin","title","price"}`
  - `item/description/features/reviews/done` 页：当前商品摘要，固定为 `{"asin","title","price"}`

### 2. 环境内部维护完整状态，并提供 canonical delta
新增两类接口：
- `get_state_json()`
  返回当前完整 JSON state
- `get_state_delta(prev_state, next_state, raw_action)`
  返回 SRP 监督目标，只保留一个主字段变化

单字段增量规则固定如下：
- `search[...]`
  预测 `query`
- `click[next >]` / `click[< prev]` on results
  预测 `page_number`
- `click[asin]`
  预测 `selected_item`
- `click[description]` / `click[features]` / `click[reviews]`
  预测 `page_type`
- `click[buy now]`
  预测 `page_type = done`
- `click[back to search]`
  预测 `page_type = search`
- `click[< prev]` from subpage or item page
  预测 `page_type`
- `click[option_value]`
  预测对应 option 字段；若是非四个固定字段，则预测对应 `option_extra_k_value`

实现约束：
- SRP 只看一个主字段变化。
- 环境真实状态仍然完整更新，例如 `results -> item` 时完整 state 会同时更新 `page_type=item` 和 `selected_item=asin`，但 delta 只监督 `selected_item`。
- 这样可以保住“单字段预测”设定，同时不破坏 full WebShop 的真实转移。

### 3. 结构化商品摘要抽取
在 env 内新增稳定摘要抽取辅助函数：
- `build_results_item_list(products)`  
  从 `search_results` 的 `products` 构建 `item` 列表
- `build_current_item_summary(product_info)`  
  从 `product_item_dict[asin]` 构建当前商品摘要

摘要内容统一只保留：
- `asin`
- `title`
- `price`

不把描述全文、feature 全文、review 全文塞进 JSON；你已经选了“prompt 只用 JSON”，这一步要尽量保持 schema 小而稳。

### 4. WebShop manager 切到 JSON prompt
在 [env_manager.py](/root/autodl-tmp/liuxc/verl-agent/agent_system/environments/env_manager.py) 的 WebShop 分支新增结构化观察流：
- `reset/step` 不再基于 `format_obs(text_obs)` 构造核心 prompt
- 改为从 `infos` 或 env 新接口读取 `state_json`
- memory 中存储结构化 state，而不是网页展开文本

保留原始 `available_actions`，但只用于 ARP/action prompt，不放进 `state_json`。

### 5. 新增模仿 ALFWorld 论文风格的 WebShop prompt
在 [prompts/webshop.py](/root/autodl-tmp/liuxc/verl-agent/agent_system/environments/prompts/webshop.py) 新增两套模板，而不是继续沿用现有 ReAct 模板。

SRP prompt：
- 输入：任务描述、当前 JSON state
- 目标：预测“下一步最合理的单字段状态增量”
- 输出格式固定：
  - `<think>...</think>`
  - `<answer>{"field_name": ...}</answer>`
- 约束文字明确写：
  - 只允许修改一个主字段
  - 输出必须是合法 JSON object
  - 不得生成 action
  - `page_number` 只能 `+1/-1`
  - `page_type` 只能是合法页面之一

ARP prompt：
- 输入：任务描述、当前 JSON state、预测的 next-state delta、当前 admissible actions
- 目标：从 admissible actions 中恢复唯一动作
- 输出格式固定：
  - `<think>...</think>`
  - `<action>...</action>`

推荐的 SRP 主提示语要点：
- 明确状态机：`search -> results -> item -> description/features/reviews -> item -> results -> search/done`
- 强调一次只改一个字段
- 强调 option 只能改一个字段值
- 强调翻页只允许页码增减 1

## Test Plan

### 状态构造测试
覆盖每种页面类型的 `get_state_json()`：
- `reset` 后得到 `page_type=search`
- `search[...]` 后得到 `page_type=results`、`query`、`page_number=1`、`item` 为当前页商品列表
- `click[asin]` 后得到 `page_type=item`、`selected_item=asin`、`item` 为当前商品摘要
- `click[description/features/reviews]` 后 `page_type` 正确切换
- `click[buy now]` 后 `page_type=done`

### option 映射测试
- `color/size/material/style` 正确落到固定字段
- 其他 option 稳定落到 `extra_1/extra_2`
- 同一商品多次切换 option 时字段更新稳定

### 单字段 delta 测试
逐类动作验证 `get_state_delta()`：
- search 只产出 `query`
- 翻页只产出 `page_number`
- 点商品只产出 `selected_item`
- 进 description/features/reviews/done/back/search 只产出 `page_type`
- 选规格只产出一个 option 字段

### prompt 组装测试
- SRP prompt 只包含任务 + 当前 JSON state
- ARP prompt 包含任务 + 当前 JSON state + 预测 delta + admissible actions
- 历史存在时，memory 使用 JSON state，而不是旧文本 observation

## Assumptions And Defaults
- `item` 字段按你的选择实现为“各页都带商品摘要”。
- SRP 的“单字段”定义采用“主字段监督”，不允许双字段联合预测。
- prompt 采用“只用 JSON”的设定，不额外放原始网页文本。
- 为兼容 full WebShop，option 使用 `4 个固定字段 + 2 个溢出槽`。
- 本次改动只替换 WebShop 的状态表示与 prompt；原始搜索、翻页、商品页、子页、购买逻辑保持不变。
