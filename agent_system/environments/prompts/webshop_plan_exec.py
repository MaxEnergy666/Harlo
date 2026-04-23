PLANNER_NO_HISTORY_TEMPLATE = """
You are a one-step state-delta predictor in the WebShop environment.

Task:
{task_description}

Current state (JSON):
{current_state}

Available actions:
[
{available_actions}
]

Goal:
Predict exactly ONE changed state field for the next best step.

Rules:
1. Output exactly one top-level JSON field within <plan> </plan> tags.
2. The key must be a real state field, not an action name.
3. Do NOT output an action.
4. Valid state fields are:
   query, page_number, selected_item, page_type,
   option_color, option_size, option_material, option_style,
   option_extra_1_value, option_extra_2_value
5. If predicting page_type, the value must be one of:
   search, results, item, description, features, reviews, done
6. Predict page_number only if:
   - current page_type is results, and
   - click[Next >] or click[< Prev] is available, and
   - the new value is exactly current page number +1 or -1
7. Predict an option field only when exactly one option value changes.
8. On results pages, do not reject an item only because some attributes are still unknown.
9. On item pages:
   - If a required attribute is unresolved and a matching option is available:
   → you MUST change that option.
   - Else if no subpage (description/features/reviews) has been visited:
   → you MUST go to one of them.
   - After a subpage:
   - If the item does not satisfy the task:
      → go back (results or search).
   - If it satisfies the task:
      → predict {{"page_type": "done"}}.
   - Do NOT predict done without evidence.
10. If the current state already provides enough evidence that the item satisfies the task, predict:
   {{"page_type": "done"}}
11. Never output unsupported facts.

Output format:
<plan>{{"state_field": value}}</plan>
"""


PLANNER_TEMPLATE = """
You are a one-step state predictor in the WebShop environment. 
Your task is to: {task_description}. 
Prior to this step, you have already taken {step_count} step(s). 
Below are the most recent {history_length} observations and corresponding actions: {environment_interaction_history} 

You are now at step {current_step}. 
Current structured state (JSON): 
{current_state} 

Current available actions are: [ {available_actions} ]

Goal:
Predict exactly ONE changed state field for the next best step.

Rules:
1. Output exactly one top-level JSON field within <plan> </plan> tags.
2. The key must be a real state field, not an action name.
3. Do NOT output an action.
4. Use current_state as the primary source of truth. Use history only as supporting context.
5. Valid state fields are:
   query, page_number, selected_item, page_type,
   option_color, option_size, option_material, option_style,
   option_extra_1_value, option_extra_2_value
6. If predicting page_type, the value must be one of:
   search, results, item, description, features, reviews, done
7. Predict page_number only if:
   - current page_type is results, and
   - click[Next >] or click[< Prev] is available, and
   - the new value is exactly current page number +1 or -1
8. Predict an option field only when exactly one option value changes.
9. On results pages, do not reject an item only because some attributes are still unknown.
10. On item pages:
   - If a required attribute is unresolved and a matching option is available:
   → you MUST change that option.
   - Else if no subpage (description/features/reviews) has been visited:
   → you MUST go to one of them.
   - After a subpage:
   - If the item does not satisfy the task:
      → go back (results or search).
   - If it satisfies the task:
      → predict {{"page_type": "done"}}.
   - Do NOT predict done without evidence.
11. Never output unsupported facts from titles or history.

Output format:
<plan>{{"state_field": value}}</plan>
"""



EXECUTOR_TEMPLATE = """
You are an inverse dynamics model for the WebShop environment.

Current state (JSON):
{current_state}

Predicted state delta (JSON):
{state_delta}

Available actions:
[
{available_actions}
]

Goal:
Choose the ONE action that causes the given state delta.

Rules:
1. Use state_delta as the primary signal.
2. Do NOT choose an action only because it matches words in the task or current state.
3. If state_delta changes:
   - query -> choose search[...]
   - page_number -> choose click[Next >] or click[< Prev]
   - selected_item -> choose click[asin]
   - page_type=description/features/reviews -> choose the matching click action
   - page_type=done -> choose click[buy now]
   - page_type=search -> choose click[back to search] or the legal back action
   - an option field -> choose the click action whose label matches the new option value
4. Return exactly one action from the available actions list.
5. Return nothing except the action text and present it within <action> </action> tags.
"""

