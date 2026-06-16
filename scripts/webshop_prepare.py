from datasets import load_dataset, load_from_disk
import logging
import numpy as np
import time
import json
import re
from agent_system.environments.prompts import *
from openai import OpenAI
import random

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

NUM_TRAJS = 300

# Load API key from api.env file
logger.info("Loading API key from api.env...")
try:
    with open("api.env", "r") as f:
        api_key = f.read().strip()
    logger.info(f"API key loaded successfully (length: {len(api_key)})")
except FileNotFoundError:
    logger.error("api.env file not found!")
    raise
except Exception as e:
    logger.error(f"Error loading api.env: {e}")
    raise

client = OpenAI(
    base_url="https://api.apiyi.com/v1",
    api_key=api_key,
)
MODEL = "gpt-4o"  # Replace with your desired model
SAVE_PATH = "data/webshop_cold-start.json"

logger.info("Loading datasets...")
webshop_dataset = load_from_disk("data/webshop_expert_traj")
logger.info(f"Loaded webshop_dataset: {len(webshop_dataset)} samples")

logger.info("Processing trajectories...")
trajs = []
for idx, traj in enumerate(webshop_dataset):
    conversations = traj["conversations"][2:]  # Skip first 2 system messages
    traj_log = []
    
    # Extract task from first human message
    first_msg = conversations[0]["value"]
    # WebShop format: "WebShop [SEP] Instruction: [SEP] ... [SEP] Search"
    task_match = re.search(r'Instruction:\s*\[SEP\]\s*(.+?)\s*\[SEP\]', first_msg)
    if task_match:
        task = task_match.group(1).strip()
    else:
        # Fallback: use first line
        task = first_msg.split("\n")[0].strip()
    
    for i in range(0, len(conversations), 2):
        obs = conversations[i]["value"].strip()
        llm_action = conversations[i + 1]["value"]
        # Extract action from "Action:\nclick[...]" or "Action:\nsearch[...]"
        action_match = re.search(r'Action:\s*(.+?)(?:\n|$)', llm_action, re.DOTALL)
        if action_match:
            action = action_match.group(1).strip()
        else:
            action = llm_action.strip()
        traj_log.append({"observation": obs, "action": action})
    
    if len(traj_log) < 30:
        trajs.append({"task": task, "traj": traj_log})

logger.info(f"Filtered trajectories (len < 30): {len(trajs)} / {len(webshop_dataset)}")
random.shuffle(trajs)
logger.info("Trajectories shuffled")

def llm(prompt, model, temperature=0.0, max_tokens=1024, retries=3):
    for attempt in range(retries):
        try:
            logger.debug(f"LLM call attempt {attempt + 1}/{retries}")
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            logger.debug(f"LLM call successful")
            return response.choices[0].message.content
        except Exception as e:
            logger.warning(f"LLM call failed (attempt {attempt + 1}/{retries}): {e}")
            time.sleep(2**attempt)
    logger.error(f"LLM call failed after {retries} retries")
    return None


def llm_json(prompt, model, temperature=0.0, max_tokens=1024, retries=3):
    for attempt in range(retries):
        try:
            logger.debug(f"LLM JSON call attempt {attempt + 1}/{retries}")
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = (
                response.choices[0].message.content
                .replace("```json", "")
                .replace("```", "")
                .strip()
            )
            result = json.loads(content)
            logger.debug(f"LLM JSON call successful")
            return result
        except json.JSONDecodeError as e:
            logger.warning(f"JSON decode error (attempt {attempt + 1}/{retries}): {e}")
            time.sleep(2**attempt)
        except Exception as e:
            logger.warning(f"LLM JSON call failed (attempt {attempt + 1}/{retries}): {e}")
            time.sleep(2**attempt)
    
    logger.error(f"LLM JSON call failed after {retries} retries")
    return []


def merge(res, traj):
    if len(res) != len(traj):
        print(f"Length mismatch: {len(res)} vs {len(traj)}")
        return False, None

    if "action" not in res[0]:
        print("Missing 'action' in the response structure.")
        return False, None

    output = []
    for a, b in zip(res, traj):
        if a["action"] != b["action"]:
            print(f"Action mismatch: {a['action']} vs {b['action']}")
            return False, None
        # First step needs planning, subsequent steps don't
        reason = a.get("reason", "")
        output.append(
            {
                "obs": b["observation"],
                "reason": reason,
                "action": a["action"],
            }
        )
    return True, output


meta_traj = []
sft_data = []

logger.info(f"Starting processing {min(NUM_TRAJS, len(trajs))} trajectories...")

for traj_idx, traj in enumerate(trajs[:NUM_TRAJS]):
    logger.info(f"Processing trajectory {traj_idx + 1}/{min(NUM_TRAJS, len(trajs))}")
    logger.info(f"Task: {traj['task'][:100]}...")
    
    prompt = WEBSHOP_TAGGING_TEMPLATE.format(traj=json.dumps(traj["traj"], ensure_ascii=False))
    res = llm_json(prompt, MODEL)
    valid, res = merge(res, traj["traj"])

    if not valid:
        logger.warning(f"Invalid response for task: {traj['task'][:100]}...")
        logger.warning(f"Response: {res}")
        continue

    if valid:
        logger.info(f"Trajectory {traj_idx + 1} valid, processing {len(res)} steps...")
        meta_traj.append({"task": traj["task"], "traj": res})

        step_level_data = []
        latest_planning = "No plan."
        for i, item in enumerate(res):
            if (i + 1) % 10 == 0 or i == 0:
                logger.debug(f"Processing step {i + 1}/{len(res)}")
            if i == 0:
                # First step: PLANNER role - output planning + action
                prompt = WEBSHOP_TEMPLATE_NO_HIS_CS.format(
                    task_description=traj["task"],
                    current_observation=item["obs"],
                )
                # First step response: planning + action
                if item["reason"] and "<planning>" in item["reason"]:
                    current_planning = re.search(
                        r"<planning>(.*?)</planning>", item["reason"], re.DOTALL
                    )
                    if current_planning:
                        latest_planning = current_planning.group(1).strip()
                    response = f"{item['reason']}\n<action>{item['action']}</action>\n"
                else:
                    # Default format if no planning
                    response = f"<planning>Step 1: Analyze the task. Step 2: Search for products. Step 3: Select and purchase.</planning>\n<action>{item['action']}</action>\n"
            else:
                # Subsequent steps: EXECUTOR role - only output action
                action_history = "\n".join(
                    [
                        f"[Observation {j + 1}: '{res[j]['obs']}', Action {j + 1}: '{res[j]['action']}']"
                        for j in range(i)
                    ]
                )
                prompt = WEBSHOP_TEMPLATE_CS.format(
                    task_description=traj["task"],
                    step_count=i,
                    history_length=i,
                    action_history=action_history,
                    current_step=i + 1,
                    current_observation=item["obs"],
                    planning=latest_planning,
                )
                # Subsequent steps response: only action, no reasoning
                response = f"<action>{item['action']}</action>\n"

            step_level_data.append(
                {
                    "step": i + 1,
                    "obs": item["obs"],
                    "prompt": prompt,
                    "response": response,
                }
            )

        sft_data.append({"task": traj["task"], "done": "True", "data": step_level_data})
        logger.info(f"Trajectory {traj_idx + 1} completed. Total SFT data: {len(sft_data)}")

logger.info(f"Processing complete. Valid trajectories: {len(meta_traj)}/{min(NUM_TRAJS, len(trajs))}")
logger.info(f"Saving data to {SAVE_PATH}...")

with open(SAVE_PATH, "w", encoding="utf-8") as f:
    json.dump(sft_data, f, ensure_ascii=False, indent=4)

logger.info(f"Data saved successfully. Total samples: {len(sft_data)}")
