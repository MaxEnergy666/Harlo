import json
from datasets import Dataset
import os

# 读取 JSON 文件
json_path = "/root/EXPERIMENT.TA.Webshop/data/webshop_train.json"
output_dir = "/root/EXPERIMENT.TA.Webshop/data/webshop_expert_traj"

print(f"Reading {json_path}...")
with open(json_path, "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Total samples: {len(data)}")

# 数据已经是正确的格式，直接转换为 Dataset
# 格式: [{"conversations": [...], "item_id": "..."}, ...]

# 创建 Hugging Face Dataset
dataset = Dataset.from_list(data)

print(f"Dataset columns: {dataset.column_names}")
print(f"Dataset size: {len(dataset)}")

# 保存为 Arrow 格式
os.makedirs(output_dir, exist_ok=True)
dataset.save_to_disk(output_dir)

print(f"Dataset saved to {output_dir}")

# 验证保存的数据
from datasets import load_from_disk
loaded_dataset = load_from_disk(output_dir)
print(f"Verification - Loaded dataset size: {len(loaded_dataset)}")
print(f"First item item_id: {loaded_dataset[0]['item_id']}")
print(f"First item conversations length: {len(loaded_dataset[0]['conversations'])}")
