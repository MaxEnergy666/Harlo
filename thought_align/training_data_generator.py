#!/usr/bin/env python3
"""
Training Data Generator for Thought Alignment

从 WebShop 日志文件中提取 planner-executor 配对，生成训练数据。
"""

import json
import os
import glob
from pathlib import Path
from typing import List, Dict, Any, Optional


def extract_thought_and_action(action_text: str) -> tuple:
    """
    从 executor 的 action 中提取 thought 和 action
    
    Args:
        action_text: 包含 <think> 和 <action> 标签的文本
        
    Returns:
        (thought, action) 元组
    """
    thought = ""
    action = ""
    
    # 提取 <think> 内容
    if "<think>" in action_text and "</think>" in action_text:
        start = action_text.find("<think>") + len("<think>")
        end = action_text.find("</think>")
        thought = action_text[start:end].strip()
    
    # 提取 <action> 内容
    if "<action>" in action_text and "</action>" in action_text:
        start = action_text.find("<action>") + len("<action>")
        end = action_text.find("</action>")
        action = action_text[start:end].strip()
    
    return thought, action


def pair_planner_executor(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    将 planner 和 executor 记录配对
    
    训练数据格式:
    - planner_input: planner 的 input_text
    - planner_output: planner 的 action
    - executor_input: executor 的 input_text
    - executor_output: executor 的 action (包含完整 <think> 和 <action> 标签)
    
    Args:
        records: 所有记录列表
        
    Returns:
        配对后的训练数据列表
    """
    pairs = []
    i = 0
    
    while i < len(records):
        record = records[i]
        agent_type = record.get("agent_type", "")
        
        if agent_type == "planner":
            # 查找下一个 executor 记录
            planner_record = record
            j = i + 1
            executor_record = None
            
            while j < len(records):
                if records[j].get("agent_type") == "executor":
                    executor_record = records[j]
                    break
                j += 1
            
            if executor_record:
                # 构建训练数据样本
                training_sample = {
                    "planner_input": planner_record.get("input_text", ""),
                    "planner_output": planner_record.get("action", ""),
                    "executor_input": executor_record.get("input_text", ""),
                    "executor_output": executor_record.get("action", ""),
                    "metadata": {
                        "planner_step": planner_record.get("step"),
                        "executor_step": executor_record.get("step"),
                        "environment_id": planner_record.get("environment_id"),
                        "batch_id": planner_record.get("batch_id"),
                        "timestamp": executor_record.get("timestamp")
                    }
                }
                
                pairs.append(training_sample)
                i = j + 1  # 跳到 executor 之后
            else:
                i += 1
        else:
            i += 1
    
    return pairs


def parse_jsonl_file(file_path: str) -> List[Dict[str, Any]]:
    """
    解析单个 JSONL 文件
    
    Args:
        file_path: JSONL 文件路径
        
    Returns:
        解析后的记录列表
    """
    records = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    record = json.loads(line)
                    records.append(record)
                except json.JSONDecodeError as e:
                    print(f"Warning: Failed to parse JSON line in {file_path}: {e}")
    return records


def process_single_file(input_file: str, output_file: str) -> int:
    """
    处理单个 JSONL 文件并生成训练数据
    
    Args:
        input_file: 输入 JSONL 文件路径
        output_file: 输出 JSONL 文件路径
        
    Returns:
        生成的训练样本数量
    """
    records = parse_jsonl_file(input_file)
    pairs = pair_planner_executor(records)
    
    # 写入输出文件
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        for sample in pairs:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')
    
    return len(pairs)


def find_all_jsonl_files(batch_dir: str) -> List[str]:
    """
    查找目录下所有 JSONL 文件
    
    Args:
        batch_dir: 批次目录路径
        
    Returns:
        JSONL 文件路径列表
    """
    pattern = os.path.join(batch_dir, "*.jsonl")
    return glob.glob(pattern)


def generate_training_data(
    batch_dir: str,
    output_dir: str,
    output_filename: str = "training_data.jsonl"
) -> Dict[str, Any]:
    """
    从批次目录生成训练数据
    
    Args:
        batch_dir: 批次日志目录路径
        output_dir: 输出目录
        output_filename: 输出文件名
        
    Returns:
        统计信息字典
    """
    # 查找所有 JSONL 文件
    jsonl_files = find_all_jsonl_files(batch_dir)
    
    if not jsonl_files:
        print(f"Warning: No JSONL files found in {batch_dir}")
        return {"total_samples": 0, "files_processed": 0}
    
    print(f"Found {len(jsonl_files)} JSONL files in {batch_dir}")
    
    all_samples = []
    file_stats = []
    
    for input_file in sorted(jsonl_files):
        filename = os.path.basename(input_file)
        print(f"Processing: {filename}")
        
        records = parse_jsonl_file(input_file)
        pairs = pair_planner_executor(records)
        
        for sample in pairs:
            sample["metadata"]["source_file"] = filename
        
        all_samples.extend(pairs)
        file_stats.append({
            "file": filename,
            "samples": len(pairs)
        })
        print(f"  -> Generated {len(pairs)} training samples")
    
    # 写入合并的输出文件
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, output_filename)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for sample in all_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')
    
    print(f"\nTotal training samples: {len(all_samples)}")
    print(f"Output saved to: {output_path}")
    
    return {
        "total_samples": len(all_samples),
        "files_processed": len(jsonl_files),
        "file_stats": file_stats,
        "output_path": output_path
    }


def generate_training_data_multi_batch(
    batch_dirs: List[str],
    output_dir: str,
    output_filename: str = "training_data.jsonl"
) -> Dict[str, Any]:
    """
    从多个批次目录生成训练数据

    Args:
        batch_dirs: 批次目录路径列表
        output_dir: 输出目录
        output_filename: 输出文件名

    Returns:
        统计信息字典
    """
    all_samples = []
    batch_stats = []
    total_files = 0

    for batch_dir in sorted(batch_dirs):
        if not os.path.exists(batch_dir):
            print(f"Warning: Batch directory not found, skipping: {batch_dir}")
            continue

        batch_name = os.path.basename(batch_dir)
        print(f"\nProcessing batch: {batch_name}")

        # 查找该批次下的所有 JSONL 文件
        jsonl_files = find_all_jsonl_files(batch_dir)

        if not jsonl_files:
            print(f"  Warning: No JSONL files found in {batch_dir}")
            continue

        print(f"  Found {len(jsonl_files)} JSONL files")

        batch_samples = []
        file_stats = []

        for input_file in sorted(jsonl_files):
            filename = os.path.basename(input_file)

            records = parse_jsonl_file(input_file)
            pairs = pair_planner_executor(records)

            for sample in pairs:
                sample["metadata"]["source_file"] = filename
                sample["metadata"]["batch_name"] = batch_name

            batch_samples.extend(pairs)
            file_stats.append({
                "file": filename,
                "samples": len(pairs)
            })

        all_samples.extend(batch_samples)
        total_files += len(jsonl_files)

        batch_stats.append({
            "batch_name": batch_name,
            "files": len(jsonl_files),
            "samples": len(batch_samples),
            "file_stats": file_stats
        })

        print(f"  -> Generated {len(batch_samples)} training samples from {batch_name}")

    # 写入合并的输出文件
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, output_filename)

    with open(output_path, 'w', encoding='utf-8') as f:
        for sample in all_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    print(f"\n{'='*50}")
    print(f"Total training samples: {len(all_samples)}")
    print(f"Total files processed: {total_files}")
    print(f"Total batches: {len(batch_stats)}")
    print(f"Output saved to: {output_path}")
    print(f"{'='*50}")

    return {
        "total_samples": len(all_samples),
        "total_files": total_files,
        "total_batches": len(batch_stats),
        "batch_stats": batch_stats,
        "output_path": output_path
    }


def main():
    """主函数"""
    # 配置路径
    base_dir = "/root/EXPERIMENT.TA.Webshop"
    logs_dir = os.path.join(base_dir, "logs")
    output_dir = os.path.join(base_dir, "thought_align")

    # 查找所有 batch 目录（限制最多10个）
    batch_dirs = []
    if os.path.exists(logs_dir):
        for item in os.listdir(logs_dir):
            item_path = os.path.join(logs_dir, item)
            if os.path.isdir(item_path) and item.startswith("batch_"):
                batch_dirs.append(item_path)

    # 限制最多处理10个batch
    MAX_BATCHES = 10
    if len(batch_dirs) > MAX_BATCHES:
        print(f"Warning: Found {len(batch_dirs)} batches, limiting to first {MAX_BATCHES}")
        batch_dirs = sorted(batch_dirs)[:MAX_BATCHES]

    if not batch_dirs:
        print(f"Error: No batch directories found in {logs_dir}")
        print("Please check if the logs directory exists and contains batch_* folders.")
        return

    print(f"Found {len(batch_dirs)} batch directories:")
    for batch_dir in sorted(batch_dirs):
        print(f"  - {os.path.basename(batch_dir)}")

    # 生成训练数据
    stats = generate_training_data_multi_batch(
        batch_dirs=batch_dirs,
        output_dir=output_dir,
        output_filename="training_data.jsonl"
    )

    # 打印详细统计信息
    print("\n=== Detailed Statistics ===")
    print(f"Total samples: {stats['total_samples']}")
    print(f"Total files: {stats['total_files']}")
    print(f"Total batches: {stats['total_batches']}")

    if stats.get('batch_stats'):
        print("\nPer-batch breakdown:")
        for batch_stat in stats['batch_stats']:
            print(f"\n  {batch_stat['batch_name']}:")
            print(f"    Files: {batch_stat['files']}")
            print(f"    Samples: {batch_stat['samples']}")
            if batch_stat.get('file_stats'):
                print("    File details:")
                for file_stat in batch_stat['file_stats']:
                    print(f"      - {file_stat['file']}: {file_stat['samples']} samples")


if __name__ == "__main__":
    main()
