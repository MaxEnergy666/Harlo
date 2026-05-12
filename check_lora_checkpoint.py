#!/usr/bin/env python3
"""
诊断LoRA checkpoint加载问题的脚本
"""
import os
import glob
import json
from pathlib import Path

def check_checkpoint_structure(checkpoint_dir):
    """检查checkpoint目录结构"""
    print(f"\n检查checkpoint目录: {checkpoint_dir}")
    print("=" * 80)
    
    if not os.path.exists(checkpoint_dir):
        print(f"✗ 目录不存在: {checkpoint_dir}")
        return False
    
    actor_dir = os.path.join(checkpoint_dir, "actor")
    if not os.path.exists(actor_dir):
        print(f"✗ actor目录不存在: {actor_dir}")
        return False
    
    # 检查完整的模型checkpoint文件
    model_files = glob.glob(os.path.join(actor_dir, "model_world_size_*_rank_*.pt"))
    optim_files = glob.glob(os.path.join(actor_dir, "optim_world_size_*_rank_*.pt"))
    extra_files = glob.glob(os.path.join(actor_dir, "extra_state_world_size_*_rank_*.pt"))
    
    has_full_checkpoint = len(model_files) > 0
    
    print(f"\n1. 完整模型checkpoint检查:")
    if has_full_checkpoint:
        print(f"   ✓ 找到 {len(model_files)} 个模型文件")
        print(f"   ✓ 找到 {len(optim_files)} 个优化器文件")
        print(f"   ✓ 找到 {len(extra_files)} 个额外状态文件")
        print(f"   → 这是完整的checkpoint，可以使用 load_lora_only=False")
    else:
        print(f"   ✗ 没有找到完整的模型checkpoint文件")
        print(f"   → 这是只保存LoRA的checkpoint，只能使用 load_lora_only=True")
    
    # 检查LoRA adapter
    lora_actor_path = os.path.join(actor_dir, "lora_adapter", "actor", "adapter_model.safetensors")
    lora_inverse_path = os.path.join(actor_dir, "lora_adapter", "inverse", "adapter_model.safetensors")
    
    print(f"\n2. LoRA adapter检查:")
    if os.path.exists(lora_actor_path):
        file_size = os.path.getsize(lora_actor_path) / (1024 * 1024)  # MB
        print(f"   ✓ actor adapter存在: {lora_actor_path} ({file_size:.2f} MB)")
        
        # 读取adapter配置
        config_path = os.path.join(actor_dir, "lora_adapter", "actor", "adapter_config.json")
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
            print(f"   → LoRA rank: {config.get('r', 'N/A')}")
            print(f"   → LoRA alpha: {config.get('lora_alpha', 'N/A')}")
            print(f"   → Target modules: {config.get('target_modules', 'N/A')}")
    else:
        print(f"   ✗ actor adapter不存在: {lora_actor_path}")
    
    if os.path.exists(lora_inverse_path):
        file_size = os.path.getsize(lora_inverse_path) / (1024 * 1024)  # MB
        print(f"   ✓ inverse adapter存在: {lora_inverse_path} ({file_size:.2f} MB)")
    else:
        print(f"   ✗ inverse adapter不存在: {lora_inverse_path}")
    
    # 检查inverse optimizer
    inv_opt_path = os.path.join(actor_dir, "inverse_optimizer.pt")
    print(f"\n3. Inverse optimizer检查:")
    if os.path.exists(inv_opt_path):
        file_size = os.path.getsize(inv_opt_path) / (1024 * 1024)  # MB
        print(f"   ✓ inverse optimizer存在: {inv_opt_path} ({file_size:.2f} MB)")
    else:
        print(f"   ✗ inverse optimizer不存在: {inv_opt_path}")
    
    # 总结和建议
    print(f"\n" + "=" * 80)
    print("诊断结果和建议:")
    print("=" * 80)
    
    if has_full_checkpoint:
        print("✓ 这是完整的checkpoint（包含base model + LoRA + optimizer）")
        print("  建议:")
        print("  - 使用 load_lora_only=False 来加载完整模型")
        print("  - 这样可以确保base model的所有更新都被正确加载")
    else:
        print("⚠ 这是只保存LoRA的checkpoint（不包含base model的更新）")
        print("  建议:")
        print("  - 如果训练时base model没有被更新，可以使用 load_lora_only=True")
        print("  - 如果训练时base model被更新了（如embedding层），需要:")
        print("    1. 重新训练并设置 save_lora_only=False")
        print("    2. 或者确保训练时base model完全冻结")
    
    return has_full_checkpoint

def main():
    import sys
    
    # 默认检查最新的checkpoint
    base_dir = "/root/autodl-tmp/liuxc/Verl-agent-Reverse/checkpoints/verl_agent_alfworld/sft_1024_7b_0.1_pred_0114"
    
    if len(sys.argv) > 1:
        checkpoint_dir = sys.argv[1]
    else:
        # 读取最新的checkpoint
        latest_file = os.path.join(base_dir, "latest_checkpointed_iteration.txt")
        if os.path.exists(latest_file):
            with open(latest_file, 'r') as f:
                latest_step = f.read().strip()
            checkpoint_dir = os.path.join(base_dir, f"global_step_{latest_step}")
        else:
            # 查找所有checkpoint目录
            checkpoints = sorted(glob.glob(os.path.join(base_dir, "global_step_*")))
            if checkpoints:
                checkpoint_dir = checkpoints[-1]
                print(f"未找到latest_checkpointed_iteration.txt，使用最新的checkpoint: {checkpoint_dir}")
            else:
                print(f"未找到任何checkpoint目录")
                return
    
    check_checkpoint_structure(checkpoint_dir)
    
    # 检查多个checkpoint
    print(f"\n\n检查所有checkpoint目录:")
    print("=" * 80)
    all_checkpoints = sorted(glob.glob(os.path.join(base_dir, "global_step_*")))
    for ckpt_dir in all_checkpoints:
        step = os.path.basename(ckpt_dir)
        actor_dir = os.path.join(ckpt_dir, "actor")
        if os.path.exists(actor_dir):
            has_full = len(glob.glob(os.path.join(actor_dir, "model_world_size_*_rank_*.pt"))) > 0
            has_lora = os.path.exists(os.path.join(actor_dir, "lora_adapter", "actor", "adapter_model.safetensors"))
            status = "完整" if has_full else ("LoRA" if has_lora else "空")
            print(f"  {step}: {status}")

if __name__ == "__main__":
    main()
