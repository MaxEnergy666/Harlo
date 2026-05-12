#!/usr/bin/env python3
"""
Debug script for fsdp_sft_trainer
This script allows you to debug the trainer with the same parameters as run_deepseek_6b7.sh

Usage:
    # Method 1: Direct execution
    python debug_fsdp_sft_trainer.py
    
    # Method 2: With environment variables
    DEBUG_NPROC_PER_NODE=1 DEBUG_SAVE_PATH=/path/to/save python debug_fsdp_sft_trainer.py
    
    # Method 3: In VS Code
    - Set breakpoints in fsdp_sft_trainer.py
    - Select "Debug FSDP SFT Trainer (Single GPU)" configuration
    - Press F5
"""
import os
import sys

# Set environment variables
os.environ["NCCL_DEBUG"] = "WARN"
os.environ["TOKENIZERS_PARALLELISM"] = "true"

# Set default values (can be overridden by environment variables)
HOME = os.environ.get("HOME", "/root")
nproc_per_node = int(os.environ.get("DEBUG_NPROC_PER_NODE", "1"))
save_path = os.environ.get("DEBUG_SAVE_PATH", f"{HOME}/checkpoints/debug_sft")

# Build sys.argv for Hydra
# Hydra expects: python -m verl.trainer.fsdp_sft_trainer key1=value1 key2=value2 ...
# We need to set sys.argv[0] to the script name and add arguments
original_argv = sys.argv.copy()
sys.argv = [
    __file__,  # Script name
    f"data.train_files={HOME}/data/gsm8k/train.parquet",
    f"data.val_files={HOME}/data/gsm8k/test.parquet",
    "data.prompt_key=extra_info",
    "data.response_key=extra_info",
    "data.prompt_dict_keys=['question']",
    "+data.response_dict_keys=['answer']",
    "data.micro_batch_size_per_gpu=4",
    "model.partial_pretrain=jingyaogong/MiniMind2",
    f"trainer.default_local_dir={save_path}",
    "trainer.project_name=gsm8k-sft",
    "trainer.experiment_name=gsm8k-sft-deepseek-coder-6.7b-instruct",
    "trainer.total_epochs=4",
    "trainer.logger=['console']",  # Use console only for debugging, remove wandb
    "trainer.default_hdfs_dir=null",
    # Add minimal training steps for quick debugging
    "trainer.total_training_steps=2",  # Only 2 steps for quick debugging
]

# For single GPU debugging, we can run directly without torchrun
# For multi-GPU, you still need torchrun
if nproc_per_node == 1:
    print("=" * 80)
    print("Running in SINGLE GPU DEBUG MODE")
    print("=" * 80)
    print(f"Save path: {save_path}")
    print(f"Arguments: {sys.argv[1:]}")
    print("=" * 80)
    
    # Set environment variables for single GPU mode
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    os.environ["RANK"] = "0"
    os.environ["LOCAL_RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    
    # Import the module and run it
    # We need to modify sys.argv[0] to make Hydra think it's being run as a module
    import importlib.util
    import importlib
    
    # Change to the module's directory context
    module_name = "verl.trainer.fsdp_sft_trainer"
    
    # Temporarily change sys.argv[0] to simulate module execution
    original_argv0 = sys.argv[0]
    sys.argv[0] = f"-m {module_name}"
    
    try:
        # Import and run the module
        import runpy
        runpy.run_module(module_name, run_name="__main__", alter_sys=True)
    finally:
        # Restore original argv
        sys.argv[0] = original_argv0
        sys.argv = original_argv
else:
    print("=" * 80)
    print(f"Multi-GPU mode detected (nproc_per_node={nproc_per_node})")
    print("For multi-GPU debugging, use torchrun with debugpy:")
    print("=" * 80)
    print("torchrun --standalone --nnodes=1 --nproc_per_node=1 \\")
    print("    -m verl.trainer.fsdp_sft_trainer \\")
    for arg in sys.argv[1:]:
        print(f"    {arg} \\")
    print("=" * 80)
    sys.exit(1)

