#!/usr/bin/env python3
"""
Simplified debug script for fsdp_sft_trainer
This version uses Hydra's compose API directly, avoiding the decorator complexity.

Usage:
    python debug_fsdp_sft_trainer_simple.py
    Or set breakpoints and run in VS Code debugger
"""
import os
import sys

# Set environment variables
os.environ["NCCL_DEBUG"] = "WARN"
os.environ["TOKENIZERS_PARALLELISM"] = "true"

# Set default values
HOME = os.environ.get("HOME", "/root")
save_path = os.environ.get("DEBUG_SAVE_PATH", f"{HOME}/checkpoints/debug_sft")

# Set environment variables for single GPU mode
os.environ["MASTER_ADDR"] = "localhost"
os.environ["MASTER_PORT"] = "29500"
os.environ["RANK"] = "0"
os.environ["LOCAL_RANK"] = "0"
os.environ["WORLD_SIZE"] = "1"

print("=" * 80)
print("Running in SINGLE GPU DEBUG MODE")
print("=" * 80)
print(f"Save path: {save_path}")
print("=" * 80)

# Use Hydra's compose API to create config
from hydra import compose, initialize
from omegaconf import OmegaConf

# Initialize Hydra
# Note: config_path is relative to the current working directory
# When run from workspace root (via VS Code or command line), use "verl/trainer/config"
# The launch.json sets cwd to ${workspaceFolder}, so this path works
with initialize(config_path="verl/trainer/config", version_base=None):
    # Compose the config with overrides
    cfg = compose(
        config_name="sft_trainer",
        overrides=[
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
            "trainer.logger=['console']",
            "trainer.default_hdfs_dir=null",
            "trainer.total_training_steps=2",  # Only 2 steps for quick debugging
        ],
    )
    
    # Now import and call the main function logic directly
    # We need to import the necessary components
    from verl.trainer.fsdp_sft_trainer import (
        FSDPSFTTrainer,
        create_sft_dataset,
    )
    from verl.utils.device import get_device_name
    from verl.utils.distributed import initialize_global_process_group
    from verl.utils.fs import copy_to_local
    from verl.utils import hf_tokenizer
    from torch.distributed.device_mesh import init_device_mesh
    
    # Initialize process group
    device_name = get_device_name()
    local_rank, rank, world_size = initialize_global_process_group()
    
    # Create device meshes
    device_mesh = init_device_mesh(
        device_type=device_name,
        mesh_shape=(world_size,),
        mesh_dim_names=("fsdp",)
    )
    dp_size = world_size // cfg.ulysses_sequence_parallel_size
    ulysses_device_mesh = init_device_mesh(
        device_type=device_name,
        mesh_shape=(dp_size, cfg.ulysses_sequence_parallel_size),
        mesh_dim_names=("dp", "sp")
    )
    
    # Build tokenizer and datasets
    local_model_path = copy_to_local(src=cfg.model.partial_pretrain, verbose=True)
    tokenizer = hf_tokenizer(local_model_path, trust_remote_code=cfg.model.trust_remote_code)
    train_dataset = create_sft_dataset(cfg.data.train_files, cfg.data, tokenizer)
    val_dataset = create_sft_dataset(cfg.data.val_files, cfg.data, tokenizer)
    
    # Create trainer
    trainer = FSDPSFTTrainer(
        config=cfg,
        device_mesh=device_mesh,
        ulysses_device_mesh=ulysses_device_mesh,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        val_dataset=val_dataset
    )
    
    # Run training
    trainer.fit()

