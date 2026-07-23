# Example workflow for Harlo training (do not run this file directly).
# Set environment variables before running the individual scripts.

# PYTHONPATH should include the repository root
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Cold-start SFT
bash examples/sft/cold_start/run_sciworld_qwen2.5-1.5b.sh

# Harlo RL training
bash examples/harlo_trainer/run_sciworld.sh

# Merge FSDP checkpoints into a HuggingFace-format model
python scripts/model_merger.py merge \
    --backend fsdp \
    --hf_model_path ${COLD_START_MODEL:-/path/to/cold_start_model} \
    --local_dir ${CHECKPOINT_DIR:-./checkpoints}/global_step_N/actor \
    --target_dir ${MERGED_MODEL_DIR:-./checkpoints/merged}
