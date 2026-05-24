# https://github.com/Tencent/digitalhuman/tree/main/RLVMR
# 这个文件不允许直接运行

conda activate verl-agent-webshop
source /etc/network_turbo

export PYTHONPATH="/root/EXPERIMENT.TA.Webshop:$PYTHONPATH"

# Prepare cold start data
python scripts/sciworld_prepare.py

# Cold Start
bash examples/sft/cold_start/run_sciworld_qwen2.5-1.5b.sh

# RLVMR
bash examples/rlvmr_trainer/run_sciworld.sh

# merge model
python scripts/model_merger.py \
    --backend fsdp \
    --hf_model_path /root/autodl-tmp/cold_start/sciworld/qwen1.5b/global_step_70 \
    --local_dir /root/autodl-tmp/rlvmr-sciworld-qwen1.5b/global_step_100/actor \
    --target_dir /root/autodl-fs/rlvmr-sciworld-qwen1.5b