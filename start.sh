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
python scripts/model_merger.py merge \
    --backend fsdp \
    --hf_model_path /root/autodl-fs/plan-exec-sciworld-qwen1.5b-cold_start \
    --local_dir /root/autodl-tmp/base_qwen2.5-1.5b_L0_0608/global_step_50/actor \
    --target_dir /root/autodl-tmp/base_qwen2.5-1.5b_L0_0608_merged

python scripts/model_merger.py merge \
    --backend fsdp \
    --hf_model_path /root/autodl-fs/plan-exec-sciworld-qwen1.5b-cold_start \
    --local_dir /root/autodl-tmp/ours_qwen2.5-1.5b_L0_0609/global_step_50/actor \
    --target_dir /root/autodl-tmp/ours_qwen2.5-1.5b_L0_0609_merged