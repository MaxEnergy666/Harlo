# https://github.com/Tencent/digitalhuman/tree/main/RLVMR

conda activate verl-agent-webshop
source /etc/network_turbo

export PYTHONPATH="/root/EXPERIMENT.TA.Webshop:$PYTHONPATH"

# Prepare cold start data
python scripts/sciworld_prepare.py

# Cold Start
bash examples/sft/cold_start/run_sciworld_qwen2.5-1.5b.sh

# RLVMR
bash examples/rlvmr_trainer/run_sciworld.sh