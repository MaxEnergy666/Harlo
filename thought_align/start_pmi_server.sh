#!/bin/bash
# PMI 服务启动脚本
# 在训练启动前手动运行此脚本

# 设置 CUDA 设备为 2 号卡
export CUDA_VISIBLE_DEVICES=2

# 设置 PMI 服务端口
export PMI_SERVER_PORT=8080

# 可选：设置模型路径
# export PMI_MODEL_PATH="/root/autodl-fs/Qwen2.5-1.5B"
# export PMI_LMI_MODEL_PATH="/root/EXPERIMENT.TA.Webshop/thought_align/pmi_model.pt"
# export PMI_STATES_DIR="/root/EXPERIMENT.TA.Webshop/thought_align/training_states"

echo "Starting PMI Server on CUDA device 2..."
echo "Server will listen on port ${PMI_SERVER_PORT}"

# 启动服务
cd /root/EXPERIMENT.TA.Webshop/thought_align
python pmi_server.py \
    --device cuda:0 \
    --port ${PMI_SERVER_PORT} \
    --host 0.0.0.0

echo "PMI Server stopped."
