#!/bin/bash
# ALFWorld 逆动力学模型训练脚本
# 用于冷启动阶段：训练 π²₀(a | s, s')

set -e

# ==================== 配置参数 ====================
# 数据路径
INPUT_JSON="${INPUT_JSON:-cold_start/alfworld_trajectories.json}"
OUTPUT_DATA_DIR="${OUTPUT_DATA_DIR:-~/data/alfworld_inverse_dynamics}"

# 训练参数
NUM_GPUS="${NUM_GPUS:-1}"
CONFIG_NAME="${CONFIG_NAME:-inverse_dynamics_sft}"

# 模型路径（可通过环境变量覆盖）
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}"

# 日志配置（使用wandb记录完整训练日志）
# 可选值: "['console']" 或 "['console','wandb']"
LOGGER="${LOGGER:-['console','wandb']}"

# 实验名称（用于wandb追踪）
PROJECT_NAME="${PROJECT_NAME:-alfworld-inverse-dynamics}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen2.5-1.5b-$(date +%Y%m%d_%H%M%S)}"

# ==================== 步骤1: 数据转换 ====================
echo "=========================================="
echo "步骤1: 将JSON轨迹转换为SFT训练格式"
echo "=========================================="

# 检查输入文件是否存在
if [ ! -f "$INPUT_JSON" ]; then
    echo "错误: 输入文件不存在: $INPUT_JSON"
    echo "请先收集轨迹数据，或指定正确的输入文件路径"
    exit 1
fi

# 创建输出目录
mkdir -p "$(eval echo $OUTPUT_DATA_DIR)"

# 转换数据
python cold_start/convert_traj_to_sft.py \
    --input_json "$INPUT_JSON" \
    --output_path "$(eval echo $OUTPUT_DATA_DIR)/" \
    --val_ratio 0.1

echo ""
echo "数据转换完成！"
echo ""

# ==================== 步骤2: 训练模型 ====================
echo "=========================================="
echo "步骤2: 训练逆动力学模型"
echo "=========================================="

# 设置训练参数
TRAIN_FILES="$(eval echo $OUTPUT_DATA_DIR)/train.parquet"
VAL_FILES="$(eval echo $OUTPUT_DATA_DIR)/val.parquet"

# 检查训练数据是否存在
if [ ! -f "$TRAIN_FILES" ]; then
    echo "错误: 训练数据不存在: $TRAIN_FILES"
    exit 1
fi

# 运行训练
echo "Logger配置: $LOGGER"
echo "项目名称: $PROJECT_NAME"
echo "实验名称: $EXPERIMENT_NAME"
echo ""

torchrun --nproc_per_node=$NUM_GPUS \
    -m verl.trainer.fsdp_sft_trainer \
    --config-name $CONFIG_NAME \
    data.train_files="$TRAIN_FILES" \
    data.val_files="$VAL_FILES" \
    model.partial_pretrain="$MODEL_PATH" \
    trainer.logger="$LOGGER" \
    trainer.project_name="$PROJECT_NAME" \
    trainer.experiment_name="$EXPERIMENT_NAME"

echo ""
echo "=========================================="
echo "训练完成！"
echo "=========================================="
echo ""
echo "训练日志已保存到 wandb 目录:"
echo "  ./wandb/latest-run/files/output.log"
echo ""
echo "可使用以下命令绘制训练曲线:"
echo "  python plot_training_curve.py"
echo "=========================================="
