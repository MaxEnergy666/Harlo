#!/bin/bash
# 多次运行验证脚本，每次使用不同的seed

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VALID_SCRIPT="$SCRIPT_DIR/examples/gigpo_trainer/run_alfworld_A800_val.sh"
echo "检查: 校验的脚本= '$VALID_SCRIPT'"

# 检查脚本是否存在
if [ ! -f "$VALID_SCRIPT" ]; then
    echo "错误: 找不到脚本 $VALID_SCRIPT"
    exit 1
fi

# 设置seeds数组
seeds=(0 1 2 3)

# 循环调用，每次使用不同的seed
for seed in "${seeds[@]}"; do
    echo "=========================================="
    echo "开始运行，seed=$seed"
    echo "=========================================="
    
    # 调用原始脚本，通过env.seed参数覆盖seed值
    # 注意：需要先传递一个默认的ENGINE参数，然后再传递env.seed参数
    bash "$VALID_SCRIPT" vllm env.seed=$seed "$@"
    
    # 等待当前任务完成再执行下一个
    if [ $? -ne 0 ]; then
        echo "警告: seed=$seed 的运行失败，继续下一个..."
    fi
    
    echo "=========================================="
    echo "seed=$seed 运行完成"
    echo "=========================================="
    echo ""
done

echo "所有seed运行完成！"

echo "运行脚本二"

# 这里替换 checkpoints/verl_agent_alfworld/sft_1024_7b_0.1_pred_0114/latest_checkpointed_iteration.txt 里面的内容替换成100，再跑
CHECKPOINT_FILE="$SCRIPT_DIR/checkpoints/verl_agent_alfworld/sft_1024_7b_0.1_pred_0114/latest_checkpointed_iteration.txt"

# 检查文件是否存在
if [ ! -f "$CHECKPOINT_FILE" ]; then
    echo "警告: 找不到文件 $CHECKPOINT_FILE，尝试创建..."
    # 创建目录（如果不存在）
    mkdir -p "$(dirname "$CHECKPOINT_FILE")"
    # 创建文件并写入100
    echo "100" > "$CHECKPOINT_FILE"
    echo "已创建文件并写入100"
else
    # 备份原文件（可选）
    cp "$CHECKPOINT_FILE" "${CHECKPOINT_FILE}.bak"
    # 将文件内容替换为100
    echo "100" > "$CHECKPOINT_FILE"
    echo "已将 $CHECKPOINT_FILE 的内容替换为100"
fi

# 循环调用，每次使用不同的seed
for seed in "${seeds[@]}"; do
    echo "=========================================="
    echo "开始运行，seed=$seed"
    echo "=========================================="
    
    # 调用原始脚本，通过env.seed参数覆盖seed值
    # 注意：需要先传递一个默认的ENGINE参数，然后再传递env.seed参数
    bash "$VALID_SCRIPT" vllm env.seed=$seed "$@"
    
    # 等待当前任务完成再执行下一个
    if [ $? -ne 0 ]; then
        echo "警告: seed=$seed 的运行失败，继续下一个..."
    fi
    
    echo "=========================================="
    echo "seed=$seed 运行完成"
    echo "=========================================="
    echo ""
done

echo "所有seed运行完成！"
