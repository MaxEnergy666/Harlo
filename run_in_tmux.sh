#!/bin/bash
# 在tmux中运行训练脚本的辅助脚本（带日志）

SESSION_NAME="verl-training"
SCRIPT_PATH="examples/gigpo_trainer/run_webshop_A800.sh"
WORK_DIR="/root/autodl-tmp/liuxc/Verl-agent-Reverse"

# 自动生成带时间戳的日志文件名
LOG_FILE="$WORK_DIR/logs/train_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$WORK_DIR/logs"

# 检查tmux会话是否已存在
if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    echo "Tmux会话 '$SESSION_NAME' 已存在，正在附加...,如果想进去，请复制:  tmux attach-session -t '$SESSION_NAME'"
else
    echo "创建新的tmux会话 '$SESSION_NAME'..."
    echo "日志将保存到: $LOG_FILE"
    cd "$WORK_DIR"
    # 关键修改：将 stdout 和 stderr 重定向到日志文件
    tmux new-session -d -s "$SESSION_NAME" -c "$WORK_DIR" "bash $SCRIPT_PATH > \"$LOG_FILE\" 2>&1"
    echo "会话已创建并在后台运行。使用以下命令查看："
    echo "  tmux attach-session -t $SESSION_NAME"
    echo "或者实时查看日志："
    echo "  tail -f \"$LOG_FILE\""
    echo "日志文件: $LOG_FILE"
fi