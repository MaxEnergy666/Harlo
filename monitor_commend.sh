#!/bin/bash

# 默认模式（不关机）
# ./monitor_command.sh

# 启用自动关机功能（默认等待1小时）
# ./monitor_command.sh --shutdown-on-missing

# 启用自动关机功能，自定义等待时间（例如等待2小时）
# ./monitor_command.sh --shutdown-on-missing --shutdown-wait-time 7200


# ==================== 配置区 ====================
# 监控命令（用于检查进程是否在运行）
# 可以是命令的关键字，脚本会通过 ps 或 pgrep 查找包含该关键字的进程
MONITOR_COMMAND="examples/gigpo_trainer/run_alfworld_A800_val.sh"

# 检查间隔（秒）
CHECK_INTERVAL=60  # 默认5分钟，可根据需要修改

# 项目目录
PROJECT_DIR="/root/autodl-tmp/liuxc/verl-agent-yuanma"

# 日志文件
LOG_FILE="logs/monitor_command.log"

# 邮件配置
EMAIL_TO="610953596@qq.com"  # 收件人邮箱
EMAIL_SUBJECT="进程监控警告：$MONITOR_COMMAND 未运行"  # 邮件主题
HOSTNAME="015服务器"  # 服务器标识

# SMTP配置
USE_SMTP="yes"  # 设置为 "yes" 启用SMTP发送
SMTP_SERVER="smtp.qq.com"
SMTP_PORT="587"
SMTP_USER="610953596@qq.com"
SMTP_PASSWORD="lmyrnwazlhtmbaja"  # 请替换为你的授权码
EMAIL_FROM="610953596@qq.com"

# 邮件内容模板（可以使用变量：$MONITOR_COMMAND, $CHECK_TIME, $HOSTNAME）
EMAIL_BODY_TEMPLATE="警告：监控的进程未运行！

服务器: $HOSTNAME
检查时间: {CHECK_TIME}
监控命令: $MONITOR_COMMAND

进程状态: 未找到运行中的进程

请检查：
1. 进程是否已停止
2. 进程是否崩溃
3. 是否需要重启进程

日志文件: $LOG_FILE
项目目录: $PROJECT_DIR"

# 是否启用邮件去重（避免短时间内重复发送邮件）
ENABLE_EMAIL_DEDUP="yes"  # 设置为 "yes" 启用去重
EMAIL_SENT_FILE="logs/monitor_command_email_sent.txt"  # 邮件已发送标记文件
EMAIL_DEDUP_INTERVAL=1200  # 去重间隔（秒），默认1小时内不重复发送

# 是否在进程缺失时关机（默认不启用）
SHUTDOWN_ON_MISSING="no"  # 设置为 "yes" 启用关机功能
SHUTDOWN_WAIT_TIME=1800  # 等待时间（秒），默认1小时（3600秒）

# ==================== 函数定义 ====================

# 确保日志目录存在
mkdir -p logs

# 日志函数
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$LOG_FILE"
}

# 发送邮件函数（使用独立的Python脚本）
send_email_smtp() {
    local subject="$1"
    local body="$2"
    
    # 创建临时文件存储邮件正文
    local temp_body_file=$(mktemp)
    echo "$body" > "$temp_body_file"
    
    # 获取脚本所在目录
    local script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    local python_script="${script_dir}/send_email.py"
    
    # 检查 Python 脚本是否存在
    if [ ! -f "$python_script" ]; then
        log "WARNING: send_email.py not found at $python_script, trying to use system mail command instead."
        return 1
    fi
    
    # 调用独立的Python脚本发送邮件
    python3 "$python_script" \
        --from "$EMAIL_FROM" \
        --to "$EMAIL_TO" \
        --server "$SMTP_SERVER" \
        --port "$SMTP_PORT" \
        --user "$SMTP_USER" \
        --password "$SMTP_PASSWORD" \
        --subject "$subject" \
        --body-file "$temp_body_file" 2>&1
    
    local exit_code=$?
    # 清理临时文件
    rm -f "$temp_body_file"
    return $exit_code
}

# 发送邮件函数
send_email() {
    local subject="$1"
    local body="$2"
    local mail_output
    local mail_exit_code
    
    # 如果启用了SMTP，优先使用SMTP发送
    if [ "${USE_SMTP:-no}" = "yes" ]; then
        log "尝试使用SMTP发送邮件..."
        mail_output=$(send_email_smtp "$subject" "$body" 2>&1)
        mail_exit_code=$?
        if [ -n "$mail_output" ]; then
            log "SMTP output: $mail_output"
        fi
        if [ $mail_exit_code -eq 0 ]; then
            log "SMTP邮件发送成功"
            return 0
        else
            log "SMTP发送失败，尝试使用系统mail命令..."
        fi
    fi
    
    # 尝试使用 mail 命令发送邮件
    if command -v mail >/dev/null 2>&1; then
        mail_output=$(echo "$body" | mail -s "$subject" "$EMAIL_TO" 2>&1)
        mail_exit_code=$?
        if [ -n "$mail_output" ]; then
            log "Mail output: $mail_output"
        fi
        if [ $mail_exit_code -eq 0 ]; then
            log "系统mail命令发送成功"
            return 0
        else
            log "Mail command failed with exit code: $mail_exit_code"
        fi
    # 尝试使用 sendmail 命令
    elif command -v sendmail >/dev/null 2>&1; then
        mail_output=$({
            echo "To: $EMAIL_TO"
            echo "Subject: $subject"
            echo ""
            echo "$body"
        } | sendmail "$EMAIL_TO" 2>&1)
        mail_exit_code=$?
        if [ -n "$mail_output" ]; then
            log "Sendmail output: $mail_output"
        fi
        if [ $mail_exit_code -eq 0 ]; then
            log "Sendmail命令发送成功"
            return 0
        else
            log "Sendmail command failed with exit code: $mail_exit_code"
        fi
    else
        log "ERROR: 未找到 mail 或 sendmail 命令，且SMTP未配置，无法发送邮件。"
        log "请配置SMTP参数或安装mailutils并配置邮件服务。"
        return 1
    fi
}

# 检查邮件是否在去重间隔内已发送
is_email_sent_recently() {
    if [ "${ENABLE_EMAIL_DEDUP:-no}" != "yes" ]; then
        return 1  # 未启用去重，返回false（可以发送）
    fi
    
    if [ ! -f "$EMAIL_SENT_FILE" ]; then
        return 1  # 文件不存在，返回false（可以发送）
    fi
    
    # 读取上次发送时间
    local last_sent_time=$(cat "$EMAIL_SENT_FILE" 2>/dev/null)
    if [ -z "$last_sent_time" ]; then
        return 1  # 文件为空，返回false（可以发送）
    fi
    
    # 计算时间差
    local current_time=$(date +%s)
    local time_diff=$((current_time - last_sent_time))
    
    if [ $time_diff -lt $EMAIL_DEDUP_INTERVAL ]; then
        log "邮件在去重间隔内（${time_diff}秒前已发送），跳过发送"
        return 0  # 在去重间隔内，返回true（不发送）
    else
        return 1  # 超过去重间隔，返回false（可以发送）
    fi
}

# 标记邮件已发送
mark_email_sent() {
    if [ "${ENABLE_EMAIL_DEDUP:-yes}" = "yes" ]; then
        date +%s > "$EMAIL_SENT_FILE"
        log "已标记邮件发送时间"
    fi
}

# 检查进程是否在运行
check_process() {
    local cmd="$1"
    local found=0
    
    # 方法1: 使用 pgrep 查找进程（更精确）
    if command -v pgrep >/dev/null 2>&1; then
        # 提取命令的关键部分（去掉路径，只保留文件名和参数）
        local cmd_keywords=$(echo "$cmd" | awk '{print $NF}' | xargs basename 2>/dev/null)
        if pgrep -f "$cmd" >/dev/null 2>&1; then
            found=1
            log "通过 pgrep 找到进程: $cmd"
        fi
    fi
    
    # 方法2: 使用 ps 查找进程（备用方法）
    if [ $found -eq 0 ]; then
        if ps aux | grep -v grep | grep -i "$cmd" >/dev/null 2>&1; then
            found=1
            log "通过 ps 找到进程: $cmd"
        fi
    fi
    
    return $((1 - found))  # 找到返回0，未找到返回1
}

# 获取进程详细信息
get_process_info() {
    local cmd="$1"
    local info=""
    
    # 尝试获取进程ID和详细信息
    if command -v pgrep >/dev/null 2>&1; then
        local pids=$(pgrep -f "$cmd" 2>/dev/null)
        if [ -n "$pids" ]; then
            for pid in $pids; do
                local proc_info=$(ps -p "$pid" -o pid,user,etime,cmd --no-headers 2>/dev/null)
                if [ -n "$proc_info" ]; then
                    info="${info}PID $pid: $proc_info\n"
                fi
            done
        fi
    fi
    
    # 如果 pgrep 没找到，使用 ps
    if [ -z "$info" ]; then
        info=$(ps aux | grep -v grep | grep -i "$cmd" | head -5)
    fi
    
    echo -e "$info"
}

# 解析命令行参数
parse_args() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            --shutdown-on-missing)
                SHUTDOWN_ON_MISSING="yes"
                log "已启用进程缺失时自动关机功能"
                shift
                ;;
            --shutdown-wait-time)
                SHUTDOWN_WAIT_TIME="$2"
                log "设置关机等待时间为: ${SHUTDOWN_WAIT_TIME}秒"
                shift 2
                ;;
            *)
                log "未知参数: $1"
                shift
                ;;
        esac
    done
}

# 关机函数
shutdown_system() {
    local reason="$1"
    log "准备关机，原因: $reason"
    
    # 发送关机通知邮件
    local shutdown_body="系统即将关机

服务器: $HOSTNAME
关机时间: $(date '+%Y-%m-%d %H:%M:%S')
原因: $reason
监控命令: $MONITOR_COMMAND

系统将在1分钟后关机。"
    
    local shutdown_subject="系统关机通知：进程监控检测到进程缺失"
    send_email "$shutdown_subject" "$shutdown_body" || true
    
    # 等待1分钟后关机（给系统时间发送邮件）
    log "等待60秒后关机..."
    sleep 60
    
    # 执行关机命令
    log "执行关机命令: /usr/bin/shutdown -h now"
    /usr/bin/shutdown -h now 2>&1 | tee -a "$LOG_FILE" || {
        log "ERROR: 关机命令执行失败，尝试使用其他方式..."
        # 如果 shutdown 失败，尝试其他方式
        if command -v poweroff >/dev/null 2>&1; then
            log "尝试使用 poweroff 命令..."
            /usr/sbin/poweroff 2>&1 | tee -a "$LOG_FILE" || {
                log "ERROR: 所有关机方式都失败，请手动检查"
            }
        else
            log "ERROR: 未找到 poweroff 命令，请手动检查"
        fi
    }
}

# ==================== 主监控循环 ====================

# 主函数
main() {
    # 解析命令行参数
    parse_args "$@"
    log "=========================================="
    log "监控脚本启动"
    log "=========================================="
    log "监控命令: $MONITOR_COMMAND"
    log "检查间隔: ${CHECK_INTERVAL}秒 ($(($CHECK_INTERVAL / 60))分钟)"
    log "邮件收件人: $EMAIL_TO"
    log "邮件主题: $EMAIL_SUBJECT"
    log "日志文件: $LOG_FILE"
    log "项目目录: $PROJECT_DIR"
    if [ "${ENABLE_EMAIL_DEDUP:-no}" = "yes" ]; then
        log "邮件去重: 已启用 (间隔: ${EMAIL_DEDUP_INTERVAL}秒)"
    else
        log "邮件去重: 未启用"
    fi
    if [ "${SHUTDOWN_ON_MISSING:-no}" = "yes" ]; then
        log "自动关机: 已启用 (等待时间: ${SHUTDOWN_WAIT_TIME}秒 = $(($SHUTDOWN_WAIT_TIME / 60))分钟)"
    else
        log "自动关机: 未启用"
    fi
    log "=========================================="
    
    # 切换到项目目录
    cd "$PROJECT_DIR" || {
        log "ERROR: 无法切换到项目目录: $PROJECT_DIR"
        exit 1
    }
    
    # 发送启动通知邮件
    local startup_body="监控脚本已启动

服务器: $HOSTNAME
启动时间: $(date '+%Y-%m-%d %H:%M:%S')
监控命令: $MONITOR_COMMAND
检查间隔: ${CHECK_INTERVAL}秒
日志文件: $LOG_FILE
项目目录: $PROJECT_DIR

脚本将定期检查进程状态，并在检测到进程未运行时立即发送通知。"
    
    local startup_subject="进程监控脚本启动通知"
    if send_email "$startup_subject" "$startup_body"; then
        log "启动通知邮件发送成功"
    else
        log "启动通知邮件发送失败（继续运行）"
    fi
    
    # 主循环
    while true; do
        local check_time=$(date '+%Y-%m-%d %H:%M:%S')
        log "--- 检查进程状态 (时间: $check_time) ---"
        
        # 检查进程
        if check_process "$MONITOR_COMMAND"; then
            # 进程在运行
            local process_info=$(get_process_info "$MONITOR_COMMAND")
            if [ -n "$process_info" ]; then
                log "✓ 进程正在运行"
                log "进程信息:"
                echo "$process_info" | while IFS= read -r line; do
                    if [ -n "$line" ]; then
                        log "  $line"
                    fi
                done
            else
                log "✓ 进程正在运行（无法获取详细信息）"
            fi
        else
            # 进程未运行
            log "✗ 警告：未找到运行中的进程！"
            
            # 检查是否需要发送邮件（去重检查）
            if ! is_email_sent_recently; then
                log "准备发送警告邮件..."
                
                # 生成邮件正文（替换模板中的变量）
                local email_body=$(echo "$EMAIL_BODY_TEMPLATE" | sed "s/{CHECK_TIME}/$check_time/g")
                
                # 如果启用了自动关机，在邮件中添加提示
                if [ "${SHUTDOWN_ON_MISSING:-no}" = "yes" ]; then
                    email_body="${email_body}

⚠️ 警告：已启用自动关机功能！
如果进程在 ${SHUTDOWN_WAIT_TIME} 秒（$(($SHUTDOWN_WAIT_TIME / 60))分钟）内仍未恢复，系统将自动关机。"
                fi
                
                # 发送邮件
                if send_email "$EMAIL_SUBJECT" "$email_body"; then
                    log "警告邮件发送成功"
                    mark_email_sent
                else
                    log "警告邮件发送失败"
                fi
            else
                log "邮件已在去重间隔内发送过，跳过本次发送"
            fi
            
            # 如果启用了自动关机功能，开始等待倒计时
            if [ "${SHUTDOWN_ON_MISSING:-no}" = "yes" ]; then
                log "已启用自动关机功能，开始等待倒计时..."
                local wait_start_time=$(date +%s)
                local wait_end_time=$((wait_start_time + SHUTDOWN_WAIT_TIME))
                local remaining_time=$SHUTDOWN_WAIT_TIME
                
                # 在等待期间持续检查进程是否恢复
                while [ $remaining_time -gt 0 ]; do
                    log "等待进程恢复，剩余时间: ${remaining_time}秒 ($(($remaining_time / 60))分钟)"
                    
                    # 每30秒检查一次进程是否恢复
                    local check_interval=30
                    if [ $remaining_time -lt $check_interval ]; then
                        check_interval=$remaining_time
                    fi
                    
                    sleep $check_interval
                    remaining_time=$((wait_end_time - $(date +%s)))
                    
                    # 检查进程是否已恢复
                    if check_process "$MONITOR_COMMAND"; then
                        log "✓ 进程已恢复！取消关机计划"
                        local process_info=$(get_process_info "$MONITOR_COMMAND")
                        if [ -n "$process_info" ]; then
                            log "进程信息:"
                            echo "$process_info" | while IFS= read -r line; do
                                if [ -n "$line" ]; then
                                    log "  $line"
                                fi
                            done
                        fi
                        
                        # 发送恢复通知邮件
                        local recovery_body="进程已恢复，取消关机计划

服务器: $HOSTNAME
恢复时间: $(date '+%Y-%m-%d %H:%M:%S')
监控命令: $MONITOR_COMMAND

进程已重新运行，系统不会关机。"
                        
                        local recovery_subject="进程监控：进程已恢复，取消关机"
                        send_email "$recovery_subject" "$recovery_body" || true
                        break
                    fi
                done
                
                # 如果等待时间结束，进程仍未恢复，执行关机
                if [ $remaining_time -le 0 ]; then
                    log "等待时间已到，进程仍未恢复，准备关机..."
                    shutdown_system "监控的进程在 ${SHUTDOWN_WAIT_TIME} 秒内未恢复"
                fi
            fi
        fi
        
        log "等待 ${CHECK_INTERVAL} 秒后进行下次检查..."
        sleep "$CHECK_INTERVAL"
    done
}

# 捕获退出信号，记录日志
trap 'log "监控脚本被终止"; exit 0' SIGTERM SIGINT

# 运行主函数，传递所有命令行参数
main "$@"
