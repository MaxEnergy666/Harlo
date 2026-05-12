#!/bin/bash
export WANDB_API_KEY=8e2511bb65cb6178ffc1061b24fded5c9cbccbb8
# xray-ctl start
# 配置区
# 自动检测实例信息
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTANCE_HOSTNAME=$(hostname 2>/dev/null || echo "unknown")
INSTANCE_IP=$(hostname -I 2>/dev/null | awk '{print $1}' || ip addr 2>/dev/null | grep 'inet ' | grep -v '127.0.0.1' | head -n1 | awk '{print $2}' | cut -d/ -f1 || echo "unknown")
HOST_ALIAS_FILE="$PROJECT_DIR/hostname_alias_map.txt"

# 从映射表读取机器别名（格式：hostname<tab>alias）
MACHINE_ALIAS=$(awk -v h="$INSTANCE_HOSTNAME" 'BEGIN{FS="\t"} $0 !~ /^#/ && NF>=2 && $1==h {print $2; exit}' "$HOST_ALIAS_FILE" 2>/dev/null)
if [ -z "$MACHINE_ALIAS" ]; then
    MACHINE_ALIAS="未知机器"
    echo "[WARN] hostname not found in map: $INSTANCE_HOSTNAME"
fi

# 1) 优先从 ps 中 tmux 启动命令提取实际正在跑的脚本
RUN_SCRIPT_FROM_PS=$(ps -ef 2>/dev/null | grep "tmux new-session" | grep -v grep | grep -oE 'bash[[:space:]]+[^[:space:]]+\.sh' | tail -n1 | awk '{print $2}')

if [ -n "$RUN_SCRIPT_FROM_PS" ]; then
    if [[ "$RUN_SCRIPT_FROM_PS" = /* ]]; then
        EXPERIMENT_SOURCE_FILE="$RUN_SCRIPT_FROM_PS"
    else
        EXPERIMENT_SOURCE_FILE="$PROJECT_DIR/$RUN_SCRIPT_FROM_PS"
    fi
fi

# 2) 未从 ps 获取到或脚本不存在时，直接报错退出（不回退）
if [ -z "$EXPERIMENT_SOURCE_FILE" ] || [ ! -f "$EXPERIMENT_SOURCE_FILE" ]; then
    echo "[ERROR] failed to locate running training script from tmux process." >&2
    echo "[ERROR] expected pattern like: tmux new-session ... bash xxx.sh" >&2
    exit 1
fi

EXPERIMENT_NAME=$(grep "trainer.experiment_name=" "$EXPERIMENT_SOURCE_FILE" 2>/dev/null | sed -n "s/.*trainer.experiment_name='\([^']*\)'.*/\1/p" | tail -n1)
if [ -z "$EXPERIMENT_NAME" ]; then
    echo "[ERROR] trainer.experiment_name not found in script: $EXPERIMENT_SOURCE_FILE" >&2
    exit 1
fi
echo "###################################################"
echo "Instance Hostname: $INSTANCE_HOSTNAME"
echo "Instance IP: $INSTANCE_IP"
echo "Project Directory: $PROJECT_DIR"
echo "Host Alias File: $HOST_ALIAS_FILE"
echo "Machine Alias: $MACHINE_ALIAS"
echo "Experiment Source Script: ${EXPERIMENT_SOURCE_FILE:-not found}"
echo "Experiment Name: $EXPERIMENT_NAME"
echo "###################################################"

LOG_FILE="logs/monitor.log"
COUNT_FILE="logs/monitor_count.txt"
EMAIL_FILE="logs/monitor_email_sent.txt"
SESSION_NAME="verl-training"  # tmux会话名称，需要与run_in_tmux.sh中的SESSION_NAME保持一致
TARGET_CMD="tmux has-session -t $SESSION_NAME"  # 检查tmux会话是否存在
# 可选：显式指定要同步的单个wandb目录（优先级最高）
# 例如：WANDB_SYNC_PATH="wandb/offline-run-20260329_142754-z94n4e6p"
WANDB_SYNC_PATH=""
# 未显式指定时，从该目录下自动查找最新run
WANDB_ROOT_DIR="wandb"

# 资源监控配置
# 磁盘按剩余空间告警；内存/GPU为空时自动使用总量作为阈值
SYSTEM_DISK_PATH="/"
SYSTEM_DISK_FREE_THRESHOLD_GB="5"      # 系统盘剩余空间低于该值(GB)报警
DATA_DISK_PATH="/root/autodl-tmp"
DATA_DISK_FREE_THRESHOLD_GB="35"       # 数据盘剩余空间低于该值(GB)报警
MEM_THRESHOLD_GB=""       # 例如: 220
GPU_MEM_THRESHOLD_MB=""   # 例如: 70000 (对每张GPU生效)
MEM_ALERT_RATIO="0.95"       # 内存触发比例
GPU_MEM_ALERT_RATIO="0.95"   # GPU显存触发比例
RESOURCE_TEST_MODE="yes"      # yes: 启动后立即发送资源监控测试邮件
RESOURCE_ALERT_REPEAT_MINUTES="30"  # 0表示每次触发都发邮件；>0表示最小重复告警间隔（分钟）

# AutoDL 环境信息快照（由 source ~/.bashrc 输出）
AUTODL_INFO_OUTPUT=""

# 邮件配置
EMAIL_TO="610953596@qq.com"
EMAIL_SUBJECT="VERL训练进程异常警告 [$MACHINE_ALIAS][$INSTANCE_HOSTNAME:$INSTANCE_IP] $EXPERIMENT_NAME"
HOSTNAME="$MACHINE_ALIAS ($INSTANCE_HOSTNAME, IP: $INSTANCE_IP) - 实验: $EXPERIMENT_NAME"
# SMTP配置（如果系统mail命令不可用，可以使用SMTP方式发送邮件）
# 如果需要使用SMTP，请取消注释并配置以下参数
USE_SMTP="yes"  # 设置为 "yes" 启用SMTP发送
SMTP_SERVER="smtp.qq.com"  # SMTP服务器地址
SMTP_PORT="587"  # SMTP端口（QQ邮箱使用587）
SMTP_USER="610953596@qq.com"  # SMTP用户名（通常是邮箱地址）
SMTP_PASSWORD="lmyrnwazlhtmbaja"  # SMTP密码（QQ邮箱需要使用授权码，请替换为你的授权码）
EMAIL_FROM="610953596@qq.com"  # 发件人邮箱地址

# 确保日志目录存在
mkdir -p logs

# 日志函数
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$LOG_FILE"
}

# 按需加载用户shell环境，便于使用用户在~/.bashrc中配置的命令环境
load_bashrc_env() {
    if [ -f "$HOME/.bashrc" ]; then
        # shellcheck disable=SC1090
        source "$HOME/.bashrc" >/dev/null 2>&1 || true
    fi
}

collect_autodl_info() {
    # 使用交互式子shell，确保拿到 AutoDL 的目录说明输出；并去掉 ANSI 颜色控制符
    AUTODL_INFO_OUTPUT=$(bash -ic 'source ~/.bashrc' 2>/dev/null | sed -r 's/\x1B\[[0-9;]*[A-Za-z]//g')
}

extract_mem_total_gb_from_autodl() {
    if [ -z "$AUTODL_INFO_OUTPUT" ]; then
        return 1
    fi
    echo "$AUTODL_INFO_OUTPUT" | sed -nE 's/.*内存[：:] *([0-9]+(\.[0-9]+)?) *GB.*/\1/p' | head -n1
}

extract_disk_used_total_gb_from_autodl() {
    local path="$1"
    local raw_line
    if [ -z "$AUTODL_INFO_OUTPUT" ]; then
        return 1
    fi

    raw_line=$(extract_disk_storage_line_from_autodl "$path")
    echo "$raw_line" | sed -nE 's/.* ([0-9]+(\.[0-9]+)?)G\/([0-9]+(\.[0-9]+)?)G.*/\1 \3/p'
}

extract_disk_storage_line_from_autodl() {
    local path="$1"
    if [ -z "$AUTODL_INFO_OUTPUT" ]; then
        return 1
    fi

    if [ "$path" = "/" ]; then
        # 兼容 "系 统 盘/" 这类带空格标签，取第一条包含 "盘/" 且带容量格式 "xG/yG" 的行
        echo "$AUTODL_INFO_OUTPUT" | awk '/盘\/.*[0-9]+(\.[0-9]+)?G\/[0-9]+(\.[0-9]+)?G/ {print; exit}'
    else
        echo "$AUTODL_INFO_OUTPUT" | awk -v p="$path" 'index($0,p)>0 {print; exit}'
    fi
}

get_disk_info_by_path() {
    local path="$1"
    local used_gb total_gb raw_line fallback_line

    raw_line=$(extract_disk_storage_line_from_autodl "$path")
    read -r used_gb total_gb <<< "$(extract_disk_used_total_gb_from_autodl "$path")"

    if [ -z "$used_gb" ] || [ -z "$total_gb" ]; then
        fallback_line=$(df -BG "$path" 2>/dev/null | awk 'NR==2')
        if [ -z "$fallback_line" ]; then
            return 1
        fi
        total_gb=$(echo "$fallback_line" | awk '{gsub(/G/,"",$2); print $2}')
        used_gb=$(echo "$fallback_line" | awk '{gsub(/G/,"",$3); print $3}')
        raw_line="$(echo "$fallback_line" | awk '{printf "%s: %s %s/%s", $6, $5, $3, $2}')"
    fi

    echo "$used_gb|$total_gb|$raw_line"
}

to_gb_from_mb() {
    local mb="$1"
    awk -v m="$mb" 'BEGIN { printf "%.1f", m / 1024 }'
}

to_gb_from_kb() {
    local kb="$1"
    awk -v k="$kb" 'BEGIN { printf "%.1f", k / 1024 / 1024 }'
}

to_one_decimal() {
    local v="$1"
    awk -v x="$v" 'BEGIN { printf "%.1f", x }'
}

is_leq() {
    local a="$1"
    local b="$2"
    awk -v x="$a" -v y="$b" 'BEGIN { if (x <= y) exit 0; else exit 1 }'
}

is_geq() {
    local a="$1"
    local b="$2"
    awk -v x="$a" -v y="$b" 'BEGIN { if (x >= y) exit 0; else exit 1 }'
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
    
    # 调用独立的Python脚本发送邮件
    python3 "$python_script" \
        --from "$EMAIL_FROM" \
        --to "$EMAIL_TO" \
        --server "$SMTP_SERVER" \
        --port "$SMTP_PORT" \
        --user "$SMTP_USER" \
        --password "$SMTP_PASSWORD" \
        --subject "$subject" \
        --body-file "$temp_body_file"
    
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
        log "Using SMTP to send email..."
        mail_output=$(send_email_smtp "$subject" "$body" 2>&1)
        mail_exit_code=$?
        if [ -n "$mail_output" ]; then
            log "SMTP output: $mail_output"
        fi
        if [ $mail_exit_code -eq 0 ]; then
            return 0
        else
            log "SMTP发送失败，尝试使用系统mail命令..."
        fi
    fi
    
    # 尝试使用 mail 命令发送邮件
    if command -v mail >/dev/null 2>&1; then
        mail_output=$(echo "$body" | mail -s "$subject" "$EMAIL_TO" 2>&1)
        mail_exit_code=$?
        # 记录输出到日志
        if [ -n "$mail_output" ]; then
            log "Mail output: $mail_output"
        fi
        if [ $mail_exit_code -ne 0 ]; then
            log "Mail command failed with exit code: $mail_exit_code"
        fi
        return $mail_exit_code
    # 尝试使用 sendmail 命令
    elif command -v sendmail >/dev/null 2>&1; then
        mail_output=$({
            echo "To: $EMAIL_TO"
            echo "Subject: $subject"
            echo ""
            echo "$body"
        } | sendmail "$EMAIL_TO" 2>&1)
        mail_exit_code=$?
        # 记录输出到日志
        if [ -n "$mail_output" ]; then
            log "Sendmail output: $mail_output"
        fi
        if [ $mail_exit_code -ne 0 ]; then
            log "Sendmail command failed with exit code: $mail_exit_code"
        fi
        return $mail_exit_code
    else
        log "ERROR: 未找到 mail 或 sendmail 命令，且SMTP未配置，无法发送邮件。"
        log "请配置SMTP参数或安装mailutils并配置邮件服务。"
        return 1
    fi
}

# 读取计数
read_count() {
    if [ -f "$COUNT_FILE" ]; then
        cat "$COUNT_FILE"
    else
        echo "0"
    fi
}

# 写入计数
write_count() {
    echo "$1" > "$COUNT_FILE"
}

# 检查邮件是否已发送
is_email_sent() {
    [ -f "$EMAIL_FILE" ]
}

# 标记邮件已发送
mark_email_sent() {
    touch "$EMAIL_FILE"
}

# 重置计数和邮件标记（当进程恢复时）
reset_count() {
    write_count "0"
    if [ -f "$EMAIL_FILE" ]; then
        rm "$EMAIL_FILE"
    fi
}

# 资源告警标记文件
resource_alert_file() {
    local name="$1"
    echo "logs/resource_alert_${name}.txt"
}

is_resource_alert_sent() {
    local name="$1"
    [ -f "$(resource_alert_file "$name")" ]
}

mark_resource_alert_sent() {
    local name="$1"
    touch "$(resource_alert_file "$name")"
}

should_send_resource_alert() {
    local name="$1"
    local interval_minutes="${RESOURCE_ALERT_REPEAT_MINUTES:-0}"
    local f
    f=$(resource_alert_file "$name")

    if [ "$interval_minutes" = "0" ]; then
        return 0
    fi

    if [ ! -f "$f" ]; then
        return 0
    fi

    local now_ts last_ts diff_min
    now_ts=$(date +%s)
    last_ts=$(stat -c %Y "$f" 2>/dev/null || echo 0)
    diff_min=$(( (now_ts - last_ts) / 60 ))

    if [ "$diff_min" -ge "$interval_minutes" ]; then
        return 0
    fi

    return 1
}

reset_resource_alert() {
    local name="$1"
    local f
    f=$(resource_alert_file "$name")
    if [ -f "$f" ]; then
        rm -f "$f"
    fi
}

to_mb_from_gb() {
    local gb="$1"
    awk -v g="$gb" 'BEGIN { printf "%d", g * 1024 }'
}

calc_trigger_value() {
    local threshold_mb="$1"
    local ratio="$2"
    awk -v t="$threshold_mb" -v r="$ratio" 'BEGIN { printf "%d", t * r }'
}

check_single_disk_resource() {
    local disk_label="$1"
    local disk_path="$2"
    local disk_threshold_gb="$3"
    local alert_key="$4"
    local disk_info disk_used_gb disk_total_gb disk_avail_gb disk_raw_line

    disk_info=$(get_disk_info_by_path "$disk_path")
    if [ -z "$disk_info" ]; then
        log "WARNING: failed to read disk info for path: $disk_path"
        return
    fi

    disk_used_gb=$(echo "$disk_info" | awk -F'|' '{print $1}')
    disk_total_gb=$(echo "$disk_info" | awk -F'|' '{print $2}')
    disk_raw_line=$(echo "$disk_info" | awk -F'|' '{print $3}')
    disk_used_gb=$(to_one_decimal "$disk_used_gb")
    disk_total_gb=$(to_one_decimal "$disk_total_gb")
    disk_avail_gb=$(awk -v t="$disk_total_gb" -v u="$disk_used_gb" 'BEGIN { printf "%.1f", t - u }')

    if is_leq "$disk_avail_gb" "$disk_threshold_gb"; then
        if should_send_resource_alert "$alert_key"; then
            local subject body
            subject="[资源告警][$MACHINE_ALIAS] ${disk_label}剩余空间低于阈值 $EXPERIMENT_NAME"
            body="${disk_label}告警：

服务器: $HOSTNAME
检查时间: $(date '+%Y-%m-%d %H:%M:%S')
监控路径: $disk_path
${disk_label}原始信息: ${disk_raw_line:-N/A}
${disk_label}总量(GB): $disk_total_gb
${disk_label}已用(GB): $disk_used_gb
${disk_label}剩余(GB): $disk_avail_gb
${disk_label}剩余阈值(GB): $disk_threshold_gb

日志文件: $LOG_FILE"
            if send_email "$subject" "$body"; then
                log "${disk_label} alert email sent. avail=${disk_avail_gb}GB, threshold=${disk_threshold_gb}GB"
                mark_resource_alert_sent "$alert_key"
            else
                log "Failed to send ${disk_label} alert email."
            fi
        fi
    else
        reset_resource_alert "$alert_key"
    fi
}

check_disk_resources() {
    check_single_disk_resource "系统盘" "$SYSTEM_DISK_PATH" "$SYSTEM_DISK_FREE_THRESHOLD_GB" "disk_system"
    check_single_disk_resource "数据盘" "$DATA_DISK_PATH" "$DATA_DISK_FREE_THRESHOLD_GB" "disk_data"
}

check_memory_resource() {
    local mem_used_kb mem_used_gb mem_total_gb mem_threshold_gb mem_trigger_gb mem_total_gb_from_autodl
    mem_used_kb=$(free -k 2>/dev/null | awk '/^Mem:/ {print $2 - $7}')
    mem_total_gb_from_autodl=$(extract_mem_total_gb_from_autodl)

    if [ -z "$mem_total_gb_from_autodl" ]; then
        log "WARNING: failed to parse memory total from source ~/.bashrc output"
        return
    fi

    if [ -z "$mem_used_kb" ]; then
        log "WARNING: failed to read memory used from free -k"
        return
    fi

    mem_total_gb=$(to_one_decimal "$mem_total_gb_from_autodl")
    mem_used_gb=$(to_gb_from_kb "$mem_used_kb")

    if [ -n "$MEM_THRESHOLD_GB" ]; then
        mem_threshold_gb=$(to_one_decimal "$MEM_THRESHOLD_GB")
    else
        mem_threshold_gb="$mem_total_gb"
    fi

    mem_trigger_gb=$(awk -v t="$mem_threshold_gb" -v r="$MEM_ALERT_RATIO" 'BEGIN { printf "%.1f", t * r }')

    if is_geq "$mem_used_gb" "$mem_trigger_gb"; then
        if should_send_resource_alert "memory"; then
            local subject body
            subject="[资源告警][$MACHINE_ALIAS] 内存使用达到阈值 $EXPERIMENT_NAME"
            body="内存告警：

服务器: $HOSTNAME
检查时间: $(date '+%Y-%m-%d %H:%M:%S')
内存总量(GB): $mem_total_gb
告警阈值(GB): $mem_threshold_gb
触发比例: $MEM_ALERT_RATIO
触发值(GB): $mem_trigger_gb
当前已用(GB): $mem_used_gb

日志文件: $LOG_FILE"
            if send_email "$subject" "$body"; then
                log "Memory alert email sent. used=${mem_used_gb}GB, trigger=${mem_trigger_gb}GB"
                mark_resource_alert_sent "memory"
            else
                log "Failed to send memory alert email."
            fi
        fi
    else
        reset_resource_alert "memory"
    fi
}

check_gpu_resource() {
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        log "WARNING: nvidia-smi not found, skipping GPU memory monitor."
        return
    fi

    local gpu_lines
    gpu_lines=$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits 2>/dev/null)
    if [ -z "$gpu_lines" ]; then
        log "WARNING: failed to query GPU memory via nvidia-smi"
        return
    fi

    local idx=0
    while IFS= read -r line; do
        local total_mb used_mb threshold_mb trigger_mb total_gb used_gb threshold_gb trigger_gb alert_name
        total_mb=$(echo "$line" | awk -F',' '{gsub(/ /,"",$1); print $1}')
        used_mb=$(echo "$line" | awk -F',' '{gsub(/ /,"",$2); print $2}')

        if [ -z "$total_mb" ] || [ -z "$used_mb" ]; then
            idx=$((idx + 1))
            continue
        fi

        if [ -n "$GPU_MEM_THRESHOLD_MB" ]; then
            threshold_mb="$GPU_MEM_THRESHOLD_MB"
        else
            threshold_mb="$total_mb"
        fi

        trigger_mb=$(calc_trigger_value "$threshold_mb" "$GPU_MEM_ALERT_RATIO")
        total_gb=$(to_gb_from_mb "$total_mb")
        used_gb=$(to_gb_from_mb "$used_mb")
        threshold_gb=$(to_gb_from_mb "$threshold_mb")
        trigger_gb=$(to_gb_from_mb "$trigger_mb")
        alert_name="gpu_${idx}"

        if is_geq "$used_mb" "$trigger_mb"; then
            if should_send_resource_alert "$alert_name"; then
                local subject body
                subject="[资源告警][$MACHINE_ALIAS] GPU${idx} 显存使用达到阈值 $EXPERIMENT_NAME"
                body="GPU显存告警：

服务器: $HOSTNAME
检查时间: $(date '+%Y-%m-%d %H:%M:%S')
GPU索引: $idx
显存总量(GB): $total_gb
告警阈值(GB): $threshold_gb
触发比例: $GPU_MEM_ALERT_RATIO
触发值(GB): $trigger_gb
当前已用(GB): $used_gb

日志文件: $LOG_FILE"
                if send_email "$subject" "$body"; then
                    log "GPU${idx} memory alert email sent. used=${used_gb}GB, trigger=${trigger_gb}GB"
                    mark_resource_alert_sent "$alert_name"
                else
                    log "Failed to send GPU${idx} memory alert email."
                fi
            fi
        else
            reset_resource_alert "$alert_name"
        fi

        idx=$((idx + 1))
    done <<< "$gpu_lines"
}

check_resources() {
    load_bashrc_env
    collect_autodl_info
    check_disk_resources
    check_memory_resource
    check_gpu_resource
}

send_resource_test_email() {
    if [ "${RESOURCE_TEST_MODE:-no}" != "yes" ]; then
        return
    fi

    load_bashrc_env
    collect_autodl_info

    local system_disk_info data_disk_info
    local system_disk_used_gb system_disk_total_gb system_disk_avail_gb system_disk_raw_line
    local data_disk_used_gb data_disk_total_gb data_disk_avail_gb data_disk_raw_line
    local mem_used_kb mem_total_gb mem_used_gb mem_total_gb_from_autodl
    local gpu_summary="nvidia-smi not found or no GPU info"

    system_disk_info=$(get_disk_info_by_path "$SYSTEM_DISK_PATH")
    if [ -n "$system_disk_info" ]; then
        system_disk_used_gb=$(echo "$system_disk_info" | awk -F'|' '{print $1}')
        system_disk_total_gb=$(echo "$system_disk_info" | awk -F'|' '{print $2}')
        system_disk_raw_line=$(echo "$system_disk_info" | awk -F'|' '{print $3}')
        system_disk_used_gb=$(to_one_decimal "$system_disk_used_gb")
        system_disk_total_gb=$(to_one_decimal "$system_disk_total_gb")
        system_disk_avail_gb=$(awk -v t="$system_disk_total_gb" -v u="$system_disk_used_gb" 'BEGIN { printf "%.1f", t - u }')
    else
        system_disk_used_gb="N/A"
        system_disk_total_gb="N/A"
        system_disk_avail_gb="N/A"
        system_disk_raw_line="N/A"
    fi

    data_disk_info=$(get_disk_info_by_path "$DATA_DISK_PATH")
    if [ -n "$data_disk_info" ]; then
        data_disk_used_gb=$(echo "$data_disk_info" | awk -F'|' '{print $1}')
        data_disk_total_gb=$(echo "$data_disk_info" | awk -F'|' '{print $2}')
        data_disk_raw_line=$(echo "$data_disk_info" | awk -F'|' '{print $3}')
        data_disk_used_gb=$(to_one_decimal "$data_disk_used_gb")
        data_disk_total_gb=$(to_one_decimal "$data_disk_total_gb")
        data_disk_avail_gb=$(awk -v t="$data_disk_total_gb" -v u="$data_disk_used_gb" 'BEGIN { printf "%.1f", t - u }')
    else
        data_disk_used_gb="N/A"
        data_disk_total_gb="N/A"
        data_disk_avail_gb="N/A"
        data_disk_raw_line="N/A"
    fi

    mem_used_kb=$(free -k 2>/dev/null | awk '/^Mem:/ {print $2 - $7}')
    mem_total_gb_from_autodl=$(extract_mem_total_gb_from_autodl)
    if [ -n "$mem_total_gb_from_autodl" ] && [ -n "$mem_used_kb" ]; then
        mem_total_gb=$(to_one_decimal "$mem_total_gb_from_autodl")
        mem_used_gb=$(to_gb_from_kb "$mem_used_kb")
    else
        mem_total_gb="N/A"
        mem_used_gb="N/A"
    fi

    if command -v nvidia-smi >/dev/null 2>&1; then
        gpu_summary=$(nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader,nounits 2>/dev/null | awk -F',' '{gsub(/ /,"",$1); gsub(/ /,"",$2); gsub(/ /,"",$3); printf "GPU%s: used=%.1fGB total=%.1fGB\n", $1, ($3/1024), ($2/1024)}')
        if [ -z "$gpu_summary" ]; then
            gpu_summary="failed to query nvidia-smi"
        fi
    fi

    local subject body
    subject="[测试][资源监控][$MACHINE_ALIAS] $EXPERIMENT_NAME"
    body="资源监控测试邮件（启动即发）：

服务器: $HOSTNAME
时间: $(date '+%Y-%m-%d %H:%M:%S')
RESOURCE_TEST_MODE: $RESOURCE_TEST_MODE
SYSTEM_DISK_FREE_THRESHOLD_GB: $SYSTEM_DISK_FREE_THRESHOLD_GB
DATA_DISK_FREE_THRESHOLD_GB: $DATA_DISK_FREE_THRESHOLD_GB
MEM_ALERT_RATIO: $MEM_ALERT_RATIO
GPU_MEM_ALERT_RATIO: $GPU_MEM_ALERT_RATIO

系统盘: ${system_disk_used_gb}/${system_disk_total_gb}GB
数据盘: ${data_disk_used_gb}/${data_disk_total_gb}GB
内存: ${mem_used_gb}/${mem_total_gb}GB

GPU信息:
$gpu_summary

日志文件: $LOG_FILE"

    if send_email "$subject" "$body"; then
        log "Resource test email sent successfully."
    else
        log "Failed to send resource test email."
    fi
}

# 检查进程函数（每10分钟执行一次）
check_process() {
    while true; do
        cd "$PROJECT_DIR" || exit 1
        
        # 执行 tmux has-session 命令检查目标会话是否存在
        if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
            # 会话存在，正常
            log "Target tmux session '$SESSION_NAME' is running."
            
            # 获取会话详细信息
            tmux_output=$(tmux list-sessions 2>/dev/null | grep "^$SESSION_NAME")
            if [ -n "$tmux_output" ]; then
                log "Session details: $tmux_output"
            fi
            
            # 如果之前有计数，重置计数
            current_count=$(read_count)
            if [ "$current_count" != "0" ]; then
                log "Process recovered. Resetting count from $current_count to 0."
                reset_count
            fi
        else
            # 会话不存在，增加计数
            current_count=$(read_count)
            new_count=$((current_count + 1))
            write_count "$new_count"
            
            log "WARNING: Target tmux session '$SESSION_NAME' NOT found! Count: $new_count/3"
            
            # 列出所有现有会话（用于调试）
            all_sessions=$(tmux list-sessions 2>/dev/null)
            if [ -n "$all_sessions" ]; then
                log "Available tmux sessions:"
                echo "$all_sessions" | while IFS= read -r line; do
                    log "  $line"
                done
            else
                log "No tmux sessions found."
            fi
            
            if [ "$new_count" -ge 3 ]; then
                # 累计3次，发送邮件通知
                if ! is_email_sent; then
                    log "Sending email notification..."
                    email_body="警告：VERL训练进程已连续3次检查未找到！

检查时间: $(date '+%Y-%m-%d %H:%M:%S')
目标会话名称: $SESSION_NAME
检查命令: $TARGET_CMD
累计失败次数: $new_count

系统将在1小时后自动关机。
如需取消，请登录服务器并重启训练进程。

日志文件: $LOG_FILE"
                    
                    if send_email "$EMAIL_SUBJECT" "$email_body"; then
                        log "Email notification sent successfully."
                        mark_email_sent
                    else
                        log "Failed to send email notification."
                    fi
                fi
                
                # 等待1小时后关机
                log "Waiting 1 hour before shutdown..."
                sleep 3600  # 1小时 = 3600秒
                
                # 再次检查进程是否恢复
                if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
                    log "Process recovered during wait period. Canceling shutdown."
                    reset_count
                else
                    log "Process still not found after 1 hour. Shutting down the system NOW!"
                    # 关机（谨慎！确保这是你想要的）
                    /usr/bin/shutdown
                fi
            fi
        fi

        # 资源监控：磁盘、内存、GPU显存
        check_resources
        
        # 等待10分钟
        sleep 600  # 10分钟 = 600秒
    done
}

# 同步wandb函数（每30分钟执行一次）
resolve_wandb_sync_target() {
    # 1) 如果显式传入了同步目标，直接使用
    if [ -n "${WANDB_SYNC_PATH:-}" ]; then
        echo "$WANDB_SYNC_PATH"
        return 0
    fi

    # 2) 否则在给定目录中自动查找最新的run目录
    local root_dir="$WANDB_ROOT_DIR"
    if [ ! -d "$root_dir" ]; then
        return 1
    fi

    # 常见目录名：offline-run-* / run-*
    local latest
    latest=$(find "$root_dir" -mindepth 1 -maxdepth 1 -type d \( -name "offline-run-*" -o -name "run-*" \) -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | awk '{print $2}')

    if [ -z "$latest" ]; then
        return 1
    fi

    echo "$latest"
    return 0
}

sync_wandb() {
    while true; do
        cd "$PROJECT_DIR" || exit 1

        if command -v wandb >/dev/null 2>&1; then
            sync_target=$(resolve_wandb_sync_target)
            if [ -n "$sync_target" ]; then
                log "Selected wandb sync target: $sync_target"
                log "Running: wandb sync --entity 610953596-1 --project verl_agent_alfworld $sync_target"
                wandb sync --entity 610953596-1 --project verl_agent_alfworld "$sync_target" >> "$LOG_FILE" 2>&1
                log "Wandb sync completed."
            else
                log "WARNING: No wandb run found in $WANDB_ROOT_DIR and WANDB_SYNC_PATH is empty. Skipping sync."
            fi
        else
            log "WARNING: wandb command not found. Skipping sync."
        fi
        
        # 等待30分钟
        sleep 1800  # 30分钟 = 1800秒
    done
}

# 主函数
main() {
    load_bashrc_env

    log "Monitor script started."
    log "Process check interval: 10 minutes"
    log "System disk free threshold(GB): $SYSTEM_DISK_FREE_THRESHOLD_GB"
    log "Data disk free threshold(GB): $DATA_DISK_FREE_THRESHOLD_GB"
    log "Resource alert repeat interval(minutes): $RESOURCE_ALERT_REPEAT_MINUTES"
    log "Memory alert ratio: $MEM_ALERT_RATIO"
    log "GPU memory alert ratio: $GPU_MEM_ALERT_RATIO"
    log "Resource test mode: $RESOURCE_TEST_MODE"
    # log "Wandb sync interval: 30 minutes"
    log "Email notification: $EMAIL_TO"
    
    # 启动两个后台任务
    check_process &
    CHECK_PID=$!
    
    sync_wandb &
    SYNC_PID=$!
    
    # log "Background tasks started. Check PID: $CHECK_PID, Sync PID: $SYNC_PID"
    log "Background tasks started. Check PID: $CHECK_PID"
    # 等待一小段时间，确认后台任务正常运行
    sleep 2
    
    # 检查后台任务是否还在运行
    # if kill -0 $CHECK_PID 2>/dev/null && kill -0 $SYNC_PID 2>/dev/null; then
    if kill -0 $CHECK_PID 2>/dev/null; then
        log "Background tasks are running successfully. Sending startup notification email..."
        send_resource_test_email
        
        # 检查当前进程状态
        current_process_status="未知"
        if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
            current_process_status="运行中 (会话: $SESSION_NAME)"
        else
            current_process_status="未运行"
        fi
        
        startup_email_body="
服务器: $HOSTNAME
启动时间: $(date '+%Y-%m-%d %H:%M:%S')
进程检查任务 PID: $CHECK_PID
# Wandb同步任务 PID: $SYNC_PID

监控配置:
- 进程检查间隔: 10分钟
- Wandb同步间隔: 30分钟
- 目标会话名称: $SESSION_NAME
- 检查命令: $TARGET_CMD

当前训练进程状态: $current_process_status

监控日志: $LOG_FILE
项目目录: $PROJECT_DIR

脚本将持续监控训练进程，并在异常时发送通知。"
        
        startup_subject="[启动][$MACHINE_ALIAS] $EXPERIMENT_NAME 监控脚本启动成功"
        
        if send_email "$startup_subject" "$startup_email_body"; then
            log "Startup notification email sent successfully."
        else
            log "Failed to send startup notification email."
        fi
    else
        log "ERROR: Background tasks failed to start properly!"
        if ! kill -0 $CHECK_PID 2>/dev/null; then
            log "ERROR: Check process task (PID: $CHECK_PID) is not running!"
        fi
        # if ! kill -0 $SYNC_PID 2>/dev/null; then
        #     log "ERROR: Sync wandb task (PID: $SYNC_PID) is not running!"
        # fi
        exit 1
    fi
    
    # 等待后台任务（实际上会一直运行）
    # wait $CHECK_PID $SYNC_PID
    wait $CHECK_PID
}

# 运行主函数
main


## 后台运行
#nohup bash monitor_verl.sh > /dev/null 2>&1 &

# 或者使用screen/tmux
# screen -S monitor
# bash monitor_verl.sh