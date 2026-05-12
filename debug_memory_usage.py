#!/usr/bin/env python3
"""快速抓取训练过程中的内存使用详情"""
import os
import psutil
import time
from datetime import datetime

def _list_target_pids(scope="ray"):
    """根据监控范围查找目标进程。"""
    pids = []
    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            name = (proc.info.get('name') or "").lower()
            cmdline = " ".join(proc.info.get('cmdline') or []).lower()

            if scope == "taskrunner":
                # 仅主控制进程
                if "ray::taskrunner" in name or "ray::taskrunner" in cmdline:
                    pids.append(proc.pid)
            elif scope == "all-ray":
                # 所有 ray 相关进程（含系统组件）
                if "ray" in name or "ray" in cmdline:
                    pids.append(proc.pid)
            else:
                # 默认：训练相关 ray worker（ray::xxx actor/worker）
                if "ray::" in name or "ray::" in cmdline:
                    pids.append(proc.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            pass
    return sorted(set(pids))


def monitor_training(interval=10, duration=None, scope="ray"):
    """
    监控ray进程中的内存使用
    
    Args:
        interval: 检查间隔（秒）
        duration: 监控持续时间（秒），None表示不限制
    """
    # 自动创建日志文件：logs/YYYYMMDD_HHMMSS_memory_log.log
    os.makedirs("logs", exist_ok=True)
    log_path = os.path.join("logs", f"memory_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

    def emit(line=""):
        print(line)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    emit("\n" + "=" * 80)
    emit("Ray TaskRunner Memory Monitor")
    emit("=" * 80)
    emit(f"Log file: {log_path}")
    emit("Press Ctrl+C to stop\n")
    
    ray_pids = _list_target_pids(scope=scope)
    
    if not ray_pids:
        emit(f"❌ No target process found for scope='{scope}'. Training may not have started.")
        emit("\n尝试查找所有ray进程：")
        for proc in psutil.process_iter(['pid', 'name']):
            try:
                if 'ray' in proc.name().lower():
                    emit(f"  Found: PID {proc.pid} ({proc.name()})")
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return
    
    emit(f"✓ Scope: {scope}")
    emit(f"✓ Found {len(ray_pids)} process(es): {ray_pids}\n")
    emit(f"{'Time':<10} {'TotalRSS(GB)':<14} {'AvgRSS(GB)':<12} {'TotalVMS(GB)':<14} {'Growth(GB)':<12} {'SystemUsed(GB)':<16} {'Status':<18}")
    emit("-" * 116)
    
    baseline_rss = None
    start_time = time.time()
    prev_rss = None
    max_rss = 0
    
    try:
        while True:
            total_rss = 0
            total_vms = 0
            alive_count = 0
            
            for pid in ray_pids:
                try:
                    proc = psutil.Process(pid)
                    info = proc.memory_info()
                    rss_gb = info.rss / (1024**3)
                    vms_gb = info.vms / (1024**3)
                    total_rss += rss_gb
                    total_vms += vms_gb
                    alive_count += 1
                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                    pass
            
            if alive_count == 0:
                emit("\n❌ All ray processes terminated!")
                break
            
            avg_rss = total_rss / alive_count
            
            if baseline_rss is None:
                baseline_rss = total_rss
            
            elapsed_secs = time.time() - start_time
            elapsed_mins = elapsed_secs / 60
            
            # 计算增长
            if prev_rss is None:
                growth_gb = 0
                growth_status = "baseline"
            else:
                growth_gb = total_rss - prev_rss
                growth_rate_gb_per_min = growth_gb / (interval / 60)
                
                if abs(growth_gb) < 1.0:
                    growth_status = "stable"
                elif growth_gb > 10.0:
                    growth_status = f"⚠️ LEAK +{growth_rate_gb_per_min:.2f}GB/min"
                elif growth_gb > 0:
                    growth_status = f"↗ +{growth_rate_gb_per_min:.2f}GB/min"
                else:
                    growth_status = f"↘ {growth_rate_gb_per_min:.2f}GB/min"
            
            max_rss = max(max_rss, total_rss)
            
            timestamp = datetime.now().strftime("%H:%M:%S")
            total_growth = total_rss - baseline_rss
            vm = psutil.virtual_memory()
            system_used_gb = (vm.total - vm.available) / (1024**3)
            
            emit(
                f"{timestamp:<10} {total_rss:>12.1f}  {avg_rss:>10.2f}  {total_vms:>12.1f}  "
                f"{total_growth:>+10.1f}  {system_used_gb:>14.1f}  {growth_status:<18}"
            )
            
            prev_rss = total_rss

            # 检查是否超过阈值
            if total_rss > 400:
                emit("⚠️  WARNING: Total target RSS > 400GB! Risk of OOM")
            
            if duration and elapsed_secs >= duration:
                emit(f"\n⏱️ Monitoring duration ended ({duration}s)")
                break
            
            time.sleep(interval)
    
    except KeyboardInterrupt:
        emit("\n\n⏹️  Monitoring stopped by user")
    
    finally:
        # 打印总结
        if baseline_rss is None:
            baseline_rss = 0.0
            elapsed_mins = 0.0
        emit("\n" + "="*80)
        emit("Summary:")
        emit(f"  Duration: {elapsed_mins:.1f} minutes")
        emit(f"  Baseline RSS: {baseline_rss:.1f} GB")
        emit(f"  Peak RSS: {max_rss:.1f} GB")
        emit(f"  Total Growth: {max_rss - baseline_rss:+.1f} GB")
        
        if max_rss - baseline_rss > 50:
            emit(f"  ⚠️ ALERT: Memory grew {max_rss - baseline_rss:.1f} GB - Likely memory leak!")
        else:
            emit("  ✓ Memory stable - No significant leak detected")
        emit("="*80 + "\n")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Monitor Ray TaskRunner memory usage')
    parser.add_argument('--interval', type=int, default=30, help='Check interval in seconds (default: 60)')
    parser.add_argument('--duration', type=int, default=None, help='Monitor duration in seconds (default: unlimited)')
    parser.add_argument(
        '--scope',
        type=str,
        default='ray',
        choices=['ray', 'taskrunner', 'all-ray'],
        help='Process scope: ray (default, ray:: workers), taskrunner (only driver), all-ray (all ray processes)'
    )
    
    args = parser.parse_args()
    
    monitor_training(interval=args.interval, duration=args.duration, scope=args.scope)
