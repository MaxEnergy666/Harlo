#!/usr/bin/env python3
"""统计每个 batch 的 total_rewards 平均值和 success_rate"""
import json, glob, os, sys

log_dir = sys.argv[1] if len(sys.argv) > 1 else "/root/EXPERIMENT.TA.Webshop/logs"

dirs = sorted(glob.glob(os.path.join(log_dir, "batch_*_with_plan/")))

print(f"{'Time':<12} {'AvgReward':>10} {'Success%':>10} {'AvgSteps':>10}")
print("-" * 46)

for d in dirs:
    sf = os.path.join(d, "batch_summary.json")
    if not os.path.exists(sf):
        continue
    with open(sf) as f:
        s = json.load(f)["summary"]
    rewards = s["total_rewards"]
    successes = s["success_metrics"]["success_rate"]
    steps = s["total_steps"]
    time_str = os.path.basename(d.rstrip("/")).split("_")[2]
    avg_r = sum(rewards) / len(rewards)
    succ_rate = sum(successes) / len(successes) * 100
    avg_s = sum(steps) / len(steps)
    print("{:<12} {:>10.2f} {:>9.1f}% {:>10.1f}".format(time_str, avg_r, succ_rate, avg_s))
