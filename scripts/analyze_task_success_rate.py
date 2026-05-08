#!/usr/bin/env python3
"""
统计 logs 文件夹中各个任务的成功率
"""

import json
import os
from pathlib import Path
from collections import defaultdict
import argparse


def parse_batch_summary(json_path: str):
    """解析单个 batch_summary.json 文件"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    summary = data.get('summary', {})
    goal_indices = summary.get('goal_indices', [])
    success_metrics = summary.get('success_metrics', {})
    success_rates = success_metrics.get('success_rate', [])
    task_descriptions = summary.get('task_descriptions', [])
    
    return {
        'goal_indices': goal_indices,
        'success_rates': success_rates,
        'task_descriptions': task_descriptions,
        'batch_id': data.get('batch_id', ''),
    }


def analyze_tasks(data_list: list):
    """分析任务成功率"""
    task_stats = defaultdict(lambda: {'success': 0, 'total': 0, 'task_desc': ''})
    
    for data in data_list:
        goal_indices = data.get('goal_indices', [])
        success_rates = data.get('success_rates', [])
        task_descriptions = data.get('task_descriptions', [])
        
        for i, goal_idx in enumerate(goal_indices):
            success = success_rates[i] if i < len(success_rates) else 0
            task_desc = task_descriptions[i] if i < len(task_descriptions) else ''
            
            task_stats[goal_idx]['total'] += 1
            task_stats[goal_idx]['success'] += int(success)
            if task_desc and not task_stats[goal_idx]['task_desc']:
                task_stats[goal_idx]['task_desc'] = task_desc[:100]
    
    return task_stats


def print_statistics(task_stats: dict, top_n: int = None):
    """打印统计结果"""
    results = []
    for goal_idx, stats in task_stats.items():
        success_rate = stats['success'] / stats['total'] if stats['total'] > 0 else 0
        results.append({
            'goal_index': goal_idx,
            'success_rate': success_rate,
            'success_count': stats['success'],
            'total_count': stats['total'],
            'task_desc': stats['task_desc']
        })
    
    results.sort(key=lambda x: x['goal_index'])
    
    print(f"\n{'='*80}")
    print(f"任务成功率统计 (共 {len(results)} 个不同任务)")
    print(f"{'='*80}")
    print(f"{'任务索引':<12} {'成功次数':<10} {'总次数':<8} {'成功率':<12} {'任务描述'}")
    print(f"{'-'*80}")
    
    for r in results:
        success_rate_pct = r['success_rate'] * 100
        print(f"{r['goal_index']:<12} {r['success_count']:<10} {r['total_count']:<8} {success_rate_pct:>6.2f}%    {r['task_desc'][:40]}")
    
    if top_n and top_n > 0:
        print(f"\n{'='*80}")
        print(f"成功率最高的前 {top_n} 个任务:")
        print(f"{'='*80}")
        top_results = sorted(results, key=lambda x: x['success_rate'], reverse=True)[:top_n]
        for r in top_results:
            success_rate_pct = r['success_rate'] * 100
            print(f"  索引 {r['goal_index']}: {success_rate_pct:.2f}% ({r['success_count']}/{r['total_count']})")
        
        print(f"\n{'='*80}")
        print(f"成功率最低的前 {top_n} 个任务:")
        print(f"{'='*80}")
        bottom_results = sorted(results, key=lambda x: x['success_rate'])[:top_n]
        for r in bottom_results:
            success_rate_pct = r['success_rate'] * 100
            print(f"  索引 {r['goal_index']}: {success_rate_pct:.2f}% ({r['success_count']}/{r['total_count']})")
    
    overall_success = sum(r['success_count'] for r in results)
    overall_total = sum(r['total_count'] for r in results)
    overall_rate = overall_success / overall_total if overall_total > 0 else 0
    
    low_success_tasks = [r for r in results if r['success_rate'] < 0.5]
    low_success_tasks.sort(key=lambda x: x['success_rate'])
    
    print(f"\n{'='*80}")
    print(f"总体统计:")
    print(f"  总任务执行次数: {overall_total}")
    print(f"  总成功次数: {overall_success}")
    print(f"  总体成功率: {overall_rate*100:.2f}%")
    print(f"  不同任务总数: {len(results)}")
    print(f"{'='*80}")
    
    if low_success_tasks:
        print(f"\n{'='*80}")
        print(f"成功率低于 50% 的任务 (共 {len(low_success_tasks)} 个):")
        print(f"{'='*80}")
        for r in low_success_tasks:
            success_rate_pct = r['success_rate'] * 100
            print(f"  索引 {r['goal_index']}: {success_rate_pct:.2f}% ({r['success_count']}/{r['total_count']})")
        print(f"{'='*80}\n")
    else:
        print(f"\n没有成功率低于 50% 的任务\n")


def main():
    parser = argparse.ArgumentParser(description='统计 logs 文件夹中各个任务的成功率')
    parser.add_argument('--logs_dir', type=str, default='logs', help='日志文件夹路径')
    parser.add_argument('--top_n', type=int, default=10, help='显示成功率最高/最低的任务数量')
    parser.add_argument('--batch_filter', type=str, default=None, help='只统计包含特定字符串的批次 (如 "with_plan" 或 "without_plan")')
    parser.add_argument('--export_low_success', type=str, default=None, help='导出成功率低于指定阈值的任务索引到JSON文件 (如 "0.5" 表示50%)')
    args = parser.parse_args()
    
    logs_dir = Path(args.logs_dir)
    if not logs_dir.exists():
        print(f"错误: 日志文件夹不存在: {logs_dir}")
        return
    
    batch_files = list(logs_dir.glob('**/batch_summary.json'))
    
    if args.batch_filter:
        batch_files = [f for f in batch_files if args.batch_filter in str(f)]
    
    print(f"找到 {len(batch_files)} 个 batch_summary.json 文件")
    
    all_data = []
    for batch_file in batch_files:
        try:
            data = parse_batch_summary(str(batch_file))
            all_data.append(data)
            print(f"  - {batch_file.parent.name}: {len(data['goal_indices'])} 条记录")
        except Exception as e:
            print(f"  - {batch_file.parent.name}: 解析失败 ({e})")
    
    if not all_data:
        print("没有找到有效的数据")
        return
    
    task_stats = analyze_tasks(all_data)
    print_statistics(task_stats, top_n=args.top_n)
    
    if args.export_low_success:
        threshold = float(args.export_low_success)
        results = []
        for goal_idx, stats in task_stats.items():
            success_rate = stats['success'] / stats['total'] if stats['total'] > 0 else 0
            if success_rate < threshold:
                results.append({
                    'goal_index': goal_idx,
                    'success_rate': success_rate,
                    'success_count': stats['success'],
                    'total_count': stats['total'],
                })
        results.sort(key=lambda x: x['goal_index'])
        
        output_file = f'logs/low_success_tasks_{int(threshold*100)}pct.json'
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n已导出成功率低于 {threshold*100}% 的任务到: {output_file}")
        print(f"共 {len(results)} 个任务")


if __name__ == '__main__':
    main()
