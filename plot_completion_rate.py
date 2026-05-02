import json
import os
import glob
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from matplotlib.patches import Patch

matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

def moving_average(data, window_size=5):
    """计算移动平均线"""
    if len(data) < window_size:
        return data
    return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

def extract_batch_info(file_path):
    """从文件路径和JSON内容中提取batch信息"""
    with open(file_path, 'r') as f:
        data = json.load(f)
    
    # 从文件名中提取时间戳和类型（with_plan/without_plan）
    dirname = os.path.basename(os.path.dirname(file_path))
    parts = dirname.split('_')
    
    # 解析时间戳 (batch_YYYYMMDD_HHMMSS_type)
    date_str = parts[1]
    time_str = parts[2]
    batch_type = '_'.join(parts[3:])  # with_plan 或 without_plan
    
    # 创建datetime对象用于排序
    dt = datetime.strptime(f"{date_str}_{time_str}", "%Y%m%d_%H%M%S")
    
    completion_rate = data.get('summary', {}).get('completion_rate', 0)
    batch_size = data.get('summary', {}).get('batch_size', 0)
    
    return {
        'datetime': dt,
        'timestamp': data.get('timestamp', 0),
        'type': batch_type,
        'completion_rate': completion_rate,
        'batch_size': batch_size,
        'file': dirname
    }

def main():
    logs_dir = "logs"
       
    # 查找所有batch_summary.json文件
    pattern = os.path.join(logs_dir, 'batch_*', 'batch_summary.json')
    files = glob.glob(pattern)
    
    print(f"找到 {len(files)} 个batch summary文件")
    
    # 提取所有batch信息
    batches = []
    for file_path in files:
        try:
            info = extract_batch_info(file_path)
            batches.append(info)
        except Exception as e:
            print(f"处理文件 {file_path} 时出错: {e}")
    
    # 按时间排序
    batches.sort(key=lambda x: x['datetime'])
    
    # 分离with_plan和without_plan的数据
    with_plan_batches = [b for b in batches if b['type'] == 'with_plan']
    without_plan_batches = [b for b in batches if b['type'] == 'without_plan']
    
    print(f"\nWith plan: {len(with_plan_batches)} 个batch")
    print(f"Without plan: {len(without_plan_batches)} 个batch")
    
    # 创建图表 - 单图布局
    fig, ax_main = plt.subplots(figsize=(14, 8))
    
    # 颜色方案 - 更亮的颜色
    color_with_plan = '#4ECDC4'  # 亮青色
    color_without_plan = '#FF6B6B'  # 亮红色
    color_with_plan_smooth = '#00CED1'  # 深亮青色
    color_without_plan_smooth = '#FF4757'  # 深亮红色
    
    # 绘制with_plan的数据
    if with_plan_batches:
        x_with = list(range(1, len(with_plan_batches) + 1))
        y_with = [b['completion_rate'] * 100 for b in with_plan_batches]
        
        # 原始数据点（半透明）
        ax_main.scatter(x_with, y_with, c=color_with_plan, alpha=0.4, s=40, zorder=2, edgecolors='white', linewidth=0.5)
        ax_main.plot(x_with, y_with, '-', color=color_with_plan, alpha=0.4, linewidth=1.5, zorder=1)
        
        # 移动平均线
        if len(y_with) >= 5:
            y_with_smooth = moving_average(y_with, window_size=5)
            x_with_smooth = list(range(3, len(y_with_smooth) + 3))  # 调整x轴对齐
            ax_main.plot(x_with_smooth, y_with_smooth, '-o', color=color_with_plan_smooth, 
                        label='With Plan (MA-5)', linewidth=3, markersize=6, zorder=4, 
                        markerfacecolor='white', markeredgewidth=2)
    
    # 绘制without_plan的数据
    if without_plan_batches:
        x_without = list(range(1, len(without_plan_batches) + 1))
        y_without = [b['completion_rate'] * 100 for b in without_plan_batches]
        
        # 原始数据点（半透明）
        ax_main.scatter(x_without, y_without, c=color_without_plan, alpha=0.4, s=40, zorder=3, edgecolors='white', linewidth=0.5)
        ax_main.plot(x_without, y_without, '-', color=color_without_plan, alpha=0.4, linewidth=1.5, zorder=1)
        
        # 移动平均线
        if len(y_without) >= 5:
            y_without_smooth = moving_average(y_without, window_size=5)
            x_without_smooth = list(range(3, len(y_without_smooth) + 3))
            ax_main.plot(x_without_smooth, y_without_smooth, '-s', color=color_without_plan_smooth, 
                        label='Without Plan (MA-5)', linewidth=3, markersize=6, zorder=4,
                        markerfacecolor='white', markeredgewidth=2)
    
    # 设置图表属性
    ax_main.set_xlabel('Batch Number', fontsize=14, fontweight='bold')
    ax_main.set_ylabel('Completion Rate (%)', fontsize=14, fontweight='bold')
    ax_main.set_title('Completion Rate Trend: With Plan vs Without Plan\n(Raw Data + 5-Batch Moving Average)', 
                     fontsize=16, fontweight='bold', pad=20)
    
    # 改进图例
    legend_elements = [
        plt.Line2D([0], [0], color=color_with_plan_smooth, marker='o', linewidth=3, 
                  markersize=8, markerfacecolor='white', markeredgewidth=2, label='With Plan (MA-5)'),
        plt.Line2D([0], [0], color=color_without_plan_smooth, marker='s', linewidth=3, 
                  markersize=8, markerfacecolor='white', markeredgewidth=2, label='Without Plan (MA-5)'),
        plt.Line2D([0], [0], color=color_with_plan, alpha=0.6, linewidth=2, label='With Plan (Raw)'),
        plt.Line2D([0], [0], color=color_without_plan, alpha=0.6, linewidth=2, label='Without Plan (Raw)')
    ]
    ax_main.legend(handles=legend_elements, fontsize=11, loc='upper left', 
                  framealpha=0.95, edgecolor='gray', fancybox=True, shadow=True)
    
    # 改进网格
    ax_main.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
    ax_main.set_axisbelow(True)
    
    # 设置y轴范围从0开始，上限留一些空间
    ax_main.set_ylim(bottom=0, top=105)
    
    # 添加统计信息框
    stats_text = []
    if with_plan_batches:
        avg_with = sum([b['completion_rate'] for b in with_plan_batches]) / len(with_plan_batches) * 100
        std_with = np.std([b['completion_rate'] * 100 for b in with_plan_batches])
        stats_text.append(f'With Plan:\n  Mean: {avg_with:.2f}%\n  Std: {std_with:.2f}%\n  Count: {len(with_plan_batches)}')
    
    if without_plan_batches:
        avg_without = sum([b['completion_rate'] for b in without_plan_batches]) / len(without_plan_batches) * 100
        std_without = np.std([b['completion_rate'] * 100 for b in without_plan_batches])
        stats_text.append(f'Without Plan:\n  Mean: {avg_without:.2f}%\n  Std: {std_without:.2f}%\n  Count: {len(without_plan_batches)}')
    
    if stats_text:
        stats_str = '\n\n'.join(stats_text)
        ax_main.text(0.98, 0.02, stats_str, transform=ax_main.transAxes, fontsize=10, 
                    verticalalignment='bottom', horizontalalignment='right',
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', 
                             edgecolor='gray', alpha=0.95))
    
    plt.tight_layout()
    
    # 保存图表
    output_path = os.path.join(logs_dir, 'completion_rate_trend.png')
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"\n图表已保存到: {output_path}")
    
    # 打印详细数据
    print("\n" + "="*80)
    print("详细数据:")
    print("="*80)
    print(f"{'Batch #':<10} {'Type':<15} {'DateTime':<20} {'Completion Rate':<15}")
    print("-"*80)
    
    for i, batch in enumerate(batches, 1):
        print(f"{i:<10} {batch['type']:<15} {batch['datetime'].strftime('%Y-%m-%d %H:%M'):<20} {batch['completion_rate']*100:.2f}%")
    
    print("="*80)
    
    # 显示图表
    plt.show()

if __name__ == '__main__':
    main()
