import json
import os
import glob
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd

matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False


def extract_batch_info(file_path):
    """从correlation_stats.json文件中提取batch信息"""
    with open(file_path, 'r') as f:
        data = json.load(f)
    
    # 从文件路径中提取batch类型和时间戳
    dirname = os.path.basename(os.path.dirname(file_path))
    parts = dirname.split('_')
    
    # 解析时间戳 (batch_YYYYMMDD_HHMMSS_type)
    date_str = parts[1]
    time_str = parts[2]
    batch_type = '_'.join(parts[3:])  # with_plan 或 without_plan
    
    # 创建datetime对象用于排序
    dt = datetime.strptime(f"{date_str}_{time_str}", "%Y%m%d_%H%M%S")
    
    summary = data.get('summary', {})
    step_correlations = data.get('step_correlations', [])
    
    return {
        'datetime': dt,
        'timestamp': data.get('timestamp', 0),
        'type': batch_type,
        'batch_id': data.get('batch_id', ''),
        'success_rate': summary.get('success_rate', 0),
        'num_steps': summary.get('num_steps', 0),
        'correlations': [step['correlation'] for step in step_correlations],
        'will_get_bonus': [step['will_get_bonus'] for step in step_correlations],
        'dirname': dirname
    }


def main():
    logs_dir = "logs"
    
    # 查找所有correlation_stats.json文件
    pattern = os.path.join(logs_dir, 'batch_*', 'correlation_stats.json')
    files = glob.glob(pattern)
    
    print(f"找到 {len(files)} 个correlation stats文件")
    
    if not files:
        print("未找到任何correlation stats文件，请确保日志目录正确")
        return
    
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
    
    print(f"\n成功解析 {len(batches)} 个batch")
    
    # 只保留without_plan的数据
    without_plan_batches = [b for b in batches if b['type'] == 'without_plan']
    
    print(f"Without plan: {len(without_plan_batches)} 个batch")
    
    if not without_plan_batches:
        print("未找到任何 without_plan 的batch数据")
        return
    
    # 创建图表 - 只绘制without_plan的热力图
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # 自定义颜色映射：负相关用蓝色，正相关用红色
    colors = ['#2166ac', '#4393c3', '#92c5de', '#d1e5f0', '#f7f7f7', 
              '#fddbc7', '#f4a582', '#d6604d', '#b2182b']
    cmap = LinearSegmentedColormap.from_list('RdBu_custom', colors)
    
    # 绘制without_plan的热力图
    plot_heatmap(ax, without_plan_batches, 'Without Plan', cmap)
    
    plt.tight_layout()
    
    # 保存图表
    output_path = os.path.join(logs_dir, 'correlation_heatmap.png')
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"\n热力图已保存到: {output_path}")
    
    # 打印统计信息（只打印without_plan）
    print_correlation_stats(without_plan_batches)
    
    # 显示图表
    plt.show()


def plot_heatmap(ax, batches, title_suffix, cmap):
    """绘制单个热力图"""
    if not batches:
        return
    
    # 找到最大的step数量
    max_steps = max(b['num_steps'] for b in batches)
    num_batches = len(batches)
    
    # 构建数据矩阵
    data = np.full((num_batches, max_steps), np.nan)
    bonus_mask = np.zeros((num_batches, max_steps), dtype=bool)
    
    for i, batch in enumerate(batches):
        correlations = batch['correlations']
        will_get_bonus = batch['will_get_bonus']
        for j, (corr, bonus) in enumerate(zip(correlations, will_get_bonus)):
            data[i, j] = corr
            bonus_mask[i, j] = bonus
    
    # 绘制热力图
    im = ax.imshow(data, cmap=cmap, aspect='auto', vmin=-0.5, vmax=0.5)
    
    # 在每个格子上添加数值标注和bonus标记
    for i in range(num_batches):
        for j in range(max_steps):
            if not np.isnan(data[i, j]):
                value = data[i, j]
                # 根据背景色选择文字颜色
                text_color = 'white' if abs(value) > 0.3 else 'black'
                # 如果有bonus，添加星号标记
                marker = '★' if bonus_mask[i, j] else ''
                ax.text(j, i, f'{value:+.2f}{marker}', 
                       ha='center', va='center', color=text_color, fontsize=8)
    
    # 设置坐标轴
    ax.set_xticks(range(max_steps))
    ax.set_xticklabels([f'Step {i}' for i in range(max_steps)], fontsize=10)
    ax.set_yticks(range(num_batches))
    ax.set_yticklabels([f'Batch {i+1}' for i in range(num_batches)], fontsize=9)
    
    # 设置标题和标签
    ax.set_title(f'Correlation Heatmap\n(★ = Will Get Bonus)', 
                fontsize=14, fontweight='bold', pad=10)
    ax.set_xlabel('Executor Step', fontsize=12, fontweight='bold')
    ax.set_ylabel('Batch Number', fontsize=12, fontweight='bold')
    
    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Correlation Coefficient', fontsize=11, fontweight='bold')
    cbar.ax.tick_params(labelsize=9)
    
    # 添加网格线
    ax.set_xticks(np.arange(-0.5, max_steps, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, num_batches, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=1)


def print_correlation_stats(batches):
    """打印相关系数统计信息（只打印without_plan）"""
    print("\n" + "="*100)
    print("相关系数统计信息 (Without Plan):")
    print("="*100)
    
    if not batches:
        print("  没有数据")
        print("="*100)
        return
    
    print(f"\n  Batch数量: {len(batches)}")
    
    # 计算每个step的平均相关系数
    max_steps = max(b['num_steps'] for b in batches)
    step_correlations = [[] for _ in range(max_steps)]
    
    for batch in batches:
        for i, corr in enumerate(batch['correlations']):
            step_correlations[i].append(corr)
    
    print(f"\n  {'Step':<8} {'Mean Corr':<12} {'Std':<12} {'Max':<12} {'Min':<12} {'Bonus %':<10}")
    print("  " + "-"*80)
    
    for i, corrs in enumerate(step_correlations):
        if corrs:
            mean_corr = np.mean(corrs)
            std_corr = np.std(corrs)
            max_corr = np.max(corrs)
            min_corr = np.min(corrs)
            bonus_pct = sum(1 for c in corrs if c >= 0.1) / len(corrs) * 100
            print(f"  {i:<8} {mean_corr:>+10.4f}  {std_corr:>10.4f}  "
                  f"{max_corr:>+10.4f}  {min_corr:>+10.4f}  {bonus_pct:>8.1f}%")
    
    print("="*100)


if __name__ == '__main__':
    main()
