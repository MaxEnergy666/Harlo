import matplotlib.pyplot as plt
import numpy as np

# ============================================================================
# 统一配色方案 - 满足 WCAG 2.0 对比度 ≥ 4.5:1，灰度打印友好
# ============================================================================
# 主色调（深色系，高对比度）
COLORS = {
    'primary': '#003366',      # 深蓝 - 对比度 ~12:1
    'secondary': '#CC3700',    # 橙红 - 对比度 ~7:1
    'tertiary': '#006633',     # 深绿 - 对比度 ~10:1
    'quaternary': '#4B0082',   # 深紫 - 对比度 ~9:1
}

# 浅色填充色（用于图表元素）
FILL_COLORS = {
    'reset': '#FFCC80',        # 浅橙
    'rollout': '#80BBD9',      # 浅蓝
    'infogain': '#FFE066',     # 浅黄
    'update': '#A3D9A5',       # 浅绿
}

# 边框色（深色，确保对比度）
EDGE_COLORS = {
    'reset': '#994D00',        # 深橙边框
    'rollout': '#003366',      # 深蓝边框
    'infogain': '#996600',     # 深黄边框
    'update': '#004d00',       # 深绿边框
}

# 填充图案（灰度打印友好）
PATTERNS = ['///', '...', '\\\\\\', 'xxx']  # hatches for grayscale

# ============================================================================
# 全局样式设置
# ============================================================================
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'font.size': 11,
    'axes.linewidth': 1.2,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    # 'axes.labelweight': 'semibold',
    'xtick.major.width': 1.0,
    'ytick.major.width': 1.0,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 10,
    'legend.framealpha': 0.95,
})

# 数据
methods = ['GRPO', 'Harlo', 'EAGLET-style']

# GRPO: rollout + update (无InfoGain)
grpo_reset = 10.987
grpo_rollout = 136.287
grpo_infogain = 0
grpo_update = 113.379

# Harlo: rollout + InfoGain + update
harlo_reset = 10.987
harlo_rollout = 136.287
harlo_infogain = 66.278
harlo_update = 113.379

# EAGLET-style: 2倍rollout + update + 额外开销
eaglet_reset = 21.974
eaglet_rollout = 272.574
eaglet_infogain = 0
eaglet_update = 113.379

# 堆叠数据
reset = [grpo_reset, harlo_reset, eaglet_reset]
rollout = [grpo_rollout, harlo_rollout, eaglet_rollout]
infogain = [grpo_infogain, harlo_infogain, eaglet_infogain]
update = [grpo_update, harlo_update, eaglet_update]

# 计算总计
totals = [sum(x) for x in zip(reset, rollout, infogain, update)]

# ============================================================================
# 绘图
# ============================================================================
fig, ax = plt.subplots(figsize=(5, 4))
bar_width = 0.6
x = np.arange(len(methods))

# 堆叠柱状图 - 使用填充图案和边框确保灰度可读性
categories = ['Environment Reset', 'Rollout Collection', 'InfoGain Computation', 'Policy Update']
data_layers = [reset, rollout, infogain, update]
fill_colors = [FILL_COLORS['reset'], FILL_COLORS['rollout'], 
               FILL_COLORS['infogain'], FILL_COLORS['update']]
edge_colors = [EDGE_COLORS['reset'], EDGE_COLORS['rollout'], 
               EDGE_COLORS['infogain'], EDGE_COLORS['update']]
patterns = PATTERNS

# 计算每层的底部位置
bottoms = [np.zeros(len(methods))]
for i in range(len(data_layers) - 1):
    bottoms.append(bottoms[i] + np.array(data_layers[i]))

# 绘制堆叠柱状图
bars = []
for i, (data, fill_color, edge_color, pattern) in enumerate(zip(
        data_layers, fill_colors, edge_colors, patterns)):
    bar = ax.bar(x, data, bar_width, bottom=bottoms[i],
                 label=categories[i],
                 color=fill_color, 
                 edgecolor=edge_color,
                 linewidth=1.5,
                 hatch=pattern)  # 添加填充图案
    bars.append(bar)

# 添加总计标签
for i, total in enumerate(totals):
    ax.text(i, total + 8, f'{total:.1f}s', 
            ha='center', va='bottom',
            fontsize=11, fontweight='bold', 
            color='#1a1a1a')  # 深色文字确保可读性

# 图表样式
ax.set_ylabel('Time per Iteration (seconds)')
ax.set_xticks(x)
ax.set_xticklabels(methods)
ax.set_ylim(0, max(totals) * 1.18)

# 网格 - 使用浅灰色，不干扰数据
ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.8, color='#666666')
ax.set_axisbelow(True)

# 边框样式
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(1.2)
ax.spines['left'].set_color('#333333')
ax.spines['bottom'].set_linewidth(1.2)
ax.spines['bottom'].set_color('#333333')

# 图例 - 添加填充图案说明
legend = ax.legend(loc='upper left', fontsize=8,
                   frameon=True, fancybox=False,
                   edgecolor='#333333', framealpha=0.95)

plt.tight_layout()
plt.savefig('harlo_time_comparison.png', dpi=300, bbox_inches='tight', format='png')
plt.show()