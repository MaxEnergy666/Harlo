# Success Rate Comparison - 多环境对比版本
# ALFWorld, SciWorld, WebShop - 7B vs 1.5B模型

import wandb
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# ============================================================================
# 统一配色方案 - 满足 WCAG 2.0 对比度 ≥ 4.5:1,灰度打印友好
# ============================================================================
# 主色调（深色系，高对比度）
COLORS = {
    'primary': '#003366',      # 深蓝 - 对比度 ~12:1
    'secondary': '#CC3700',    # 橙红 - 对比度 ~7:1
}

# 线型样式（灰度打印友好）
LINE_STYLES = ['-', '--']
MARKERS = ['o', 's']
MARKER_SIZES = [6, 6]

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

    'xtick.major.width': 1.0,
    'ytick.major.width': 1.0,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 10,
    'legend.framealpha': 0.95,
})

api = wandb.Api()

# Define runs for each environment
environments = {
    'ALFWorld': {
        'runs': [
            ("/2961830890-south-china-university-of-technology/verl_agent_alfworld/runs/g4df6lsi", "7B"),
            ("/2961830890-south-china-university-of-technology/verl_agent_alfworld/runs/j7lvviaa", "1.5B"),
        ]
    },
    'SciWorld': {
        'runs': [
            ("/2961830890-south-china-university-of-technology/verl_agent_sciworld/runs/2ewyawuv", "7B"),
            ("/2961830890-south-china-university-of-technology/verl_agent_sciworld/runs/f3zzu5aq", "1.5B"),
        ]
    },
    'WebShop': {
        'runs': [
            ("/2961830890-south-china-university-of-technology/verl_agent_webshop/runs/l87bdkvz", "7B"),
            ("/2961830890-south-china-university-of-technology/verl_agent_webshop/runs/4nmolqfq", "1.5B"),
        ]
    }
}

def smooth_data(data, window_size=10):
    """Apply moving average smoothing to the data."""
    if len(data) < window_size:
        return data
    return data.rolling(window=window_size, min_periods=1).mean()

# ============================================================================
# 绘制三个子图
# ============================================================================
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

for env_idx, (env_name, env_data) in enumerate(environments.items()):
    ax = axes[env_idx]
    
    for idx, (run_path, label) in enumerate(env_data['runs']):
        run = api.run(run_path)
        history = run.history()

        if "episode/success_rate" in history.columns:
            data = history["episode/success_rate"].dropna()

            # Smooth the data
            smoothed_data = smooth_data(data, window_size=5)
            
            # 使用颜色 + 线型 + 标记三重编码（灰度友好）
            ax.plot(smoothed_data.index, smoothed_data.values,
                    label=label,
                    color=list(COLORS.values())[idx],
                    linestyle=LINE_STYLES[idx],
                    linewidth=2.5,
                    marker=MARKERS[idx],
                    markersize=MARKER_SIZES[idx],
                    markevery=20,  # 每20个点显示一个标记
                    markeredgecolor='white',
                    markeredgewidth=1)

            print(f"{env_name} - {label}: Found {len(data)} data points")
        else:
            print(f"{env_name} - {label}: 'episode/success_rate' not found in columns")
            print(f"Available columns: {list(history.columns)}")

    # 图表样式
    ax.set_title(f"{env_name}", pad=10)

    # 网格
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8, color='#666666')
    ax.set_axisbelow(True)

    # 边框样式
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['left'].set_color('#333333')
    ax.spines['bottom'].set_linewidth(1.2)
    ax.spines['bottom'].set_color('#333333')

    # 图例
    legend = ax.legend(loc='lower right', fontsize=10,
                       frameon=True, fancybox=False,
                       edgecolor='#333333', framealpha=0.95)

plt.tight_layout()
plt.savefig("success_rate_comparison_all.png", dpi=300, bbox_inches='tight')
plt.show()

print("\nPlot saved to success_rate_comparison_all.png")