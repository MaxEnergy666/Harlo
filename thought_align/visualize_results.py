#!/usr/bin/env python3
"""
可视化实验结果：PMI vs 文本损坏比例
"""
import json
import matplotlib.pyplot as plt
import numpy as np


def load_results(filepath="results.json"):
    """加载实验结果"""
    with open(filepath, 'r') as f:
        return json.load(f)


def extract_data(results, corruption_mode, experiment_type):
    """提取特定实验的数据"""
    data = results[corruption_mode][experiment_type]
    ratios = [item["ratio"] for item in data]
    pmis = [item["pmi"] for item in data]
    return ratios, pmis


def plot_single_experiment(ax, ratios, pmis, title, color, ylim=None):
    """绘制单个实验结果"""
    ax.plot(ratios, pmis, marker='o', linewidth=2, markersize=6, color=color)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('Corruption Ratio', fontsize=12)
    ax.set_ylabel('PMI', fontsize=12)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    if ylim:
        ax.set_ylim(ylim)
    ax.set_xlim(-0.02, 1.02)


def create_comparison_plot(results, save_path="comparison_plot.png"):
    """创建对比图：replace和delete两种模式的对比"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('PMI vs Text Corruption: Replace vs Delete', fontsize=16, fontweight='bold')

    # Replace mode - Z_p^(subtask) vs Z_e^(subtask)
    ratios, pmis = extract_data(results, "replace", "z_p_subtask_vs_z_e_subtask")
    plot_single_experiment(
        axes[0, 0], ratios, pmis,
        'Replace Mode: $Z_p^{(subtask)}$ vs $Z_e^{(subtask)}$',
        'tab:blue'
    )

    # Replace mode - Z_p^(subtask) vs Z_e^(query)
    ratios, pmis = extract_data(results, "replace", "z_p_subtask_vs_z_e_query")
    plot_single_experiment(
        axes[0, 1], ratios, pmis,
        'Replace Mode: $Z_p^{(subtask)}$ vs $Z_e^{(query)}$ (Control)',
        'tab:orange'
    )

    # Delete mode - Z_p^(subtask) vs Z_e^(subtask)
    ratios, pmis = extract_data(results, "delete", "z_p_subtask_vs_z_e_subtask")
    plot_single_experiment(
        axes[1, 0], ratios, pmis,
        'Delete Mode: $Z_p^{(subtask)}$ vs $Z_e^{(subtask)}$',
        'tab:green'
    )

    # Delete mode - Z_p^(subtask) vs Z_e^(query)
    ratios, pmis = extract_data(results, "delete", "z_p_subtask_vs_z_e_query")
    plot_single_experiment(
        axes[1, 1], ratios, pmis,
        'Delete Mode: $Z_p^{(subtask)}$ vs $Z_e^{(query)}$ (Control)',
        'tab:red'
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved comparison plot to {save_path}")
    plt.close()


def create_overlay_plot(results, save_path="overlay_plot.png"):
    """创建叠加图：两种损坏模式的对比"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('PMI vs Text Corruption: Replace vs Delete Overlay', fontsize=16, fontweight='bold')

    # 左图：Z_p^(subtask) vs Z_e^(subtask) - 两种模式对比
    ratios_replace, pmis_replace = extract_data(results, "replace", "z_p_subtask_vs_z_e_subtask")
    ratios_delete, pmis_delete = extract_data(results, "delete", "z_p_subtask_vs_z_e_subtask")

    axes[0].plot(ratios_replace, pmis_replace, marker='o', linewidth=2, markersize=6,
                 label='Replace', color='tab:blue')
    axes[0].plot(ratios_delete, pmis_delete, marker='s', linewidth=2, markersize=6,
                 label='Delete', color='tab:green')
    axes[0].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    axes[0].set_xlabel('Corruption Ratio', fontsize=12)
    axes[0].set_ylabel('PMI', fontsize=12)
    axes[0].set_title('$Z_p^{(subtask)}$ vs $Z_e^{(subtask)}$', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim(-0.02, 1.02)

    # 右图：Control组 - 两种模式对比（应该都保持不变）
    ratios_replace, pmis_replace = extract_data(results, "replace", "z_p_subtask_vs_z_e_query")
    ratios_delete, pmis_delete = extract_data(results, "delete", "z_p_subtask_vs_z_e_query")

    axes[1].plot(ratios_replace, pmis_replace, marker='o', linewidth=2, markersize=6,
                 label='Replace', color='tab:orange')
    axes[1].plot(ratios_delete, pmis_delete, marker='s', linewidth=2, markersize=6,
                 label='Delete', color='tab:red')
    axes[1].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    axes[1].set_xlabel('Corruption Ratio', fontsize=12)
    axes[1].set_ylabel('PMI', fontsize=12)
    axes[1].set_title('$Z_p^{(subtask)}$ vs $Z_e^{(query)}$ (Control)', fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim(-0.02, 1.02)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved overlay plot to {save_path}")
    plt.close()


def create_summary_plot(results, save_path="summary_plot.png"):
    """创建总结图：所有实验结果汇总"""
    fig, ax = plt.subplots(figsize=(12, 7))

    # 提取所有数据
    ratios_replace_subtask, pmis_replace_subtask = extract_data(results, "replace", "z_p_subtask_vs_z_e_subtask")
    ratios_replace_query, pmis_replace_query = extract_data(results, "replace", "z_p_subtask_vs_z_e_query")
    ratios_delete_subtask, pmis_delete_subtask = extract_data(results, "delete", "z_p_subtask_vs_z_e_subtask")
    ratios_delete_query, pmis_delete_query = extract_data(results, "delete", "z_p_subtask_vs_z_e_query")

    # 绘制四条曲线
    ax.plot(ratios_replace_subtask, pmis_replace_subtask, marker='o', linewidth=2.5, markersize=7,
            label='Replace: $Z_p^{(subtask)}$ vs $Z_e^{(subtask)}$', color='tab:blue')
    ax.plot(ratios_replace_query, pmis_replace_query, marker='o', linewidth=2.5, markersize=7,
            label='Replace: $Z_p^{(subtask)}$ vs $Z_e^{(query)}$ (Control)', color='tab:cyan', linestyle='--')
    ax.plot(ratios_delete_subtask, pmis_delete_subtask, marker='s', linewidth=2.5, markersize=7,
            label='Delete: $Z_p^{(subtask)}$ vs $Z_e^{(subtask)}$', color='tab:green')
    ax.plot(ratios_delete_query, pmis_delete_query, marker='s', linewidth=2.5, markersize=7,
            label='Delete: $Z_p^{(subtask)}$ vs $Z_e^{(query)}$ (Control)', color='tab:olive', linestyle='--')

    ax.axhline(y=0, color='gray', linestyle='-', alpha=0.4)
    ax.set_xlabel('Corruption Ratio', fontsize=13)
    ax.set_ylabel('Pointwise Mutual Information (PMI)', fontsize=13)
    ax.set_title('PMI vs Text Corruption: All Experiments', fontsize=15, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.02, 1.02)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved summary plot to {save_path}")
    plt.close()


def print_statistics(results):
    """打印统计信息"""
    print("\n" + "="*60)
    print("EXPERIMENT RESULTS SUMMARY")
    print("="*60)

    for mode in ["replace", "delete"]:
        print(f"\n--- {mode.upper()} MODE ---")

        for exp_type in ["z_p_subtask_vs_z_e_subtask", "z_p_subtask_vs_z_e_query"]:
            ratios, pmis = extract_data(results, mode, exp_type)

            pmi_start = pmis[0]
            pmi_end = pmis[-1]
            pmi_min = min(pmis)
            pmi_max = max(pmis)

            exp_name = "Z_p^(subtask) vs Z_e^(subtask)" if "subtask" in exp_type else "Z_p^(subtask) vs Z_e^(query)"
            print(f"\n{exp_name}:")
            print(f"  PMI at ratio=0.0:  {pmi_start:.4f}")
            print(f"  PMI at ratio=1.0:  {pmi_end:.4f}")
            print(f"  PMI min:           {pmi_min:.4f}")
            print(f"  PMI max:           {pmi_max:.4f}")
            print(f"  PMI change:        {pmi_end - pmi_start:.4f}")


def main():
    # 加载结果
    results = load_results("results.json")

    # 生成各种可视化
    create_comparison_plot(results, "result/comparison_plot.png")
    create_overlay_plot(results, "result/overlay_plot.png")
    create_summary_plot(results, "result/summary_plot.png")

    # 打印统计信息
    print_statistics(results)

    print("\n" + "="*60)
    print("All visualizations generated successfully!")
    print("="*60)


if __name__ == "__main__":
    main()
