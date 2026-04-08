#!/usr/bin/env python3
"""
绘制 NMI (Normalized Mutual Information) 矩阵的热力图
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def plot_nmi_heatmap(csv_path: str, output_path: str = None, figsize=(14, 10), cmap="YlOrRd"):
    """
    从 CSV 文件读取 NMI 矩阵并绘制热力图
    
    Args:
        csv_path: NMI 矩阵 CSV 文件路径
        output_path: 输出图片路径 (默认与 CSV 同目录)
        figsize: 图片大小
        cmap: 颜色映射
    """
    # 读取 CSV
    df = pd.read_csv(csv_path, index_col=0)
    
    # 如果没有指定输出路径，使用与 CSV 相同的目录
    if output_path is None:
        csv_file = Path(csv_path)
        output_path = csv_file.parent / f"{csv_file.stem}_heatmap.png"
    
    # 创建图形
    fig, ax = plt.subplots(figsize=figsize)
    
    # 设置全局字体大小
    plt.rcParams.update({'font.size': 14})

    # 绘制热力图
    mask = np.triu(np.ones_like(df, dtype=bool), k=1)  # 只显示下三角
    sns.heatmap(
        df,
        annot=True,
        fmt=".3f",
        cmap=cmap,
        vmin=0,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "NMI"},
        ax=ax,
        mask=mask,
        annot_kws={"size": 12}
    )

    # 设置标题和标签
    ax.set_title("Normalized Mutual Information (NMI) Matrix", fontsize=18, fontweight='bold', pad=20)

    # 旋转标签
    plt.xticks(rotation=45, ha='right', fontsize=12)
    plt.yticks(rotation=0, fontsize=12)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Heatmap saved to: {output_path}")
    
    # 显示图片
    plt.show()
    
    return fig, ax


def plot_nmi_heatmap_full(csv_path: str, output_path: str = None, figsize=(14, 10), cmap="YlOrRd"):
    """
    绘制完整的 NMI 热力图（显示所有数值）
    """
    # 读取 CSV
    df = pd.read_csv(csv_path, index_col=0)
    
    # 如果没有指定输出路径，使用与 CSV 相同的目录
    if output_path is None:
        csv_file = Path(csv_path)
        output_path = csv_file.parent / f"{csv_file.stem}_heatmap_full.png"
    
    # 创建图形
    fig, ax = plt.subplots(figsize=figsize)
    
    # 设置全局字体大小
    plt.rcParams.update({'font.size': 14})

    # 绘制热力图（显示所有值）
    sns.heatmap(
        df,
        annot=True,
        fmt=".3f",
        cmap=cmap,
        vmin=0,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "NMI"},
        ax=ax,
        annot_kws={"size": 12}
    )

    # 设置标题和标签
    ax.set_title("Normalized Mutual Information (NMI) Matrix", fontsize=18, fontweight='bold', pad=20)

    # 旋转标签
    plt.xticks(rotation=45, ha='right', fontsize=12)
    plt.yticks(rotation=0, fontsize=12)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Full heatmap saved to: {output_path}")
    
    # 显示图片
    plt.show()
    
    return fig, ax


def main():
    parser = argparse.ArgumentParser(
        description="Plot NMI matrix heatmap from CSV file"
    )
    parser.add_argument(
        "--csv_path",
        required=True,
        help="Path to NMI matrix CSV file"
    )
    parser.add_argument(
        "--output_path",
        default=None,
        help="Output image path (default: same directory as CSV)"
    )
    parser.add_argument(
        "--full",
        action='store_true',
        help="Plot full matrix (default: lower triangle only)"
    )
    parser.add_argument(
        "--cmap",
        default="YlOrRd",
        help="Colormap (default: YlOrRd)"
    )
    args = parser.parse_args()
    
    if args.full:
        plot_nmi_heatmap_full(args.csv_path, args.output_path, cmap=args.cmap)
    else:
        plot_nmi_heatmap(args.csv_path, args.output_path, cmap=args.cmap)


if __name__ == "__main__":
    main()
