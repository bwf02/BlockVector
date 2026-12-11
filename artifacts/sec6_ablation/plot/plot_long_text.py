import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.plot_box import plotBox, plotAxeBox, get_data
import common.config as config
import matplotlib.pyplot as plt
import numpy as np
import os

if __name__ == "__main__":

    fig, axes = plt.subplots(1, 3, figsize=(8, 4))
    fig.subplots_adjust(left=0.08, bottom=0.08, right=config.right, top=0.82, wspace=config.wspace, hspace=config.hspace)
    xlabel = ["M0", "M1", "M2", "M3"]
    vector_length = 32
    fontsize = 14

    datasets = "artifacts/results/sec6_ablation/plot_long_text.pdf"

    data = get_data(datasets, 32, config)
    spath_arr, bv_arr = data

    x = range(len(spath_arr))

    width = 0.35  # 设置柱子的宽度

    axes[0].bar([i - width/2 for i in x], spath_arr, width, color='#8267FF', align='center', edgecolor='black')  # 绘制 spath_arr 的柱状图
    axes[0].bar([i + width/2 for i in x], bv_arr, width, color='#F08784', align='center', edgecolor='black')  # 绘制 bv_arr 的柱状图
    axes[0].set_title("V=32", fontsize=fontsize)
    axes[0].set_ylabel("Speedup over cuBLASHgemm", fontsize=fontsize)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(xlabel)


    data = get_data(datasets, 64, config)
    spath_arr, bv_arr = data

    axes[1].bar([i - width/2 for i in x], spath_arr, width, color='#8267FF', align='center', edgecolor='black')  # 绘制 spath_arr 的柱状图
    axes[1].bar([i + width/2 for i in x], bv_arr, width, color='#F08784', align='center', edgecolor='black')  # 绘制 bv_arr 的柱状图
    axes[1].set_title("V=64", fontsize=fontsize)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(xlabel)

    data = get_data(datasets, 128, config)
    spath_arr, bv_arr = data

    print([i / j for i, j in zip(bv_arr, spath_arr)])

    axes[2].bar([i - width/2 for i in x], spath_arr, width, color='#8267FF', align='center', edgecolor='black')  # 绘制 spath_arr 的柱状图
    axes[2].bar([i + width/2 for i in x], bv_arr, width, color='#F08784', align='center', edgecolor='black')  # 绘制 bv_arr 的柱状图
    axes[2].set_title("V=128", fontsize=fontsize)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(xlabel)


    legends = [
               config.Line2D([0], [0], color="#8267FF", marker='s', markersize=8, label="Spatha", linestyle="None"),
               config.Line2D([0], [0], color="#F08784", marker='s', markersize=8, label="BlockVector", linestyle="None")
               ]

    fig.legend(handles=legends, loc='upper center', bbox_to_anchor=(0.51, 1), ncol=3, 
               fontsize=config.fontsize, columnspacing=0.4, handletextpad=0.4, labelspacing=0.8)
    
    # fig.text(0.53, 0.02, 'Sparsity', ha='center', fontsize=config.fontsize)
    # fig.text(0.005, 0.55, 'Speedup over cuBLASHgemm(log scale)', va='center', rotation='vertical', fontsize=config.fontsize)
    # plt.tight_layout()
    save_path = "artifacts/results/sec6_ablation/plot_long_text.pdf"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=1000)
    print(save_path)
