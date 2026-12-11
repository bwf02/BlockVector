import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.plot_box import plotBox, plotAxeBox, plot_comparison
import common.config as config
import matplotlib.pyplot as plt
import numpy as np
import os
from matplotlib.lines import Line2D

if __name__ == "__main__":

    fig, axes = plt.subplots(2, 2, figsize=(16, 13))
    fig.subplots_adjust(left=config.left, bottom=0.07, right=config.right, top=0.94, wspace=0.12, hspace=0.18)

    vector_length = 128
    bert_large = "artifacts/results/sec5_main_results/plot_scalability.pdf"
    bert_base = "artifacts/results/sec5_main_results/plot_scalability.pdf"
    result_path = "artifacts/results/sec5_main_results/plot_scalability.pdf"
    config.fontsize = 16
    dlmc_color="#8267FF"
    bert_color="#FF5359"
    xoffset=0.1

    dlmc_mean = plotAxeBox(f"{result_path}/dlmc_256.csv", vector_length, config.dlmc_yticks[0], None, "VectorSparse", axes[0, 0], config, specify_name="Vectorsparse", specify_color=dlmc_color)
    bert_mean = plotAxeBox(bert_large, vector_length, config.dlmc_yticks[0], None, "VectorSparse", axes[0, 0], config, specify_name="Vectorsparse", specify_color=bert_color)
    plot_comparison(dlmc_mean, bert_mean, axes[0, 0], xoffset=xoffset, hline_width=0.02, yticks=config.dlmc_yticks[0], ylabel=None, ylog=True)

    dlmc_mean = plotAxeBox(f"{result_path}/dlmc_256.csv", vector_length, config.dlmc_yticks[1], None, "CLASP", axes[0, 1], config, specify_name="CLASP", specify_color=dlmc_color)
    bert_mean = plotAxeBox(bert_large, vector_length, config.bert_yticks[1], None, "CLASP", axes[0, 1], config, specify_name="CLASP", specify_color=bert_color)
    plot_comparison(dlmc_mean, bert_mean, axes[0, 1], xoffset=xoffset, hline_width=0.02, yticks=config.dlmc_yticks[0], ylabel=None, ylog=True)

    dlmc_mean = plotAxeBox(f"{result_path}/dlmc_256.csv", vector_length, config.dlmc_yticks[1], None, "Spatha", axes[1, 0], config, specify_name="Spatha", specify_color=dlmc_color)
    bert_mean = plotAxeBox(bert_large, vector_length, config.bert_yticks[3], None, "Spatha", axes[1, 0], config, specify_name="Spatha", specify_color=bert_color)
    plot_comparison(dlmc_mean, bert_mean, axes[1, 0], xoffset=xoffset, hline_width=0.02, yticks=config.bert_yticks[3], ylabel=None, ylog=True)

    dlmc_mean = plotAxeBox(f"{result_path}/dlmc_256.csv", vector_length, config.dlmc_yticks[1], None, "BlockVector", axes[1, 1], config, specify_name="BlockVector", specify_color=dlmc_color)
    bert_mean = plotAxeBox(bert_large, vector_length, config.bert_yticks[5], None, "BlockVector", axes[1, 1], config, specify_name="BlockVector", specify_color=bert_color)
    plot_comparison(dlmc_mean, bert_mean, axes[1, 1], xoffset=xoffset, hline_width=0.02, yticks=config.bert_yticks[5], ylabel=None, ylog=True)

    legends = [Line2D([0], [0], color="#377D22", marker='none', markersize=8, label="cuBLAS", linestyle='--'),
               Line2D([0], [0], color=bert_color, marker='s', markersize=8, label="Bert-large", linestyle='None'),
               Line2D([0], [0], color=dlmc_color, marker='s', markersize=8, label="DLMC N=256", linestyle='None')]

    for i in range(2):
        for j in range(2):
            axes[i, j].legend(handles=legends, loc='upper center', bbox_to_anchor=(0.4, 1.005), ncol=3, 
                                fontsize=config.fontsize, columnspacing=0.4, handletextpad=0.4, labelspacing=0.8)
 
    
    fig.text(0.52, 0.02, 'Sparsity', ha='center', fontsize=config.fontsize)
    fig.text(0.013, 0.54, 'Speedup over cuBLASHgemm(log scale)', va='center', rotation='vertical', fontsize=config.fontsize)
    
    save_path = "artifacts/results/sec5_main_results/plot_scalability.pdf"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=1000)
    print(save_path)
