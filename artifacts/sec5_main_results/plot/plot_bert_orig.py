import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.plot_box import plotBox, plotAxeBox
import common.config as config
import matplotlib.pyplot as plt
import numpy as np
import os

if __name__ == "__main__":

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    fig.subplots_adjust(left=config.left, bottom=config.bottom, right=config.right, top=config.top, wspace=config.wspace, hspace=config.hspace)

    vector_length = 128
    bert_large = sys.argv[1] if len(sys.argv) > 1 else "artifacts/results/sec5_main_results/bert_large.csv"
    bert_base = sys.argv[2] if len(sys.argv) > 2 else "artifacts/results/sec5_main_results/bert_base.csv"

    plotAxeBox(bert_base, 32, config.bert_yticks[0], "BERT-base", "V=32", axes[0, 0], config)
    plotAxeBox(bert_base, 64, config.bert_yticks[1], None, "V=64", axes[0, 1], config)
    plotAxeBox(bert_base, 128, config.bert_yticks[2], None, "V=128", axes[0, 2], config)

    plotAxeBox(bert_large, 32, config.bert_yticks[3], "BERT-large", "V=32", axes[1, 0], config)
    plotAxeBox(bert_large, 64, config.bert_yticks[4], None, "V=64", axes[1, 1], config)
    plotAxeBox(bert_large, 128, config.bert_yticks[5], None, "V=128", axes[1, 2], config)

    # fig.tight_layout()

    fig.legend(handles=config.legends, loc='upper center', bbox_to_anchor=(0.52, 1.005), ncol=7, 
               fontsize=config.fontsize, columnspacing=0.4, handletextpad=0.4, labelspacing=0.8)
    
    fig.text(0.5, 0.02, 'Sparsity', ha='center', fontsize=config.fontsize)
    fig.text(0.005, 0.5, 'Speedup over cuBLASHgemm(log scale)', va='center', rotation='vertical', fontsize=config.fontsize)

    save_path = "artifacts/results/sec5_main_results/bert_kernel_zill.pdf"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=1000)
    print(save_path)
