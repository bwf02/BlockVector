import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib.pyplot as plt
import numpy as np
import os

# Data configuration
kernels = ['Spatha', 'CLASP', 'VectorSparse']
without_meta = [68.64, 84.51, 698.43]  # Time in microseconds
naive = [75.04, 145.92, 722.14]        # Time in microseconds
fontsize = 14

# Matrix dimensions and FLOP calculation
M, N, K = 2048, 1024, 1024
flops = 2 * M * N * K  # Total FLOP for matrix multiplication

# Convert time (us) to throughput (GFLOPS)
without_meta_gflops = [flops / (time * 1e-6) / 1e9 for time in without_meta]
naive_gflops = [flops / (time * 1e-6) / 1e9 for time in naive]

# Plotting configuration
x = np.arange(len(kernels))
fontsize = 14
width = 0.1
# Create figure and axis
fig, ax = plt.subplots(figsize=(10, 6))  # 图形宽度为10英寸，高度为6英寸

# Create bars
plt.bar(x - width/2, without_meta_gflops, width, 
               label='without metadata', color='#F08784', edgecolor='black')
plt.bar(x + width/2, naive_gflops, width, 
               label='with metadata', color='#8267FF', edgecolor='black')

xw  = 0.05
linewidth=1
# Add connecting lines and difference annotations
for i in range(len(kernels)):
    ano_pos = i + width + 0.02

    x1 = x[i] - width/2
    x2 = x[i] + width/2
    y1 = without_meta_gflops[i]
    y2 = naive_gflops[i]
    
    # Calculate difference
    # diff = f"{max(y1,y2)/min(y1,y2):.2f}"
    # diff = f"{max(y1,y2) - min(y1,y2):.2f}"
    diff = f"{(max(y1,y2) - min(y1,y2))/y2 * 100:.2f}"

    # Draw horizontal line connecting bars
    plt.hlines(y=y1, xmin=ano_pos , xmax=ano_pos + xw, 
             colors='red', linestyles='--', linewidth=linewidth)
    plt.hlines(y=y2, xmin=ano_pos , xmax=ano_pos + xw, 
             colors='red', linestyles='--', linewidth=linewidth)
    
    # Draw vertical lines connecting to bars
    plt.vlines(x=ano_pos + xw/2, ymin=min(y1, y2), ymax=max(y1, y2), 
             colors='red', linestyles='--', linewidth=linewidth)
    
    # label = f'Δ={diff}x'
    label = f'Δ={diff}%'

    mid_y = (y1 + y2) / 2
    plt.annotate(label,
                xy=(ano_pos + xw/2, mid_y),
                xytext=(12, 0),
                textcoords='offset points',
                ha='left',
                va='center',
                bbox=dict(boxstyle='round,pad=0.5',
                        fc='yellow',
                        alpha=0.3),
                zorder=2,
                fontsize=fontsize)

# Customize plot
plt.ylabel('Throughput (GFLOPS)', fontsize=fontsize)

plt.xticks(x, kernels, fontsize=fontsize)
plt.legend(fontsize=fontsize, ncol=1)
# plt.grid(axis='y')

# Adjust layout to prevent annotation cutoff
plt.tight_layout()

# Save plot
save_path = "artifacts/results/sec3_motivation/plot_without_col.pdf"
os.makedirs(os.path.dirname(save_path), exist_ok=True)
plt.savefig(save_path, dpi=1000, bbox_inches='tight')
print(f"{save_path}")