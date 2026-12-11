import matplotlib.pyplot as plt
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.calac import get_mem
import os
from matplotlib.patches import Patch  # 导入 Patch 用于创建自定义标注

add_list = lambda x, y: [x[i] + y[i] for i in range(len(x))]

vec_row_bytes = []
vec_col_bytes = []
vnm_metas = []
vnm_cols = []
bv_pads = []
bv_cols = []
values = []

m = 2048
k = 1024
sparsity = [50, 70, 75, 80, 90, 95, 98]
Ms = [4, 7, 8, 10, 20, 40, 100]

for idx, (sp, M) in enumerate(zip(sparsity, Ms)):
    sp = float(sp) / 100
    values.append(m * k * (1 - sp) * 2 / 1024 / 1024)
    print(m * k * 2 / 1024 / 1024)
    vec_row, vec_col = get_mem("vec", (m, k), sp)
    vec_row_bytes.append(vec_row)
    vec_col_bytes.append(vec_col)
    vnm_col, vnm_meta = get_mem("vnm", (m, k), sp, M=M)
    vnm_metas.append(vnm_meta)
    vnm_cols.append(vnm_col)
    bv_col, bv_pad = get_mem("bv", (m, k), sp)
    bv_pads.append(bv_pad)
    bv_cols.append(bv_col)

fig, ax = plt.subplots(figsize=(10, 6))  # 图形宽度为10英寸，高度为6英寸

fontsize = 14
bar_width = 0.15
offset = 1.02 * bar_width
x = np.arange(len(sparsity))

print(add_list(vnm_cols, vnm_metas))
print(add_list(vec_col_bytes, vec_row_bytes))

# Add edgecolor='black' and hatch='/' to each bar
plt.bar(x - offset, values, bar_width, label=None, color="#F09B59", edgecolor='black', hatch='//')
plt.bar(x - offset, add_list(vec_col_bytes, vec_row_bytes), bar_width, label='Vector-Encoding metadata', color="#F09B59", bottom=values, edgecolor='black')

plt.bar(x, values, bar_width, label=None, color="#8267FF", edgecolor='black', hatch='//')
plt.bar(x, vnm_cols, bar_width, label='V:N:M col_indices', color="#8267FF", bottom=values, edgecolor='black')
plt.bar(x, vnm_metas, bar_width, label='V:N:M meta_array', color="#8267FF", bottom=add_list(vnm_cols, values), edgecolor='black', hatch='..')

plt.bar(x + offset, values, bar_width, label=None, color="#F08784", edgecolor='black', hatch='//')
plt.bar(x + offset, add_list(bv_pads, bv_cols), bar_width, label='Block-N:M metadata', color="#F08784", bottom=values, edgecolor='black')

plt.bar(x - offset, values, bar_width, label="non-zeros velues", fill=False, hatch='//')

# Define custom legend with hatch pattern using Patch
legends = [
        Patch(color="#F09B59", label="Vector-Encoding metadata"),
        Patch(color="#8267FF", label="V:N:M metadata"),
        Patch(color="#F08784", label="Block-N:M metadata")
]

# Set legend
# plt.legend(handles=legends, loc='upper center', bbox_to_anchor=(0.75, 1.005), ncol=1, 
#            fontsize=fontsize, columnspacing=0.4, handletextpad=0.4, labelspacing=0.8)

plt.xlabel('Sparsity', fontsize=fontsize)
plt.ylabel('Storage memory size (MB)', fontsize=fontsize)
plt.xticks(x, [f"{s}%" for s in sparsity], fontsize=fontsize)
plt.legend(fontsize=fontsize, ncol=1)
fig.tight_layout()

# Save the plot
save_path = "artifacts/results/sec3_motivation/format_store_mem.pdf"
os.makedirs(os.path.dirname(save_path), exist_ok=True)
plt.savefig(save_path, dpi=1000)
print(save_path)
