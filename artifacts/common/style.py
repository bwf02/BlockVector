"""Shared plotting style strictly aligned with blockvecotr_taco_major_revision.pdf."""

import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

# Exact color palette extracted from the TACO major revision PDF figures
CUBLAS_COLOR = "#377D22"
LIB_COLORS = {
    "cuSPARSE":     "#007EA7",
    "cuSPARSELt":   "#22B14C",
    "VectorSparse": "#EB8E4E",
    "CLASP":        "#00C5C2",
    "Sputnik":      "#A33DA8",
    "Spatha":       "#7E6BF0",
    "BlockVector":  "#CE5252",
}
# Soft coral / lavender used in motivation bar charts (tc_level_throughtput & format_store_mem)
BAR_CORAL = "#E6867E"
BAR_PURPLE = "#8575D6"
BAR_ORANGE = "#EB8E4E"
BAR_TEAL = "#00C5C2"
BAR_GREEN = "#22B14C"
BAR_CRIMSON = "#CE5252"

LIB_ORDER = ["cuSPARSE", "cuSPARSELt", "VectorSparse", "CLASP", "Sputnik", "Spatha", "BlockVector"]

FONTSIZE = 13
LINEWIDTH = 1.6
EDGE_LW = 1.0
MARKERSIZE = 4.5
BOX_WIDTH = 0.13


def apply_paper_rc():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": FONTSIZE,
        "axes.linewidth": 1.0,
        "axes.edgecolor": "black",
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "legend.framealpha": 0.95,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def make_paper_legends(libs=None, include_cublas=True, use_patch=False):
    libs = libs or LIB_ORDER
    handles = []
    if include_cublas:
        handles.append(
            Line2D([0], [0], color=CUBLAS_COLOR, linestyle="--", linewidth=1.8, label="cuBLAS")
        )
    for name in libs:
        c = LIB_COLORS[name]
        if use_patch:
            handles.append(Patch(facecolor=c, edgecolor="black", linewidth=0.9, label=name))
        else:
            handles.append(Line2D([0], [0], color=c, marker="s", markersize=8, linestyle="None", label=name))
    return handles


def plot_paper_boxplot(ax, sparsity_labels, lib_data_map, title=None, ylabel=None, yticks=None):
    """Exact A100.pdf boxplot style: log y-axis, green dashed y=1, white median, dashed mean line."""
    ax.set_axisbelow(True)
    ax.grid(True, which="major", axis="y", color="#CCCCCC", linewidth=0.8)
    ax.axhline(y=1.0, color=CUBLAS_COLOR, linestyle="--", linewidth=1.6, zorder=2)

    libs = [l for l in LIB_ORDER if l in lib_data_map and any(lib_data_map[l])]
    n_libs = len(libs)
    offset0 = -0.5 * (n_libs - 1) * BOX_WIDTH

    for idx, lib in enumerate(libs):
        color = LIB_COLORS[lib]
        series = lib_data_map[lib]
        valid_pos, valid_data = [], []
        for s_idx, vals in enumerate(series):
            if vals:
                valid_pos.append(s_idx + offset0 + idx * BOX_WIDTH)
                valid_data.append(vals)
        if not valid_data:
            continue
        ax.boxplot(
            valid_data,
            patch_artist=True,
            positions=valid_pos,
            widths=BOX_WIDTH * 0.82,
            boxprops=dict(facecolor=color, color=color, linewidth=1.0),
            whiskerprops=dict(color=color, linewidth=LINEWIDTH),
            flierprops=dict(markeredgecolor=color, markerfacecolor="none", marker="o", markersize=MARKERSIZE, markeredgewidth=1.0),
            medianprops=dict(color="white", linewidth=1.8),
            capprops=dict(color=color, linewidth=LINEWIDTH),
            zorder=3,
        )
        if len(valid_pos) > 1:
            means = [float(np.mean(v)) for v in valid_data]
            ax.plot(valid_pos, means, "--", color=color, linewidth=1.3, zorder=4)

    ax.set_yscale("log")
    if yticks:
        ax.set_yticks(yticks)
        ax.set_yticklabels([f"{y:.1f}" for y in yticks], fontsize=FONTSIZE)
    if title:
        ax.set_title(title, fontsize=FONTSIZE, pad=6)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=FONTSIZE)
    ax.set_xticks(range(len(sparsity_labels)))
    ax.set_xticklabels(sparsity_labels, rotation=22, fontsize=FONTSIZE)
    ax.tick_params(axis="y", labelsize=FONTSIZE)
    ax.yaxis.set_tick_params(which="minor", size=0, width=0)
