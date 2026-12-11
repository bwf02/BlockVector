#!/usr/bin/env python3
"""Section 3 (Motivation): Strictly aligned with tc_level_throughtput.pdf & format_store_mem.pdf."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.style import (
    BAR_CORAL,
    BAR_ORANGE,
    BAR_PURPLE,
    EDGE_LW,
    FONTSIZE,
    apply_paper_rc,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", default="artifacts/results/sec3_motivation")
    args = parser.parse_args()
    in_dir = Path(args.in_dir)
    apply_paper_rc()

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # (a) DETC vs SPTC instruction throughput — exact tc_level_throughtput.pdf style
    ax0 = axes[0]
    tc_rows = list(csv.DictReader((in_dir / "tc_throughput.csv").open()))
    detc = next(r for r in tc_rows if "DETC" in r["kernel"])
    sptc = next(r for r in tc_rows if "SPTC" in r["kernel"])
    groups = ["Useful\n(non-zero)", "Dense-equiv\n(2:4 nominal)"]
    detc_vals = [float(detc["useful_tflops"]), float(detc["dense_eq_tflops"])]
    sptc_vals = [float(sptc["useful_tflops"]), float(sptc["dense_eq_tflops"])]
    x = np.arange(len(groups))
    w = 0.30

    ax0.set_axisbelow(True)
    ax0.grid(True, axis="y", color="#E0E0E0", linewidth=0.8)
    ax0.bar(x - w / 2, detc_vals, w, label="DETC MMA", color=BAR_CORAL, edgecolor="black", linewidth=EDGE_LW)
    ax0.bar(x + w / 2, sptc_vals, w, label="SPTC MMA", color=BAR_PURPLE, edgecolor="black", linewidth=EDGE_LW)
    for i in range(len(groups)):
        ratio = detc_vals[i] / sptc_vals[i]
        top_y = max(detc_vals[i], sptc_vals[i])
        ax0.text(x[i], top_y + 3.5, f"{ratio:.3f}×", ha="center", va="bottom", fontweight="bold", fontsize=FONTSIZE - 1)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.set_xticks(x)
    ax0.set_xticklabels(groups, fontsize=FONTSIZE - 1)
    ax0.set_ylim(0, max(sptc_vals) * 1.18)
    ax0.set_ylabel("Throughput (TFLOP/s)", fontsize=FONTSIZE)
    ax0.set_title("(a) DETC vs. SPTC Throughput", fontsize=FONTSIZE)
    ax0.legend(frameon=False, loc="upper left", ncol=2, fontsize=FONTSIZE - 2, columnspacing=1.0, handlelength=1.4)

    # (b) Metadata & format storage — exact format_store_mem.pdf style (coral/purple/orange + black edge + dot hatch)
    ax1 = axes[1]
    by_fmt = defaultdict(list)
    sps = []
    for r in csv.DictReader((in_dir / "storage_footprint.csv").open()):
        if r["sparsity"] not in sps:
            sps.append(r["sparsity"])
        by_fmt[r["format"]].append(float(r["size_mb"]))

    # Compute pure metadata MB (subtract FP16 value bytes for 4096x4096)
    val_mb = [(4096 * 4096 * (1.0 - int(s.rstrip("%")) / 100.0) * 2) / (1024 * 1024) for s in sps]
    ve_meta = [max(0.0, t - v) for t, v in zip(by_fmt["VectorSparse"], val_mb)]
    bv_meta = [max(0.0, t - v) for t, v in zip(by_fmt["BlockVector"], val_mb)]
    # Split VENOM metadata into V:N:M col_indices + SPTC 2-bit meta_array
    sptc_2bit = [(4096 * 4096 * (1.0 - int(s.rstrip("%")) / 100.0) * 0.25) / (1024 * 1024) for s in sps]
    vnm_col = [max(0.0, t - v - s2) for t, v, s2 in zip(by_fmt["Spatha"], val_mb, sptc_2bit)]

    x2 = np.arange(len(sps))
    bw = 0.22
    ax1.set_axisbelow(True)
    ax1.bar(x2 - bw, ve_meta, bw, label="Vector-Encoding metadata", color=BAR_ORANGE, edgecolor="black", linewidth=EDGE_LW)
    ax1.bar(x2, vnm_col, bw, label="V:N:M col_indices", color=BAR_PURPLE, edgecolor="black", linewidth=EDGE_LW)
    ax1.bar(x2, sptc_2bit, bw, bottom=vnm_col, label="SPTC meta_array", color=BAR_PURPLE, edgecolor="black", linewidth=EDGE_LW, hatch="..")
    ax1.bar(x2 + bw, bv_meta, bw, label="Tiled-VW metadata", color=BAR_CORAL, edgecolor="black", linewidth=EDGE_LW)

    ax1.set_xticks(x2)
    ax1.set_xticklabels(sps, fontsize=FONTSIZE)
    ax1.set_xlabel("Sparsity ratio", fontsize=FONTSIZE)
    ax1.set_ylabel("Metadata usage (MB)", fontsize=FONTSIZE)
    ax1.set_title("(b) Format Metadata Overhead (4096×4096, V=64)", fontsize=FONTSIZE)
    ax1.legend(loc="upper right", fontsize=FONTSIZE - 2.5, frameon=True, edgecolor="#CCCCCC")

    plt.tight_layout()
    out_pdf = in_dir / "fig_motivation.pdf"
    plt.savefig(out_pdf, dpi=1000)
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    main()
