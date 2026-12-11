#!/usr/bin/env python3
"""Section 5 (Main Results): Strictly aligned with A100.pdf (boxplots) & flash.pdf (OPT-30B bars)."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.style import (
    BAR_CRIMSON,
    BAR_PURPLE,
    EDGE_LW,
    FONTSIZE,
    apply_paper_rc,
    make_paper_legends,
    plot_paper_boxplot,
)


def plot_overall_boxplots(rows, out_path: Path):
    """Replicate A100.pdf: 1x3 horizontal row (DLMC, BERT-base, BERT-large) log-scale boxplots."""
    target_suites = [("dlmc", "DLMC", [0.5, 1.0, 2.0, 4.0, 6.0]),
                     ("bert_base", "BERT-base", [0.5, 1.0, 2.0, 6.0, 10.0]),
                     ("bert_large", "BERT-large", [0.5, 1.0, 2.0, 6.0, 10.0])]
    present = [s for s in target_suites if any(r["suite"] == s[0] for r in rows)]
    if not present:
        return

    fig, axes = plt.subplots(1, len(present), figsize=(5.4 * len(present), 4.0), squeeze=False)
    fig.subplots_adjust(left=0.06, bottom=0.18, right=0.99, top=0.80, wspace=0.18)

    active_libs = set()
    for idx, (sname, title, yticks) in enumerate(present):
        ax = axes[0][idx]
        s_rows = [r for r in rows if r["suite"] == sname]
        sps = sorted({r["sparsity"] for r in s_rows}, key=lambda s: int(s.rstrip("%")))
        lib_data = defaultdict(lambda: [[] for _ in sps])
        for r in s_rows:
            si = sps.index(r["sparsity"])
            for col, name in [
                ("cusparse_vs_cublas", "cuSPARSE"),
                ("cusparselt_vs_cublas", "cuSPARSELt"),
                ("vectorsparse_vs_cublas", "VectorSparse"),
                ("clasp_vs_cublas", "CLASP"),
                ("sputnik_vs_cublas", "Sputnik"),
                ("spatha_vs_cublas", "Spatha"),
                ("bv_vs_cublas", "BlockVector"),
            ]:
                if r.get(col):
                    lib_data[name][si].append(float(r[col]))
                    active_libs.add(name)
        plot_paper_boxplot(ax, sps, lib_data, title=title, ylabel=("Speedup over cuBLAS" if idx == 0 else None), yticks=yticks)

    ordered_active = [l for l in ["cuSPARSE", "cuSPARSELt", "VectorSparse", "CLASP", "Sputnik", "Spatha", "BlockVector"] if l in active_libs]
    handles = make_paper_legends(ordered_active)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.99), ncol=len(handles), fontsize=FONTSIZE, frameon=True, edgecolor="#CCCCCC")
    fig.text(0.52, 0.02, "Sparsity ratio", ha="center", fontsize=FONTSIZE)

    plt.savefig(out_path, dpi=1000)
    print(f"Saved {out_path}")


def plot_opt30b_bars(rows, out_path: Path):
    """Replicate flash.pdf: OPT-30B speedup over Spatha grouped by N (batch size)."""
    opt_rows = [r for r in rows if r["suite"] == "opt_30b" and r.get("bv_vs_spatha")]
    if not opt_rows:
        return

    ns = sorted({int(r["n"]) for r in opt_rows})
    sps = sorted({r["sparsity"] for r in opt_rows}, key=lambda s: int(s.rstrip("%")))
    fig, axes = plt.subplots(1, len(ns), figsize=(3.6 * len(ns), 3.6), squeeze=False, sharey=True)
    fig.subplots_adjust(left=0.07, bottom=0.18, right=0.99, top=0.78, wspace=0.08)

    ymax = 1.6
    for idx, n_val in enumerate(ns):
        ax = axes[0][idx]
        x = np.arange(len(sps))
        w = 0.36
        bv_means = []
        for sp in sps:
            vals = [float(r["bv_vs_spatha"]) for r in opt_rows if int(r["n"]) == n_val and r["sparsity"] == sp]
            bv_means.append(float(np.mean(vals)) if vals else 1.0)
        ymax = max(ymax, max(bv_means) + 0.12)
        ax.bar(x - w / 2, [1.0] * len(sps), w, color=BAR_PURPLE, edgecolor="black", linewidth=EDGE_LW, label="Spatha")
        ax.bar(x + w / 2, bv_means, w, color=BAR_CRIMSON, edgecolor="black", linewidth=EDGE_LW, label="BlockVector")
        ax.set_xticks(x)
        ax.set_xticklabels(sps, fontsize=FONTSIZE - 1)
        ax.set_title(f"N={n_val}", fontsize=FONTSIZE)
        if idx == 0:
            ax.set_ylabel("Average Speedup over Spatha", fontsize=FONTSIZE)

    for ax in axes[0]:
        ax.set_ylim(0.8, round(ymax, 1))

    handles = make_paper_legends(["Spatha", "BlockVector"], include_cublas=False, use_patch=True)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.99), ncol=2, fontsize=FONTSIZE, frameon=True, edgecolor="#CCCCCC")
    fig.text(0.53, 0.02, "Sparsity ratio", ha="center", fontsize=FONTSIZE)

    plt.savefig(out_path, dpi=1000)
    print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="artifacts/results/sec5_main_results/main_results.csv")
    parser.add_argument("--out", default="artifacts/results/sec5_main_results/fig_main_results.pdf")
    args = parser.parse_args()
    apply_paper_rc()

    rows = list(csv.DictReader(open(args.csv, newline="")))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plot_overall_boxplots(rows, out_path)
    plot_opt30b_bars(rows, out_path.with_name("fig_opt30b_vs_spatha.pdf"))


if __name__ == "__main__":
    main()
