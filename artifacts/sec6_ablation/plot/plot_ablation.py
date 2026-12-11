#!/usr/bin/env python3
"""Section 6 (Ablation Study): Strictly aligned with ablation.pdf & flash.pdf style."""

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
    BAR_GREEN,
    BAR_ORANGE,
    BAR_PURPLE,
    BAR_TEAL,
    CUBLAS_COLOR,
    EDGE_LW,
    FONTSIZE,
    apply_paper_rc,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="artifacts/results/sec6_ablation/ablation.csv")
    parser.add_argument("--out", default="artifacts/results/sec6_ablation/fig_ablation.pdf")
    args = parser.parse_args()
    apply_paper_rc()

    rows = list(csv.DictReader(open(args.csv, newline="")))
    cases = []
    by_case = defaultdict(dict)
    for r in rows:
        if r["case"] not in cases:
            cases.append(r["case"])
        by_case[r["case"]][r["config"]] = float(r["speedup"])

    # Exact paper palette with black bar borders
    key_cfgs = [
        ("128x128_w32x64_s3_noswz", "128×128 s3 (no swz)", BAR_GREEN),
        ("128x128_w32x64_s3",       "128×128 s3 (swz4)",   BAR_TEAL),
        ("128x64_w32x32_s3",        "128×64 w32×32 s3",    BAR_ORANGE),
        ("64x64_w32x32_s3_noswz",   "64×64 w32×32 (no swz)", BAR_PURPLE),
        ("64x64_w32x32_s3",         "64×64 w32×32 (swz4)", BAR_CRIMSON),
    ]

    fig, ax = plt.subplots(figsize=(11.5, 4.2))
    ax.set_axisbelow(True)
    ax.grid(True, axis="y", linestyle="--", color="#AAAAAA", linewidth=0.8)
    ax.axhline(y=1.0, color=CUBLAS_COLOR, linestyle="--", linewidth=1.6, zorder=2)

    x = np.arange(len(cases))
    w = 0.15
    for idx, (cfg_key, label, color) in enumerate(key_cfgs):
        vals = [by_case[c].get(cfg_key, 0.0) for c in cases]
        ax.bar(x + (idx - 2) * w, vals, w, label=label, color=color, edgecolor="black", linewidth=EDGE_LW, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(cases, fontsize=FONTSIZE - 1)
    ax.set_ylabel("Speedup over cuBLAS", fontsize=FONTSIZE)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3, fontsize=FONTSIZE - 2, frameon=True, edgecolor="#CCCCCC")

    plt.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=1000)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
