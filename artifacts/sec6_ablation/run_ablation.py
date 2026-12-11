#!/usr/bin/env python3
"""Section 6 (Ablation Study): Tile size, pipeline depth, CTA swizzle, and V granularity."""

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.shapes import ABLATION_SHAPES, align_k


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bv-bin", default="./build/bench_spmm")
    parser.add_argument("--out", default="artifacts/results/sec6_ablation/ablation.csv")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for label, m, k, n, v, sp, mm_row in ABLATION_SHAPES:
        k_eff = align_k(k, mm_row)
        bw = 64 if mm_row in (4, 8) else (20 if mm_row == 20 else 10)
        cmd = [
            args.bv_bin, "--m", str(m), "--k", str(k_eff), "--n", str(n),
            "--v", str(v), "--bw", str(bw), "--sparsity", str(sp),
            "--no-verify", "--dump-all",
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, check=True)
        for line in p.stdout.splitlines():
            m_re = re.match(r"CONFIG=(\S+)\s+ms=([0-9.]+)\s+cublas=([0-9.]+)\s+speedup=([0-9.]+)", line)
            if m_re:
                rows.append({
                    "case": label, "m": m, "k": k_eff, "n": n, "v": v, "sparsity": f"{int(sp*100)}%",
                    "config": m_re.group(1), "ms": m_re.group(2),
                    "cublas_ms": m_re.group(3), "speedup": m_re.group(4),
                })

    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} ablation rows to {out_path}")


if __name__ == "__main__":
    main()
