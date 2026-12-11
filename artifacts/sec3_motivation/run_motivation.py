#!/usr/bin/env python3
"""Section 3 (Motivation): TC throughput micro-benchmark + format storage footprint."""

import argparse
import csv
import math
import subprocess
from pathlib import Path


def compute_storage_bytes(m: int, k: int, v: int, sparsity: float):
    """Exact theoretical payload bytes (values + metadata) for FP16 sparse formats."""
    nnz_ratio = 1.0 - sparsity
    nnz = int(round(m * k * nnz_ratio))
    val_bytes = nnz * 2  # FP16
    # CSR: int32 col_idx per nnz + int32 row_ptr per row
    csr = val_bytes + nnz * 4 + (m + 1) * 4
    # Vector-Encoding (V=8, int32 col_idx per vector)
    ve = val_bytes + (nnz // 8) * 4 + (m // 8 + 1) * 4
    # VENOM (V:2:M -> 2-bit SPTC metadata per nnz + uint32 col_idx per 4-col tile)
    venom_sptc_meta = math.ceil(nnz * 2 / 8)
    venom_col_meta = (m // v) * (nnz // m // 2) * 4 if m > 0 else 0
    venom = val_bytes + venom_sptc_meta + venom_col_meta
    # Tiled-VW (BlockVector): 1-byte uint8 col_idx per V-element vector
    tiled_vw = val_bytes + (nnz // v) * 1
    return {
        "CSR": csr,
        "VectorSparse": ve,
        "Spatha": venom,
        "BlockVector": tiled_vw,
        "Dense": m * k * 2,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--motiv-bin", default="./build/bench_motivation")
    parser.add_argument("--out-dir", default="artifacts/results/sec3_motivation")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Run TC instruction throughput micro-benchmark
    p = subprocess.run([args.motiv_bin], capture_output=True, text=True, check=True)
    tc_csv = out_dir / "tc_throughput.csv"
    tc_csv.write_text(p.stdout)
    print(p.stdout.strip())

    # 2. Compute storage footprint across sparsities (4096 x 4096, V=64)
    storage_csv = out_dir / "storage_footprint.csv"
    rows = []
    for sp in [0.50, 0.75, 0.80, 0.90]:
        b = compute_storage_bytes(4096, 4096, 64, sp)
        dense_mb = b["Dense"] / (1024 * 1024)
        for fmt in ["CSR", "VectorSparse", "Spatha", "BlockVector"]:
            rows.append({
                "sparsity": f"{int(sp * 100)}%",
                "format": fmt,
                "size_mb": f"{b[fmt] / (1024 * 1024):.3f}",
                "ratio_to_dense": f"{b[fmt] / b['Dense']:.4f}",
            })
    with storage_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved motivation CSVs to {out_dir}")


if __name__ == "__main__":
    main()
