#!/usr/bin/env python3
"""Section 5 (Main Results): Run matched-V BlockVector vs. cuSPARSE/cuSPARSELt/CLASP/Sputnik/Spatha/cuBLAS."""

import argparse
import csv
import math
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.shapes import SUITES, align_k


def run_cmd(cmd: str) -> str:
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    lines = p.stdout.strip().splitlines()
    return lines[-1] if lines else ""


def run_blockvector(bv_bin: str, m: int, k: int, n: int, v: int, sp: float, mm_row: int, verify: bool, with_cusparse: bool):
    bw = 64 if mm_row in (4, 8) else (20 if mm_row == 20 else 10)
    flags = ("" if verify else "--no-verify") + (" --cusparse" if with_cusparse else "")
    cmd = f"{bv_bin} --m {m} --k {k} --n {n} --v {v} --bw {bw} --sparsity {sp} {flags}"
    out = run_cmd(cmd)
    m_re = re.search(r"best=(\S+)\s+BV=([0-9.]+)ms\s+cuBLAS=([0-9.]+)ms.*err=([0-9.]+)", out)
    if not m_re:
        return None, None, None, None, None
    cs_re = re.search(r"cuSPARSE=([0-9.]+)ms", out)
    cs_ms = float(cs_re.group(1)) if cs_re else None
    return m_re.group(1), float(m_re.group(2)), float(m_re.group(3)), cs_ms, float(m_re.group(4))


def parse_venom_ms(out: str):
    parts = out.split(",")
    if len(parts) >= 24:
        try:
            t = float(parts[20])
            if t > 0.001:
                return t
        except ValueError:
            pass
    return None


def run_spatha(venom_bin: str, m: int, k: int, n: int, v: int, mm_row: int):
    if not venom_bin or not os.path.exists(venom_bin):
        return None
    best = 1e9
    for bm, wm, ns in [(128, 32, 2), (128, 64, 2), (64, 32, 3)]:
        cmd = (
            f"{venom_bin} --sparsity-type n-to-m --spmm spatha --gemm cuBlas --precision half "
            f"--meta-block-size {v} --block-size 4 --nn_row 2 --mm_row {mm_row} "
            f"--m {m} --k {k} --n {n} --d 0.5 --bm {bm} --bn 64 --bk 32 "
            f"--wm {wm} --wn 64 --wk 32 --mm 16 --mn 8 --mk 32 --nstage {ns}"
        )
        t = parse_venom_ms(run_cmd(cmd))
        if t and t < best:
            best = t
    return best if best < 1e8 else None


def run_cusparselt(venom_bin: str, m: int, k: int, n: int):
    if not venom_bin or not os.path.exists(venom_bin):
        return None
    cmd = f"{venom_bin} --sparsity-type csr --spmm cuSparseLt --gemm cuBlas --precision half --m {m} --k {k} --n {n} --d 0.5"
    return parse_venom_ms(run_cmd(cmd))


def run_clasp(venom_bin: str, m: int, k: int, n: int, sp: float):
    if not venom_bin or not os.path.exists(venom_bin):
        return None
    d = round(1.0 - sp, 2)
    best = 1e9
    for v_cl in [4, 8]:
        cmd = (
            f"{venom_bin} --use-vec 0 --sparsity-type cvs --spmm CLASP --gemm cuBlas "
            f"--precision half --acc_t fp32 --block-size {v_cl} --m {m} --k {k} --n {n} --d {d}"
        )
        t = parse_venom_ms(run_cmd(cmd))
        if t and t < best:
            best = t
    return best if best < 1e8 else None


def run_sputnik(venom_bin: str, m: int, k: int, n: int, sp: float):
    if not venom_bin or not os.path.exists(venom_bin):
        return None
    d = round(1.0 - sp, 2)
    cmd = f"{venom_bin} --sparsity-type csr --spmm sputnik --gemm cuBlas --precision half --m {m} --k {k} --n {n} --d {d}"
    return parse_venom_ms(run_cmd(cmd))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=list(SUITES.keys()) + ["all"], default="all")
    parser.add_argument("--bv-bin", default="./build/bench_spmm")
    parser.add_argument("--venom-bin", default="")
    parser.add_argument("--v", type=int, default=0, help="Override V (32/64/128); 0 uses suite default")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--all-baselines", action="store_true", help="Also run cuSPARSE, CLASP, and Sputnik")
    parser.add_argument("--out", default="artifacts/results/sec5_main_results/main_results.csv")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suites = list(SUITES.keys()) if args.suite == "all" else [args.suite]

    rows = []
    for sname in suites:
        cfg = SUITES[sname]
        v = args.v if args.v > 0 else cfg["v"]
        r_spa, r_cb = [], []
        for m, k, n in cfg["shapes"]:
            for sp, mm_row in cfg["sparsities"]:
                k_eff = align_k(k, mm_row)
                run_extra = args.all_baselines and (sname != "opt_30b")
                best_cfg, bv_ms, cb_ms, cs_ms, err = run_blockvector(
                    args.bv_bin, m, k_eff, n, v, sp, mm_row, args.verify, run_extra
                )
                spa_ms = run_spatha(args.venom_bin, m, k_eff, n, v, mm_row)
                clt_ms = run_cusparselt(args.venom_bin, m, k_eff, n) if sp == 0.50 else None
                clasp_ms = run_clasp(args.venom_bin, m, k_eff, n, sp) if run_extra else None
                sput_ms = run_sputnik(args.venom_bin, m, k_eff, n, sp) if run_extra else None

                ratio = lambda a, b: f"{(a / b):.3f}" if (a and b) else ""
                if bv_ms and cb_ms:
                    r_cb.append(cb_ms / bv_ms)
                if bv_ms and spa_ms:
                    r_spa.append(spa_ms / bv_ms)
                rows.append({
                    "suite": sname, "m": m, "k": k_eff, "n": n, "v": v,
                    "sparsity": f"{int(sp * 100)}%", "mm_row": mm_row, "bv_config": best_cfg or "",
                    "bv_ms": f"{bv_ms:.4f}" if bv_ms else "",
                    "cublas_ms": f"{cb_ms:.4f}" if cb_ms else "",
                    "cusparse_ms": f"{cs_ms:.4f}" if cs_ms else "",
                    "cusparselt_ms": f"{clt_ms:.4f}" if clt_ms else "",
                    "clasp_ms": f"{clasp_ms:.4f}" if clasp_ms else "",
                    "sputnik_ms": f"{sput_ms:.4f}" if sput_ms else "",
                    "spatha_ms": f"{spa_ms:.4f}" if spa_ms else "",
                    "cusparse_vs_cublas": ratio(cb_ms, cs_ms),
                    "cusparselt_vs_cublas": ratio(cb_ms, clt_ms),
                    "clasp_vs_cublas": ratio(cb_ms, clasp_ms),
                    "sputnik_vs_cublas": ratio(cb_ms, sput_ms),
                    "spatha_vs_cublas": ratio(cb_ms, spa_ms),
                    "bv_vs_cublas": ratio(cb_ms, bv_ms),
                    "bv_vs_spatha": ratio(spa_ms, bv_ms),
                    "max_abs_err": f"{err:.4f}" if err is not None else "",
                })
        print(f"=== {sname} (V={v}) ===")
        if r_cb:
            print(f"  vs cuBLAS: avg={statistics.mean(r_cb):.2f}x  max={max(r_cb):.2f}x")
        if r_spa:
            gm = math.exp(sum(math.log(x) for x in r_spa) / len(r_spa))
            print(f"  vs Spatha: avg={statistics.mean(r_spa):.2f}x  geomean={gm:.2f}x  min={min(r_spa):.2f}x  max={max(r_spa):.2f}x")

    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
