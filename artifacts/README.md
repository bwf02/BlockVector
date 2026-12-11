# BlockVector Paper Artifacts (`artifacts/`)

This directory contains all experiment runners, standard benchmark shapes, paper-aligned plotting scripts, and collected result summaries for reproducing the figures and tables of:

> **BlockVector: Unlocking the Potential of Dense Tensor Cores for Accelerating SpMM with N:M Sparsity** (ACM TACO)

All CUDA/C++ implementations and compiled benchmark binaries live in the main project (`../include/`, `../src/`, `../benchmarks/`). External baselines live in `../3rd/`.

---

## Directory Layout

```text
artifacts/
├── README.md
├── common/                          # Shared shapes, paper-aligned color/font styles & original plot utils
│   ├── shapes.py, style.py
│   └── config.py, plot_box.py, preprocess.py, calac.py
├── sec2_background/
│   └── drawio/                      # structured_sparsity.drawio, tc_different.drawio
├── sec3_motivation/
│   ├── run_motivation.py
│   ├── drawio/                      # data_dependency.drawio, async.drawio
│   └── plot/                        # plot_figure5.py, plot_store_format.py, plot_without_col.py, plot_motivation.py, plot_patterns.py
├── sec4_methodology/
│   └── drawio/                      # overview.drawio, format.drawio, pipeline.drawio, BLoadBankConflict.drawio, outpad.drawio, Aload.drawio, TensorCoreComputer.drawio
├── sec5_main_results/
│   ├── run_main_results.py
│   └── plot/                        # plot_main_results.py, plot_bert_orig.py, plot_dlmc_orig.py, plot_scalability.py
├── sec6_ablation/
│   ├── run_ablation.py
│   ├── drawio/                      # MHA.drawio
│   └── plot/                        # plot_ablation.py, plot_pipeline_depth.py, plot_k_model_validation.py, plot_long_text.py
└── results/                         # Collected CSVs, compact summary JSONs, and generated PDF figures (gitignored)
```

---

## Prerequisites

Build the main BlockVector benchmarks from the repository root (`../`):

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86   # 80=A100, 86=RTX 3090, 89=RTX 4090
cmake --build build -j
```

Optional (for Spatha / cuSPARSELt / CLASP / Sputnik baseline comparisons): build VENOM for the same SM architecture via `3rd/build_venom.sh`.

---

## Reproducing Paper Sections

All commands below assume working directory is the repository root (`code/`).

### Section 3 — Motivation (Fig. 4 & Fig. 5)

```bash
# TC instruction throughput + storage footprint
python3 artifacts/sec3_motivation/run_motivation.py --motiv-bin ./build/bench_motivation
python3 artifacts/sec3_motivation/plot_motivation.py

# Stacked format storage comparison (original paper script)
python3 artifacts/sec3_motivation/plot_store_format.py

# Paper Fig. 5 (kernel-level & TC-level DETC vs. SPTC useful throughput)
python3 artifacts/sec3_motivation/plot_figure5.py
```

### Section 5 — Main Results (BERT-base, BERT-large, OPT-30B, DLMC)

```bash
python3 artifacts/sec5_main_results/run_main_results.py \
  --suite all \
  --bv-bin ./build/bench_spmm \
  --venom-bin ./3rd/venom/build_sm86/src/benchmark_spmm \
  --out artifacts/results/sec5_main_results/main_results.csv

python3 artifacts/sec5_main_results/plot_main_results.py \
  --csv artifacts/results/sec5_main_results/main_results.csv \
  --out artifacts/results/sec5_main_results/fig_main_results.pdf
```

### Section 6 — Ablation Study (Tile Size, Pipeline Depth, CTA L2 Swizzle)

```bash
python3 artifacts/sec6_ablation/run_ablation.py --bv-bin ./build/bench_spmm
python3 artifacts/sec6_ablation/plot_ablation.py
```

---

## Verified Reference Results (RTX 3090, SM86, FP32 Accumulation)

Collected in `results/sec5_main_results/main_results.csv` (140 matched-$V$ configurations, FP16 input → FP32 accumulation → FP16 output, verified against cuBLAS):

| Suite | Matched $V$ | Points | Avg Speedup vs. Spatha | Range vs. Spatha | Avg Speedup vs. cuBLAS |
| --- | :---: | :---: | :---: | :---: | :---: |
| **BERT-base** | 128 | 24 | **1.11×** | 1.00× – 1.21× | 4.38× (up to 9.00×) |
| **BERT-large** | 128 | 24 | **1.15×** | 1.06× – 1.22× | 4.64× (up to 10.49×) |
| **OPT-30B** | 128 | 36 | **1.28×** | 1.11× – 1.45× | 5.86× (up to 11.86×) |
| **DLMC** | 64 | 56 | **1.69×** | 1.04× – 2.41× | 2.14× (up to 4.89×) |
