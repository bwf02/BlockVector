# Third-Party Baselines (`3rd/`)

This directory holds setup and build scripts for external SpMM baselines evaluated alongside BlockVector:

- **Spatha (VENOM)**, **CLASP**, **Sputnik**, **cuSPARSELt**, and **cuBLAS**: built via the VENOM benchmark suite (`benchmark_spmm`).
- **cuSPARSE**: built directly into `bench_spmm` via `--cusparse` (uses CUDA Toolkit's `cusparseSpMM`).
- **VectorSparse** (optional): standalone repository using `mma.m8n8k4` (`vectorsparse_vs_cublas` column in `main_results.csv` is plotted automatically when provided).

## Quick Setup

1. Clone VENOM (with Spatha / CLASP / Sputnik) into `3rd/venom` (or point `VENOM_DIR` to an existing checkout) and place NVIDIA `libcusparseLt` under `3rd/cusparselt` (or set `CUSPARSELT_PATH`).
2. Build `benchmark_spmm` for your target GPU architecture (e.g., `80` for A100, `86` for RTX 3090, `89` for RTX 4090):

```bash
CUDA_ARCH=86 CUSPARSELT_PATH=/path/to/cusparselt bash 3rd/build_venom.sh
```

> **Note**: Make sure `CUDA_ARCH` matches your GPU so that Spatha's `mma.sp` instructions (`__CUDA_ARCH__ >= 800`) are compiled into the binary.
