# Third-Party Baselines (`3rd/`)

This directory holds setup and build scripts for external SpMM baselines evaluated alongside BlockVector:

- **Spatha (VENOM)**, **CLASP**, **Sputnik**, **cuSPARSELt**, and **cuBLAS**: built via the upstream [VENOM](https://github.com/UDC-GAC/venom) benchmark suite (`benchmark_spmm`).
- **cuSPARSE**: built directly into `bench_spmm` via `--cusparse` (uses CUDA Toolkit's `cusparseSpMM`).
- **VectorSparse** (optional): standalone repository using `mma.m8n8k4` (`vectorsparse_vs_cublas` column in `main_results.csv` is plotted automatically when provided).

## Quick Setup

`3rd/build_venom.sh` automatically clones `https://github.com/UDC-GAC/venom.git` into `3rd/venom/`, applies CUDA 12.x / cuSPARSELt >= 0.4 compatibility patches, and builds `benchmark_spmm` for your target GPU architecture (e.g., `80` for A100, `86` for RTX 3090, `89` for RTX 4090):

```bash
# Requires libglog-dev and libboost-filesystem-dev on Ubuntu/Debian
CUDA_ARCH=86 CUSPARSELT_PATH=/path/to/cusparselt bash 3rd/build_venom.sh
```

Environment variables supported by `3rd/build_venom.sh`:
- `CUDA_ARCH`: target SM architecture (default: `86`). Make sure it matches your GPU so Spatha's `mma.sp` instructions (`__CUDA_ARCH__ >= 800`) are compiled into the binary.
- `CUSPARSELT_PATH`: path to NVIDIA `libcusparseLt` (defaults to `3rd/cusparselt` if present).
- `CUDA_TOOLKIT_PATH`: CUDA Toolkit root (auto-detected from `nvcc` if unset).
- `VENOM_DIR` / `VENOM_REPO`: override local checkout path or upstream git URL.
