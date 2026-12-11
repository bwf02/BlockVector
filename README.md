# BlockVector

**BlockVector: Unlocking the Potential of Dense Tensor Cores for Accelerating SpMM with N:M Sparsity**

BlockVector is a high-performance FP16/BF16 GPU SpMM library targeting vector-wise $V:N:M$ structured sparsity on NVIDIA Dense Tensor Cores (Ampere / Ada / Hopper). All kernels use FP32 accumulation (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`) with FP16 or BF16 output to match standard dense/sparse library precision.

## Repository Structure

All CUDA/C++ implementations and compiled benchmark binaries live in the main project (`include/`, `src/`, `benchmarks/`). External baselines live in `3rd/`. Paper experiment scripts, standard shapes, and paper-aligned plotting scripts live in `artifacts/`, organized by paper section:

```text
.
├── CMakeLists.txt
├── include/blockvector/              # Header-only CUDA kernels, Tiled-VW format, MMA & FastDiv
│   ├── fast_div.cuh
│   ├── format.hpp
│   ├── mma_utils.cuh
│   ├── spmm.hpp
│   └── spmm_kernel.cuh
├── src/
│   └── spmm_dispatch.cu              # V = 32 / 64 / 128 multi-tile & multi-stage dispatcher
├── benchmarks/                       # Compiled C++/CUDA benchmark executables
│   ├── bench_spmm.cu                 # Main SpMM benchmark + --dump-all ablation mode
│   └── bench_motivation.cu           # DETC vs. SPTC instruction throughput micro-benchmark
├── 3rd/                              # Third-party baseline build scripts (VENOM/Spatha, cuSPARSELt)
│   ├── README.md
│   └── build_venom.sh
└── artifacts/                        # Experiment runners, plotting scripts & .drawio sources
    ├── README.md                     # Detailed artifact guide & RTX 3090 verified summary
    ├── common/                       # Paper color palette, shapes, shared plot helpers
    ├── sec2_background/drawio/       # Section 2 diagrams (.drawio)
    ├── sec3_motivation/              # Section 3: TC throughput, storage footprint & diagrams
    │   ├── run_motivation.py
    │   ├── plot/
    │   └── drawio/
    ├── sec4_methodology/drawio/      # Section 4 architecture & kernel diagrams (.drawio)
    ├── sec5_main_results/            # Section 5: Overall performance vs. baselines
    │   ├── run_main_results.py
    │   └── plot/
    ├── sec6_ablation/                # Section 6: Tile, pipeline depth, swizzle & MHA
    │   ├── run_ablation.py
    │   ├── plot/
    │   └── drawio/
    └── results/                      # Generated CSVs & PDFs (gitignored)
```

## Build

Requires CUDA Toolkit 12.x and CMake 3.18+. Set `CMAKE_CUDA_ARCHITECTURES` to your GPU SM (`80` A100, `86` RTX 3090, `89` RTX 4090):

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build -j
```

## Reproducing Paper Sections (`artifacts/`)

See [artifacts/README.md](artifacts/README.md) for the complete figure-to-script mapping and baseline setup.

```bash
# Section 3: Motivation (TC throughput + storage footprint)
python3 artifacts/sec3_motivation/run_motivation.py --motiv-bin ./build/bench_motivation
python3 artifacts/sec3_motivation/plot/plot_motivation.py

# Section 5: Main Results (matched-V BlockVector vs. cuBLAS / cuSPARSE / cuSPARSELt / CLASP / Sputnik / Spatha)
python3 artifacts/sec5_main_results/run_main_results.py \
  --suite all --all-baselines --bv-bin ./build/bench_spmm \
  --venom-bin ./3rd/venom/build_sm86/src/benchmark_spmm
python3 artifacts/sec5_main_results/plot/plot_main_results.py

# Section 6: Ablation Study (tile size, pipeline stages, CTA swizzle)
python3 artifacts/sec6_ablation/run_ablation.py --bv-bin ./build/bench_spmm
python3 artifacts/sec6_ablation/plot/plot_ablation.py
```
