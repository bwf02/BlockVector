#pragma once
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <string>
#include <vector>

namespace blockvector {

struct SpmmParams {
    int m;
    int k;
    int n;
    int v;
    int block_width;
    int nnz_vec_block;
    int nnz_vec_per_row;
    int nnz_vec_per_row_pad;
    const uint8_t* col_idx_d;
    const half* values_d;
    const half* rhs_d;
    cudaStream_t stream = nullptr;
};

struct ConfigResult {
    std::string config;
    float ms = 1e9f;
    double max_abs_err = 0.0;
};

struct AutotuneResult {
    std::string best_config;
    float best_ms = 1e9f;
    double max_abs_err = 0.0;
    std::vector<ConfigResult> all_results;
};

// Autotune across supported tile/stage configs and return the fastest valid config
// along with per-config timings (used by ablation sweeps).
AutotuneResult autotune_spmm_fp16(
    const SpmmParams& p, half* out_d,
    const std::vector<half>& ref_h, double error_tol = 0.05,
    int warmup = 10, int iters = 50, bool include_no_swizzle = false);

AutotuneResult autotune_spmm_bf16(
    const SpmmParams& p, __nv_bfloat16* out_d,
    const std::vector<half>& ref_h, double error_tol = 0.25,
    int warmup = 10, int iters = 50, bool include_no_swizzle = false);

}  // namespace blockvector
