#include "blockvector/spmm.hpp"
#include "blockvector/spmm_kernel.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#define BV_CHECK_CUDA(x)                                                             \
    do {                                                                             \
        cudaError_t e = (x);                                                         \
        if (e != cudaSuccess) {                                                      \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,            \
                    cudaGetErrorString(e));                                          \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

namespace blockvector {
namespace {

template <typename OutT, int V, int BM, int BN, int WM, int WN, int NStage, int SWZ>
float bench_candidate(
    const SpmmParams& p, OutT* out_d,
    const std::vector<half>& ref_h, double& max_err,
    int warmup, int iters) {
    int smem_pipe = NStage * (BM * 32 + 32 * BN) * static_cast<int>(sizeof(half));
    int smem_epi = BM * (BN + 8) * static_cast<int>(sizeof(OutT));
    int smem = std::max(smem_pipe, smem_epi);
    if (smem > 99 * 1024) {
        max_err = 999.0;
        return 1e9f;
    }

    auto kernel = BlockVectorSpmmKernel<OutT, V, BM, BN, WM, WN, NStage, SWZ>;
    if (smem > 48 * 1024) {
        BV_CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    }

    FastDiv fdiv = FastDiv::make(static_cast<uint32_t>(p.nnz_vec_block));
    dim3 grid((p.m + BM - 1) / BM, (p.n + BN - 1) / BN, 1);
    dim3 block(32 * (BM / WM) * (BN / WN), 1, 1);

    if (!ref_h.empty()) {
        BV_CHECK_CUDA(cudaMemsetAsync(out_d, 0, static_cast<size_t>(p.m) * p.n * sizeof(OutT), p.stream));
        kernel<<<grid, block, smem, p.stream>>>(
            p.m, p.k, p.n, p.block_width, fdiv, p.nnz_vec_per_row, p.nnz_vec_per_row_pad,
            p.col_idx_d, p.values_d, p.rhs_d, out_d);
        BV_CHECK_CUDA(cudaStreamSynchronize(p.stream));

        std::vector<OutT> h_out(static_cast<size_t>(p.m) * p.n);
        BV_CHECK_CUDA(cudaMemcpy(h_out.data(), out_d, h_out.size() * sizeof(OutT), cudaMemcpyDeviceToHost));
        max_err = 0.0;
        for (size_t i = 0; i < ref_h.size(); ++i) {
            float got = std::is_same<OutT, half>::value
                            ? __half2float(*reinterpret_cast<const half*>(&h_out[i]))
                            : __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&h_out[i]));
            max_err = std::max(max_err, std::fabs(static_cast<double>(got) - static_cast<double>(__half2float(ref_h[i]))));
        }
    } else {
        max_err = 0.0;
    }

    for (int i = 0; i < warmup; ++i) {
        kernel<<<grid, block, smem, p.stream>>>(
            p.m, p.k, p.n, p.block_width, fdiv, p.nnz_vec_per_row, p.nnz_vec_per_row_pad,
            p.col_idx_d, p.values_d, p.rhs_d, out_d);
    }
    BV_CHECK_CUDA(cudaStreamSynchronize(p.stream));

    cudaEvent_t st, ed;
    BV_CHECK_CUDA(cudaEventCreate(&st));
    BV_CHECK_CUDA(cudaEventCreate(&ed));
    BV_CHECK_CUDA(cudaEventRecord(st, p.stream));
    for (int i = 0; i < iters; ++i) {
        kernel<<<grid, block, smem, p.stream>>>(
            p.m, p.k, p.n, p.block_width, fdiv, p.nnz_vec_per_row, p.nnz_vec_per_row_pad,
            p.col_idx_d, p.values_d, p.rhs_d, out_d);
    }
    BV_CHECK_CUDA(cudaEventRecord(ed, p.stream));
    BV_CHECK_CUDA(cudaEventSynchronize(ed));
    float ms = 0.0f;
    BV_CHECK_CUDA(cudaEventElapsedTime(&ms, st, ed));
    BV_CHECK_CUDA(cudaEventDestroy(st));
    BV_CHECK_CUDA(cudaEventDestroy(ed));
    return ms / static_cast<float>(iters);
}

template <typename OutT>
AutotuneResult autotune_impl(
    const SpmmParams& p, OutT* out_d,
    const std::vector<half>& ref_h, double error_tol,
    int warmup, int iters, bool include_no_swizzle) {
    AutotuneResult res;
    res.best_config = "NONE";
    double err = 0.0;

    auto try_cfg = [&](const char* name, float ms, double e) {
        res.all_results.push_back({name, ms, e});
        if (e <= error_tol && ms < res.best_ms) {
            res.best_ms = ms;
            res.best_config = name;
            res.max_abs_err = e;
        }
    };

    if (p.v == 32) {
        try_cfg("32x32_w16x16_s4",  bench_candidate<OutT, 32, 32, 32, 16, 16, 4, 4>(p, out_d, ref_h, err, warmup, iters), err);
        try_cfg("32x64_w16x32_s3",  bench_candidate<OutT, 32, 32, 64, 16, 32, 3, 4>(p, out_d, ref_h, err, warmup, iters), err);
        try_cfg("32x64_w16x32_s4",  bench_candidate<OutT, 32, 32, 64, 16, 32, 4, 4>(p, out_d, ref_h, err, warmup, iters), err);
        try_cfg("32x128_w16x32_s3", bench_candidate<OutT, 32, 32, 128, 16, 32, 3, 4>(p, out_d, ref_h, err, warmup, iters), err);
    } else if (p.v == 64) {
        try_cfg("32x64_w16x32_s4",  bench_candidate<OutT, 64, 32, 64, 16, 32, 4, 4>(p, out_d, ref_h, err, warmup, iters), err);
        try_cfg("64x32_w32x16_s4",  bench_candidate<OutT, 64, 64, 32, 32, 16, 4, 4>(p, out_d, ref_h, err, warmup, iters), err);
        try_cfg("64x64_w32x32_s3",  bench_candidate<OutT, 64, 64, 64, 32, 32, 3, 4>(p, out_d, ref_h, err, warmup, iters), err);
        try_cfg("64x64_w32x32_s4",  bench_candidate<OutT, 64, 64, 64, 32, 32, 4, 4>(p, out_d, ref_h, err, warmup, iters), err);
        try_cfg("64x64_w32x32_s5",  bench_candidate<OutT, 64, 64, 64, 32, 32, 5, 4>(p, out_d, ref_h, err, warmup, iters), err);
        try_cfg("64x128_w32x32_s3", bench_candidate<OutT, 64, 64, 128, 32, 32, 3, 4>(p, out_d, ref_h, err, warmup, iters), err);
        try_cfg("64x128_w32x32_s4", bench_candidate<OutT, 64, 64, 128, 32, 32, 4, 4>(p, out_d, ref_h, err, warmup, iters), err);
        if (include_no_swizzle) {
            try_cfg("64x64_w32x32_s3_noswz", bench_candidate<OutT, 64, 64, 64, 32, 32, 3, 1>(p, out_d, ref_h, err, warmup, iters), err);
        }
    } else if (p.v == 128) {
        try_cfg("64x32_w32x16_s4",   bench_candidate<OutT, 128, 64, 32, 32, 16, 4, 4>(p, out_d, ref_h, err, warmup, iters), err);
        try_cfg("128x32_w32x32_s4",  bench_candidate<OutT, 128, 128, 32, 32, 32, 4, 4>(p, out_d, ref_h, err, warmup, iters), err);
        try_cfg("64x64_w32x32_s3",   bench_candidate<OutT, 128, 64, 64, 32, 32, 3, 4>(p, out_d, ref_h, err, warmup, iters), err);
        try_cfg("64x64_w32x32_s4",   bench_candidate<OutT, 128, 64, 64, 32, 32, 4, 4>(p, out_d, ref_h, err, warmup, iters), err);
        try_cfg("64x128_w32x32_s3",  bench_candidate<OutT, 128, 64, 128, 32, 32, 3, 4>(p, out_d, ref_h, err, warmup, iters), err);
        try_cfg("128x64_w32x32_s3",  bench_candidate<OutT, 128, 128, 64, 32, 32, 3, 4>(p, out_d, ref_h, err, warmup, iters), err);
        try_cfg("128x64_w32x32_s4",  bench_candidate<OutT, 128, 128, 64, 32, 32, 4, 4>(p, out_d, ref_h, err, warmup, iters), err);
        try_cfg("128x128_w32x64_s3", bench_candidate<OutT, 128, 128, 128, 32, 64, 3, 4>(p, out_d, ref_h, err, warmup, iters), err);
        if (include_no_swizzle) {
            try_cfg("64x64_w32x32_s3_noswz",   bench_candidate<OutT, 128, 64, 64, 32, 32, 3, 1>(p, out_d, ref_h, err, warmup, iters), err);
            try_cfg("128x128_w32x64_s3_noswz", bench_candidate<OutT, 128, 128, 128, 32, 64, 3, 1>(p, out_d, ref_h, err, warmup, iters), err);
        }
    }
    return res;
}

}  // namespace

AutotuneResult autotune_spmm_fp16(
    const SpmmParams& p, half* out_d,
    const std::vector<half>& ref_h, double error_tol,
    int warmup, int iters, bool include_no_swizzle) {
    return autotune_impl<half>(p, out_d, ref_h, error_tol, warmup, iters, include_no_swizzle);
}

AutotuneResult autotune_spmm_bf16(
    const SpmmParams& p, __nv_bfloat16* out_d,
    const std::vector<half>& ref_h, double error_tol,
    int warmup, int iters, bool include_no_swizzle) {
    return autotune_impl<__nv_bfloat16>(p, out_d, ref_h, error_tol, warmup, iters, include_no_swizzle);
}

}  // namespace blockvector
