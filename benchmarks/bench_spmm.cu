#include "blockvector/format.hpp"
#include "blockvector/spmm.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cublas_v2.h>
#include <cusparse.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <random>
#include <vector>

#define CHECK_CUDA(x)                                                                \
    do {                                                                             \
        cudaError_t e = (x);                                                         \
        if (e != cudaSuccess) {                                                      \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,            \
                    cudaGetErrorString(e));                                          \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

int main(int argc, const char** argv) {
    int m = 1024, k = 4096, n = 4096, v = 128, bw = 64;
    int warmup = 10, iters = 50;
    float sparsity = 0.75f;
    bool verify = true;
    bool use_bf16 = false;
    bool dump_all = false;
    bool run_cusparse = false;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--m") && i + 1 < argc) m = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--k") && i + 1 < argc) k = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--n") && i + 1 < argc) n = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--v") && i + 1 < argc) v = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--bw") && i + 1 < argc) bw = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--sparsity") && i + 1 < argc) sparsity = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--no-verify")) verify = false;
        else if (!std::strcmp(argv[i], "--bf16")) use_bf16 = true;
        else if (!std::strcmp(argv[i], "--dump-all")) dump_all = true;
        else if (!std::strcmp(argv[i], "--cusparse")) run_cusparse = true;
    }

    std::vector<half> a_dense;
    auto mat = blockvector::generate_random_tiled_vw(m, k, v, bw, sparsity, &a_dense, 12345);

    std::mt19937 rng(54321);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<half> b_h(static_cast<size_t>(k) * n);
    for (auto& x : b_h) x = __float2half(dist(rng));

    uint8_t* col_d = nullptr;
    half *val_d = nullptr, *a_d = nullptr, *b_d = nullptr, *c_cb_d = nullptr;
    CHECK_CUDA(cudaMalloc(&col_d, mat.col_idx.size()));
    CHECK_CUDA(cudaMemcpy(col_d, mat.col_idx.data(), mat.col_idx.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&val_d, mat.values.size() * sizeof(half)));
    CHECK_CUDA(cudaMemcpy(val_d, mat.values.data(), mat.values.size() * sizeof(half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&a_d, a_dense.size() * sizeof(half)));
    CHECK_CUDA(cudaMemcpy(a_d, a_dense.data(), a_dense.size() * sizeof(half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&b_d, b_h.size() * sizeof(half)));
    CHECK_CUDA(cudaMemcpy(b_d, b_h.data(), b_h.size() * sizeof(half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&c_cb_d, static_cast<size_t>(m) * n * sizeof(half)));

    cublasHandle_t handle;
    cublasCreate(&handle);
    cublasSetMathMode(handle, CUBLAS_TENSOR_OP_MATH);
    float alpha = 1.0f, beta = 0.0f;
    for (int i = 0; i < warmup; ++i) {
        cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
                     b_d, CUDA_R_16F, n, a_d, CUDA_R_16F, k, &beta,
                     c_cb_d, CUDA_R_16F, n, CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t st, ed;
    CHECK_CUDA(cudaEventCreate(&st));
    CHECK_CUDA(cudaEventCreate(&ed));
    CHECK_CUDA(cudaEventRecord(st));
    for (int i = 0; i < iters; ++i) {
        cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
                     b_d, CUDA_R_16F, n, a_d, CUDA_R_16F, k, &beta,
                     c_cb_d, CUDA_R_16F, n, CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    CHECK_CUDA(cudaEventRecord(ed));
    CHECK_CUDA(cudaEventSynchronize(ed));
    float cb_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&cb_ms, st, ed));
    cb_ms /= static_cast<float>(iters);

    std::vector<half> ref_h;
    if (verify) {
        ref_h.resize(static_cast<size_t>(m) * n);
        CHECK_CUDA(cudaMemcpy(ref_h.data(), c_cb_d, ref_h.size() * sizeof(half), cudaMemcpyDeviceToHost));
    }

    blockvector::SpmmParams params{
        m, k, n, v, bw,
        mat.nnz_vec_block, mat.nnz_vec_per_row, mat.nnz_vec_per_row_pad,
        col_d, val_d, b_d, nullptr};

    blockvector::AutotuneResult res;
    if (use_bf16) {
        __nv_bfloat16* c_d = nullptr;
        CHECK_CUDA(cudaMalloc(&c_d, static_cast<size_t>(m) * n * sizeof(__nv_bfloat16)));
        res = blockvector::autotune_spmm_bf16(params, c_d, ref_h, 0.25, warmup, iters, dump_all);
        CHECK_CUDA(cudaFree(c_d));
    } else {
        half* c_d = nullptr;
        CHECK_CUDA(cudaMalloc(&c_d, static_cast<size_t>(m) * n * sizeof(half)));
        res = blockvector::autotune_spmm_fp16(params, c_d, ref_h, 0.05, warmup, iters, dump_all);
        CHECK_CUDA(cudaFree(c_d));
    }

    float cs_ms = -1.0f;
    if (run_cusparse) {
        std::vector<int> row_ptr(m + 1, 0);
        std::vector<int> csr_col;
        std::vector<half> csr_val;
        for (int r = 0; r < m; ++r) {
            row_ptr[r] = static_cast<int>(csr_col.size());
            for (int c = 0; c < k; ++c) {
                half val = a_dense[static_cast<size_t>(r) * k + c];
                if (__half2float(val) != 0.0f) {
                    csr_col.push_back(c);
                    csr_val.push_back(val);
                }
            }
        }
        row_ptr[m] = static_cast<int>(csr_col.size());
        int *d_rp = nullptr, *d_ci = nullptr;
        half* d_cv = nullptr;
        CHECK_CUDA(cudaMalloc(&d_rp, row_ptr.size() * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_ci, csr_col.size() * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_cv, csr_val.size() * sizeof(half)));
        CHECK_CUDA(cudaMemcpy(d_rp, row_ptr.data(), row_ptr.size() * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ci, csr_col.data(), csr_col.size() * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cv, csr_val.data(), csr_val.size() * sizeof(half), cudaMemcpyHostToDevice));

        cusparseHandle_t sp_h;
        cusparseCreate(&sp_h);
        cusparseSpMatDescr_t matA;
        cusparseDnMatDescr_t matB, matC;
        cusparseCreateCsr(&matA, m, k, static_cast<int64_t>(csr_col.size()),
                          d_rp, d_ci, d_cv, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                          CUSPARSE_INDEX_BASE_ZERO, CUDA_R_16F);
        cusparseCreateDnMat(&matB, k, n, n, b_d, CUDA_R_16F, CUSPARSE_ORDER_ROW);
        cusparseCreateDnMat(&matC, m, n, n, c_cb_d, CUDA_R_16F, CUSPARSE_ORDER_ROW);
        size_t buf_sz = 0;
        cusparseSpMM_bufferSize(sp_h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                &alpha, matA, matB, &beta, matC, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, &buf_sz);
        void* d_buf = nullptr;
        if (buf_sz > 0) CHECK_CUDA(cudaMalloc(&d_buf, buf_sz));
        for (int i = 0; i < warmup; ++i) {
            cusparseSpMM(sp_h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                         &alpha, matA, matB, &beta, matC, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, d_buf);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(st));
        for (int i = 0; i < iters; ++i) {
            cusparseSpMM(sp_h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                         &alpha, matA, matB, &beta, matC, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, d_buf);
        }
        CHECK_CUDA(cudaEventRecord(ed));
        CHECK_CUDA(cudaEventSynchronize(ed));
        CHECK_CUDA(cudaEventElapsedTime(&cs_ms, st, ed));
        cs_ms /= static_cast<float>(iters);
        if (d_buf) cudaFree(d_buf);
        cusparseDestroySpMat(matA);
        cusparseDestroyDnMat(matB);
        cusparseDestroyDnMat(matC);
        cusparseDestroy(sp_h);
        cudaFree(d_rp);
        cudaFree(d_ci);
        cudaFree(d_cv);
    }

    if (dump_all) {
        for (const auto& r : res.all_results) {
            printf("CONFIG=%-24s ms=%.4f cublas=%.4f speedup=%.3f err=%.4f\n",
                   r.config.c_str(), r.ms, cb_ms, cb_ms / r.ms, r.max_abs_err);
        }
    }
    if (run_cusparse) {
        printf("M=%4d K=%5d N=%4d V=%3d sp=%.2f %s | best=%-18s BV=%.4fms cuBLAS=%.4fms (%.2fx) cuSPARSE=%.4fms err=%.4f\n",
               m, k, n, v, sparsity, use_bf16 ? "BF16" : "FP16",
               res.best_config.c_str(), res.best_ms, cb_ms, cb_ms / res.best_ms, cs_ms, res.max_abs_err);
    } else {
        printf("M=%4d K=%5d N=%4d V=%3d sp=%.2f %s | best=%-18s BV=%.4fms cuBLAS=%.4fms (%.2fx) err=%.4f\n",
               m, k, n, v, sparsity, use_bf16 ? "BF16" : "FP16",
               res.best_config.c_str(), res.best_ms, cb_ms, cb_ms / res.best_ms, res.max_abs_err);
    }

    cublasDestroy(handle);
    cudaFree(col_d);
    cudaFree(val_d);
    cudaFree(a_d);
    cudaFree(b_d);
    cudaFree(c_cb_d);
    return 0;
}
