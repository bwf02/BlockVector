#pragma once
#include <cuda_runtime.h>
#include "blockvector/fast_div.cuh"
#include "blockvector/mma_utils.cuh"

namespace blockvector {

// BlockVector FP16-input -> FP32-accumulate -> FP16/BF16-output SpMM kernel.
// Supports V in {32, 64, 128}, BM <= V (V % BM == 0), BN in {32, 64, 128},
// BK = 32, NStage >= 3, and optional L2 CTA swizzling (SWIZZLE_M).
template <typename OutT, int V, int BM, int BN, int WM, int WN, int NStage, int SWIZZLE_M>
__global__ void __launch_bounds__(32 * (BM / WM) * (BN / WN))
BlockVectorSpmmKernel(
    int m, int k, int n,
    int block_width, FastDiv nnz_blk_div, int nnz_vec_per_row, int nnz_vec_per_row_pad,
    const uint8_t* __restrict__ columns_idx,
    const half* __restrict__ values,
    const half* __restrict__ rhs_matrix,
    OutT* __restrict__ output_matrix) {
    constexpr int BK = 32;
    constexpr int MajorWidth = 8;
    constexpr int WARPS_M = BM / WM;
    constexpr int WARPS_N = BN / WN;
    constexpr int NUM_THREADS = 32 * WARPS_M * WARPS_N;
    constexpr int ITERS_M = WM / 16;
    constexpr int ITERS_N = WN / 8;

    int bm_idx, bn_idx;
    if constexpr (SWIZZLE_M > 1) {
        int grid_m = gridDim.x;
        int grid_n = gridDim.y;
        int linear = blockIdx.y * grid_m + blockIdx.x;
        int group_size = SWIZZLE_M * grid_n;
        int group_id = linear / group_size;
        int first_m = group_id * SWIZZLE_M;
        int group_m = min(grid_m - first_m, SWIZZLE_M);
        int in_group = linear % group_size;
        bm_idx = first_m + (in_group % group_m);
        bn_idx = in_group / group_m;
    } else {
        bm_idx = blockIdx.x;
        bn_idx = blockIdx.y;
    }

    const int m_index = bm_idx * BM;
    const int n_index = bn_idx * BN;
    if (m_index >= m || n_index >= n) return;

    const int num_tiles = nnz_vec_per_row_pad / BK;
    if (num_tiles == 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int warp_m = warp_id % WARPS_M;
    const int warp_n = warp_id / WARPS_M;

    constexpr int A_STAGE_ELEMS = BM * BK;
    constexpr int B_STAGE_ELEMS = BK * BN;

    extern __shared__ char smem_raw[];
    half* A_smem = reinterpret_cast<half*>(smem_raw);
    half* B_smem = A_smem + NStage * A_STAGE_ELEMS;

    float c_acc[ITERS_M][ITERS_N][4];
    #pragma unroll
    for (int i = 0; i < ITERS_M; ++i) {
        #pragma unroll
        for (int j = 0; j < ITERS_N; ++j) {
            c_acc[i][j][0] = 0.0f;
            c_acc[i][j][1] = 0.0f;
            c_acc[i][j][2] = 0.0f;
            c_acc[i][j][3] = 0.0f;
        }
    }

    constexpr int SUB_M = V / BM;
    const int vg_idx = bm_idx / SUB_M;
    const int vg_row_off = (bm_idx % SUB_M) * BM;

    const uint8_t* col_row_ptr = columns_idx + static_cast<size_t>(vg_idx) * nnz_vec_per_row_pad;
    const half* val_row_ptr = values + static_cast<size_t>(vg_idx) * V * nnz_vec_per_row_pad;

    constexpr int A_VECS = (BM * BK) / 8;
    constexpr int A_ITERS = A_VECS / NUM_THREADS;
    constexpr int B_N_VECS = BN / 8;
    constexpr int B_VECS = BK * B_N_VECS;
    constexpr int B_ITERS = B_VECS / NUM_THREADS;

    auto issue_tile = [&](int tile_idx, int stage) {
        half* a_dst = A_smem + stage * A_STAGE_ELEMS;
        half* b_dst = B_smem + stage * B_STAGE_ELEMS;

        if constexpr (SUB_M == 1) {
            const half* a_src_tile = val_row_ptr + static_cast<size_t>(tile_idx) * A_STAGE_ELEMS;
            #pragma unroll
            for (int it = 0; it < A_ITERS; ++it) {
                int off = (it * NUM_THREADS + tid) * 8;
                cp_async16_zfill(a_dst + off, a_src_tile + off, true);
            }
        } else {
            #pragma unroll
            for (int it = 0; it < A_ITERS; ++it) {
                int vec = it * NUM_THREADS + tid;
                int s8 = vec / BM;
                int r = vec & (BM - 1);
                size_t g_off = (static_cast<size_t>(tile_idx * 4 + s8) * V + vg_row_off + r) * MajorWidth;
                int s_off = (s8 * BM + r) * MajorWidth;
                cp_async16_zfill(a_dst + s_off, val_row_ptr + g_off, true);
            }
        }

        #pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            int vec = it * NUM_THREADS + tid;
            int local_r = vec / B_N_VECS;
            int col8 = vec & (B_N_VECS - 1);
            int global_nnz = tile_idx * BK + local_r;
            bool valid = (global_nnz < nnz_vec_per_row);
            int row_b = 0;
            if (valid) {
                uint32_t local_col = static_cast<uint32_t>(__ldg(col_row_ptr + global_nnz));
                uint32_t blk_col = nnz_blk_div.div(static_cast<uint32_t>(global_nnz));
                row_b = static_cast<int>(blk_col * static_cast<uint32_t>(block_width) + local_col);
            }
            const half* src = rhs_matrix + static_cast<size_t>(row_b) * n + n_index + col8 * 8;
            half* dst = b_dst + local_r * BN + swz_b<BN>(local_r, col8);
            cp_async16_zfill(dst, src, valid);
        }
        cp_async_commit();
    };

    const int prologue = min(NStage - 1, num_tiles);
    for (int t = 0; t < prologue; ++t) {
        issue_tile(t, t);
    }

    const int a_lane_sub = lane_id >> 4;
    const int a_lane_row = lane_id & 15;
    const int a_warp_base = warp_m * WM * MajorWidth + a_lane_sub * (BM * MajorWidth) + a_lane_row * MajorWidth;
    const int b_col8_base = (warp_n * WN) >> 3;

    int stage_read = 0;
    int stage_write = prologue % NStage;

    auto compute_stage = [&](int s_read, bool do_issue, int next_t) {
        const half* a_cur = A_smem + s_read * A_STAGE_ELEMS + a_warp_base;
        const half* b_cur = B_smem + s_read * B_STAGE_ELEMS + lane_id * BN;

        uint32_t a_k0[ITERS_M][4], a_k1[ITERS_M][4];
        uint32_t b_reg[ITERS_N][4];

        #pragma unroll
        for (int i = 0; i < ITERS_M; ++i) {
            ldmatrix_x4(a_k0[i], a_cur + i * 16 * MajorWidth);
        }
        #pragma unroll
        for (int j = 0; j < ITERS_N; ++j) {
            ldmatrix_x4_trans(b_reg[j], b_cur + swz_b<BN>(lane_id, b_col8_base + j));
        }

        #pragma unroll
        for (int i = 0; i < ITERS_M; ++i) {
            ldmatrix_x4(a_k1[i], a_cur + 2 * BM * MajorWidth + i * 16 * MajorWidth);
            #pragma unroll
            for (int j = 0; j < ITERS_N; ++j) {
                mma_m16n8k16_f32(a_k0[i][0], a_k0[i][1], a_k0[i][2], a_k0[i][3],
                                 b_reg[j][0], b_reg[j][1],
                                 c_acc[i][j][0], c_acc[i][j][1], c_acc[i][j][2], c_acc[i][j][3]);
            }
        }

        if (do_issue) {
            issue_tile(next_t, stage_write);
            stage_write = (stage_write + 1 == NStage) ? 0 : (stage_write + 1);
        }

        #pragma unroll
        for (int i = 0; i < ITERS_M; ++i) {
            #pragma unroll
            for (int j = 0; j < ITERS_N; ++j) {
                mma_m16n8k16_f32(a_k1[i][0], a_k1[i][1], a_k1[i][2], a_k1[i][3],
                                 b_reg[j][2], b_reg[j][3],
                                 c_acc[i][j][0], c_acc[i][j][1], c_acc[i][j][2], c_acc[i][j][3]);
            }
        }
    };

    // 1. Branchless steady-state pipeline loop
    const int steady_end = max(0, num_tiles - (NStage - 1));
    for (int t = 0; t < steady_end; ++t) {
        cp_async_wait<NStage - 2>();
        __syncthreads();
        compute_stage(stage_read, true, t + (NStage - 1));
        stage_read = (stage_read + 1 == NStage) ? 0 : (stage_read + 1);
    }

    // 2. Safe epilogue drain loop
    for (int t = steady_end; t < num_tiles; ++t) {
        cp_async_wait<0>();
        __syncthreads();
        compute_stage(stage_read, false, 0);
        stage_read = (stage_read + 1 == NStage) ? 0 : (stage_read + 1);
    }

    // 3. Coalesced 128-bit epilogue reusing shared memory
    __syncthreads();
    OutT* C_smem = reinterpret_cast<OutT*>(A_smem);
    constexpr int C_STRIDE = BN + 8;
    const int r0 = lane_id >> 2;
    const int c0 = (lane_id & 3) * 2;
    #pragma unroll
    for (int i = 0; i < ITERS_M; ++i) {
        int sm0 = warp_m * WM + i * 16 + r0;
        int sm1 = sm0 + 8;
        #pragma unroll
        for (int j = 0; j < ITERS_N; ++j) {
            int sn = warp_n * WN + j * 8 + c0;
            pack_store_pair<OutT>(C_smem + sm0 * C_STRIDE + sn, c_acc[i][j][0], c_acc[i][j][1]);
            pack_store_pair<OutT>(C_smem + sm1 * C_STRIDE + sn, c_acc[i][j][2], c_acc[i][j][3]);
        }
    }
    __syncthreads();

    constexpr int C_N_VECS = BN / 8;
    constexpr int C_TOTAL_VECS = BM * C_N_VECS;
    #pragma unroll
    for (int vec = tid; vec < C_TOTAL_VECS; vec += NUM_THREADS) {
        int row = vec / C_N_VECS;
        int col8 = vec & (C_N_VECS - 1);
        int gm = m_index + row;
        int gn = n_index + col8 * 8;
        if (gm < m && gn + 7 < n) {
            *reinterpret_cast<uint4*>(output_matrix + static_cast<size_t>(gm) * n + gn) =
                *reinterpret_cast<const uint4*>(C_smem + row * C_STRIDE + col8 * 8);
        }
    }
}

}  // namespace blockvector
