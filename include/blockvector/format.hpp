#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <numeric>
#include <random>
#include <vector>

namespace blockvector {

// Tiled-VW compressed representation of a vector-wise N:M sparse matrix A (M x K).
// For each row group of V rows and column window of block_width columns,
// nnz_vec_block shared column vectors are retained and packed into (V x 8) tiles.
struct TiledVWMatrix {
    int m = 0;
    int k = 0;
    int v = 64;
    int block_width = 64;
    int rows_blk = 0;
    int cols_blk = 0;
    int nnz_vec_block = 0;
    int nnz_vec_per_row = 0;
    int nnz_vec_per_row_pad = 0;

    std::vector<uint8_t> col_idx;  // [rows_blk, nnz_vec_per_row_pad]
    std::vector<half> values;      // [rows_blk, nnz_vec_per_row_pad/8, v, 8]
};

inline TiledVWMatrix generate_random_tiled_vw(
    int m, int k, int v, int block_width, float sparsity,
    std::vector<half>* dense_out = nullptr, uint32_t seed = 12345) {
    TiledVWMatrix mat;
    mat.m = m;
    mat.k = k;
    mat.v = v;
    mat.block_width = block_width;
    mat.rows_blk = (m + v - 1) / v;
    mat.cols_blk = k / block_width;
    mat.nnz_vec_block = std::max(1, static_cast<int>(std::floor(block_width * (1.0f - sparsity) + 1e-6f)));
    mat.nnz_vec_per_row = mat.nnz_vec_block * mat.cols_blk;
    mat.nnz_vec_per_row_pad = ((mat.nnz_vec_per_row + 31) / 32) * 32;

    mat.col_idx.assign(static_cast<size_t>(mat.rows_blk) * mat.nnz_vec_per_row_pad, 255);
    mat.values.assign(static_cast<size_t>(mat.rows_blk) * v * mat.nnz_vec_per_row_pad, __float2half(0.0f));
    if (dense_out) {
        dense_out->assign(static_cast<size_t>(m) * k, __float2half(0.0f));
    }

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<int> perm(block_width);
    std::iota(perm.begin(), perm.end(), 0);

    for (int rb = 0; rb < mat.rows_blk; ++rb) {
        for (int cb = 0; cb < mat.cols_blk; ++cb) {
            std::shuffle(perm.begin(), perm.end(), rng);
            std::vector<int> chosen(perm.begin(), perm.begin() + mat.nnz_vec_block);
            std::sort(chosen.begin(), chosen.end());
            for (int j = 0; j < mat.nnz_vec_block; ++j) {
                int slot = cb * mat.nnz_vec_block + j;
                mat.col_idx[static_cast<size_t>(rb) * mat.nnz_vec_per_row_pad + slot] = static_cast<uint8_t>(chosen[j]);
                int gcol = cb * block_width + chosen[j];
                int tile8 = slot / 8;
                int in8 = slot % 8;
                for (int rv = 0; rv < v; ++rv) {
                    int gr = rb * v + rv;
                    half val = (gr < m) ? __float2half(dist(rng)) : __float2half(0.0f);
                    if (dense_out && gr < m) {
                        (*dense_out)[static_cast<size_t>(gr) * k + gcol] = val;
                    }
                    mat.values[(static_cast<size_t>(rb) * (mat.nnz_vec_per_row_pad / 8) + tile8) * v * 8 + rv * 8 + in8] = val;
                }
            }
        }
    }
    return mat;
}

}  // namespace blockvector
