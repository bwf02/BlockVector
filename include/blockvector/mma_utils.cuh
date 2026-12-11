#pragma once
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace blockvector {

__device__ __forceinline__ void cp_async16_zfill(void* smem_ptr, const void* gmem_ptr, bool valid) {
    unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t* dst, const void* src) {
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(src));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t* dst, const void* src) {
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(src));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
                 : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_f32(
    const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3,
    const uint32_t b0, const uint32_t b1,
    float& d0, float& d1, float& d2, float& d3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Bank-conflict-free XOR swizzle for B tiles in shared memory.
template <int BN>
__device__ __forceinline__ int swz_b(int row, int col8) {
    if constexpr (BN >= 64) {
        int n_half = col8 >> 3;
        int c_in = col8 & 7;
        return n_half * 64 + ((c_in ^ (row & 7)) * 8);
    } else {
        return (col8 ^ (row & 3)) * 8;
    }
}

template <typename OutT>
__device__ __forceinline__ void pack_store_pair(OutT* ptr, float a, float b);

template <>
__device__ __forceinline__ void pack_store_pair<half>(half* ptr, float a, float b) {
    *reinterpret_cast<half2*>(ptr) = __floats2half2_rn(a, b);
}

template <>
__device__ __forceinline__ void pack_store_pair<__nv_bfloat16>(__nv_bfloat16* ptr, float a, float b) {
    *reinterpret_cast<__nv_bfloat162*>(ptr) = __floats2bfloat162_rn(a, b);
}

}  // namespace blockvector
