// Motivation micro-benchmark:
// 1) Dense TC (mma.m16n8k16.f32) vs Sparse TC (mma.sp.m16n8k32.f32) instruction throughput
//    reported in both useful (non-zero) TFLOP/s and dense-equivalent TFLOP/s.
// 2) Metadata & total storage footprint of Tiled-VW vs Vector-Encoding vs VENOM vs CSR.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

__global__ void dense_mma_bench(float* sink, int iters) {
    uint32_t a0 = 0x3c003c00u, a1 = 0x3c003c00u, a2 = 0x3c003c00u, a3 = 0x3c003c00u;
    uint32_t b0 = 0x3c003c00u, b1 = 0x3c003c00u;
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
    for (int i = 0; i < iters; ++i) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(e0), "+f"(e1), "+f"(e2), "+f"(e3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) sink[0] = d0 + e0;
}

__global__ void sparse_mma_bench(float* sink, int iters) {
#if __CUDA_ARCH__ >= 800
    uint32_t a0 = 0x3c003c00u, a1 = 0x3c003c00u, a2 = 0x3c003c00u, a3 = 0x3c003c00u;
    uint32_t b0 = 0x3c003c00u, b1 = 0x3c003c00u, b2 = 0x3c003c00u, b3 = 0x3c003c00u;
    uint32_t meta = 0x44444444u;
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
    for (int i = 0; i < iters; ++i) {
        asm volatile(
            "mma.sp.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%0,%1,%2,%3}, %12, 0x0;\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(meta));
        asm volatile(
            "mma.sp.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%0,%1,%2,%3}, %12, 0x0;\n"
            : "+f"(e0), "+f"(e1), "+f"(e2), "+f"(e3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(meta));
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) sink[0] = d0 + e0;
#endif
}

int main() {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    int blocks = prop.multiProcessorCount * 4;
    int threads = 256;  // 8 warps/block
    int warps_total = blocks * (threads / 32);
    int iters = 20000;

    float* sink = nullptr;
    cudaMalloc(&sink, sizeof(float));
    cudaEvent_t st, ed;
    cudaEventCreate(&st);
    cudaEventCreate(&ed);

    auto measure = [&](auto fn, double useful_flops_per_warp_iter, double dense_eq_flops_per_warp_iter, const char* name) {
        fn<<<blocks, threads>>>(sink, 1000);
        cudaDeviceSynchronize();
        cudaEventRecord(st);
        fn<<<blocks, threads>>>(sink, iters);
        cudaEventRecord(ed);
        cudaEventSynchronize(ed);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, st, ed);
        double sec = ms * 1e-3;
        double useful_tflops = (useful_flops_per_warp_iter * iters * warps_total) / sec / 1e12;
        double dense_tflops = (dense_eq_flops_per_warp_iter * iters * warps_total) / sec / 1e12;
        printf("TC_BENCH,%s,%.3f,%.2f,%.2f\n", name, ms, useful_tflops, dense_tflops);
    };

    // 2 instructions per iter: m16n8k16 = 2*16*8*16 = 4096 useful FLOPs; m16n8k32.sp = 4096 useful / 8192 dense-eq FLOPs
    printf("type,kernel,ms,useful_tflops,dense_eq_tflops\n");
    measure(dense_mma_bench, 2.0 * 4096.0, 2.0 * 4096.0, "DETC_m16n8k16_f32");
    measure(sparse_mma_bench, 2.0 * 4096.0, 2.0 * 8192.0, "SPTC_m16n8k32_f32");

    cudaFree(sink);
    return 0;
}
