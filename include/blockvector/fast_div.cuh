#pragma once
#include <cstdint>

namespace blockvector {

// Host-precomputed Barrett / Granlund-Montgomery fast unsigned division.
// Eliminates 32-bit integer division latency inside the inner K-tile loop.
struct FastDiv {
    uint32_t mul;
    uint32_t shift;
    uint32_t d;

    static FastDiv make(uint32_t d_) {
        FastDiv f{0, 0, d_};
        if (d_ <= 1) return f;
        uint32_t l = 32 - __builtin_clz(d_ - 1);
        if ((d_ & (d_ - 1)) == 0) {
            f.shift = l;
            return f;
        }
        uint64_t low = (1ULL << (32 + l)) / d_;
        uint64_t high = ((1ULL << (32 + l)) + (1ULL << (l + 1))) / d_;
        while ((low >> 1) < (high >> 1) && l > 0) {
            low >>= 1;
            high >>= 1;
            --l;
        }
        f.mul = static_cast<uint32_t>(high);
        f.shift = l;
        return f;
    }

    __device__ __forceinline__ uint32_t div(uint32_t x) const {
        return (mul == 0) ? (x >> shift) : (__umulhi(x, mul) >> shift);
    }
};

}  // namespace blockvector
