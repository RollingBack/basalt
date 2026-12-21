// src/models/voxcpm2/host.cuh - host helpers: BF16 rounding and torch CUDA Philox 4x32-10 randn draws.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace basalt::models::voxcpm2 {

inline float host_bf16_round(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    bits &= 0xFFFF0000u;
    std::memcpy(&v, &bits, 4);
    return v;
}

// ---- torch CUDA Philox 4x32-10 + normal distribution (contiguous float tensor draws)

inline uint32_t philox_mul_hi_lo(uint32_t lhs, uint32_t rhs, uint32_t& lo) {
    const uint64_t p = (uint64_t) lhs * (uint64_t) rhs;
    lo = (uint32_t) p;
    return (uint32_t) (p >> 32);
}

inline std::array<uint32_t, 4> philox_round(const std::array<uint32_t, 4>& c, uint32_t k0, uint32_t k1) {
    uint32_t lo0, lo1;
    const uint32_t hi0 = philox_mul_hi_lo(0xD2511F53u, c[0], lo0);
    const uint32_t hi1 = philox_mul_hi_lo(0xCD9E8D57u, c[2], lo1);
    return {hi1 ^ c[1] ^ k0, lo1, hi0 ^ c[3] ^ k1, lo0};
}

inline std::array<uint32_t, 4> philox_4x32_10(std::array<uint32_t, 4> c, uint32_t k0, uint32_t k1) {
    for (int i = 0; i < 10; ++i) {
        c = philox_round(c, k0, k1);
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return c;
}

inline uint64_t tensor_iterator_stride(uint64_t total) {
    constexpr uint64_t kBlock = 256;
    const uint64_t grid = std::max<uint64_t>(1, (total + kBlock - 1) / kBlock);
    const uint64_t blocks_per_sm = 2048 / 256;
    const uint64_t cap = 188ull * blocks_per_sm;
    return kBlock * std::max<uint64_t>(1, std::min(grid, cap));
}

inline uint64_t offset_blocks_increment(uint64_t total) {
    const uint64_t stride = tensor_iterator_stride(total);
    return (total - 1) / (stride * 4) + 1;
}

inline void fill_philox_randn(float* out, uint64_t total, uint64_t seed, uint64_t offset, bool round_bf16) {
    if (total == 0) return;
    const uint64_t stride = tensor_iterator_stride(total);
    const uint64_t loop_count = (total + stride * 4 - 1) / (stride * 4);
    const float inv = 2.3283064365386963e-10f;
    const float inv_2pi = 1.4629180792671596e-9f;
    auto bm = [&](uint32_t u0, uint32_t u1, float& a, float& b) {
        const float r_in = (float) u0 * inv + inv * 0.5f;
        const float ang = (float) u1 * inv_2pi + inv_2pi * 0.5f;
        const float radius = sqrtf(-2.0f * logf(r_in));
        a = radius * sinf(ang);
        b = radius * cosf(ang);
        if (round_bf16) {
            uint32_t bits = 0;
            std::memcpy(&bits, &a, 4);
            bits += 0x7FFFu + ((bits >> 16) & 1u);
            bits &= 0xFFFF0000u;
            std::memcpy(&a, &bits, 4);
            std::memcpy(&bits, &b, 4);
            bits += 0x7FFFu + ((bits >> 16) & 1u);
            bits &= 0xFFFF0000u;
            std::memcpy(&b, &bits, 4);
        }
    };
    for (uint64_t seq = 0; seq < stride; ++seq) {
        for (uint64_t loop = 0; loop < loop_count; ++loop) {
            const uint64_t first = loop * 4 * stride + seq;
            if (first >= total) continue;
            const uint64_t off = offset + loop;
            const std::array<uint32_t, 4> cnt = {(uint32_t) off, (uint32_t) (off >> 32), (uint32_t) seq,
                                                 (uint32_t) (seq >> 32)};
            const auto rnd = philox_4x32_10(cnt, (uint32_t) seed, (uint32_t) (seed >> 32));
            float n0, n1, n2, n3;
            bm(rnd[0], rnd[1], n0, n1);
            bm(rnd[2], rnd[3], n2, n3);
            out[first] = n0;
            if (first + stride < total) out[first + stride] = n1;
            if (first + 2 * stride < total) out[first + 2 * stride] = n2;
            if (first + 3 * stride < total) out[first + 3 * stride] = n3;
        }
    }
}

}  // namespace basalt::models::voxcpm2
