// src/models/cosyvoice2/rng.hpp - CPU emulation of torch's CUDA Philox 4x32-10 draws, calibrated against the
// CosyVoice2 golden (oracle-verified bit-exact): every draw uses counter {draw + loop, 0, seq, 0} with key=seed;
// the element layout is grid = min(ceil(n/256), 1128) blocks of 256 threads, stride = 256*grid, and element e maps
// to seq = e % stride, loop = (e / stride) / 4, k = (e / stride) % 4. A uniform uses output word k; a normal uses
// the Box-Muller pair (words 0,1) for k = 0,1 and (words 2,3) for k = 2,3, sin for even k, cos for odd k.
// shortcut: the 1128-block cap is this GPU's torch launch cap (141 SM x 8); on another GPU torch picks a different
// cap, so only the noise draws change there (tokens and rand_ini are cap-independent for the sizes used here).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace basalt::models::cosyvoice2 {

inline uint32_t philox_mul_hi_lo(uint32_t lhs, uint32_t rhs, uint32_t& lo) {
    const uint64_t p = (uint64_t) lhs * (uint64_t) rhs;
    lo = (uint32_t) p;
    return (uint32_t) (p >> 32);
}

inline std::array<uint32_t, 4> philox_4x32_10(std::array<uint32_t, 4> c, uint32_t k0, uint32_t k1) {
    for (int i = 0; i < 10; ++i) {
        uint32_t lo0, lo1;
        const uint32_t hi0 = philox_mul_hi_lo(0xD2511F53u, c[0], lo0);
        const uint32_t hi1 = philox_mul_hi_lo(0xCD9E8D57u, c[2], lo1);
        c = {hi1 ^ c[1] ^ k0, lo1, hi0 ^ c[3] ^ k1, lo0};
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return c;
}

struct CudaRng {
    uint64_t seed = 1986;
    uint64_t draw = 0;   ///< philox counter base (torch generator offset / 4)

    static constexpr uint64_t kCapBlocks = 1128;

    static uint64_t stride_for(uint64_t n) {
        const uint64_t grid = std::min((n + 255) / 256, kCapBlocks);
        return 256 * std::max<uint64_t>(1, grid);
    }

    std::array<uint32_t, 4> counter(uint64_t off, uint64_t seq) const {
        return {(uint32_t) off, (uint32_t) (off >> 32), (uint32_t) seq, (uint32_t) (seq >> 32)};
    }

    float uniform_word(uint32_t w) const {
        constexpr float inv = 2.3283064365386963e-10f;   // 2^-32
        return (float) w * inv + inv * 0.5f;
    }

    // The (loop, k, seq, off) of flat element e, shared by the uniform and normal layouts.
    static void locate(uint64_t e, uint64_t stride, uint64_t& loop, uint64_t& k, uint64_t& seq) {
        seq = e % stride;
        const uint64_t q = e / stride;
        loop = q / 4;
        k = q % 4;
    }

    void uniform(float* out, uint64_t n) {
        if (n == 0) return;
        const uint64_t stride = stride_for(n);
        const uint64_t loops = (n + stride * 4 - 1) / (stride * 4);
        for (uint64_t e = 0; e < n; ++e) {
            uint64_t loop, k, seq;
            locate(e, stride, loop, k, seq);
            const auto c = philox_4x32_10(counter(draw + loop, seq), (uint32_t) seed, (uint32_t) (seed >> 32));
            out[e] = uniform_word(c[k]);
        }
        draw += loops;
    }

    void normal(float* out, uint64_t n) {
        if (n == 0) return;
        constexpr float inv = 2.3283064365386963e-10f;
        constexpr float inv_2pi = 1.4629180792671596e-9f;
        const uint64_t stride = stride_for(n);
        const uint64_t loops = (n + stride * 4 - 1) / (stride * 4);
        for (uint64_t e = 0; e < n; ++e) {
            uint64_t loop, k, seq;
            locate(e, stride, loop, k, seq);
            const auto c = philox_4x32_10(counter(draw + loop, seq), (uint32_t) seed, (uint32_t) (seed >> 32));
            const uint32_t w0 = k < 2 ? c[0] : c[2];
            const uint32_t w1 = k < 2 ? c[1] : c[3];
            const float r_in = (float) w0 * inv + inv * 0.5f;
            const float ang = (float) w1 * inv_2pi + inv_2pi * 0.5f;
            const float radius = sqrtf(-2.0f * logf(r_in));
            out[e] = (k % 2 == 0) ? radius * sinf(ang) : radius * cosf(ang);
        }
        draw += loops;
    }

    // torch CUDA multinomial(n_sample=1, replacement=True): exponential race argmax_j prob_j / E_j with
    // E_j = -log(u_j), u_j from counter {draw, 0, j, 0} word 0 (candidates in tensor order).
    int32_t multinomial(const float* probs, int32_t n) {
        int32_t best_j = -1;
        float best = -1.0f;
        for (int32_t j = 0; j < n; ++j) {
            if (!(probs[j] > 0.0f)) continue;
            const auto c = philox_4x32_10(counter(draw, (uint64_t) j), (uint32_t) seed, (uint32_t) (seed >> 32));
            const float u = uniform_word(c[0]);
            const float score = probs[j] / -logf(u);
            if (score > best) {
                best = score;
                best_j = j;
            }
        }
        draw += (n + stride_for((uint64_t) n) * 4 - 1) / (stride_for((uint64_t) n) * 4);
        return best_j;
    }
};

}  // namespace basalt::models::cosyvoice2
