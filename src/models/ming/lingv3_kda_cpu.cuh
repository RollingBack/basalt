// src/models/ming/lingv3_kda_cpu.cuh - FLA chunk_kda forward semantics (safe_gate, TF32-truncated blocks and BF16
// storage points) on the host. The reference runs the chunk path, whose BF16/TF32 rounding differs enough from a
// plain f32 recurrence that MoE routing can flip; this keeps the port bit-close to the checkpoint's runtime.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace basalt::models::ming {
namespace {

constexpr int kKdaBT = 64, kKdaBC = 16, kKdaK = 128, kKdaV = 128;
constexpr float kKdaRcpLn2 = 1.4426950408889634f;

inline float kda_tf32_rz(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    u &= 0xFFFFE000u;
    std::memcpy(&v, &u, 4);
    return v;
}

inline bool kda_block_needed(int br, int bc, int len) { return br * kKdaBC < len && bc * kKdaBC < len; }

void kda_matmul16_tf32(const float* a, const float* b, float* c) {
    for (int i = 0; i < kKdaBC; ++i) {
        for (int j = 0; j < kKdaBC; ++j) {
            float s = 0.f;
            for (int k = 0; k < kKdaBC; ++k) s += kda_tf32_rz(a[i * kKdaBC + k]) * kda_tf32_rz(b[k * kKdaBC + j]);
            c[i * kKdaBC + j] = s;
        }
    }
}

struct KdaExp2 {
    const float* gc;
    const float* tab;
    int L;
    int ref_rows[10];
    inline float get(int slot, int sign, int t, int d) const {
        if (tab) return tab[((size_t) (slot * 2 + sign) * L + t) * kKdaK + d];
        const float a = gc[(size_t) t * kKdaK + d];
        const float r = (slot == 0) ? 0.f : gc[(size_t) ref_rows[slot] * kKdaK + d];
        return std::exp2(sign ? (r - a) : (a - r));
    }
};

void kda_chunk_head(int h, int T, const float* q, const float* k, const float* v,
                    const float* g_host, const float* beta_host, const float* etab, float* state, float* out) {
    constexpr int BT = kKdaBT, BC = kKdaBC, K = kKdaK, V = kKdaV;
    const float scale = 1.f / std::sqrt((float) K);
    const int hcol = h * K;
    const int T_rows = BT;
    std::vector<float> qc((size_t) T_rows * K), kc((size_t) T_rows * K), vc((size_t) T_rows * V);
    std::vector<float> gc((size_t) T_rows * K), bc(T_rows);
    std::vector<float> Aqk((size_t) BT * BT), Ainv((size_t) BT * BT), Akk_blk((size_t) 16 * BC * BC),
        Inv_blk((size_t) 16 * BC * BC);
    std::vector<float> vb((size_t) BT * V), kb((size_t) BT * K), u((size_t) BT * V), w((size_t) BT * K),
        kg((size_t) BT * K), vnew((size_t) BT * V), hsnap((size_t) K * V), dotw((size_t) BT * V),
        qg((size_t) BT * K);
    std::vector<float> qg_tf((size_t) BC * K), kg_tf((size_t) BC * K), kgt_tf((size_t) BC * K);
    const int NT = (T + BT - 1) / BT;
    for (int c = 0; c < NT; ++c) {
        const int t0 = c * BT;
        const int L = std::min(BT, T - t0);
        std::fill(qc.begin(), qc.end(), 0.f);
        std::fill(kc.begin(), kc.end(), 0.f);
        std::fill(vc.begin(), vc.end(), 0.f);
        std::fill(gc.begin(), gc.end(), 0.f);
        std::fill(bc.begin(), bc.end(), 0.f);
        std::fill(Aqk.begin(), Aqk.end(), 0.f);
        std::fill(Ainv.begin(), Ainv.end(), 0.f);
        std::fill(Akk_blk.begin(), Akk_blk.end(), 0.f);
        std::fill(Inv_blk.begin(), Inv_blk.end(), 0.f);
        std::fill(vb.begin(), vb.end(), 0.f);
        std::fill(kb.begin(), kb.end(), 0.f);
        std::fill(u.begin(), u.end(), 0.f);
        std::fill(w.begin(), w.end(), 0.f);
        std::fill(kg.begin(), kg.end(), 0.f);
        std::fill(vnew.begin(), vnew.end(), 0.f);
        std::fill(dotw.begin(), dotw.end(), 0.f);
        std::fill(qg.begin(), qg.end(), 0.f);

        // Chunk-local log2 decay cumsum and beta (computed on the device with the reference's arithmetic).
        for (int t = 0; t < L; ++t) {
            const size_t ti = (size_t) (t0 + t);
            const float* src = g_host + ti * kLingProjection + hcol;
            float* gr = gc.data() + (size_t) t * K;
            std::memcpy(gr, src, (size_t) K * sizeof(float));
            bc[(size_t) t] = beta_host[ti * kLingHeads + h];
        }
        KdaExp2 G;
        G.gc = gc.data();
        G.L = L;
        G.ref_rows[0] = 0;
        G.ref_rows[1] = L - 1;
        for (int ii = 0; ii < 4; ++ii) {
            const int i0 = ii * 16;
            G.ref_rows[2 + ii] = (i0 < L) ? i0 : 0;
            G.ref_rows[6 + ii] = (i0 < L) ? i0 + std::min(8, std::min(16, L - i0) - 1) : 0;
        }
        G.tab = nullptr;
        if (etab) {
            size_t base = 0;
            for (int cc = 0; cc < c; ++cc) base += (size_t) kLingHeads * 20 * std::min(64, T - cc * 64) * K;
            G.tab = etab + base + (size_t) h * 20 * L * K;
        }
        // q/k arrive already L2-normalized (BF16) from the device kernel; copy them and v (already BF16-exact).
        for (int t = 0; t < L; ++t) {
            const size_t ti = (size_t) (t0 + t);
            const float* qr = q + ti * kLingProjection + hcol;
            const float* kr = k + ti * kLingProjection + hcol;
            const float* vr = v + ti * kLingProjection + hcol;
            std::memcpy(qc.data() + (size_t) t * K, qr, (size_t) K * sizeof(float));
            std::memcpy(kc.data() + (size_t) t * K, kr, (size_t) K * sizeof(float));
            for (int d = 0; d < V; ++d) vc[(size_t) t * V + d] = host_bf16_round(vr[d]);
        }

        // Intra-chunk blocks: 4 diagonal 16x16 blocks (with fp32 forward substitution) and 6 off-diagonal blocks.
        for (int ii = 0; ii < 4; ++ii) {
            const int i0 = ii * BC;
            if (i0 >= L) break;
            const int r = std::min(BC, L - i0);
            for (int t = 0; t < r; ++t) {
                const float* qrow = qc.data() + (size_t) (i0 + t) * K;
                const float* krow = kc.data() + (size_t) (i0 + t) * K;
                for (int d = 0; d < K; ++d) {
                    const float gq = G.get(6 + ii, 0, i0 + t, d);
                    const float gk = G.get(6 + ii, 1, i0 + t, d);
                    qg_tf[(size_t) t * K + d] = kda_tf32_rz(qrow[d] * gq);
                    kg_tf[(size_t) t * K + d] = kda_tf32_rz(krow[d] * gq);
                    kgt_tf[(size_t) t * K + d] = kda_tf32_rz(krow[d] * gk);
                }
            }
            float raw[BC * BC] = {};
            for (int t = 0; t < r; ++t) {
                for (int s = 0; s <= t; ++s) {
                    float sq = 0.f, sk = 0.f;
                    const float* a = qg_tf.data() + (size_t) t * K;
                    const float* b = kg_tf.data() + (size_t) t * K;
                    const float* c2 = kgt_tf.data() + (size_t) s * K;
                    for (int d = 0; d < K; ++d) {
                        sq += a[d] * c2[d];
                        sk += b[d] * c2[d];
                    }
                    Aqk[(size_t) (i0 + t) * BT + (i0 + s)] = host_bf16_round(sq * scale);
                    if (t > s) raw[t * BC + s] = sk * bc[(size_t) (i0 + t)];
                }
            }
            float Ai[BC * BC] = {};
            for (int t = 0; t < r; ++t)
                for (int s = 0; s < t; ++s) Ai[t * BC + s] = -raw[t * BC + s];
            for (int i = 2; i < r; ++i) {
                float a[BC] = {};
                for (int s = 0; s < i; ++s) a[s] = -raw[i * BC + s];
                float res[BC] = {};
                for (int s = 0; s < i; ++s) res[s] = a[s];
                for (int j = 0; j < i; ++j) {
                    if (a[j] == 0.f) continue;
                    const float* rowj = Ai + j * BC;
                    for (int s = 0; s < BC; ++s) res[s] += a[j] * rowj[s];
                }
                for (int s = 0; s < BC; ++s) Ai[i * BC + s] = res[s];
            }
            for (int t = 0; t < r; ++t) Ai[t * BC + t] += 1.f;
            float* dst = Inv_blk.data() + (size_t) (ii * 4 + ii) * BC * BC;
            for (int t = 0; t < r; ++t)
                for (int s = 0; s < r; ++s) dst[t * BC + s] = Ai[t * BC + s];
        }
        for (int ii = 0; ii < 4; ++ii) {
            const int i0 = ii * BC;
            if (i0 >= L) break;
            const int ri = std::min(BC, L - i0);
            for (int jj = 0; jj < ii; ++jj) {
                const int j0 = jj * BC;
                if (j0 >= L) continue;
                const int rj = std::min(BC, L - j0);
                float* rawblk = Akk_blk.data() + (size_t) (ii * 4 + jj) * BC * BC;
                for (int t = 0; t < ri; ++t) {
                    const float* qrow = qc.data() + (size_t) (i0 + t) * K;
                    const float* krow = kc.data() + (size_t) (i0 + t) * K;
                    for (int d = 0; d < K; ++d) {
                        const float e = G.get(2 + ii, 0, i0 + t, d);
                        qg_tf[(size_t) t * K + d] = kda_tf32_rz(qrow[d] * e);
                        kg_tf[(size_t) t * K + d] = kda_tf32_rz(krow[d] * e);
                    }
                }
                for (int s = 0; s < rj; ++s) {
                    const float* krow = kc.data() + (size_t) (j0 + s) * K;
                    for (int d = 0; d < K; ++d)
                        kgt_tf[(size_t) s * K + d] = kda_tf32_rz(krow[d] * G.get(2 + ii, 1, j0 + s, d));
                }
                for (int t = 0; t < ri; ++t) {
                    const float* qa = qg_tf.data() + (size_t) t * K;
                    const float* ka = kg_tf.data() + (size_t) t * K;
                    for (int s = 0; s < rj; ++s) {
                        const float* kb2 = kgt_tf.data() + (size_t) s * K;
                        float sq = 0.f, sk = 0.f;
                        for (int d = 0; d < K; ++d) {
                            sq += qa[d] * kb2[d];
                            sk += ka[d] * kb2[d];
                        }
                        Aqk[(size_t) (i0 + t) * BT + (j0 + s)] = host_bf16_round(sq * scale);
                        rawblk[t * BC + s] = sk * bc[(size_t) (i0 + t)];
                    }
                }
            }
        }
        // Merge the 4 diagonal inverses with the off-diagonal Akk blocks (TF32 dots, matching solve_tril).
        float t1[BC * BC], t2[BC * BC], t3[BC * BC];
        auto blk = [&](std::vector<float>& arr, int br, int bc, const float*& p) {
            p = arr.data() + (size_t) (br * 4 + bc) * BC * BC;
        };
        auto computed = [&](int br, int bc, const float*& a, const float*& b, const float*& c, const float*& d) {
            blk(Akk_blk, br, bc, a), blk(Inv_blk, br, br, b), blk(Inv_blk, bc, bc, c), blk(Inv_blk, br, bc, d);
            (void) d;
        };
        (void) t3;
        if (kda_block_needed(1, 0, L)) {
            const float *a10, *i11, *i00, *unused;
            computed(1, 0, a10, i11, i00, unused);
            kda_matmul16_tf32(i11, a10, t1);
            kda_matmul16_tf32(t1, i00, t2);
            float* dst = Inv_blk.data() + (size_t) (1 * 4 + 0) * BC * BC;
            for (int i = 0; i < BC * BC; ++i) dst[i] = -t2[i];
        }
        if (kda_block_needed(2, 1, L)) {
            const float *a21, *i22, *i11, *unused;
            computed(2, 1, a21, i22, i11, unused);
            kda_matmul16_tf32(i22, a21, t1);
            kda_matmul16_tf32(t1, i11, t2);
            float* dst = Inv_blk.data() + (size_t) (2 * 4 + 1) * BC * BC;
            for (int i = 0; i < BC * BC; ++i) dst[i] = -t2[i];
        }
        if (kda_block_needed(3, 2, L)) {
            const float *a32, *i33, *i22, *unused;
            computed(3, 2, a32, i33, i22, unused);
            kda_matmul16_tf32(i33, a32, t1);
            kda_matmul16_tf32(t1, i22, t2);
            float* dst = Inv_blk.data() + (size_t) (3 * 4 + 2) * BC * BC;
            for (int i = 0; i < BC * BC; ++i) dst[i] = -t2[i];
        }
        if (kda_block_needed(2, 0, L)) {
            const float *a20, *a21, *i10, *i00, *i22;
            blk(Akk_blk, 2, 0, a20);
            blk(Akk_blk, 2, 1, a21);
            blk(Inv_blk, 1, 0, i10);
            blk(Inv_blk, 0, 0, i00);
            blk(Inv_blk, 2, 2, i22);
            kda_matmul16_tf32(a20, i00, t1);
            kda_matmul16_tf32(a21, i10, t2);
            for (int i = 0; i < BC * BC; ++i) t1[i] += t2[i];
            kda_matmul16_tf32(i22, t1, t2);
            float* dst = Inv_blk.data() + (size_t) (2 * 4 + 0) * BC * BC;
            for (int i = 0; i < BC * BC; ++i) dst[i] = -t2[i];
        }
        if (kda_block_needed(3, 1, L)) {
            const float *a31, *a32, *i21, *i11, *i33;
            blk(Akk_blk, 3, 1, a31);
            blk(Akk_blk, 3, 2, a32);
            blk(Inv_blk, 2, 1, i21);
            blk(Inv_blk, 1, 1, i11);
            blk(Inv_blk, 3, 3, i33);
            kda_matmul16_tf32(a31, i11, t1);
            kda_matmul16_tf32(a32, i21, t2);
            for (int i = 0; i < BC * BC; ++i) t1[i] += t2[i];
            kda_matmul16_tf32(i33, t1, t2);
            float* dst = Inv_blk.data() + (size_t) (3 * 4 + 1) * BC * BC;
            for (int i = 0; i < BC * BC; ++i) dst[i] = -t2[i];
        }
        if (kda_block_needed(3, 0, L)) {
            const float *a30, *a31, *a32, *i10, *i20, *i00, *i33;
            blk(Akk_blk, 3, 0, a30);
            blk(Akk_blk, 3, 1, a31);
            blk(Akk_blk, 3, 2, a32);
            blk(Inv_blk, 1, 0, i10);
            blk(Inv_blk, 2, 0, i20);
            blk(Inv_blk, 0, 0, i00);
            blk(Inv_blk, 3, 3, i33);
            kda_matmul16_tf32(a30, i00, t1);
            kda_matmul16_tf32(a31, i10, t2);
            for (int i = 0; i < BC * BC; ++i) t1[i] += t2[i];
            kda_matmul16_tf32(a32, i20, t2);
            for (int i = 0; i < BC * BC; ++i) t1[i] += t2[i];
            kda_matmul16_tf32(i33, t1, t2);
            float* dst = Inv_blk.data() + (size_t) (3 * 4 + 0) * BC * BC;
            for (int i = 0; i < BC * BC; ++i) dst[i] = -t2[i];
        }
        for (int br = 0; br < 4; ++br)
            for (int bc2 = 0; bc2 < 4; ++bc2) {
                const float* src = Inv_blk.data() + (size_t) (br * 4 + bc2) * BC * BC;
                for (int i = 0; i < BC; ++i)
                    for (int j = 0; j < BC; ++j)
                        Ainv[(size_t) (br * BC + i) * BT + (bc2 * BC + j)] =
                            host_bf16_round(src[i * BC + j]);
            }
        // recompute_w_u: u = A @ (beta*v), w = A @ (beta*k*exp2(g)), kg = k*exp2(g_last - g), all BF16 stores.
        for (int t = 0; t < L; ++t) {
            const float bt = bc[(size_t) t];
            for (int vv = 0; vv < V; ++vv)
                vb[(size_t) t * V + vv] = host_bf16_round(vc[(size_t) t * V + vv] * bt);
            for (int d = 0; d < K; ++d)
                kb[(size_t) t * K + d] =
                    host_bf16_round(kc[(size_t) t * K + d] * bt * G.get(0, 0, t, d));
        }
        for (int t = 0; t < L; ++t) {
            const float* arow = Ainv.data() + (size_t) t * BT;
            for (int vv = 0; vv < V; ++vv) {
                float s = 0.f;
                for (int j = 0; j < L; ++j) s += arow[j] * vb[(size_t) j * V + vv];
                u[(size_t) t * V + vv] = host_bf16_round(s);
            }
            for (int d = 0; d < K; ++d) {
                float s = 0.f;
                for (int j = 0; j < L; ++j) s += arow[j] * kb[(size_t) j * K + d];
                w[(size_t) t * K + d] = host_bf16_round(s);
            }
        }
        for (int t = 0; t < L; ++t)
            for (int d = 0; d < K; ++d)
                kg[(size_t) t * K + d] = host_bf16_round(kc[(size_t) t * K + d] * G.get(1, 1, t, d));


        // Chunk state step: snapshot h in BF16, v_new = bf16(u - w @ h_bf16), h = decay*h + kg^T @ v_new.
        for (size_t i = 0; i < (size_t) K * V; ++i) hsnap[i] = host_bf16_round(state[i]);
        for (int t = 0; t < L; ++t) {
            const float* wrow = w.data() + (size_t) t * K;
            for (int vv = 0; vv < V; ++vv) {
                float s0 = 0.f, s1 = 0.f;
                for (int d = 0; d < 64; ++d) s0 += wrow[d] * hsnap[(size_t) d * V + vv];
                for (int d = 64; d < K; ++d) s1 += wrow[d] * hsnap[(size_t) d * V + vv];
                dotw[(size_t) t * V + vv] = s0 + s1;
                vnew[(size_t) t * V + vv] =
                    host_bf16_round(u[(size_t) t * V + vv] - dotw[(size_t) t * V + vv]);
            }
        }
        // Output: bf16(scale * (q*exp2(g)) @ h_bf16 + Aqk_bf16 @ v_new_bf16).
        for (int t = 0; t < L; ++t)
            for (int d = 0; d < K; ++d)
                qg[(size_t) t * K + d] = host_bf16_round(qc[(size_t) t * K + d] * G.get(0, 0, t, d));
        for (int t = 0; t < L; ++t) {
            const float* qrow = qg.data() + (size_t) t * K;
            const float* arow = Aqk.data() + (size_t) t * BT;
            for (int vv = 0; vv < V; ++vv) {
                float s0 = 0.f, s1 = 0.f;
                for (int d = 0; d < 64; ++d) s0 += qrow[d] * hsnap[(size_t) d * V + vv];
                for (int d = 64; d < K; ++d) s1 += qrow[d] * hsnap[(size_t) d * V + vv];
                float bo = (s0 + s1) * scale;
                float at = 0.f;
                for (int j = 0; j <= t; ++j) at += arow[j] * vnew[(size_t) j * V + vv];
                out[(size_t) (t0 + t) * kLingProjection + hcol + vv] = host_bf16_round(bo + at);
            }
        }
        for (int d = 0; d < K; ++d) {
            const float decay = G.get(0, 0, L - 1, d);
            for (int vv = 0; vv < V; ++vv) {
                float s = 0.f;
                for (int t = 0; t < L; ++t) s += kg[(size_t) t * K + d] * vnew[(size_t) t * V + vv];
                state[(size_t) d * V + vv] = state[(size_t) d * V + vv] * decay + s;
            }
        }
    }
}
}  // namespace

inline void lingv3_kda_chunk_cpu(int T, const float* q, const float* k, const float* v,
                                 const float* g_host, const float* beta_host, const float* etab, float* state,
                                 float* out) {
    if (T < 16) {
        for (int h = 0; h < kLingHeads; ++h)
            kda_chunk_head(h, T, q, k, v, g_host, beta_host, etab, state + (size_t) h * kKdaK * kKdaV, out);
        return;
    }
    unsigned hc = std::thread::hardware_concurrency();
    int nt = (int) std::min<unsigned>(hc ? hc : 4u, (unsigned) kLingHeads);
    if (nt <= 1) {
        for (int h = 0; h < kLingHeads; ++h)
            kda_chunk_head(h, T, q, k, v, g_host, beta_host, etab, state + (size_t) h * kKdaK * kKdaV, out);
        return;
    }
    std::vector<std::thread> th;
    th.reserve((size_t) nt);
    for (int tid = 0; tid < nt; ++tid) {
        th.emplace_back([=] {
            for (int h = tid; h < kLingHeads; h += nt)
                kda_chunk_head(h, T, q, k, v, g_host, beta_host, etab, state + (size_t) h * kKdaK * kKdaV,
                               out);
        });
    }
    for (auto& t : th) t.join();
}

}  // namespace basalt::models::ming
