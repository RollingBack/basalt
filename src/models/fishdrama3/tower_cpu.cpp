// src/models/fishdrama3/tower_cpu.cpp - FP32 host reference of FishOmniAudioDecoder (decode / 1-row prefill).
#include "basalt/models/fishdrama3/tower_cpu.hpp"

#include "basalt/kernels/bf16_bits.hpp"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>

namespace basalt::models::fishdrama3 {
namespace {

using kernels::f32_from_bf16;

constexpr int kRasWindowFrames = 16;
constexpr float kRasTemperature = 1.0f;
constexpr int kRasTopK = 30;
constexpr float kRasTopP = 0.95f;

void zero_centered_rms(const float* x, const uint16_t* w, int n, float eps, float* out) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += (double) x[i] * (double) x[i];
    const float scale = (float) (1.0 / std::sqrt(ss / (double) n + (double) eps));
    for (int i = 0; i < n; ++i) out[i] = x[i] * scale * (1.0f + f32_from_bf16(w[i]));
}

void embed_row(const Bf16Mat& E, int64_t id, float* out) {
    const int64_t V = E.rows, D = E.cols;
    id = std::clamp(id, (int64_t) 0, V - 1);
    const uint16_t* row = E.data + id * D;
    for (int64_t i = 0; i < D; ++i) out[i] = f32_from_bf16(row[i]);
}

void silu_mul(const float* a, const float* b, int n, float* out) {
    for (int i = 0; i < n; ++i) out[i] = (a[i] / (1.0f + std::exp(-a[i]))) * b[i];
}

void interleaved_rope(float* x /*[heads, head_dim]*/, int heads, int head_dim, int rotary_dim, float rope_base,
                      int position) {
    for (int h = 0; h < heads; ++h) {
        float* row = x + (size_t) h * head_dim;
        for (int i = 0; i < rotary_dim; i += 2) {
            const float exp = (float) i;
            const float angle = (float) position * std::pow(rope_base, -exp / (float) rotary_dim);
            const float c = std::cos(angle), s = std::sin(angle);
            const float even = row[i], odd = row[i + 1];
            row[i] = even * c - odd * s;
            row[i + 1] = odd * c + even * s;
        }
    }
}

void softmax_inplace(float* x, int n) {
    float m = x[0];
    for (int i = 1; i < n; ++i) m = std::max(m, x[i]);
    double z = 0;
    for (int i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - m);
        z += x[i];
    }
    const float inv = (float) (1.0 / z);
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

/// Top-k/top-p sample of one index from logits[0..n); closest to the reference's
/// `sample_top_k_top_p` (temperature, stable descending sort, top_p cumulative drop, top_k cap).
bool sample_logits(const float* logits, int n, float temperature, int top_k, float top_p, std::mt19937_64& rng,
                   int& pick, std::string& err) {
    if (n < 1) {
        err = "tower: no sampling candidates";
        return false;
    }
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(logits[i])) {
            err = "tower: non-finite logits";
            return false;
        }
    }
    temperature = std::max(temperature, 1e-5f);
    top_k = std::max(top_k, 1);
    top_p = std::clamp(top_p, 1e-6f, 1.0f);
    std::vector<std::pair<float, int>> v((size_t) n);
    for (int i = 0; i < n; ++i) v[(size_t) i] = {logits[i] / temperature, i};
    std::stable_sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    const float mx = v[0].first;
    std::vector<double> p((size_t) n);
    double z = 0;
    for (int i = 0; i < n; ++i) {
        const double e = std::exp((double) v[(size_t) i].first - (double) mx);
        p[(size_t) i] = e;
        z += e;
    }
    for (int i = 0; i < n; ++i) p[(size_t) i] /= z;
    std::vector<int> kept;
    double cum = 0, kept_sum = 0;
    for (int r = 0; r < n; ++r) {
        cum += p[(size_t) r];
        if (r > 0 && (r >= top_k || cum > (double) top_p)) continue;
        kept.push_back(r);
        kept_sum += p[(size_t) r];
    }
    if (kept.empty()) kept.push_back(0);
    if (kept_sum <= 0) kept_sum = p[(size_t) kept[0]];
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const double target = uni(rng) * kept_sum;
    double acc = 0;
    int chosen = kept.back();
    for (int r : kept) {
        acc += p[(size_t) r];
        if (target < acc) {
            chosen = r;
            break;
        }
    }
    pick = v[(size_t) chosen].second;
    return true;
}

}  // namespace

bool sample_tower_main(const float* logits, int64_t vocab, const AudioGeometry& geo, const SamplingParams& sp,
                       std::mt19937_64& rng, const int64_t* history, int n_history, int64_t& main_id, std::string& err) {
    std::vector<int64_t> candidates;
    if (geo.eos_token >= 0 && geo.eos_token < vocab) candidates.push_back(geo.eos_token);
    for (int64_t id = std::max<int64_t>(geo.semantic_start_token, 0);
         id <= geo.semantic_end_token && id < vocab; ++id)
        candidates.push_back(id);
    if (candidates.empty()) {
        err = "tower: no legal main tokens";
        return false;
    }
    std::vector<float> cand_logits(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i) cand_logits[i] = logits[candidates[i]];
    int pick = 0;
    if (!sample_logits(cand_logits.data(), (int) cand_logits.size(), sp.temperature, sp.top_k, sp.top_p, rng, pick, err))
        return false;
    main_id = candidates[(size_t) pick];
    bool repeated = false;
    if (main_id >= geo.semantic_start_token && main_id <= geo.semantic_end_token) {
        const int begin = std::max(0, n_history - kRasWindowFrames);
        for (int i = begin; i < n_history; ++i)
            if (history && history[i] == main_id) {
                repeated = true;
                break;
            }
    }
    if (repeated) {
        if (!sample_logits(cand_logits.data(), (int) cand_logits.size(), kRasTemperature, kRasTopK, kRasTopP, rng,
                           pick, err))
            return false;
        main_id = candidates[(size_t) pick];
    }
    return true;
}

bool sample_tower_residual(const float* logits, int legal, const SamplingParams& sp, std::mt19937_64& rng, int& code,
                           std::string& err) {
    if (legal < 1) {
        err = "tower: empty residual codebook";
        return false;
    }
    return sample_logits(logits, legal, sp.temperature, sp.top_k, sp.top_p, rng, code, err);
}

struct TowerCpu::Pool {
    int n = 1;
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv, done_cv;
    const std::function<void(int, int)>* job = nullptr;
    int rows = 0, done = 0, gen = 0;
    bool stop = false;

    explicit Pool(int threads) : n(std::max(1, threads)) {
        workers.reserve((size_t) (n - 1));
        for (int i = 1; i < n; ++i) workers.emplace_back([this, i] { worker(i); });
    }

    ~Pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            ++gen;
        }
        cv.notify_all();
        for (auto& t : workers) t.join();
    }

    void worker(int idx) {
        int seen = 0;
        for (;;) {
            const std::function<void(int, int)>* j = nullptr;
            int total = 0;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop || gen != seen; });
                if (stop) return;
                seen = gen;
                j = job;
                total = rows;
            }
            const int r0 = (int) ((int64_t) total * idx / n);
            const int r1 = (int) ((int64_t) total * (idx + 1) / n);
            if (j && r0 < r1) (*j)(r0, r1);
            {
                std::lock_guard<std::mutex> lk(mu);
                ++done;
                if (done == n - 1) done_cv.notify_one();
            }
        }
    }

    void run(int total_rows, const std::function<void(int, int)>& fn) {
        if (n <= 1 || total_rows < 8) {
            fn(0, total_rows);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            job = &fn;
            rows = total_rows;
            done = 0;
            ++gen;
        }
        cv.notify_all();
        const int main_end = total_rows / n;
        if (main_end > 0) fn(0, main_end);
        std::unique_lock<std::mutex> lk(mu);
        done_cv.wait(lk, [&] { return done == n - 1; });
        job = nullptr;
    }
};

TowerCpu::TowerCpu() = default;
TowerCpu::~TowerCpu() = default;

void TowerCpu::set_seed(uint64_t seed) { rng_.seed(seed); }

void TowerCpu::gemv(const Bf16Mat& W, const float* x, float* y) {
    // W [rows, cols]: y[r] = sum_c W[r,c] * x[c]
    const int rows = (int) W.rows;
    const int64_t cols = W.cols;
    const auto work = [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint16_t* row = W.data + (int64_t) r * cols;
            float acc = 0.0f;
            for (int64_t c = 0; c < cols; ++c) acc += f32_from_bf16(row[c]) * x[c];
            y[r] = acc;
        }
    };
    if (pool_) pool_->run(rows, work);
    else work(0, rows);
}

bool TowerCpu::init(const TowerWeights& w, int max_seq_len, std::string& err) {
    if (max_seq_len < 1) {
        err = "tower: max_seq_len < 1";
        return false;
    }
    w_ = &w;
    geo_ = w.geo;
    max_seq_ = max_seq_len;
    rotary_dim_ = (int) std::lround((double) geo_.head_dim * (double) geo_.rotary_percent);
    if (rotary_dim_ <= 0 || (rotary_dim_ & 1)) {
        err = "tower: rotary_dim must be positive even";
        return false;
    }
    const int kv = geo_.n_local_heads * geo_.head_dim;
    auto resize = [&](std::vector<LayerCache>& caches, size_t n) {
        caches.assign(n, {});
        for (auto& c : caches) {
            c.k.assign((size_t) max_seq_ * kv, 0.0f);
            c.v.assign((size_t) max_seq_ * kv, 0.0f);
        }
    };
    resize(shared_cache_, w.shared.size());
    resize(residual_cache_, w.residual.size());
    if (!pool_) {
        const unsigned hw = std::thread::hardware_concurrency();
        pool_ = std::make_unique<Pool>((int) std::min<unsigned>(std::max(1u, hw), 16u));
    }
    return true;
}

bool TowerCpu::attn_ffn(const TowerLayerWeights& L, LayerCache& cache, const float* x_d, int position, float* y_d,
                        std::string& err) {
    const int D = geo_.dim, H = geo_.head_dim, n_h = geo_.n_head, n_kv = geo_.n_local_heads, I = geo_.intermediate_size;
    const int q_w = n_h * H, kv_w = n_kv * H;
    if (position < 0 || position >= max_seq_) {
        err = "tower: position out of range";
        return false;
    }

    std::vector<float> xn(D), qkv(2 * q_w + 2 * kv_w), attn_in(D);
    zero_centered_rms(x_d, L.attn_norm.data, D, geo_.norm_eps, xn.data());
    gemv(L.wqkv, xn.data(), qkv.data());
    float* q = qkv.data();
    float* gate = qkv.data() + q_w;
    float* k = qkv.data() + 2 * q_w;
    float* v = qkv.data() + 2 * q_w + kv_w;

    // q/k zero-centered RMSNorm over head_dim
    for (int h = 0; h < n_h; ++h) zero_centered_rms(q + h * H, L.q_norm.data, H, geo_.norm_eps, q + h * H);
    for (int h = 0; h < n_kv; ++h) zero_centered_rms(k + h * H, L.k_norm.data, H, geo_.norm_eps, k + h * H);
    interleaved_rope(q, n_h, H, rotary_dim_, geo_.rope_base, position);
    interleaved_rope(k, n_kv, H, rotary_dim_, geo_.rope_base, position);

    // write cache row
    std::memcpy(cache.k.data() + (size_t) position * kv_w, k, sizeof(float) * kv_w);
    std::memcpy(cache.v.data() + (size_t) position * kv_w, v, sizeof(float) * kv_w);
    const int end = position + 1;
    const float scale = 1.0f / std::sqrt((float) H);

    // GQA attention for T=1
    std::vector<float> attn_out(q_w);
    const int groups = n_h / n_kv;
    std::vector<float> scores(end);
    for (int h = 0; h < n_h; ++h) {
        const int kv_h = h / groups;
        const float* qh = q + h * H;
        for (int t = 0; t < end; ++t) {
            const float* kh = cache.k.data() + (size_t) t * kv_w + kv_h * H;
            double dot = 0;
            for (int i = 0; i < H; ++i) dot += (double) qh[i] * (double) kh[i];
            scores[t] = (float) (dot * scale);
        }
        softmax_inplace(scores.data(), end);
        float* oh = attn_out.data() + h * H;
        std::fill(oh, oh + H, 0.0f);
        for (int t = 0; t < end; ++t) {
            const float* vh = cache.v.data() + (size_t) t * kv_w + kv_h * H;
            for (int i = 0; i < H; ++i) oh[i] += scores[t] * vh[i];
        }
    }
    for (int i = 0; i < q_w; ++i) attn_out[i] *= 1.0f / (1.0f + std::exp(-gate[i]));   // sigmoid gate
    gemv(L.wo, attn_out.data(), attn_in.data());

    // residual + FFN
    std::vector<float> h(D), fn(D), g(I), u(I), gu(I);
    for (int i = 0; i < D; ++i) h[i] = x_d[i] + attn_in[i];
    zero_centered_rms(h.data(), L.ffn_norm.data, D, geo_.norm_eps, fn.data());
    gemv(L.w1, fn.data(), g.data());
    gemv(L.w3, fn.data(), u.data());
    silu_mul(g.data(), u.data(), I, gu.data());
    gemv(L.w2, gu.data(), y_d);
    for (int i = 0; i < D; ++i) y_d[i] += h[i];
    return true;
}

bool TowerCpu::layer_forward(const TowerLayerWeights& L, LayerCache& cache, const float* hidden_in, int position,
                             int code, bool semantic, const float* shared_extra, float* hidden_out, std::string& err) {
    const int D = geo_.dim, V = geo_.codebook_vocab;
    std::vector<float> e(D, 0.0f), en(D), hn(D), cat(2 * D), mixed(D), mid(D);
    if (semantic) embed_row(L.embed, std::clamp(code, 0, V - 1), e.data());
    // The first shared layer sees the previous frame's unseen codebooks whether or not this frame is semantic.
    if (shared_extra)
        for (int i = 0; i < D; ++i) e[(size_t) i] += shared_extra[i];
    zero_centered_rms(e.data(), L.enorm.data, D, geo_.norm_eps, en.data());
    zero_centered_rms(hidden_in, L.hnorm.data, D, geo_.norm_eps, hn.data());
    std::memcpy(cat.data(), en.data(), sizeof(float) * D);
    std::memcpy(cat.data() + D, hn.data(), sizeof(float) * D);
    gemv(L.eh_proj, cat.data(), mixed.data());
    if (!attn_ffn(L, cache, mixed.data(), position, mid.data(), err)) return false;
    zero_centered_rms(mid.data(), L.final_norm.data, D, geo_.norm_eps, hidden_out);
    return true;
}

bool TowerCpu::prefill_row(const float* hidden_d, int position, const Frame& prev, const Frame& next, std::string& err) {
    if ((int) next.ids.size() != 1 + geo_.num_codebooks) {
        err = "tower: bad frame width";
        return false;
    }
    const bool semantic =
        next.ids[0] >= geo_.semantic_start_token && next.ids[0] <= geo_.semantic_end_token;
    const int c0 = (int) std::clamp(next.ids[1], (int64_t) 0, (int64_t) geo_.codebook_vocab - 1);
    const int D = geo_.dim, V = geo_.codebook_vocab;
    const int vq = geo_.vq_backbone_codebooks;

    std::vector<float> unseen(D, 0.0f);
    if ((int) prev.ids.size() == 1 + geo_.num_codebooks && prev.ids[0] >= geo_.semantic_start_token &&
        prev.ids[0] <= geo_.semantic_end_token) {
        for (int k = 1 + vq; k < geo_.num_codebooks; ++k) {
            const int64_t code = std::clamp(prev.ids[1 + k], (int64_t) 0, (int64_t) V - 1);
            const int64_t row = (int64_t) k * V + code;
            const uint16_t* src = w_->codebook_embeddings.data + row * D;
            for (int i = 0; i < D; ++i) unseen[(size_t) i] += f32_from_bf16(src[i]);
        }
    }

    std::vector<float> h(hidden_d, hidden_d + D), out(D);
    for (size_t i = 0; i < w_->shared.size(); ++i) {
        if (!layer_forward(w_->shared[i], shared_cache_[i], h.data(), position, c0, semantic,
                           i == 0 ? unseen.data() : nullptr, out.data(), err))
            return false;
        h.swap(out);
    }
    for (int j = 0; j < geo_.codebook_layers; ++j) {
        const int code = (int) std::clamp(next.ids[1 + j], (int64_t) 0, (int64_t) V - 1);
        if (!layer_forward(w_->residual[j], residual_cache_[j], h.data(), position, code, semantic, nullptr, out.data(),
                           err))
            return false;
        h.swap(out);
    }
    return true;
}

bool TowerCpu::decode_step(const float* logits, int64_t vocab, const float* hidden_d, int position, const Frame& prev,
                           const SamplingParams& sampling, const int64_t* history, int n_history, Frame& out,
                           std::string& err) {
    if (!w_) {
        err = "tower: not init";
        return false;
    }
    int64_t main_id = 0;
    if (!sample_tower_main(logits, vocab, geo_, sampling, rng_, history, n_history, main_id, err)) return false;

    out.ids.assign((size_t) (1 + geo_.num_codebooks), 0);
    out.ids[0] = main_id;
    const bool semantic = main_id >= geo_.semantic_start_token && main_id <= geo_.semantic_end_token;
    const int c0 =
        semantic ? (int) std::clamp(main_id - geo_.semantic_start_token, (int64_t) 0, (int64_t) geo_.codebook_vocab - 1)
                 : 0;
    out.ids[1] = c0;

    const int D = geo_.dim, V = geo_.codebook_vocab, vq = geo_.vq_backbone_codebooks;
    std::vector<float> unseen(D, 0.0f);
    if ((int) prev.ids.size() == 1 + geo_.num_codebooks && prev.ids[0] >= geo_.semantic_start_token &&
        prev.ids[0] <= geo_.semantic_end_token) {
        for (int k = 1 + vq; k < geo_.num_codebooks; ++k) {
            const int64_t code = std::clamp(prev.ids[1 + k], (int64_t) 0, (int64_t) V - 1);
            const uint16_t* src = w_->codebook_embeddings.data + ((int64_t) k * V + code) * D;
            for (int i = 0; i < D; ++i) unseen[(size_t) i] += f32_from_bf16(src[i]);
        }
    }

    std::vector<float> h(hidden_d, hidden_d + D), tmp(D), head_logits(V);
    for (size_t i = 0; i < w_->shared.size(); ++i) {
        if (!layer_forward(w_->shared[i], shared_cache_[i], h.data(), position, c0, semantic,
                           i == 0 ? unseen.data() : nullptr, tmp.data(), err))
            return false;
        h.swap(tmp);
    }
    int prev_code = c0;
    for (int j = 0; j < geo_.codebook_layers; ++j) {
        if (!layer_forward(w_->residual[j], residual_cache_[j], h.data(), position, prev_code, semantic, nullptr,
                           tmp.data(), err))
            return false;
        h.swap(tmp);
        gemv(w_->heads[(size_t) j], h.data(), head_logits.data());
        const int legal = std::min(geo_.residual_codebook, V);
        int code_pick = 0;
        if (!sample_tower_residual(head_logits.data(), legal, sampling, rng_, code_pick, err)) return false;
        out.ids[2 + j] = code_pick;
        prev_code = code_pick;
    }
    return true;
}

}  // namespace basalt::models::fishdrama3
