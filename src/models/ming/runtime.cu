// src/models/ming/runtime.cu - Ming-3.0-tts-0.5B inference on CUDA: Qwen2 backbone, flow-matching DiT head,
// AudioVAE encoder/decoder, and the CAM++ speaker encoder.
#include "runtime.hpp"

#include "frontend.hpp"
#include "pack.hpp"

#include "basalt/core/resample.hpp"
#include "basalt/platform/memory.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "kernels.cuh"
#include "lingv3_kernels.cuh"
#include "lingv3_kda_cpu.cuh"

namespace basalt::models::ming {

inline void flow_schedule(bool tiny_fp32, float* ts, float* dt) {
    const float raw[11] = {0, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32};
    for (int i = 0; i <= kFlowSteps; ++i) {
        const float t = raw[i] / 32.0f;
        const float sway = t - (cosf(0.5f * 3.14159265358979323846f * t) - 1.0f + t);
        ts[i] = tiny_fp32 ? sway : host_bf16_round(sway);
    }
    for (int i = 0; i < kFlowSteps; ++i)
        dt[i] = tiny_fp32 ? (ts[i + 1] - ts[i]) : host_bf16_round(ts[i + 1] - ts[i]);
}

struct Runtime::Impl {
    std::string err_probe;
    bool loaded = false;
    Pack pack;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    uint8_t* base = nullptr;
    float* weights = nullptr;
    size_t base_bytes = 0;
    size_t arena_bytes = 0;
    std::unordered_map<std::string, TensorF> ts;
    std::unordered_map<const float*, const void*> bf16_weights;
    Buf bf_x, bf_y, kda_etab_dev;
    std::vector<float> kda_etab_host;

    QwenModelW llm;
    LingModelW ling;
    AudioVaeW vae;
    FlowW flow;
    AggregatorW agg;
    const float *spk_head_w = nullptr, *spk_head_b = nullptr;
    const float *stop_w = nullptr, *stop_b = nullptr;
    const float* spk_embed[15] = {};
    bool has_campplus = false;
    std::vector<float> window_host;

    ~Impl() {
        DevicePool::get();  // keep the pool alive until after the device buffers are released
        if (weights) cudaFree(weights);
        if (base) cudaFree(base);
        if (blas) cublasDestroy(blas);
        if (stream) cudaStreamDestroy(stream);
    }

    bool init(std::string& err) {
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) { err = "ming: cannot create cuBLAS handle"; return false; }
        if (cudaStreamCreate(&stream) != cudaSuccess) { err = "ming: cannot create CUDA stream"; return false; }
        cublasSetStream(blas, stream);
        return true;
    }

    bool load_pack(const std::string& path, std::string& err) {
        if (!pack.open(path, err)) return false;
        const uint64_t host_bytes = pack.gguf.size();
        if (host_bytes == 0) { err = "ming: empty gguf section"; return false; }
        base_bytes = host_bytes;
        CK(cudaMalloc((void**) &base, (size_t) base_bytes));
        constexpr uint64_t kChunk = 64ull << 20;
        const size_t stage_bytes = (size_t) std::min<uint64_t>(kChunk, host_bytes) + 4096;
        uint8_t* raw[2] = {nullptr, nullptr};
        uint8_t* stage[2] = {nullptr, nullptr};
        cudaEvent_t ev[2] = {nullptr, nullptr};
        for (int i = 0; i < 2; ++i) {
            if (cudaHostAlloc((void**) &raw[i], stage_bytes, cudaHostAllocPortable) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming) != cudaSuccess) {
                err = "ming: cannot allocate load staging";
                for (int j = 0; j < 2; ++j) {
                    if (ev[j]) cudaEventDestroy(ev[j]);
                    if (raw[j]) cudaFreeHost(raw[j]);
                }
                return false;
            }
            stage[i] = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(raw[i]) + 4095) & ~(uintptr_t) 4095);
        }
        bool ok = true;
        uint64_t done = 0;
        for (int idx = 0; ok && done < host_bytes; ++idx) {
            const int slot = idx & 1;
            const uint64_t len = std::min<uint64_t>(kChunk, host_bytes - done);
            if (idx >= 2) {
                const cudaError_t e = cudaEventSynchronize(ev[slot]);
                if (e != cudaSuccess) { err = std::string("ming: staging sync: ") + cudaGetErrorString(e); ok = false; break; }
            }
            if (!core::read_range_at(pack.gguf, done, stage[slot], len, err)) { ok = false; break; }
            const cudaError_t ce = cudaMemcpyAsync(base + done, stage[slot], (size_t) len, cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) { err = std::string("ming: load copy: ") + cudaGetErrorString(ce); ok = false; break; }
            const cudaError_t re = cudaEventRecord(ev[slot], stream);
            if (re != cudaSuccess) { err = std::string("ming: staging event: ") + cudaGetErrorString(re); ok = false; break; }
            done += len;
        }
        const cudaError_t se = cudaStreamSynchronize(stream);
        if (ok && se != cudaSuccess) { err = std::string("ming: load sync: ") + cudaGetErrorString(se); ok = false; }
        for (int i = 0; i < 2; ++i) {
            if (ev[i]) cudaEventDestroy(ev[i]);
            if (raw[i]) cudaFreeHost(raw[i]);
        }
        if (!ok) return false;

        // One F32 arena for every tensor: BF16 tensors widened with an exact left shift, F32 copied.
        size_t total = 0;
        for (const auto& t : pack.tensors) {
            size_t numel = 1;
            for (int64_t d : t.shape) numel *= (size_t) d;
            total = (total + 255) & ~(size_t) 255;
            total += numel * 4;
        }
        arena_bytes = total;
        CK(cudaMalloc((void**) &weights, arena_bytes));
        size_t at = 0;
        for (const auto& t : pack.tensors) {
            size_t numel = 1;
            for (int64_t d : t.shape) numel *= (size_t) d;
            at = (at + 255) & ~(size_t) 255;
            float* dst = weights + at / 4;
            at += numel * 4;
            TensorF tf;
            tf.p = dst;
            tf.shape = t.shape;
            if (t.type == "BF16") {
                if (numel) k_bf16_to_f32<<<(unsigned) std::min<size_t>((numel + 255) / 256, 65535), 256, 0, stream>>>(
                    reinterpret_cast<const uint16_t*>(base + t.offset), dst, numel);
                if (pack.tiny()) bf16_weights.emplace(dst, base + t.offset);
            } else if (t.type == "F32") {
                cudaMemcpyAsync(dst, base + t.offset, numel * 4, cudaMemcpyDeviceToDevice, stream);
            } else {
                err = "ming: tensor " + t.name + " has type " + t.type;
                return false;
            }
            ts.emplace(t.name, std::move(tf));
        }
        CK(cudaStreamSynchronize(stream));
        if (!pack.tiny()) {
            cudaFree(base);
            base = nullptr;
        }
        if (pack.has_campplus) has_campplus = bind_campplus(err);
        if (!bind_weights(err)) return false;
        return true;
    }

    const float* f32(const std::string& name, std::initializer_list<int64_t> shape, std::string& err) const {
        const auto it = ts.find(name);
        if (it == ts.end()) { err = "ming: missing tensor " + name; return nullptr; }
        const auto& sh = it->second.shape;
        if (sh.size() != shape.size()) { err = "ming: " + name + " rank mismatch"; return nullptr; }
        int i = 0;
        for (int64_t d : shape) {
            if (sh[(size_t) i++] != d) { err = "ming: " + name + " shape mismatch"; return nullptr; }
        }
        return it->second.p;
    }

    bool bind_qwen(QwenModelW& m, const std::string& prefix, int n_layers, int H, int FF, int NH, int NKV, int HD,
                   float eps, float theta, int window, bool with_embed, std::string& err) {
        m.n_layers = n_layers; m.H = H; m.FF = FF; m.NH = NH; m.NKV = NKV; m.HD = HD;
        m.eps = eps; m.theta = theta; m.window = window;
        m.layers.clear();
        m.layers.reserve((size_t) n_layers);
        m.final_norm = f32(prefix + ".norm.weight", {H}, err);
        if (!err.empty()) return false;
        if (with_embed) {
            const auto it = ts.find(prefix + ".embed_tokens.weight");
            if (it == ts.end()) { err = "ming: missing " + prefix + ".embed_tokens.weight"; return false; }
            m.embed = it->second.p;
        }
        for (int l = 0; l < n_layers; ++l) {
            const std::string p = prefix + ".layers." + std::to_string(l) + ".";
            QwenLayerW w{};
            w.attn_norm = f32(p + "input_layernorm.weight", {H}, err);
            w.q_w = f32(p + "self_attn.q_proj.weight", {(int64_t) NH * HD, H}, err);
            w.q_b = f32(p + "self_attn.q_proj.bias", {(int64_t) NH * HD}, err);
            w.k_w = f32(p + "self_attn.k_proj.weight", {(int64_t) NKV * HD, H}, err);
            w.k_b = f32(p + "self_attn.k_proj.bias", {(int64_t) NKV * HD}, err);
            w.v_w = f32(p + "self_attn.v_proj.weight", {(int64_t) NKV * HD, H}, err);
            w.v_b = f32(p + "self_attn.v_proj.bias", {(int64_t) NKV * HD}, err);
            w.o_w = f32(p + "self_attn.o_proj.weight", {H, (int64_t) NH * HD}, err);
            w.ffn_norm = f32(p + "post_attention_layernorm.weight", {H}, err);
            w.gate_w = f32(p + "mlp.gate_proj.weight", {FF, H}, err);
            w.up_w = f32(p + "mlp.up_proj.weight", {FF, H}, err);
            w.down_w = f32(p + "mlp.down_proj.weight", {H, FF}, err);
            if (!err.empty()) return false;
            m.layers.push_back(w);
        }
        return true;
    }

    bool bind_dit(DitStackW& d, const std::string& prefix, int depth, int H, int FF, int NH, int HD, int out_dim,
                  float eps, std::string& err) {
        d.depth = depth; d.H = H; d.FF = FF; d.NH = NH; d.HD = HD; d.out_dim = out_dim; d.eps = eps;
        d.blocks.clear();
        d.final_norm = f32(prefix + ".final_layer.norm_final.weight", {H}, err);
        d.final_w = f32(prefix + ".final_layer.linear.weight", {out_dim, H}, err);
        d.final_b = f32(prefix + ".final_layer.linear.bias", {out_dim}, err);
        if (!err.empty()) return false;
        for (int i = 0; i < depth; ++i) {
            const std::string p = prefix + ".blocks." + std::to_string(i) + ".";
            DitBlockW b{};
            b.norm1 = f32(p + "norm1.weight", {H}, err);
            b.q_w = f32(p + "attn.to_q.weight", {H, H}, err);
            b.q_b = f32(p + "attn.to_q.bias", {H}, err);
            b.k_w = f32(p + "attn.to_k.weight", {H, H}, err);
            b.k_b = f32(p + "attn.to_k.bias", {H}, err);
            b.v_w = f32(p + "attn.to_v.weight", {H, H}, err);
            b.v_b = f32(p + "attn.to_v.bias", {H}, err);
            b.o_w = f32(p + "attn.to_out.0.weight", {H, H}, err);
            b.o_b = f32(p + "attn.to_out.0.bias", {H}, err);
            b.norm2 = f32(p + "norm2.weight", {H}, err);
            b.ff1_w = f32(p + "mlp.ff.0.0.weight", {FF, H}, err);
            b.ff1_b = f32(p + "mlp.ff.0.0.bias", {FF}, err);
            b.ff2_w = f32(p + "mlp.ff.2.weight", {H, FF}, err);
            b.ff2_b = f32(p + "mlp.ff.2.bias", {H}, err);
            if (!err.empty()) return false;
            d.blocks.push_back(b);
        }
        return true;
    }

    bool bind_lingv3(std::string& err);
    bool lingv3_forward(const float* input, int T, int start_pos, LingState& st, float* out, std::string& err);
    bool lingv3_encode_prompt_latent(const float* pcm, int samples, int rate, uint64_t seed, float* out_latents,
                                     int& n_patch, std::string& err);
    bool lingv3_synth_fragment(const SynthParams& p, bool include_lang, const TextEncode& encode, SynthOutput& out,
                               const StopPoll& stop, std::string& err);
    bool synthesize_lingv3(const SynthParams& p, const TextEncode& encode, SynthOutput& out, const StopPoll& stop,
                           std::string& err);

    bool bind_weights(std::string& err) {
        const int H = pack.hidden, FF = pack.ff;
        if (pack.audio_hidden != kHidden || pack.audio_heads != kHeads || pack.audio_kv != kKv ||
            pack.audio_head_dim != kHd || pack.latent_dim != kLatentDim || pack.patch_size != kPatch ||
            pack.hop != kHop || pack.sample_rate != kSampleRate ||
            (!pack.tiny() && (pack.hidden != kHidden || pack.n_heads != kHeads || pack.n_kv != kKv ||
                              pack.head_dim != kHd))) {
            err = pack.tiny() ? "ming: pack geometry is not Ming-3.0-tts-tiny"
                              : "ming: pack geometry is not Ming-3.0-tts-0.5B";
            return false;
        }
        if (pack.tiny()) {
            if (!bind_lingv3(err)) return false;
        } else if (!bind_qwen(llm, "model.model", pack.n_layers, H, FF, pack.n_heads, pack.n_kv, pack.head_dim,
                              pack.eps, pack.rope_theta, 0, true, err)) return false;
        if (!bind_qwen(vae.enc, "audio.encoder.encoder", pack.audio_layers, pack.audio_hidden, pack.audio_ff,
                       pack.audio_heads, pack.audio_kv, pack.audio_head_dim, pack.audio_eps, pack.audio_rope_theta,
                       pack.audio_window, false, err)) return false;
        if (!bind_qwen(vae.enc_agg, "audio.encoder.aggregator", 4, pack.audio_hidden, pack.audio_ff,
                       pack.audio_heads, pack.audio_kv, pack.audio_head_dim, pack.audio_eps, pack.audio_rope_theta,
                       pack.audio_window, false, err)) return false;
        if (!bind_qwen(vae.dec, "audio.decoder.decoder", pack.audio_layers, pack.audio_hidden, pack.audio_ff,
                       pack.audio_heads, pack.audio_kv, pack.audio_head_dim, pack.audio_eps, pack.audio_rope_theta,
                       pack.audio_window, false, err)) return false;
        vae.enc_fc1_w = f32("audio.encoder.fc1.weight", {pack.audio_hidden, 882}, err);
        vae.enc_fc2_w = f32("audio.encoder.fc2.weight", {pack.audio_hidden, pack.audio_hidden}, err);
        vae.enc_fc2_b = f32("audio.encoder.fc2.bias", {pack.audio_hidden}, err);
        vae.enc_fc3_w = f32("audio.encoder.fc3.weight", {128, pack.audio_hidden}, err);
        vae.enc_fc3_b = f32("audio.encoder.fc3.bias", {128}, err);
        vae.enc_cls = f32("audio.encoder.cls_embed", {1, 1, pack.audio_hidden}, err);
        vae.dec_fc1_w = f32("audio.decoder.fc1.weight", {pack.audio_hidden, pack.latent_dim}, err);
        vae.dec_fc1_b = f32("audio.decoder.fc1.bias", {pack.audio_hidden}, err);
        vae.dec_head_w = f32("audio.decoder.head.out.weight", {pack.spec_dim, pack.audio_hidden}, err);
        vae.dec_head_b = f32("audio.decoder.head.out.bias", {pack.spec_dim}, err);
        const float* win = f32("audio.decoder.head.istft.window", {pack.n_fft}, err);
        if (!err.empty()) return false;
        vae.window.resize((size_t) pack.n_fft);
        CK(cudaMemcpy(vae.window.data(), win, (size_t) pack.n_fft * 4, cudaMemcpyDeviceToHost));

        spk_head_w = f32("spk_head.weight", {H, pack.speaker_dim}, err);
        spk_head_b = f32("spk_head.bias", {H}, err);
        stop_w = f32("stop_head.weight", {2, H}, err);
        stop_b = f32("stop_head.bias", {2}, err);
        if (!err.empty()) return false;

        const int fh = pack.flow_hidden;
        if (!bind_dit(flow.dit, "flowloss.cfm.model", pack.flow_depth, pack.flow_hidden, pack.flow_ff,
                      pack.flow_heads, pack.flow_hidden / pack.flow_heads, 64, 1e-6f, err)) return false;
        flow.t0_w = f32("flowloss.cfm.model.t_embedder.time_mlp.0.weight", {fh, 256}, err);
        flow.t0_b = f32("flowloss.cfm.model.t_embedder.time_mlp.0.bias", {fh}, err);
        flow.t2_w = f32("flowloss.cfm.model.t_embedder.time_mlp.2.weight", {fh, fh}, err);
        flow.t2_b = f32("flowloss.cfm.model.t_embedder.time_mlp.2.bias", {fh}, err);
        flow.x_w = f32("flowloss.cfm.model.x_embedder.weight", {fh, 64}, err);
        flow.x_b = f32("flowloss.cfm.model.x_embedder.bias", {fh}, err);
        flow.c_w = f32("flowloss.cfm.model.c_embedder.cond_embedder.weight", {fh, H}, err);
        flow.c_b = f32("flowloss.cfm.model.c_embedder.cond_embedder.bias", {fh}, err);
        if (!err.empty()) return false;

        if (!bind_dit(agg.dit, "linear_proj_audio", pack.agg_depth, pack.agg_hidden, pack.agg_ff, pack.agg_heads,
                      pack.agg_hidden / pack.agg_heads, H, 1e-6f, err)) return false;
        agg.word = f32("linear_proj_audio.word_embedder.weight", {1, pack.agg_hidden}, err);
        agg.x_w = f32("linear_proj_audio.x_embedder.weight", {pack.agg_hidden, 64}, err);
        agg.x_b = f32("linear_proj_audio.x_embedder.bias", {pack.agg_hidden}, err);
        if (!err.empty()) return false;
        return true;
    }

    bool bind_campplus(std::string& err) {
        // Bound lazily by the speaker encoder; the tensors stay in the F32 arena.
        (void) err;
        return true;
    }

    bool linear_bf16(const float* x, int M, int K, const float* w, int N, float* y, std::string& err) {
        const auto it = bf16_weights.find(w);
        if (it == bf16_weights.end()) {
            if (!linear_f32(x, M, K, w, N, nullptr, y, err)) return false;
            k_ling_bf16_round_inplace_f32<<<(unsigned) std::min<size_t>(((size_t) M * N + 255) / 256, 65535), 256, 0,
                                            stream>>>(y, (size_t) M * N);
            return true;
        }
        const size_t xn = (size_t) M * K, yn = (size_t) M * N;
        if (!bf_x.ensure(xn * 2, err) || !bf_y.ensure(yn * 2, err)) return false;
        k_f32_to_bf16<<<(unsigned) std::min<size_t>((xn + 255) / 256, 65535), 256, 0, stream>>>(x, bf_x.u16(), xn);
        const float alpha = 1.f, beta = 0.f;
        CB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, it->second, CUDA_R_16BF, K, bf_x.p,
                        CUDA_R_16BF, K, &beta, bf_y.p, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        k_bf16_to_f32<<<(unsigned) std::min<size_t>((yn + 255) / 256, 65535), 256, 0, stream>>>(bf_y.u16(), y, yn);
        return true;
    }

    bool linear_f32(const float* x, int M, int K, const float* w, int N, const float* bias, float* y,
                    std::string& err) {
        const float alpha = 1.f, beta = 0.f;
        CB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, w, CUDA_R_32F, K, x, CUDA_R_32F, K, &beta,
                        y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        if (bias) {
            dim3 grid((unsigned) std::max(1, (N + 255) / 256), (unsigned) M);
            k_add_bias_f32<<<grid, 256, 0, stream>>>(y, bias, M, N);
        }
        return true;
    }

    bool qwen_forward(const QwenModelW& m, const float* input, int rows, int start_pos, float* kc, float* vc,
                      int max_seq, float* out, std::string& err) {
        LayerScratch sc;
        if (!sc.ensure(rows, m.H, m.FF, err)) return false;
        const int qdim = m.NH * m.HD, kvdim = m.NKV * m.HD;
        CK(cudaMemcpyAsync(sc.cur.p, input, (size_t) rows * m.H * 4, cudaMemcpyDeviceToDevice, stream));
        for (int l = 0; l < m.n_layers; ++l) {
            const QwenLayerW& w = m.layers[(size_t) l];
            k_rmsnorm_rows_f32<<<(unsigned) rows, 256, 0, stream>>>(sc.cur.f(), w.attn_norm, sc.norm.f(), rows, m.H,
                                                                    m.eps);
            if (!linear_f32(sc.norm.f(), rows, m.H, w.q_w, qdim, w.q_b, sc.q.f(), err)) return false;
            if (!linear_f32(sc.norm.f(), rows, m.H, w.k_w, kvdim, w.k_b, sc.k.f(), err)) return false;
            if (!linear_f32(sc.norm.f(), rows, m.H, w.v_w, kvdim, w.v_b, sc.v.f(), err)) return false;
            k_rope_neox_f32<<<(unsigned) (rows * m.NH), 32, 0, stream>>>(sc.q.f(), rows, m.NH, m.HD, start_pos,
                                                                         m.theta);
            k_rope_neox_f32<<<(unsigned) (rows * m.NKV), 32, 0, stream>>>(sc.k.f(), rows, m.NKV, m.HD, start_pos,
                                                                          m.theta);
            float* kl = kc + (size_t) l * max_seq * kvdim;
            float* vl = vc + (size_t) l * max_seq * kvdim;
            k_store_kv_f32<<<dim3((unsigned) ((kvdim + 255) / 256), (unsigned) rows), 256, 0, stream>>>(
                sc.k.f(), sc.v.f(), kl, vl, rows, start_pos, kvdim);
            int maxkeys = start_pos + rows;
            if (m.window > 0 && maxkeys > m.window) maxkeys = m.window;
            if (maxkeys < 1) maxkeys = 1;
            const size_t smem = (size_t) maxkeys * sizeof(float);
            dim3 ag((unsigned) m.NH, (unsigned) rows);
            k_attn_causal_f32<<<ag, 128, smem, stream>>>(sc.q.f(), kl, vl, sc.attn.f(), rows, start_pos, m.NH, m.NKV,
                                                         m.HD, 1.0f / sqrtf((float) m.HD), m.window);
            if (!linear_f32(sc.attn.f(), rows, qdim, w.o_w, m.H, nullptr, sc.norm.f(), err)) return false;
            k_add_f32<<<(unsigned) std::min<uint64_t>(((uint64_t) rows * m.H + 255) / 256, 65535), 256, 0, stream>>>(
                sc.cur.f(), sc.norm.f(), (size_t) rows * m.H);
            k_rmsnorm_rows_f32<<<(unsigned) rows, 256, 0, stream>>>(sc.cur.f(), w.ffn_norm, sc.norm.f(), rows, m.H,
                                                                    m.eps);
            if (!linear_f32(sc.norm.f(), rows, m.H, w.gate_w, m.FF, nullptr, sc.gate.f(), err)) return false;
            if (!linear_f32(sc.norm.f(), rows, m.H, w.up_w, m.FF, nullptr, sc.up.f(), err)) return false;
            k_swiglu_f32<<<(unsigned) std::min<uint64_t>(((uint64_t) rows * m.FF + 255) / 256, 65535), 256, 0,
                           stream>>>(sc.gate.f(), sc.up.f(), (size_t) rows * m.FF);
            if (!linear_f32(sc.gate.f(), rows, m.FF, w.down_w, m.H, nullptr, sc.down.f(), err)) return false;
            k_add_f32<<<(unsigned) std::min<uint64_t>(((uint64_t) rows * m.H + 255) / 256, 65535), 256, 0, stream>>>(
                sc.cur.f(), sc.down.f(), (size_t) rows * m.H);
        }
        k_rmsnorm_rows_f32<<<(unsigned) rows, 256, 0, stream>>>(sc.cur.f(), m.final_norm, out, rows, m.H, m.eps);
        return true;
    }

    // x_in [rows, H] -> out [rows, out_dim] through `depth` DiT blocks (full attention, interleaved rope).
    bool dit_forward(const DitStackW& d, const float* x_in, int B, int S, float* out, std::string& err,
                     bool bf16 = false) {
        const int rows = B * S;
        DitBufs bf;
        if (!bf.ensure(rows, d.H, d.FF, d.out_dim, err)) return false;
        auto rb = [&](float* p, size_t n) {
            if (bf16)
                k_ling_bf16_round_inplace_f32<<<(unsigned) std::min<size_t>((n + 255) / 256, 65535), 256, 0,
                                                stream>>>(p, n);
        };
        CK(cudaMemcpyAsync(bf.cur.p, x_in, (size_t) rows * d.H * 4, cudaMemcpyDeviceToDevice, stream));
        rb(bf.cur.f(), (size_t) rows * d.H);
        const size_t smem = (size_t) std::max(1, S) * sizeof(float);
        for (int l = 0; l < d.depth; ++l) {
            const DitBlockW& w = d.blocks[(size_t) l];
            k_rmsnorm_rows_f32<<<(unsigned) rows, 256, 0, stream>>>(bf.cur.f(), w.norm1, bf.norm.f(), rows, d.H, d.eps);
            rb(bf.norm.f(), (size_t) rows * d.H);
            if (!linear_f32(bf.norm.f(), rows, d.H, w.q_w, d.H, w.q_b, bf.q.f(), err)) return false;
            if (!linear_f32(bf.norm.f(), rows, d.H, w.k_w, d.H, w.k_b, bf.k.f(), err)) return false;
            if (!linear_f32(bf.norm.f(), rows, d.H, w.v_w, d.H, w.v_b, bf.v.f(), err)) return false;
            rb(bf.q.f(), (size_t) rows * d.H);
            rb(bf.k.f(), (size_t) rows * d.H);
            rb(bf.v.f(), (size_t) rows * d.H);
            k_rope_interleaved_f32<<<(unsigned) (rows * d.NH), 32, 0, stream>>>(bf.q.f(), rows, d.NH, d.HD, S);
            k_rope_interleaved_f32<<<(unsigned) (rows * d.NH), 32, 0, stream>>>(bf.k.f(), rows, d.NH, d.HD, S);
            dim3 ag((unsigned) (B * d.NH), (unsigned) S);
            k_attn_full_f32<<<ag, 64, smem, stream>>>(bf.q.f(), bf.k.f(), bf.v.f(), bf.attn.f(), B, S, d.NH, d.HD);
            rb(bf.attn.f(), (size_t) rows * d.H);
            if (!linear_f32(bf.attn.f(), rows, d.H, w.o_w, d.H, w.o_b, bf.norm.f(), err)) return false;
            rb(bf.norm.f(), (size_t) rows * d.H);
            k_add_f32<<<(unsigned) std::min<uint64_t>(((uint64_t) rows * d.H + 255) / 256, 65535), 256, 0, stream>>>(
                bf.cur.f(), bf.norm.f(), (size_t) rows * d.H);
            rb(bf.cur.f(), (size_t) rows * d.H);
            k_rmsnorm_rows_f32<<<(unsigned) rows, 256, 0, stream>>>(bf.cur.f(), w.norm2, bf.norm.f(), rows, d.H, d.eps);
            rb(bf.norm.f(), (size_t) rows * d.H);
            if (!linear_f32(bf.norm.f(), rows, d.H, w.ff1_w, d.FF, w.ff1_b, bf.gate.f(), err)) return false;
            rb(bf.gate.f(), (size_t) rows * d.FF);
            k_gelu_tanh_f32<<<(unsigned) std::min<uint64_t>(((uint64_t) rows * d.FF + 255) / 256, 65535), 256, 0,
                              stream>>>(bf.gate.f(), (size_t) rows * d.FF);
            rb(bf.gate.f(), (size_t) rows * d.FF);
            if (!linear_f32(bf.gate.f(), rows, d.FF, w.ff2_w, d.H, w.ff2_b, bf.norm.f(), err)) return false;
            rb(bf.norm.f(), (size_t) rows * d.H);
            k_add_f32<<<(unsigned) std::min<uint64_t>(((uint64_t) rows * d.H + 255) / 256, 65535), 256, 0, stream>>>(
                bf.cur.f(), bf.norm.f(), (size_t) rows * d.H);
            rb(bf.cur.f(), (size_t) rows * d.H);
        }
        k_rmsnorm_rows_f32<<<(unsigned) rows, 256, 0, stream>>>(bf.cur.f(), d.final_norm, bf.norm.f(), rows, d.H, d.eps);
        rb(bf.norm.f(), (size_t) rows * d.H);
        if (!linear_f32(bf.norm.f(), rows, d.H, d.final_w, d.out_dim, d.final_b, out, err)) return false;
        rb(out, (size_t) rows * d.out_dim);
        return true;
    }

    bool aggregator_forward(const float* latents_dev, int P, float* out_dev, std::string& err) {
        const int ah = agg.dit.H, ad = agg.dit.out_dim;
        Buf xe, cls, x, raw;
        if (!xe.ensure((size_t) P * ah * 4, err) || !cls.ensure((size_t) ah * 4, err) ||
            !x.ensure((size_t) P * 2 * ah * 4, err) || !raw.ensure((size_t) P * 2 * ad * 4, err)) return false;
        if (!linear_f32(latents_dev, P, 64, agg.x_w, ah, agg.x_b, xe.f(), err)) return false;
        CK(cudaMemcpyAsync(cls.p, agg.word, (size_t) ah * 4, cudaMemcpyDeviceToDevice, stream));
        k_pack_agg_input<<<(unsigned) (((size_t) P * 2 * ah + 255) / 256), 256, 0, stream>>>(cls.f(), xe.f(), x.f(),
                                                                                              P, ah);
        if (!dit_forward(agg.dit, x.f(), P, 2, raw.f(), err, pack.tiny())) return false;
        k_extract_even_rows<<<(unsigned) (((size_t) P * ad + 255) / 256), 256, 0, stream>>>(raw.f(), out_dev, P, ad);
        return true;
    }

    bool flow_time_embed(float* t_emb_all, const float* ts, std::string& err) {
        const int fh = flow.dit.H;
        std::vector<float> sin_emb((size_t) kFlowSteps * 256);
        const double log_base = std::log(10000.0) / 127.0;
        for (int s = 0; s < kFlowSteps; ++s) {
            for (int j = 0; j < 128; ++j) {
                const double e = 1000.0 * (double) ts[s] * std::exp(-(double) j * log_base);
                sin_emb[(size_t) s * 256 + j] = host_bf16_round((float) std::sin(e));
                sin_emb[(size_t) s * 256 + 128 + j] = host_bf16_round((float) std::cos(e));
            }
        }
        Buf sin_dev, h;
        if (!sin_dev.ensure(sin_emb.size() * 4, err) || !h.ensure((size_t) kFlowSteps * fh * 4, err)) return false;
        CK(cudaMemcpyAsync(sin_dev.p, sin_emb.data(), sin_emb.size() * 4, cudaMemcpyHostToDevice, stream));
        if (!linear_f32(sin_dev.f(), kFlowSteps, 256, flow.t0_w, fh, flow.t0_b, h.f(), err)) return false;
        k_silu_f32<<<(unsigned) (((size_t) kFlowSteps * fh + 255) / 256), 256, 0, stream>>>(h.f(),
                                                                                           (size_t) kFlowSteps * fh);
        if (!linear_f32(h.f(), kFlowSteps, fh, flow.t2_w, fh, flow.t2_b, t_emb_all, err)) return false;
        return true;
    }

    bool flow_sample(const float* z_diff, const float* history, const float* noise, float* out_latent,
                     std::string& err) {
        const int latent = pack.latent_dim, cond = pack.hidden, fh = flow.dit.H;
        FlowBufs fb;
        if (!fb.ensure(fh, pack.flow_ff, cond, latent, err)) return false;
        float ts[11], dt[10];
        flow_schedule(pack.tiny(), ts, dt);
        if (!flow_time_embed(fb.t_emb_all.f(), ts, err)) return false;
        CK(cudaMemcpyAsync(fb.y_state.p, noise, (size_t) latent * 4, cudaMemcpyDeviceToDevice, stream));
        // c2 = [z_diff; zeros]
        CK(cudaMemcpyAsync(fb.c2.f(), z_diff, (size_t) cond * 4, cudaMemcpyDeviceToDevice, stream));
        k_set_zero_f32<<<1, 256, 0, stream>>>(fb.c2.f() + cond, (size_t) cond);
        for (int s = 0; s < kFlowSteps; ++s) {
            if (!linear_f32(fb.c2.f(), 2, cond, flow.c_w, fh, flow.c_b, fb.c_emb.f(), err)) return false;
            // history duplicated into two rows, y_state duplicated into two rows
            CK(cudaMemcpyAsync(fb.h2.f(), history, (size_t) latent * 4, cudaMemcpyDeviceToDevice, stream));
            CK(cudaMemcpyAsync(fb.h2.f() + latent, history, (size_t) latent * 4, cudaMemcpyDeviceToDevice, stream));
            CK(cudaMemcpyAsync(fb.y2.f(), fb.y_state.f(), (size_t) latent * 4, cudaMemcpyDeviceToDevice, stream));
            CK(cudaMemcpyAsync(fb.y2.f() + latent, fb.y_state.f(), (size_t) latent * 4, cudaMemcpyDeviceToDevice,
                               stream));
            if (!linear_f32(fb.h2.f(), 2, latent, flow.x_w, fh, flow.x_b, fb.x_hist.f(), err)) return false;
            if (!linear_f32(fb.y2.f(), 2, latent, flow.x_w, fh, flow.x_b, fb.x_now.f(), err)) return false;
            k_assemble_flow_x<<<(unsigned) ((6 * (size_t) fh + 255) / 256), 256, 0, stream>>>(
                fb.t_emb_all.f() + (size_t) s * fh, fb.c_emb.f(), fb.x_hist.f(), fb.x_now.f(), fb.x.f(), fh);
            if (!dit_forward(flow.dit, fb.x.f(), 2, 3, fb.tmp.f(), err, pack.tiny())) return false;
            k_pair_from_rows<<<1, 64, 0, stream>>>(fb.tmp.f(), fb.pair.f(), 64, latent);
            if (pack.tiny()) {
                k_flow_step_tiny_f32<<<1, 64, 0, stream>>>(fb.pair.f(), fb.y_state.f(), 2.0f, dt[s], latent);
            } else {
                k_flow_step_f32<<<1, 64, 0, stream>>>(fb.pair.f(), fb.y_state.f(), host_bf16_round(2.0f), dt[s],
                                                      latent);
            }
        }
        CK(cudaMemcpyAsync(out_latent, fb.y_state.p, (size_t) latent * 4, cudaMemcpyDeviceToDevice, stream));
        return true;
    }

    bool conv1x1_ct(const float* x, int Cin, int T, const float* w, const float* b, int Cout, float* y,
                    std::string& err) {
        const float alpha = 1.f, beta = 0.f;
        CB(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, T, Cout, Cin, &alpha, x, CUDA_R_32F, T, w, CUDA_R_32F,
                        Cin, &beta, y, CUDA_R_32F, T, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        if (b) {
            dim3 grid((unsigned) std::max(1, (T + 255) / 256), (unsigned) Cout);
            k_bias_ct_f32<<<grid, 256, 0, stream>>>(y, b, Cout, T);
        }
        return true;
    }

    const float* cp_raw(const std::string& n, std::string& err) const {
        const auto it = ts.find("campplus." + n);
        if (it == ts.end()) { err = "ming: missing campplus." + n; return nullptr; }
        return it->second.p;
    }

    bool speaker_embed(const float* pcm, int samples, int rate, std::vector<float>& out, std::string& err) {
        auto need = [&](const std::string& n) -> const float* { return cp_raw(n, err); };
        if (!pack.has_campplus) { err = "ming: pack has no CAM++ speaker encoder"; return false; }
        std::vector<float> mono16;
        if (rate == 16000) mono16.assign(pcm, pcm + samples);
        else mono16 = resample_audio(pcm, samples, rate, 16000);
        std::vector<float> feat;
        int T = 0;
        kaldi_fbank(mono16, feat, T);
        if (T <= 0) { err = "ming: empty speaker input"; return false; }
        std::vector<float> in_host((size_t) 80 * T);
        for (int b = 0; b < 80; ++b)
            for (int t = 0; t < T; ++t) in_host[(size_t) b * T + t] = feat[(size_t) t * 80 + b];
        Buf xin, h1, a, b1, s, c, d1, s2, head, tdnn, cur, bn, tmp128, local32, cam32, mean, seg, ctx, g64, g32, out1,
            out2, out3, stats, logits, spk_out, bufA, bufB;
        const size_t max_ch = 1024;
        const int T1 = (T + 1) / 2;
        if (!xin.ensure(in_host.size() * 4, err) || !h1.ensure((size_t) 32 * 80 * T * 4, err) ||
            !a.ensure((size_t) 32 * 40 * T * 4, err) || !b1.ensure((size_t) 32 * 40 * T * 4, err) ||
            !s.ensure((size_t) 32 * 40 * T * 4, err) || !c.ensure((size_t) 32 * 20 * T * 4, err) ||
            !d1.ensure((size_t) 32 * 20 * T * 4, err) || !s2.ensure((size_t) 32 * 20 * T * 4, err) ||
            !head.ensure((size_t) 320 * T * 4, err) || !tdnn.ensure((size_t) 128 * T1 * 4, err) ||
            !cur.ensure(max_ch * T1 * 4, err) || !bn.ensure(max_ch * T1 * 4, err) ||
            !tmp128.ensure((size_t) 128 * T1 * 4, err) || !local32.ensure((size_t) 32 * T1 * 4, err) ||
            !cam32.ensure((size_t) 32 * T1 * 4, err) || !mean.ensure(128 * 4, err) ||
            !seg.ensure((size_t) 128 * ((T1 + 99) / 100) * 4, err) ||
            !ctx.ensure((size_t) 128 * ((T1 + 99) / 100) * 4, err) ||
            !g64.ensure((size_t) 64 * ((T1 + 99) / 100) * 4, err) ||
            !g32.ensure((size_t) 32 * ((T1 + 99) / 100) * 4, err) ||
            !out1.ensure(max_ch * T1 * 4, err) || !out2.ensure(max_ch * T1 * 4, err) ||
            !out3.ensure((size_t) 512 * T1 * 4, err) || !stats.ensure(1024 * 4, err) ||
            !logits.ensure(192 * 4, err) || !spk_out.ensure(192 * 4, err) ||
            !bufA.ensure((size_t) 512 * ((T + 99) / 100) * 4 + 1024, err) ||
            !bufB.ensure((size_t) 512 * ((T + 99) / 100) * 4 + 1024, err)) return false;
        CK(cudaMemcpyAsync(xin.p, in_host.data(), in_host.size() * 4, cudaMemcpyHostToDevice, stream));
        auto conv2 = [&](const char* wname, const char* bname, const float* x, int cin, int hin, int win,
                         float* y, int cout, int hout, int wout, int kh, int kw, int sh, int sw, int ph, int pw) -> bool {
            const float* w = need(wname); const float* b = need(bname);
            if (!w || !b) return false;
            const size_t total = (size_t) cout * hout * wout;
            k_conv2d_f32<<<(unsigned) std::min<size_t>((total + 255) / 256, 65535), 256, 0, stream>>>(
                x, cin, hin, win, w, b, y, cout, hout, wout, kh, kw, sh, sw, ph, pw);
            return true;
        };
        auto relu = [&](float* p, size_t n) {
            k_relu_inplace_f32<<<(unsigned) std::min<size_t>((n + 255) / 256, 65535), 256, 0, stream>>>(p, n);
        };
        // 2-D FCM frontend
        if (!conv2("head.conv1.weight", "head.conv1.bias", xin.f(), 1, 80, T, h1.f(), 32, 80, T, 3, 3, 1, 1, 1, 1)) return false;
        relu(h1.f(), (size_t) 32 * 80 * T);
        if (!conv2("head.layer1.layer1.0.conv1.weight", "head.layer1.layer1.0.conv1.bias", h1.f(), 32, 80, T, a.f(),
                   32, 40, T, 3, 3, 2, 1, 1, 1)) return false;
        relu(a.f(), (size_t) 32 * 40 * T);
        if (!conv2("head.layer1.layer1.0.conv2.weight", "head.layer1.layer1.0.conv2.bias", a.f(), 32, 40, T, b1.f(),
                   32, 40, T, 3, 3, 1, 1, 1, 1)) return false;
        if (!conv2("head.layer1.layer1.0.shortcut.shortcut.0.weight", "head.layer1.layer1.0.shortcut.shortcut.0.bias",
                   h1.f(), 32, 80, T, s.f(), 32, 40, T, 1, 1, 2, 1, 0, 0)) return false;
        k_add_f32<<<(unsigned) (((size_t) 32 * 40 * T + 255) / 256), 256, 0, stream>>>(b1.f(), s.f(), (size_t) 32 * 40 * T);
        relu(b1.f(), (size_t) 32 * 40 * T);
        if (!conv2("head.layer1.layer1.1.conv1.weight", "head.layer1.layer1.1.conv1.bias", b1.f(), 32, 40, T, a.f(),
                   32, 40, T, 3, 3, 1, 1, 1, 1)) return false;
        relu(a.f(), (size_t) 32 * 40 * T);
        if (!conv2("head.layer1.layer1.1.conv2.weight", "head.layer1.layer1.1.conv2.bias", a.f(), 32, 40, T, s.f(),
                   32, 40, T, 3, 3, 1, 1, 1, 1)) return false;
        k_add_f32<<<(unsigned) (((size_t) 32 * 40 * T + 255) / 256), 256, 0, stream>>>(s.f(), b1.f(), (size_t) 32 * 40 * T);
        relu(s.f(), (size_t) 32 * 40 * T);
        if (!conv2("head.layer2.layer2.0.conv1.weight", "head.layer2.layer2.0.conv1.bias", s.f(), 32, 40, T, c.f(),
                   32, 20, T, 3, 3, 2, 1, 1, 1)) return false;
        relu(c.f(), (size_t) 32 * 20 * T);
        if (!conv2("head.layer2.layer2.0.conv2.weight", "head.layer2.layer2.0.conv2.bias", c.f(), 32, 20, T, d1.f(),
                   32, 20, T, 3, 3, 1, 1, 1, 1)) return false;
        if (!conv2("head.layer2.layer2.0.shortcut.shortcut.0.weight", "head.layer2.layer2.0.shortcut.shortcut.0.bias",
                   s.f(), 32, 40, T, s2.f(), 32, 20, T, 1, 1, 2, 1, 0, 0)) return false;
        k_add_f32<<<(unsigned) (((size_t) 32 * 20 * T + 255) / 256), 256, 0, stream>>>(d1.f(), s2.f(), (size_t) 32 * 20 * T);
        relu(d1.f(), (size_t) 32 * 20 * T);
        if (!conv2("head.layer2.layer2.1.conv1.weight", "head.layer2.layer2.1.conv1.bias", d1.f(), 32, 20, T, c.f(),
                   32, 20, T, 3, 3, 1, 1, 1, 1)) return false;
        relu(c.f(), (size_t) 32 * 20 * T);
        if (!conv2("head.layer2.layer2.1.conv2.weight", "head.layer2.layer2.1.conv2.bias", c.f(), 32, 20, T, s2.f(),
                   32, 20, T, 3, 3, 1, 1, 1, 1)) return false;
        k_add_f32<<<(unsigned) (((size_t) 32 * 20 * T + 255) / 256), 256, 0, stream>>>(s2.f(), d1.f(), (size_t) 32 * 20 * T);
        relu(s2.f(), (size_t) 32 * 20 * T);
        if (!conv2("head.conv2.weight", "head.conv2.bias", s2.f(), 32, 20, T, head.f(), 32, 10, T, 3, 3, 2, 1, 1, 1)) return false;
        relu(head.f(), (size_t) 320 * T);

        // xvector: tdnn (conv5, stride 2)
        {
            const float* w = need("xvector.tdnn.linear.weight"); const float* b = need("xvector.tdnn.linear.bias");
            if (!w || !b) return false;
            k_tdnn_conv5_f32<<<(unsigned) std::min<size_t>(((size_t) 128 * T1 + 255) / 256, 65535), 256, 0, stream>>>(
                head.f(), 320, T, w, b, tdnn.f(), 128);
            relu(tdnn.f(), (size_t) 128 * T1);
        }
        auto run_group = [&](const std::string& gname, const std::string& tname, const float* start, int base_ch,
                             float* transit_out, int trans_out, bool relu_after) -> bool {
            CK(cudaMemcpyAsync(cur.p, start, (size_t) base_ch * T1 * 4, cudaMemcpyDeviceToDevice, stream));
            int cin = base_ch;
            for (int i = 1; i <= (gname == "xvector.block1" ? 12 : (gname == "xvector.block2" ? 24 : 16)); ++i) {
                const std::string p = gname + ".tdnnd" + std::to_string(i) + ".";
                const float *bnw = need(p + "nonlinear1.batchnorm.weight"), *bnb = need(p + "nonlinear1.batchnorm.bias"),
                            *bnm = need(p + "nonlinear1.batchnorm.mean"), *bnv = need(p + "nonlinear1.batchnorm.var");
                const float *l1w = need(p + "linear1.weight"), *l1b = need(p + "linear1.bias");
                const float *locw = need(p + "cam_layer.linear_local.weight");
                const float *c1w = need(p + "cam_layer.linear1.weight"), *c1b = need(p + "cam_layer.linear1.bias");
                const float *c2w = need(p + "cam_layer.linear2.weight"), *c2b = need(p + "cam_layer.linear2.bias");
                if (!bnw || !bnb || !bnm || !bnv || !l1w || !l1b || !locw || !c1w || !c1b || !c2w || !c2b) return false;
                const size_t n_in = (size_t) cin * T1;
                k_bn_relu_ct_f32<<<(unsigned) std::min<size_t>((n_in + 255) / 256, 65535), 256, 0, stream>>>(
                    cur.f(), bnw, bnb, bnm, bnv, bn.f(), cin, T1, 1e-5f, 1);
                if (!conv1x1_ct(bn.f(), cin, T1, l1w, l1b, 128, tmp128.f(), err)) return false;
                relu(tmp128.f(), (size_t) 128 * T1);
                const int cam_dil = (gname == "xvector.block1") ? 1 : 2;
                k_conv1d_ct_f32<<<(unsigned) std::min<size_t>(((size_t) 32 * T1 + 255) / 256, 65535), 256, 0, stream>>>(
                    tmp128.f(), 128, T1, locw, nullptr, local32.f(), 32, 3, cam_dil, 1, cam_dil);
                const int Nseg = (T1 + 99) / 100;
                k_row_mean_full_f32<<<128, 256, 0, stream>>>(tmp128.f(), mean.f(), 128, T1);
                k_seg_means_f32<<<dim3(128, (unsigned) Nseg), 128, 0, stream>>>(tmp128.f(), seg.f(), 128, T1, Nseg);
                k_cam_ctx_f32<<<(unsigned) std::min<size_t>(((size_t) 128 * Nseg + 255) / 256, 65535), 256, 0, stream>>>(
                    mean.f(), seg.f(), ctx.f(), 128, Nseg);
                if (!conv1x1_ct(ctx.f(), 128, Nseg, c1w, c1b, 64, g64.f(), err)) return false;
                relu(g64.f(), (size_t) 64 * Nseg);
                if (!conv1x1_ct(g64.f(), 64, Nseg, c2w, c2b, 32, g32.f(), err)) return false;
                k_sigmoid_inplace_f32<<<(unsigned) std::min<size_t>(((size_t) 32 * Nseg + 255) / 256, 65535), 256, 0,
                                       stream>>>(g32.f(), (size_t) 32 * Nseg);
                k_cam_mul_f32<<<(unsigned) std::min<size_t>(((size_t) 32 * T1 + 255) / 256, 65535), 256, 0, stream>>>(
                    local32.f(), g32.f(), cam32.f(), T1, Nseg);
                CK(cudaMemcpyAsync(cur.f() + (size_t) cin * T1, cam32.p, (size_t) 32 * T1 * 4,
                                   cudaMemcpyDeviceToDevice, stream));
                cin += 32;
            }
            const std::string tn = tname + ".nonlinear.batchnorm.";
            const float *tbw = need(tn + "weight"), *tbb = need(tn + "bias"), *tbm = need(tn + "mean"),
                        *tbv = need(tn + "var");
            const float *tw = need(tname + ".linear.weight"), *tbi = need(tname + ".linear.bias");
            if (!tbw || !tbb || !tbm || !tbv || !tw || !tbi) return false;
            const size_t n_in = (size_t) cin * T1;
            k_bn_relu_ct_f32<<<(unsigned) std::min<size_t>((n_in + 255) / 256, 65535), 256, 0, stream>>>(
                cur.f(), tbw, tbb, tbm, tbv, bn.f(), cin, T1, 1e-5f, 1);
            if (!conv1x1_ct(bn.f(), cin, T1, tw, tbi, trans_out, transit_out, err)) return false;
            if (relu_after) relu(transit_out, (size_t) trans_out * T1);
            return true;
        };
        if (!run_group("xvector.block1", "xvector.transit1", tdnn.f(), 128, out1.f(), 256, false)) return false;
        if (!run_group("xvector.block2", "xvector.transit2", out1.f(), 256, out2.f(), 512, false)) return false;
        if (!run_group("xvector.block3", "xvector.transit3", out2.f(), 512, out3.f(), 512, true)) return false;

        k_row_mean_std_f32<<<512, 256, 0, stream>>>(out3.f(), stats.f(), 512, T1);
        const float* dw = need("xvector.dense.linear.weight");
        if (!dw) return false;
        if (!conv1x1_ct(stats.f(), 1024, 1, dw, nullptr, 192, logits.f(), err)) return false;
        const float *fw = need("xvector.dense.nonlinear.batchnorm.weight"),
                    *fb = need("xvector.dense.nonlinear.batchnorm.bias"),
                    *fm = need("xvector.dense.nonlinear.batchnorm.mean"),
                    *fv = need("xvector.dense.nonlinear.batchnorm.var");
        if (!fw || !fb || !fm || !fv) return false;
        k_bn_relu_ct_f32<<<1, 256, 0, stream>>>(logits.f(), fw, fb, fm, fv, spk_out.f(), 192, 1, 1e-5f, 0);
        out.resize(192);
        CK(cudaMemcpyAsync(out.data(), spk_out.p, 192 * 4, cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        return true;
    }

    // AudioVAE encoder on a 44.1 kHz mono waveform. `noise` is Python's [1, 64, P]
    // posterior draw (P * 64 values, row-major).
    bool encode_waveform_dev(const float* wav, int samples, const float* noise, float* out_latents_dev, int& n_patch,
                             std::string& err) {
        if (samples <= 0) { err = "ming: empty reference audio"; return false; }
        const int F = (samples + kHop - 1) / kHop;
        if (F <= 0) { err = "ming: reference audio too short"; return false; }
        n_patch = (F + kPatch - 1) / kPatch;
        std::vector<float> framed((size_t) F * kHop, 0.f);
        std::memcpy(framed.data(), wav, (size_t) samples * 4);
        Buf frames, x, fc2, h, agg_in, agg_out, cls_out, h64, lat_dev, noise_dev;
        if (!frames.ensure(framed.size() * 4, err) || !x.ensure((size_t) F * 896 * 4, err) ||
            !fc2.ensure((size_t) F * 896 * 4, err) || !h.ensure((size_t) F * 896 * 4, err) ||
            !agg_in.ensure((size_t) n_patch * 5 * 896 * 4, err) ||
            !agg_out.ensure((size_t) n_patch * 5 * 896 * 4, err) ||
            !cls_out.ensure((size_t) n_patch * 896 * 4, err) || !h64.ensure((size_t) n_patch * 128 * 4, err) ||
            !lat_dev.ensure((size_t) n_patch * 64 * 4, err) || !noise_dev.ensure((size_t) n_patch * 64 * 4, err))
            return false;
        CK(cudaMemcpyAsync(frames.p, framed.data(), framed.size() * 4, cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(noise_dev.p, noise, (size_t) n_patch * 64 * 4, cudaMemcpyHostToDevice, stream));
        if (!linear_f32(frames.f(), F, 882, vae.enc_fc1_w, 896, nullptr, x.f(), err)) return false;
        if (!linear_f32(x.f(), F, 896, vae.enc_fc2_w, 896, vae.enc_fc2_b, fc2.f(), err)) return false;
        Buf kc, vc;
        const int kv_dim = pack.audio_kv * pack.audio_head_dim;
        if (!kc.ensure((size_t) pack.audio_layers * F * kv_dim * 4, err) ||
            !vc.ensure((size_t) pack.audio_layers * F * kv_dim * 4, err)) return false;
        if (!qwen_forward(vae.enc, fc2.f(), F, 0, kc.f(), vc.f(), F, h.f(), err)) return false;
        k_pack_patch_cls_f32<<<(unsigned) std::min<size_t>(((size_t) n_patch * 5 * 896 + 255) / 256, 65535), 256, 0,
                               stream>>>(h.f(), vae.enc_cls, agg_in.f(), F, n_patch, 896);
        Buf akc, avc;
        const int arows = n_patch * 5;
        if (!akc.ensure((size_t) 4 * arows * kv_dim * 4, err) ||
            !avc.ensure((size_t) 4 * arows * kv_dim * 4, err)) return false;
        if (!qwen_forward(vae.enc_agg, agg_in.f(), arows, 0, akc.f(), avc.f(), arows, agg_out.f(), err)) return false;
        k_extract_stride_rows_f32<<<(unsigned) std::min<size_t>(((size_t) n_patch * 896 + 255) / 256, 65535), 256,
                                    0, stream>>>(agg_out.f(), cls_out.f(), n_patch, 5, 4, 896);
        if (!linear_f32(cls_out.f(), n_patch, 896, vae.enc_fc3_w, 128, vae.enc_fc3_b, h64.f(), err)) return false;
        k_posterior_f32<<<(unsigned) std::min<size_t>(((size_t) n_patch * 64 + 255) / 256, 65535), 256, 0, stream>>>(
            h64.f(), noise_dev.f(), lat_dev.f(), n_patch, 64);
        CK(cudaMemcpyAsync(out_latents_dev, lat_dev.p, (size_t) n_patch * 64 * 4, cudaMemcpyDeviceToDevice, stream));
        return true;
    }

    // Reference prompt: resample, front-pad to the 4-frame alignment, encode with
    // the shared RNG (VAE posterior draw first, as in the Python reference).
    bool encode_prompt_latent(const float* pcm, int samples, int rate, uint64_t seed, float* out_latents_dev,
                              int& n_patch, uint64_t& rng_offset_after, std::string& err) {
        std::vector<float> wav;
        if (rate == kSampleRate) wav.assign(pcm, pcm + samples);
        else wav = resample_audio(pcm, samples, rate, kSampleRate);
        const int align = kHop * kPatch;
        const int pad = (align - ((int) wav.size() % align)) % align;
        std::vector<float> padded((size_t) pad, 0.f);
        padded.insert(padded.end(), wav.begin(), wav.end());
        const int F = (int) (padded.size() / kHop);
        if (F <= 0) { err = "ming: reference audio too short"; return false; }
        n_patch = (F + kPatch - 1) / kPatch;
        std::vector<float> noise((size_t) n_patch * 64);
        fill_philox_randn(noise.data(), noise.size(), seed, 0, true);
        rng_offset_after = offset_blocks_increment(noise.size());
        if (!encode_waveform_dev(padded.data(), (int) padded.size(), noise.data(), out_latents_dev, n_patch, err))
            return false;
        // The reference keeps prompt latents in BF16 (autocast); round before they reach the aggregator/history.
        std::vector<float> host((size_t) n_patch * 64);
        CK(cudaMemcpyAsync(host.data(), out_latents_dev, host.size() * 4, cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        for (float& v : host) v = host_bf16_round(v);
        CK(cudaMemcpyAsync(out_latents_dev, host.data(), host.size() * 4, cudaMemcpyHostToDevice, stream));
        return true;
    }

    bool stop_prob(const float* z_diff, float& prob, std::string& err) {
        Buf logits;
        if (!logits.ensure(2 * 4, err)) return false;
        if (!linear_f32(z_diff, 1, pack.hidden, stop_w, 2, stop_b, logits.f(), err)) return false;
        float l[2];
        CK(cudaMemcpyAsync(l, logits.p, 2 * 4, cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        l[0] = host_bf16_round(l[0]);
        l[1] = host_bf16_round(l[1]);
        const float p = 1.0f / (1.0f + expf(l[0] - l[1]));
        prob = host_bf16_round(p);
        return true;
    }

    bool decode_audio(const std::vector<float>& latents, int T, std::vector<float>& pcm, std::string& err);

    bool synthesize(const SynthParams& p, const TextEncode& encode, SynthOutput& out, const StopPoll& stop,
                    std::string& err);
    bool synthesize_fragment(const SynthParams& p, const TextEncode& encode, SynthOutput& out, const StopPoll& stop,
                             std::string& err);
    bool warmup(std::string& err);
    bool speaker_embedding(const float* pcm, int samples, int rate, std::vector<float>& out, std::string& err);
    bool encode_waveform(const float* wav, int samples, const float* noise, int noise_len, std::vector<float>& latents,
                         std::string& err);
};

namespace {

// Host ISTFT over the [S, 3530] magnitude/phase output.
static bool istft_host(const float* spec, int S, const std::vector<float>& window, int hop, int n_fft, int PAD_TRIM,
                       std::vector<float>& out) {
    const int half = n_fft / 2 + 1;
    std::vector<float> y((size_t) (S - 1) * hop + n_fft, 0.f);
    std::vector<float> env((size_t) (S - 1) * hop + n_fft, 0.f);
    std::vector<std::complex<float>> X((size_t) n_fft), full((size_t) n_fft);
    std::vector<float> frame;
    const Fft3528& fft = fft3528();
    for (int t = 0; t < S; ++t) {
        const float* base = spec + (size_t) t * (n_fft + 2);
        std::fill(X.begin(), X.end(), std::complex<float>(0.f, 0.f));
        for (int k = 0; k < half; ++k) {
            float mag = expf(base[k]);
            if (mag > 1e2f) mag = 1e2f;
            const float ph = base[half + k];
            X[(size_t) k] = std::complex<float>(mag * cosf(ph), mag * sinf(ph));
        }
        for (int k = 1; k < half - 1; ++k) X[(size_t) (n_fft - k)] = std::conj(X[(size_t) k]);
        fft.idft(X, frame);
        const size_t off = (size_t) t * hop;
        for (int i = 0; i < n_fft; ++i) {
            const float w = window[(size_t) i];
            y[off + (size_t) i] += frame[(size_t) i] * w;
            env[off + (size_t) i] += w * w;
        }
    }
    const int out_len = (int) y.size() - 2 * PAD_TRIM;
    out.resize((size_t) out_len);
    for (int i = 0; i < out_len; ++i) {
        const float e = env[(size_t) PAD_TRIM + i];
        out[(size_t) i] = e > 1e-11f ? y[(size_t) PAD_TRIM + i] / e : 0.f;
    }
    return true;
}

}  // namespace

bool Runtime::Impl::decode_audio(const std::vector<float>& latents, int T, std::vector<float>& pcm, std::string& err) {
    if (T <= 0) { pcm.clear(); return true; }
    Buf lat, x, up, h, spec;
    if (!lat.ensure((size_t) T * 64 * 4, err) || !x.ensure((size_t) T * 896 * 4, err) ||
        !up.ensure((size_t) 4 * T * 896 * 4, err) || !h.ensure((size_t) 4 * T * 896 * 4, err) ||
        !spec.ensure((size_t) 4 * T * pack.spec_dim * 4, err)) return false;
    CK(cudaMemcpyAsync(lat.p, latents.data(), latents.size() * 4, cudaMemcpyHostToDevice, stream));
    if (!linear_f32(lat.f(), T, 64, vae.dec_fc1_w, 896, vae.dec_fc1_b, x.f(), err)) return false;
    const int S = 4 * T;
    k_upsample_x4_f32<<<(unsigned) (((size_t) S * 896 + 255) / 256), 256, 0, stream>>>(x.f(), up.f(), T, 896);
    // Decoder transformer (sliding window 64, full sequence causal).
    std::vector<float> kv_zeros;  // no persistent decode KV needed: allocate one-shot caches
    Buf kc, vc;
    const int kv_dim = pack.audio_kv * pack.audio_head_dim;
    if (!kc.ensure((size_t) pack.audio_layers * S * kv_dim * 4, err) ||
        !vc.ensure((size_t) pack.audio_layers * S * kv_dim * 4, err)) return false;
    if (!qwen_forward(vae.dec, up.f(), S, 0, kc.f(), vc.f(), S, h.f(), err)) return false;
    if (!linear_f32(h.f(), S, 896, vae.dec_head_w, pack.spec_dim, vae.dec_head_b, spec.f(), err)) return false;
    std::vector<float> spec_host((size_t) S * pack.spec_dim);
    CK(cudaMemcpyAsync(spec_host.data(), spec.p, spec_host.size() * 4, cudaMemcpyDeviceToHost, stream));
    CK(cudaStreamSynchronize(stream));
    return istft_host(spec_host.data(), S, vae.window, pack.hop, pack.n_fft, (pack.n_fft - pack.hop) / 2, pcm);
}

#include "lingv3.cuh"
#include "synthesize.cuh"
#include "synthesize_lingv3.cuh"

}  // namespace basalt::models::ming
