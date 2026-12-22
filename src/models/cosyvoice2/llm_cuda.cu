// src/models/cosyvoice2/llm_cuda.cu - CosyVoice2 Qwen2LM on CUDA: device-resident weights, cuBLAS F32 projections,
// the validated RMSNorm/RoPE/GQA-attention/activation kernels, and a per-layer KV cache. The host decode loop keeps
// the calibrated CPU Philox sampling (rng.hpp) so token parity with the golden is preserved; only the network math
// moves to the GPU. The CPU runtime in llm.cpp remains the reference.
#include "model.hpp"
#include "cuda_kernels.cuh"
#include "rng.hpp"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::models::cosyvoice2 {
namespace {

constexpr int H = 896, NH = 14, NKV = 2, HD = 64, KW = NKV * HD, FF = 4864, SV = 6564, TOK = 6561;
constexpr float kEps = 1e-6f;

std::string layer(int i, const char* leaf) {
    return "lm.layers." + std::to_string(i) + "." + leaf;
}

struct DeviceWeights {
    float* dec_w = nullptr;       // [SV, H]
    float* dec_b = nullptr;       // [SV]
    float* final_norm = nullptr;  // [H]
    struct Layer {
        float* in_norm = nullptr;
        float* qw = nullptr; float* qb = nullptr;
        float* kw = nullptr; float* kb = nullptr;
        float* vw = nullptr; float* vb = nullptr;
        float* ow = nullptr;
        float* g = nullptr; float* u = nullptr; float* dw = nullptr;
        float* post_norm = nullptr;
    };
    Layer layers[24];
};

bool upload_tensor(const float* src, int64_t n, float*& dst, cudaStream_t stream, std::string& err) {
    if (!src) { err = "llm_cuda: missing weight"; return false; }
    if (cudaMalloc((void**) &dst, (size_t) n * sizeof(float)) != cudaSuccess) {
        err = "llm_cuda: cudaMalloc weight failed";
        return false;
    }
    if (cudaMemcpyAsync(dst, src, (size_t) n * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        err = "llm_cuda: weight upload failed";
        return false;
    }
    return true;
}

void free_device_weights(DeviceWeights& w) {
    auto del = [](float*& p) {
        if (p) {
            cudaFree(p);
            p = nullptr;
        }
    };
    del(w.dec_w);
    del(w.dec_b);
    del(w.final_norm);
    for (auto& L : w.layers) {
        del(L.in_norm);
        del(L.qw); del(L.qb);
        del(L.kw); del(L.kb);
        del(L.vw); del(L.vb);
        del(L.ow);
        del(L.g); del(L.u); del(L.dw);
        del(L.post_norm);
    }
}

bool sync_cuda(cudaStream_t stream, std::string& err) {
    const cudaError_t e = cudaStreamSynchronize(stream);
    if (e == cudaSuccess) return true;
    err = std::string("llm_cuda: synchronize: ") + cudaGetErrorString(e);
    return false;
}

bool launch_ok(std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    err = std::string("llm_cuda: kernel launch: ") + cudaGetErrorString(e);
    return false;
}

struct LlmCudaContext {
    cudaStream_t stream = nullptr;
    cudaStream_t old_stream = nullptr;
    cublasHandle_t handle = nullptr;
    DeviceWeights weights;

    ~LlmCudaContext() {
        if (stream) cudaStreamSynchronize(stream);
        free_device_weights(weights);
        if (handle) cublasDestroy(handle);
        if (stream) cudaStreamDestroy(stream);
        tls_cuda_stream_slot() = old_stream;
    }
};

bool load_device_weights(Model& m, DeviceWeights& w, cudaStream_t stream, std::string& err) {
    if (!upload_tensor(m.w("lm.decoder.weight"), (int64_t) SV * H, w.dec_w, stream, err) ||
        !upload_tensor(m.w("lm.decoder.bias"), SV, w.dec_b, stream, err) ||
        !upload_tensor(m.w("lm.norm.weight"), H, w.final_norm, stream, err)) return false;
    for (int i = 0; i < 24; ++i) {
        DeviceWeights::Layer& L = w.layers[i];
        if (!upload_tensor(m.w(layer(i, "input_layernorm.weight")), H, L.in_norm, stream, err) ||
            !upload_tensor(m.w(layer(i, "self_attn.q_proj.weight")), (int64_t) NH * HD * H, L.qw, stream, err) ||
            !upload_tensor(m.w(layer(i, "self_attn.q_proj.bias")), NH * HD, L.qb, stream, err) ||
            !upload_tensor(m.w(layer(i, "self_attn.k_proj.weight")), (int64_t) KW * H, L.kw, stream, err) ||
            !upload_tensor(m.w(layer(i, "self_attn.k_proj.bias")), KW, L.kb, stream, err) ||
            !upload_tensor(m.w(layer(i, "self_attn.v_proj.weight")), (int64_t) KW * H, L.vw, stream, err) ||
            !upload_tensor(m.w(layer(i, "self_attn.v_proj.bias")), KW, L.vb, stream, err) ||
            !upload_tensor(m.w(layer(i, "self_attn.o_proj.weight")), (int64_t) H * NH * HD, L.ow, stream, err) ||
            !upload_tensor(m.w(layer(i, "mlp.gate_proj.weight")), (int64_t) FF * H, L.g, stream, err) ||
            !upload_tensor(m.w(layer(i, "mlp.up_proj.weight")), (int64_t) FF * H, L.u, stream, err) ||
            !upload_tensor(m.w(layer(i, "mlp.down_proj.weight")), (int64_t) H * FF, L.dw, stream, err) ||
            !upload_tensor(m.w(layer(i, "post_attention_layernorm.weight")), H, L.post_norm, stream, err)) return false;
    }
    return true;
}

__global__ void k_rope_f32(float* x, int rows, int heads, int pos0) {
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
         idx < (int64_t) rows * heads * (HD / 2); idx += (int64_t) gridDim.x * blockDim.x) {
        const int i = (int) (idx % (HD / 2));
        const int t = (int) ((idx / (HD / 2)) % rows);
        const int h = (int) (idx / ((int64_t) (HD / 2) * rows));
        const double inv_freq = 1.0 / pow(1000000.0, (2.0 * i) / HD);
        const double ang = (double) (pos0 + t) * inv_freq;
        const float c = (float) cos(ang), s = (float) sin(ang);
        float* p = x + ((size_t) t * heads + h) * HD;
        const float a0 = p[i], a1 = p[i + HD / 2];
        p[i] = a0 * c - a1 * s;
        p[i + HD / 2] = a1 * c + a0 * s;
    }
}

// GQA attention over the layer cache: q [rows, NH*HD], kc/vc [Tk, KW], out [rows, NH*HD]. One block per (h, t).
__global__ void k_gqa_f32(const float* q, const float* kc, const float* vc, float* out, int rows, int pos0, int Tk,
                          bool causal) {
    const int idx = blockIdx.x;   // one block per (h, t)
    if (idx >= rows * NH) return;
    const int h = idx / rows, t = idx % rows;
    const int hk = h / (NH / NKV);
    const float* qp = q + ((size_t) t * NH + h) * HD;
    extern __shared__ float scores[];   // up to Tk floats
    __shared__ float red[128];
    const int jmax = causal ? pos0 + t : Tk - 1;
    float mx = -INFINITY;
    for (int j = threadIdx.x; j <= jmax; j += blockDim.x) {
        const float* kp = kc + (size_t) j * KW + hk * HD;
        float s = 0.f;
        for (int d = 0; d < HD; ++d) s += qp[d] * kp[d];
        s *= 0.125f;
        scores[j] = s;
        mx = fmaxf(mx, s);
    }
    red[threadIdx.x] = mx;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    mx = red[0];
    __syncthreads();
    float sum = 0.f;
    for (int j = threadIdx.x; j <= jmax; j += blockDim.x) {
        scores[j] = expf(scores[j] - mx);
        sum += scores[j];
    }
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = 1.f / red[0];
    __syncthreads();
    float* op = out + ((size_t) t * NH + h) * HD;
    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j <= jmax; ++j) {
            const float p = scores[j] * inv;
            acc += p * vc[(size_t) j * KW + hk * HD + d];
        }
        op[d] = acc;
    }
}

// The GQA kernel's dynamic-shared limit is a kernel property, so set it once to the device upper bound
// rather than to one request's sequence length. k_gqa_f32 also carries 128 static reduction floats.
int llm_gqa_limit(std::string& err) {
    static int limit = -1;
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    if (limit >= 0) return limit;
    int device = 0, max_shared = 0;
    if (cudaGetDevice(&device) != cudaSuccess) { err = "llm_cuda: device query failed"; return 0; }
    if (cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess) {
        err = "llm_cuda: shared-memory query failed";
        return 0;
    }
    const int dynamic = max_shared - 128 * (int) sizeof(float);
    if (dynamic < (int) sizeof(float)) { err = "llm_cuda: no shared memory for GQA scores"; return 0; }
    limit = dynamic / (int) sizeof(float);
    if (cudaFuncSetAttribute(k_gqa_f32, cudaFuncAttributeMaxDynamicSharedMemorySize, limit * (int) sizeof(float)) !=
        cudaSuccess) {
        err = "llm_cuda: GQA shared-memory opt-in failed";
        limit = -1;
        return 0;
    }
    return limit;
}

__global__ void k_append_kv_f32(const float* k, const float* v, float* kc, float* vc, int rows, int pos0) {
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < (int64_t) rows * KW;
         idx += (int64_t) gridDim.x * blockDim.x) {
        const int d = (int) (idx % KW), t = (int) (idx / KW);
        kc[(size_t) (pos0 + t) * KW + d] = k[idx];
        vc[(size_t) (pos0 + t) * KW + d] = v[idx];
    }
}

__global__ void k_residual_f32(float* y, const float* x, const float* ao, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = x[i] + ao[i];
}

__global__ void k_silu_mul_f32(float* ff, const float* fu, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float a = ff[i];
        ff[i] = a / (1.f + expf(-a)) * fu[i];
    }
}

__global__ void k_add_f32(float* y, const float* down, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] += down[i];
}

// One transformer layer on the GPU. X/Y [rows, H] device buffers; kc/vc [max_pos, KW] caches.
bool llm_layer_cuda(DeviceWeights& w, int i, const float* X, float* Y, int rows, int pos0, bool causal,
                    float* kc, float* vc, cublasHandle_t handle, cudaStream_t stream, Buf& ln, Buf& q, Buf& k, Buf& v,
                    Buf& att, Buf& ao, Buf& ff, Buf& fu, Buf& down, std::string& err) {
    const DeviceWeights::Layer& L = w.layers[i];
    const int64_t ln_bytes = (int64_t) rows * H * sizeof(float);
    const int64_t q_bytes = (int64_t) rows * NH * HD * sizeof(float);
    const int64_t kv_bytes = (int64_t) rows * KW * sizeof(float);
    const int64_t ff_bytes = (int64_t) rows * FF * sizeof(float);
    if (!ln.ensure(ln_bytes, err) || !q.ensure(q_bytes, err) || !k.ensure(kv_bytes, err) || !v.ensure(kv_bytes, err) ||
        !att.ensure(q_bytes, err) || !ao.ensure(ln_bytes, err) || !ff.ensure(ff_bytes, err) ||
        !fu.ensure(ff_bytes, err) || !down.ensure(ln_bytes, err)) return false;

    const int norm_blocks = rows, norm_threads = 128;
    k_rmsnorm_f32<<<norm_blocks, norm_threads, 0, stream>>>(X, L.in_norm, ln.f(), rows, H, kEps);
    if (!launch_ok(err)) return false;
    if (!linear_f32(handle, ln.f(), L.qw, q.f(), rows, H, NH * HD, stream, err) ||
        !linear_f32(handle, ln.f(), L.kw, k.f(), rows, H, KW, stream, err) ||
        !linear_f32(handle, ln.f(), L.vw, v.f(), rows, H, KW, stream, err)) return false;
    {
        constexpr int threads = 128;
        k_add_bias_f32<<<dim3((NH * HD + threads - 1) / threads, rows), threads, 0, stream>>>(q.f(), L.qb, rows,
                                                                                               NH * HD);
        k_add_bias_f32<<<dim3((KW + threads - 1) / threads, rows), threads, 0, stream>>>(k.f(), L.kb, rows, KW);
        k_add_bias_f32<<<dim3((KW + threads - 1) / threads, rows), threads, 0, stream>>>(v.f(), L.vb, rows, KW);
    }
    if (!launch_ok(err)) return false;
    {
        const int64_t n = (int64_t) rows * NH * (HD / 2);
        k_rope_f32<<<(int) ((n + 255) / 256), 256, 0, stream>>>(q.f(), rows, NH, pos0);
        const int64_t nk = (int64_t) rows * NKV * (HD / 2);
        k_rope_f32<<<(int) ((nk + 255) / 256), 256, 0, stream>>>(k.f(), rows, NKV, pos0);
    }
    if (!launch_ok(err)) return false;
    k_append_kv_f32<<<(int) ((rows * KW + 255) / 256), 256, 0, stream>>>(k.f(), v.f(), kc, vc, rows, pos0);
    {
        const int Tk = pos0 + rows;
        k_gqa_f32<<<rows * NH, 128, (size_t) Tk * sizeof(float), stream>>>(q.f(), kc, vc, att.f(), rows, pos0, Tk,
                                                                            causal);
    }
    if (!launch_ok(err)) return false;
    if (!linear_f32(handle, att.f(), L.ow, ao.f(), rows, NH * HD, H, stream, err)) return false;
    k_residual_f32<<<(int) ((rows * H + 255) / 256), 256, 0, stream>>>(Y, X, ao.f(), (int64_t) rows * H);
    k_rmsnorm_f32<<<rows, norm_threads, 0, stream>>>(Y, L.post_norm, ln.f(), rows, H, kEps);
    if (!launch_ok(err)) return false;
    if (!linear_f32(handle, ln.f(), L.g, ff.f(), rows, H, FF, stream, err) ||
        !linear_f32(handle, ln.f(), L.u, fu.f(), rows, H, FF, stream, err)) return false;
    k_silu_mul_f32<<<(int) ((rows * FF + 255) / 256), 256, 0, stream>>>(ff.f(), fu.f(), (int64_t) rows * FF);
    if (!launch_ok(err)) return false;
    if (!linear_f32(handle, ff.f(), L.dw, down.f(), rows, FF, H, stream, err)) return false;
    k_add_f32<<<(int) ((rows * H + 255) / 256), 256, 0, stream>>>(Y, down.f(), (int64_t) rows * H);
    return launch_ok(err);
}

}  // namespace

// CUDA LLM decode. Weights are uploaded once; the host loop keeps the calibrated CPU sampling so the generated
// token stream matches the golden exactly. max_len <= 0 means 20 * text length.
bool llm_decode_cuda(Model& m, const std::vector<int32_t>& text, const std::vector<int32_t>& prompt_text,
                     const std::vector<int32_t>& prompt_speech, int max_len, CudaRng& rng, LlmResult& out,
                     std::string& err) {
    const int N = (int) text.size();
    const int min_len = 2 * N;
    if (max_len <= 0) max_len = 20 * N;
    const int P = (int) prompt_text.size(), S = (int) prompt_speech.size();
    const int L0 = 1 + P + N + 1 + S;
    int max_pos = L0 + max_len;

    // k_gqa_f32 keeps one score per key in dynamic shared memory, so the context length also bounds the
    // generatable token count. The kernel attribute is already at the device-wide upper bound.
    const int gqa_limit = llm_gqa_limit(err);
    if (gqa_limit <= 0) return false;
    if (max_pos > gqa_limit) {
        const int cap = gqa_limit - L0;
        if (cap < 1) { err = "llm_cuda: prompt is longer than the GQA shared-memory limit"; return false; }
        max_len = std::min(max_len, cap);
        max_pos = L0 + max_len;
    }

    LlmCudaContext context;
    cudaStream_t& stream = context.stream;
    context.old_stream = tls_cuda_stream_slot();
    if (cudaStreamCreate(&stream) != cudaSuccess) { err = "llm_cuda: stream create failed"; return false; }
    tls_cuda_stream_slot() = stream;
    cublasHandle_t& handle = context.handle;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) { err = "llm_cuda: cublas create failed"; return false; }

    DeviceWeights& w = context.weights;
    if (!load_device_weights(m, w, stream, err)) return false;
    if (!sync_cuda(stream, err)) return false;

    const int64_t cache_floats = (int64_t) 24 * max_pos * KW;
    Buf kcache, vcache;
    if (!kcache.ensure(cache_floats * sizeof(float), err) || !vcache.ensure(cache_floats * sizeof(float), err)) return false;
    if (cudaMemsetAsync(kcache.f(), 0, cache_floats * sizeof(float), stream) != cudaSuccess ||
        cudaMemsetAsync(vcache.f(), 0, cache_floats * sizeof(float), stream) != cudaSuccess) {
        err = "llm_cuda: cache memset failed";
        return false;
    }

    // Build the [sos, text, task, prompt-speech] embedding sequence on the host, then upload it.
    std::vector<float> emb_host((size_t) L0 * H);
    {
        const float* embed = m.w("lm.embed_tokens.weight");
        const float* speech = m.w("lm.speech_embedding.weight");
        const float* task = m.w("lm.task_embedding.weight");
        if (!embed || !speech || !task) { err = "llm_cuda: missing embedding weights"; return false; }
        const std::vector<int64_t> task_shape = m.shape("lm.task_embedding.weight");
        if (task_shape.size() != 2 || task_shape[0] != 2 || task_shape[1] != H) {
            err = "llm_cuda: lm.task_embedding.weight must be [2, 896]";
            return false;
        }
        for (int t = 0; t < L0; ++t) {
            const float* row = nullptr;
            if (t == 0) row = task;
            else if (t == 1 + P + N) row = task + H;
            else if (t > 1 + P + N) row = speech + (size_t) prompt_speech[t - (2 + P + N)] * H;
            else {
                const int ti = t - 1;
                const int id = ti < P ? prompt_text[ti] : text[ti - P];
                row = embed + (size_t) id * H;
            }
            for (int j = 0; j < H; ++j) emb_host[(size_t) t * H + j] = row[j];
        }
    }
    Buf x, y;
    if (!x.ensure((int64_t) L0 * H * sizeof(float), err) || !y.ensure((int64_t) L0 * H * sizeof(float), err)) return false;
    if (cudaMemcpyAsync(x.f(), emb_host.data(), (size_t) L0 * H * sizeof(float), cudaMemcpyHostToDevice, stream) !=
        cudaSuccess) {
        err = "llm_cuda: embedding upload failed";
        return false;
    }

    Buf ln, q, k, v, att, ao, ff, fu, down;
    for (int i = 0; i < 24; ++i) {
        float* dst = (i % 2 == 0) ? y.f() : x.f();
        const float* src = (i % 2 == 0) ? x.f() : y.f();
        if (!llm_layer_cuda(w, i, src, dst, L0, 0, true, kcache.f() + (size_t) i * max_pos * KW,
                            vcache.f() + (size_t) i * max_pos * KW, handle, stream, ln, q, k, v, att, ao, ff, fu, down,
                            err)) return false;
    }
    if (!sync_cuda(stream, err)) return false;

    // final norm of the last prefill position -> step-0 hidden on the host
    Buf hidden;
    if (!hidden.ensure(H * sizeof(float), err)) return false;
    k_rmsnorm_f32<<<1, 128, 0, stream>>>(x.f() + (size_t) (L0 - 1) * H, w.final_norm, hidden.f(), 1, H, kEps);
    if (!launch_ok(err)) return false;
    std::vector<float> cur(H);
    if (cudaMemcpyAsync(cur.data(), hidden.f(), H * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        err = "llm_cuda: hidden download failed";
        return false;
    }
    if (!sync_cuda(stream, err)) return false;

    out.tokens.clear();
    out.hidden.clear();
    out.logp0.clear();
    std::vector<int32_t> history;

    Buf logits;
    if (!logits.ensure(SV * sizeof(float), err)) return false;
    Buf cur_dev, next;
    if (!cur_dev.ensure(H * sizeof(float), err) || !next.ensure(H * sizeof(float), err)) return false;
    if (cudaMemcpyAsync(cur_dev.f(), cur.data(), H * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        err = "llm_cuda: hidden upload failed";
        return false;
    }

    for (int i = 0; i < max_len; ++i) {
        if (!linear_f32(handle, cur_dev.f(), w.dec_w, logits.f(), 1, H, SV, stream, err)) return false;
        {
            const int blocks = (SV + 127) / 128;
            k_add_bias_f32<<<dim3(blocks, 1), 128, 0, stream>>>(logits.f(), w.dec_b, 1, SV);
        }
        if (!launch_ok(err)) return false;
        if (!sync_cuda(stream, err)) return false;
        std::vector<float> logits_host(SV);
        if (cudaMemcpyAsync(logits_host.data(), logits.f(), SV * sizeof(float), cudaMemcpyDeviceToHost, stream) !=
            cudaSuccess) {
            err = "llm_cuda: logits download failed";
            return false;
        }
        if (!sync_cuda(stream, err)) return false;
        // log_softmax on the host, exactly as the CPU reference does it
        std::vector<float> ws(SV);
        float mx = logits_host[0];
        for (int j = 1; j < SV; ++j) mx = std::max(mx, logits_host[j]);
        double sum = 0.0;
        for (int j = 0; j < SV; ++j) {
            ws[j] = expf(logits_host[j] - mx);
            sum += ws[j];
        }
        for (int j = 0; j < SV; ++j) ws[j] = logf(ws[j] / (float) sum);
        if (i == 0) out.logp0 = ws;
        out.hidden.insert(out.hidden.end(), cur.begin(), cur.end());
        if (i < min_len) ws[TOK] = -INFINITY;

        std::vector<float> probs(SV);
        mx = ws[0];
        for (int j = 1; j < SV; ++j) mx = std::max(mx, ws[j]);
        sum = 0.0;
        for (int j = 0; j < SV; ++j) {
            probs[j] = expf(ws[j] - mx);
            sum += probs[j];
        }
        for (int j = 0; j < SV; ++j) probs[j] = (float) (probs[j] / sum);
        std::vector<int32_t> order(SV);
        for (int j = 0; j < SV; ++j) order[j] = j;
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return probs[a] > probs[b]; });
        std::vector<float> plist;
        std::vector<int32_t> ilist;
        float cum = 0.f;
        for (int j = 0; j < SV; ++j) {
            if (cum < 0.8f && (int) plist.size() < 25) {
                const float prob = probs[order[j]];
                cum += prob;
                plist.push_back(prob);
                ilist.push_back(order[j]);
            } else break;
        }
        int32_t top = ilist[rng.multinomial(plist.data(), (int32_t) plist.size())];
        int rep = 0;
        for (int j = (int) history.size() - 1; j >= 0 && j >= (int) history.size() - 10; --j)
            if (history[j] == top) ++rep;
        if (rep >= 1) {
            ws[top] = -INFINITY;
            mx = ws[0];
            for (int j = 1; j < SV; ++j) mx = std::max(mx, ws[j]);
            double sum2 = 0.0;
            for (int j = 0; j < SV; ++j) {
                probs[j] = expf(ws[j] - mx);
                sum2 += probs[j];
            }
            for (int j = 0; j < SV; ++j) probs[j] = (float) (probs[j] / sum2);
            top = rng.multinomial(probs.data(), SV);
        }
        if (top == 6561 || top == 6562 || top == 6563) break;
        history.push_back(top);
        out.tokens.push_back(top);

        const int pos = L0 + (int) out.tokens.size() - 1;
        if (cudaMemcpyAsync(cur_dev.f(), m.w("lm.speech_embedding.weight") + (size_t) top * H, H * sizeof(float),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            err = "llm_cuda: token embedding upload failed";
            return false;
        }
        // 24 layers on the single new position, chaining x/y device buffers
        float* src = cur_dev.f();
        float* dst = next.f();
        for (int li = 0; li < 24; ++li) {
            if (!llm_layer_cuda(w, li, src, dst, 1, pos, false, kcache.f() + (size_t) li * max_pos * KW,
                                vcache.f() + (size_t) li * max_pos * KW, handle, stream, ln, q, k, v, att, ao, ff, fu,
                                down, err)) return false;
            std::swap(src, dst);
        }
        if (!sync_cuda(stream, err)) return false;
        k_rmsnorm_f32<<<1, 128, 0, stream>>>(src, w.final_norm, hidden.f(), 1, H, kEps);
        if (!launch_ok(err)) return false;
        if (cudaMemcpyAsync(cur.data(), hidden.f(), H * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            err = "llm_cuda: hidden download failed";
            return false;
        }
        if (!sync_cuda(stream, err)) return false;
        if (cudaMemcpyAsync(cur_dev.f(), cur.data(), H * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            err = "llm_cuda: hidden upload failed";
            return false;
        }
    }

    if (!sync_cuda(stream, err)) return false;
    return true;
}

}  // namespace basalt::models::cosyvoice2
