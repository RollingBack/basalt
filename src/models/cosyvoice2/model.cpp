// src/models/cosyvoice2/model.cpp
#include "model.hpp"

namespace basalt::models::cosyvoice2 {

bool Model::load(const std::string& path, std::string& err) {
    std::lock_guard<std::mutex> lk(transposed_mu_);
    transposed.clear();
    if (!pack.open(path, err)) return false;
    if (!core::read_range(pack.gguf, bytes, err)) return false;
    return true;
}

const float* Model::w(const std::string& name) const {
    const TensorInfo* t = pack.find(name);
    if (!t || t->type != "F32") return nullptr;
    return reinterpret_cast<const float*>(bytes.data() + t->offset);
}

const int32_t* Model::wi(const std::string& name) const {
    const TensorInfo* t = pack.find(name);
    if (!t || t->type != "I32") return nullptr;
    return reinterpret_cast<const int32_t*>(bytes.data() + t->offset);
}

std::vector<int64_t> Model::shape(const std::string& name) const {
    const TensorInfo* t = pack.find(name);
    return t ? t->shape : std::vector<int64_t>{};
}

const float* Model::wn(const std::string& name, std::string& err) {
    std::lock_guard<std::mutex> lk(transposed_mu_);
    auto it = transposed.find(name);
    if (it != transposed.end()) return it->second.data();
    const TensorInfo* t = pack.find(name);
    if (!t || t->type != "F32" || t->shape.size() != 2) {
        err = "cosyvoice2: no 2-D F32 tensor " + name;
        return nullptr;
    }
    const int64_t K = t->shape[0], N = t->shape[1];   // stored [K, N] (ONNX MatMul)
    const float* src = w(name);
    std::vector<float>& dst = transposed[name];
    dst.resize((size_t) K * N);
    parallel_for(N, [&](int64_t n) {
        for (int64_t k = 0; k < K; ++k) dst[(size_t) n * K + k] = src[(size_t) k * N + n];
    });
    return dst.data();
}

}  // namespace basalt::models::cosyvoice2
