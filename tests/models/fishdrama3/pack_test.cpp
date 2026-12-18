// Host: open a fishdrama3 pack and validate audio_tower / codec indexes (BASALT_FISHDRAMA3_PACK or argv[1]).
#include "basalt/models/fishdrama3/pack.hpp"
#include "basalt/models/fishdrama3/tower_weights.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_FISHDRAMA3_PACK");
    const char* path = argc > 1 ? argv[1] : env;
    if (!path || !*path) {
        std::fprintf(stderr, "pack_test: skip (set BASALT_FISHDRAMA3_PACK or pass the .basalt path)\n");
        return 77;
    }
    basalt::models::fishdrama3::AudioPack pack;
    std::string err;
    if (!pack.open(path, err)) {
        std::fprintf(stderr, "pack_test: open: %s\n", err.c_str());
        return 1;
    }
    if (!pack.check_tower_layout(err)) {
        std::fprintf(stderr, "pack_test: layout: %s\n", err.c_str());
        return 1;
    }
    if (pack.codec.index.size() < 100) {
        std::fprintf(stderr, "pack_test: codec has %zu tensors, expected hundreds\n", pack.codec.index.size());
        return 1;
    }
    basalt::models::fishdrama3::TowerWeights tw;
    if (!tw.load(pack, err)) {
        std::fprintf(stderr, "pack_test: tower load: %s\n", err.c_str());
        return 1;
    }
    if (!tw.codebook_embeddings.data || tw.shared.size() != 4 || tw.residual.size() != 9 || tw.heads.size() != 9)
        return 1;
    if (tw.shared[0].wqkv.rows != 9216 || tw.shared[0].wqkv.cols != 2048) {
        std::fprintf(stderr, "pack_test: wqkv shape %lld x %lld\n", (long long) tw.shared[0].wqkv.rows,
                     (long long) tw.shared[0].wqkv.cols);
        return 1;
    }
    std::printf("pack_test: ok — tower %zu tensors (%.2f GiB), codec %zu (%.2f GiB); weights bound; %s\n",
                pack.tower.index.size(), pack.tower.range.bytes / (1024.0 * 1024.0 * 1024.0), pack.codec.index.size(),
                pack.codec.range.bytes / (1024.0 * 1024.0 * 1024.0),
                basalt::models::fishdrama3::describe_audio(pack.geo).c_str());
    return 0;
}
