// End-to-end Drama 3 TTS: prompt frames → codes → 44.1 kHz wav on the NVFP4 pack.
#include "basalt/core/model_file.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/fishdrama3/adapter.hpp"
#include "basalt/models/fishdrama3/dac_cpu.hpp"
#include "basalt/models/fishdrama3/dac_cuda.hpp"
#include "basalt/models/fishdrama3/pack.hpp"
#include "basalt/models/fishdrama3/tower_cuda.hpp"
#include "basalt/models/fishdrama3/tower_weights.hpp"
#include "basalt/models/fishdrama3/voice.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace fishdrama3 = basalt::models::fishdrama3;
namespace model = basalt::model;

namespace {

bool load_frames_npy(const std::string& path, std::vector<int64_t>& flat, int& rows, int& cols, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "open " + path;
        return false;
    }
    char magic[6];
    f.read(magic, 6);
    uint8_t ver[2];
    f.read(reinterpret_cast<char*>(ver), 2);
    uint32_t header_len = 0;
    if (ver[0] == 1) {
        uint16_t hl = 0;
        f.read(reinterpret_cast<char*>(&hl), 2);
        header_len = hl;
    } else {
        f.read(reinterpret_cast<char*>(&header_len), 4);
    }
    std::string header(header_len, '\0');
    f.read(header.data(), header_len);
    const auto p = header.find("shape");
    if (p == std::string::npos || std::sscanf(header.c_str() + p, "shape': (%d, %d)", &rows, &cols) != 2) {
        err = "prompt shape: " + header;
        return false;
    }
    flat.resize((size_t) rows * cols);
    f.read(reinterpret_cast<char*>(flat.data()), (std::streamsize) flat.size() * 8);
    return (bool) f;
}

}  // namespace

int main(int argc, char** argv) {
    const char* pack_path = argc > 1 ? argv[1] : std::getenv("BASALT_FISHDRAMA3_PACK");
    const char* fixture = argc > 2 ? argv[2] : std::getenv("BASALT_FISHDRAMA3_TTS_FIXTURE");
    if (!pack_path || !*pack_path) {
        std::fprintf(stderr, "tts_smoke: skip (BASALT_FISHDRAMA3_PACK)\n");
        return 77;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::fprintf(stderr, "tts_smoke: skip (no GPU)\n");
        return 77;
    }
    const std::string fixture_dir = fixture && *fixture ? fixture : "D:/models/drama3-tts-fixture";

    std::vector<int64_t> frames;
    int rows = 0, cols = 0;
    std::string err;
    if (!load_frames_npy(fixture_dir + "/prompt_frames.npy", frames, rows, cols, err)) {
        std::fprintf(stderr, "prompt: %s\n", err.c_str());
        return 77;
    }

    // Audio assets
    fishdrama3::AudioPack pack;
    if (!pack.open(pack_path, err)) {
        std::fprintf(stderr, "audio pack: %s\n", err.c_str());
        return 1;
    }
    fishdrama3::TowerWeights tw;
    if (!tw.load(pack, err)) {
        std::fprintf(stderr, "tower: %s\n", err.c_str());
        return 1;
    }
    fishdrama3::TowerCuda tower;
    const int capacity = rows + 64;
    if (!tower.load(tw, err) || !tower.begin(capacity, err)) {
        std::fprintf(stderr, "tower init: %s\n", err.c_str());
        return 1;
    }
    fishdrama3::DacCuda dac;
    if (!dac.load(pack, err)) {
        std::fprintf(stderr, "dac: %s\n", err.c_str());
        return 1;
    }

    // Backbone
    basalt::core::ModelFile file;
    if (!file.open(pack_path, err) || !file.load_meta(err) || !file.register_gguf_view(err)) {
        std::fprintf(stderr, "model file: %s\n", err.c_str());
        return 1;
    }
    const std::unique_ptr<model::ModelAdapter> adapter = basalt::models::fishdrama3::make_adapter();
    model::LoadRequest req;
    req.paths = {pack_path};
    req.max_context = 4096;
    req.sessions = 1;
    model::Started started;
    if (const model::Result r = adapter->start(req, started); !r.ok() || started.sessions.empty()) {
        std::fprintf(stderr, "start: %s\n", r.message.c_str());
        return 1;
    }
    model::ModelSession& sess = *started.sessions.front();
    if (const model::Result r = sess.prepare(); !r.ok()) {
        std::fprintf(stderr, "prepare: %s\n", r.message.c_str());
        return 1;
    }

    fishdrama3::VoiceRequest vr;
    vr.frames = frames.data();
    vr.n_prompt_rows = rows;
    vr.max_new_frames = 32;
    vr.n_vocab = started.model->desc().n_vocab;
    vr.n_embd = (int) started.model->desc().n_embd;

    fishdrama3::VoiceResult vo;
    if (!fishdrama3::generate_voice(sess, tower, tw, dac, vr, vo, err)) {
        std::fprintf(stderr, "voice: %s\n", err.c_str());
        return 1;
    }
    const std::string wav_path = fixture_dir + "/basalt_tts.wav";
    if (!fishdrama3::write_wav_s16(wav_path, vo.wav.data(), (int) vo.wav.size(), dac.sample_rate(), err)) {
        std::fprintf(stderr, "wav: %s\n", err.c_str());
        return 1;
    }
    std::printf("tts_smoke: ok — %zu frames (%s), %zu samples → %s\n", vo.frames.size(), vo.finish.c_str(),
                vo.wav.size(), wav_path.c_str());
    if (vo.frames.empty() || vo.wav.size() < 1000) return 1;
    return 0;
}
