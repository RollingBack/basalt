// Text → frames → wav via adapter.speak (no prebuilt prompt_frames.npy).
#include "basalt/core/model_file.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/fishdrama3/adapter.hpp"
#include "basalt/models/fishdrama3/dac_cpu.hpp"
#include "basalt/program/tokenizer.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace fishdrama3 = basalt::models::fishdrama3;
namespace model = basalt::model;

int main(int argc, char** argv) {
    const char* pack_path = argc > 1 ? argv[1] : std::getenv("BASALT_FISHDRAMA3_PACK");
    const char* text = argc > 2 ? argv[2] : "<|speaker:0|> Hello.";
    if (!pack_path || !*pack_path) {
        std::fprintf(stderr, "tts_text_smoke: skip (BASALT_FISHDRAMA3_PACK)\n");
        return 77;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::fprintf(stderr, "tts_text_smoke: skip (no GPU)\n");
        return 77;
    }

    std::string err;
    basalt::core::ModelFile file;
    if (!file.open(pack_path, err) || !file.load_meta(err) || !file.register_gguf_view(err)) {
        std::fprintf(stderr, "model file: %s\n", err.c_str());
        return 1;
    }
    std::vector<uint8_t> vj, tj, mer;
    if (!basalt::core::read_range(file.range("tokenizer/vocab.json"), vj, err) ||
        !basalt::core::read_range(file.range("tokenizer/token_type.json"), tj, err)) {
        std::fprintf(stderr, "tokenizer: %s\n", err.c_str());
        return 1;
    }
    basalt::core::read_range(file.range("tokenizer/merges.txt"), mer, err);
    basalt::program::Tokenizer tok;
    const std::unique_ptr<model::ModelAdapter> adapter = fishdrama3::make_adapter();
    const auto pre = adapter->pretokenizer();
    tok.set_pretokenize(pre.split);
    tok.set_ignore_merges(pre.ignore_merges);
    tok.set_sentencepiece(pre.sentencepiece);
    if (!tok.load(std::string_view((const char*) vj.data(), vj.size()),
                  std::string_view((const char*) mer.data(), mer.size()),
                  std::string_view((const char*) tj.data(), tj.size()), err)) {
        std::fprintf(stderr, "tok load: %s\n", err.c_str());
        return 1;
    }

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
    if (const model::Result r = adapter->ensure_speech(pack_path); !r.ok()) {
        std::fprintf(stderr, "speech: %s\n", r.message.c_str());
        return 1;
    }

    model::ModelAdapter::SpeakRequest sr;
    sr.text = text;
    sr.max_new_frames = 24;
    sr.emit_every_frames = 8;
    sr.n_vocab = (int) started.model->desc().n_vocab;
    sr.n_embd = (int) started.model->desc().n_embd;

    std::vector<float> wav;
    auto encode = [&](const std::string& segment, std::vector<int32_t>& ids, std::string& e) -> bool {
        std::vector<basalt::program::Tokenizer::Span> spans;
        std::vector<size_t> cuts;
        return tok.encode(segment, true, spans, cuts, ids, e);
    };
    auto emit = [&](const float* pcm, int n) -> bool {
        wav.insert(wav.end(), pcm, pcm + n);
        return true;
    };
    std::string finish;
    int frames = 0;
    if (const model::Result r = adapter->speak(sess, sr, encode, emit, [] { return false; }, finish, frames); !r.ok()) {
        std::fprintf(stderr, "speak: %s\n", r.message.c_str());
        return 1;
    }
    const std::string out = "D:/models/drama3-tts-fixture/basalt_tts_text.wav";
    if (!fishdrama3::write_wav_s16(out, wav.data(), (int) wav.size(), 44100, err)) {
        std::fprintf(stderr, "wav: %s\n", err.c_str());
        return 1;
    }
    std::printf("tts_text_smoke: ok — %d frames (%s), %zu samples → %s\n", frames, finish.c_str(), wav.size(),
                out.c_str());
    return (frames > 0 && wav.size() > 1000) ? 0 : 1;
}
