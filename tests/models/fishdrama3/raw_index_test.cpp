// Host-only: parse audio_tower.index / codec.index without hitting Json::kJsonArrayKeep.
#include "basalt/models/fishdrama3/raw_index.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using basalt::models::fishdrama3::RawTensor;
using basalt::models::fishdrama3::parse_raw_index;

static int fail(const char* msg) {
    std::fprintf(stderr, "raw_index_test: %s\n", msg);
    return 1;
}

int main() {
    // Compact JSON like convert.py writes (separators=",:"), >64 tensors to prove no 64-cap.
    std::string json = R"({"format":"raw","tensors":[)";
    for (int i = 0; i < 80; ++i) {
        if (i) json += ',';
        char buf[128];
        std::snprintf(buf, sizeof(buf),
                      R"({"name":"t%d","dtype":"BF16","shape":[%d,2048],"offset":%d,"bytes":%d})", i, i + 1,
                      i * 100, 100);
        json += buf;
    }
    json += "]}";

    std::vector<RawTensor> out;
    std::string err;
    if (!parse_raw_index(json, out, err, /*section_bytes=*/8000)) return fail(err.c_str());
    if (out.size() != 80) return fail("expected 80 tensors");
    if (out[0].name != "t0" || out[79].name != "t79") return fail("name mismatch");
    if (out[79].offset != 7900 || out[79].bytes != 100) return fail("offset/bytes mismatch");
    if (out[5].shape.size() != 2 || out[5].shape[0] != 6 || out[5].shape[1] != 2048)
        return fail("shape mismatch");

    // Bounds check
    if (parse_raw_index(json, out, err, /*section_bytes=*/100)) return fail("expected bounds failure");
    if (err.find("exceeds") == std::string::npos) return fail("expected exceeds error");

    std::puts("raw_index_test: ok");
    return 0;
}
