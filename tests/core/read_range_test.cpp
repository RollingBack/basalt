// tests/core/read_range_test.cpp - core::read_range_at covers the aligned direct path, its unaligned tail, and the
// bounce fallback for unaligned destinations/offsets (no GPU).
#include "basalt/core/model_file.hpp"

#include "basalt/platform/memory.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#ifndef BASALT_TEST_TMPDIR
#define BASALT_TEST_TMPDIR "."
#endif

static int g_fail = 0;
#define CHECK(c)                                                       \
    do {                                                               \
        if (!(c)) {                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                  \
        }                                                              \
    } while (0)

using basalt::core::FileRange;
using basalt::core::read_range;
using basalt::core::read_range_at;

int main() {
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/read_range_test.bin";
    const size_t total = (20u << 20) + 12345;   // spans multiple 16 MiB read chunks, unaligned end
    std::vector<uint8_t> src(total);
    for (size_t i = 0; i < total; ++i) src[i] = (uint8_t) ((i * 131 + (i >> 8) * 17) & 0xff);
    {
        std::ofstream f(path, std::ios::binary);
        CHECK(f.good() && f.write(reinterpret_cast<const char*>(src.data()), (std::streamsize) src.size()).good());
    }
    std::string err;
    const FileRange whole(path);
    std::vector<uint8_t> unaligned;
    CHECK(read_range(whole, unaligned, err) && unaligned == src);

    uint8_t* aligned = static_cast<uint8_t*>(basalt::platform::alloc_aligned(18ull << 20, 4096));
    CHECK(aligned != nullptr);
    if (aligned) {
        // aligned destination, offset and length: direct reads across more than one chunk
        CHECK(read_range_at(whole, 0, aligned, 17ull << 20, err) &&
              std::memcmp(aligned, src.data(), 17ull << 20) == 0);
        // aligned direct body followed by an unaligned bounce tail
        const uint64_t n = (17ull << 20) + 123;
        CHECK(read_range_at(whole, 0, aligned, n, err) && std::memcmp(aligned, src.data(), (size_t) n) == 0);
        // exact EOF tail and a single direct block
        const uint64_t off = total - 4096 - 17;
        CHECK(read_range_at(whole, off, aligned, 4096 + 17, err) &&
              std::memcmp(aligned, src.data() + off, 4096 + 17) == 0);
        CHECK(read_range_at(whole, 8192, aligned, 4096, err) && std::memcmp(aligned, src.data() + 8192, 4096) == 0);
        basalt::platform::free_aligned(aligned);
    }

    // aligned destination with an unaligned offset takes the bounce fallback
    uint8_t* aligned4 = static_cast<uint8_t*>(basalt::platform::alloc_aligned(8ull << 20, 4096));
    CHECK(aligned4 != nullptr);
    if (aligned4) {
        const uint64_t off = 4096 + 17, n = 6ull << 20;
        CHECK(read_range_at(whole, off, aligned4, n, err) && std::memcmp(aligned4, src.data() + off, (size_t) n) == 0);
        basalt::platform::free_aligned(aligned4);
    }

    // unaligned destination and offset: bounce fallback across chunks
    std::vector<uint8_t> dst((size_t) ((5ull << 20) + 78));
    const uint64_t off5 = 123, n5 = (5ull << 20) + 45;
    CHECK(read_range_at(whole, off5, dst.data() + 1, n5, err) &&
          std::memcmp(dst.data() + 1, src.data() + off5, (size_t) n5) == 0);

    // a bounded section read at its start and a short tail inside it
    const FileRange sect(path, 2ull << 20, 4ull << 20);
    std::vector<uint8_t> out((size_t) sect.bytes);
    CHECK(read_range(sect, out, err) && std::memcmp(out.data(), src.data() + (2ull << 20), (size_t) sect.bytes) == 0);
    CHECK(read_range_at(sect, sect.bytes - 777, out.data(), 777, err) &&
          std::memcmp(out.data(), src.data() + (2ull << 20) + sect.bytes - 777, 777) == 0);

    // reads past a bounded range and uint64 offset overflow are refused
    CHECK(!read_range_at(sect, sect.bytes - 10, out.data(), 20, err));
    const FileRange overflow(path, UINT64_MAX - 10, 0);
    CHECK(!read_range_at(overflow, 20, out.data(), 4, err));

    std::remove(path.c_str());
    if (g_fail) return 1;
    std::printf("read_range_test: ok\n");
    return 0;
}
