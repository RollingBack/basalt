// src/models/fishdrama3/raw_index.cpp
#include "basalt/models/fishdrama3/raw_index.hpp"

#include "basalt/program/json_scan.hpp"

namespace basalt::models::fishdrama3 {
namespace {

bool skip_value(program::json::Scan& sc, std::string& err) {
    sc.ws();
    if (sc.i >= sc.s.size()) {
        err = "index: truncated value";
        return false;
    }
    const char c = sc.s[sc.i];
    if (c == '"') {
        std::string tmp;
        if (!sc.str(tmp)) {
            err = "index: bad string";
            return false;
        }
        return true;
    }
    if (c == '{') {
        if (!sc.eat('{')) {
            err = "index: expected '{'";
            return false;
        }
        while (!sc.eat('}')) {
            std::string key;
            if (!sc.str(key) || !sc.eat(':')) {
                err = "index: bad object field";
                return false;
            }
            if (!skip_value(sc, err)) return false;
            sc.eat(',');
        }
        return true;
    }
    if (c == '[') {
        if (!sc.eat('[')) {
            err = "index: expected '['";
            return false;
        }
        while (!sc.eat(']')) {
            if (!skip_value(sc, err)) return false;
            sc.eat(',');
        }
        return true;
    }
    // number / bool / null — consume a token of [0-9eE.+-a-zA-Z]
    const size_t b = sc.i;
    while (sc.i < sc.s.size()) {
        const unsigned char u = (unsigned char) sc.s[sc.i];
        const bool ok = (u >= '0' && u <= '9') || u == '.' || u == '-' || u == '+' || u == 'e' || u == 'E' ||
                        (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z');
        if (!ok) break;
        ++sc.i;
    }
    if (sc.i == b) {
        err = "index: unexpected value";
        return false;
    }
    return true;
}

}  // namespace

bool parse_raw_index(std::string_view text, std::vector<RawTensor>& out, std::string& err, uint64_t section_bytes) {
    out.clear();
    program::json::Scan sc{text, 0};
    if (!sc.eat('{')) {
        err = "index: expected '{'";
        return false;
    }
    while (!sc.eat('}')) {
        std::string key;
        if (!sc.str(key) || !sc.eat(':')) {
            err = "index: expected key";
            return false;
        }
        if (key == "tensors") {
            if (!sc.eat('[')) {
                err = "index: expected tensors array";
                return false;
            }
            while (!sc.eat(']')) {
                RawTensor t;
                if (!sc.eat('{')) {
                    err = "index: expected tensor object";
                    return false;
                }
                while (!sc.eat('}')) {
                    std::string fk;
                    if (!sc.str(fk) || !sc.eat(':')) {
                        err = "index: expected tensor field";
                        return false;
                    }
                    if (fk == "name") {
                        if (!sc.str(t.name)) {
                            err = "index: bad name";
                            return false;
                        }
                    } else if (fk == "dtype") {
                        if (!sc.str(t.dtype)) {
                            err = "index: bad dtype";
                            return false;
                        }
                    } else if (fk == "offset" || fk == "bytes") {
                        int64_t v = 0;
                        if (!sc.integer(v) || v < 0) {
                            err = "index: bad " + fk;
                            return false;
                        }
                        (fk == "offset" ? t.offset : t.bytes) = (uint64_t) v;
                    } else if (fk == "shape") {
                        if (!sc.eat('[')) {
                            err = "index: bad shape";
                            return false;
                        }
                        while (!sc.eat(']')) {
                            int64_t d = 0;
                            if (!sc.integer(d) || d < 0) {
                                err = "index: bad shape dim";
                                return false;
                            }
                            t.shape.push_back(d);
                            sc.eat(',');
                        }
                    } else if (!skip_value(sc, err)) {
                        return false;
                    }
                    sc.eat(',');
                }
                if (t.name.empty() || t.bytes == 0) {
                    err = "index: tensor missing name/bytes";
                    return false;
                }
                if (section_bytes != 0 &&
                    (t.offset > section_bytes || t.bytes > section_bytes - t.offset)) {
                    err = "index: " + t.name + " exceeds section bounds";
                    return false;
                }
                out.push_back(std::move(t));
                sc.eat(',');
            }
        } else if (!skip_value(sc, err)) {
            return false;
        }
        sc.eat(',');
    }
    if (out.empty()) {
        err = "index: no tensors";
        return false;
    }
    return true;
}

}  // namespace basalt::models::fishdrama3
