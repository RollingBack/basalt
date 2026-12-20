// include/basalt/program/nfc.hpp - Unicode NFC normalization for tokenizers whose checkpoint declares it.
#pragma once

#include <string>
#include <string_view>

namespace basalt::program {

/// Canonical composition (NFC) of valid UTF-8; invalid UTF-8 is returned unchanged.
std::string normalize_nfc(std::string_view text);

}  // namespace basalt::program
