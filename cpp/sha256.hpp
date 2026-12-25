#pragma once

#include <string>
#include <string_view>

namespace symawe {

/// The SHA-256 of `message` in hexadecimal (FIPS 180-4).
std::string sha256(std::string_view message);

} // namespace symawe
