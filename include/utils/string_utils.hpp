#pragma once
#include <algorithm>
#include <cctype>
#include <initializer_list>
#include <string>
#include <string_view>

namespace utils {
auto containsAny(
    std::string_view text,
    std::initializer_list<std::string_view> words
) -> bool;

auto normalize(
    std::string_view input
) -> std::string;
}