#include "utils/string_utils.hpp"
#include <algorithm>
#include <cctype>
#include <initializer_list>
#include <string>
#include <string_view>

auto utils::containsAny(
    std::string_view text,
    std::initializer_list<std::string_view> words
) -> bool
{
    return std::ranges::any_of(
        words,
        [text](std::string_view word) -> bool {
            return text.find(word) != std::string_view::npos;
        }
    );
}

auto utils::normalize(
    std::string_view input
) -> std::string
{
    std::string result;
    result.reserve(input.size());

    for (const unsigned char character : input) {
        result += static_cast<char>(
            std::tolower(character)
        );
    }

    return result;
}