#pragma once

#include "training/Dataset.hpp"

#include <cstddef>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace training {

class Tokenizer {
public:
    Tokenizer();

    auto train(const std::vector<Sample>& samples) -> void;

    [[nodiscard]]
    auto encode(std::string_view text) const
        -> std::vector<std::size_t>;

    [[nodiscard]]
    auto decode(const std::vector<std::size_t>& ids) const
        -> std::string;

    [[nodiscard]]
    auto vocabularySize() const noexcept
        -> std::size_t;

private:
    std::unordered_map<std::string, std::size_t> tokenToId_;
    std::vector<std::string> idToToken_;

    auto addToken(std::string token) -> void;
    auto tokenize(std::string_view text) const
        -> std::vector<std::string>;
};

}