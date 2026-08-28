#pragma once

#include <cstddef>
#include <string>

class LanguageModel {
public:
    virtual ~LanguageModel() = default;

    [[nodiscard]]
    virtual auto generate(
        const std::string& prompt,
        std::size_t maxTokens
    ) -> std::string = 0;
};