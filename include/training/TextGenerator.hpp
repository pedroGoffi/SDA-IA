#pragma once

#include "training/Model.hpp"
#include "training/Sampling.hpp"
#include "training/Tokenizer.hpp"

#include <cstddef>
#include <string>

namespace training {

class TextGenerator
{
public:
    TextGenerator(
        const Model& model,
        const Tokenizer& tokenizer
    );

    // samplingConfig com os defaults de SamplingConfig reproduz
    // uma geração "morna" (temperatura 0.8, top-k 40, top-p 0.9).
    // Passe SamplingConfig{1.0F, 1, 1.0F} para voltar ao
    // comportamento greedy antigo (sempre o token mais provável).
    auto generate(
        const std::string& prompt,
        std::size_t maxTokens,
        const SamplingConfig& samplingConfig = {}
    ) const -> std::string;

private:
    const Model& model_;
    const Tokenizer& tokenizer_;
    mutable Sampler sampler_;
};

}
