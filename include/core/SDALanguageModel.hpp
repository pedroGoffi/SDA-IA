#pragma once

#include "core/LanguageModel.hpp"
#include "training/Embedding.hpp"
#include "training/LMHead.hpp"
#include "training/PositionalEmbedding.hpp"
#include "training/Tokenizer.hpp"
#include "training/TransformerBlock.hpp"

#include <cstddef>
#include <string>

class SDALanguageModel final : public LanguageModel {
public:
    SDALanguageModel(
        const training::Tokenizer& tokenizer,
        training::Embedding& embedding,
        training::TransformerBlock& transformer,
        training::LMHead& lmHead,
        std::size_t sequenceLength
    );

    [[nodiscard]]
    auto generate(
        const std::string& prompt,
        std::size_t maxTokens
    ) -> std::string;

private:
    const training::Tokenizer& tokenizer_;
    training::Embedding& embedding_;
    training::TransformerBlock& transformer_;
    training::LMHead& lmHead_;
    std::size_t sequenceLength_;
};