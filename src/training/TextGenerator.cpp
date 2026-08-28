#include "training/TextGenerator.hpp"

namespace training {

TextGenerator::TextGenerator(
    const Model& model,
    const Tokenizer& tokenizer
)
    : model_(model)
    , tokenizer_(tokenizer)
    , sampler_()
{
}

auto TextGenerator::generate(
    const std::string& prompt,
    std::size_t maxTokens,
    const SamplingConfig& samplingConfig
) const -> std::string
{
    auto tokens =
        tokenizer_.encode(prompt);

    for (std::size_t i = 0; i < maxTokens; ++i) {

        const auto logits =
            model_.forward(tokens);

        if (logits.empty()) {
            break;
        }

        const auto& lastLogits =
            logits.back();

        // Antes: argmax determinístico (greedy decoding), que
        // tende a travar em loops de repetição. Agora: amostragem
        // com temperatura + top-k + top-p, que dá variedade sem
        // perder coerência.
        const auto nextToken =
            sampler_.sample(
                lastLogits,
                samplingConfig
            );

        tokens.push_back(nextToken);
    }

    return tokenizer_.decode(tokens);
}

}
