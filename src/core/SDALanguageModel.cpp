#include "core/SDALanguageModel.hpp"
#include "training/Embedding.hpp"
#include "training/LMHead.hpp"
#include "training/Tokenizer.hpp"
#include "training/TransformerBlock.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

SDALanguageModel::SDALanguageModel(
    const training::Tokenizer& tokenizer,
    training::Embedding& embedding,
    training::TransformerBlock& transformer,
    training::LMHead& lmHead,
    std::size_t sequenceLength
)
    : tokenizer_(tokenizer),
      embedding_(embedding),
      transformer_(transformer),
      lmHead_(lmHead),
      sequenceLength_(sequenceLength)
{
    if (sequenceLength_ == 0) {
        throw std::invalid_argument(
            "SDALanguageModel sequence length "
            "must be greater than zero."
        );
    }

    if (embedding_.dimension() == 0) {
        throw std::invalid_argument(
            "SDALanguageModel embedding dimension "
            "must be greater than zero."
        );
    }

    if (tokenizer_.vocabularySize() == 0) {
        throw std::invalid_argument(
            "SDALanguageModel tokenizer vocabulary "
            "must not be empty."
        );
    }
}

auto SDALanguageModel::generate(
    const std::string& prompt,
    std::size_t maxTokens
) -> std::string
{
    if (prompt.empty() || maxTokens == 0) {
        return {};
    }

    // =========================================================
    // CONFIGURAÇÃO
    // =========================================================

    constexpr float temperature = 0.8F;
    constexpr std::size_t topK = 20;
    constexpr float topP = 0.90F;

    constexpr std::size_t UNK_ID = 0;
    constexpr std::size_t BOS_ID = 1;
    constexpr std::size_t EOS_ID = 2;

    // =========================================================
    // RNG
    // =========================================================

    std::random_device randomDevice;
    std::mt19937 rng(randomDevice());

    // =========================================================
    // CONTEXTO
    // =========================================================

    auto contextIds =
        tokenizer_.encode(prompt);

    if (contextIds.empty()) {
        return {};
    }

    /*
     * Guardamos os tokens gerados separadamente.
     *
     * Isso é importante porque contextIds pode perder
     * tokens antigos quando ultrapassar sequenceLength_.
     */
    std::vector<std::size_t> generatedIds;

    generatedIds.reserve(maxTokens);

    // =========================================================
    // GERAÇÃO AUTOREGRESSIVA
    // =========================================================

    for (
        std::size_t step = 0;
        step < maxTokens;
        ++step
    ) {

        // -----------------------------------------------------
        // LIMITA O CONTEXTO
        // -----------------------------------------------------

        if (contextIds.size() > sequenceLength_) {

            const std::size_t removeCount =
                contextIds.size()
                - sequenceLength_;

            contextIds.erase(
                contextIds.begin(),
                contextIds.begin() + removeCount
            );
        }

        // -----------------------------------------------------
        // FORWARD
        // -----------------------------------------------------

        const auto embeddings =
            embedding_.encode(contextIds);

        if (embeddings.empty()) {
            break;
        }

        training::PositionalEmbedding positionalEmbedding(
            embeddings.size(),
            embedding_.dimension()
        );

        const auto positioned =
            positionalEmbedding.encode(
                embeddings
            );

        const auto transformerOutput =
            transformer_.forward(
                positioned
            );

        const auto logits =
            lmHead_.forward(
                transformerOutput
            );

        if (logits.empty()) {
            break;
        }

        const auto& lastLogits =
            logits.back();

        if (lastLogits.empty()) {
            break;
        }

        // -----------------------------------------------------
        // COPIA LOGITS
        // -----------------------------------------------------

        std::vector<float> adjustedLogits(
            lastLogits
        );

        // -----------------------------------------------------
        // BLOQUEIA TOKENS ESPECIAIS
        // -----------------------------------------------------

        if (UNK_ID < adjustedLogits.size()) {
            adjustedLogits[UNK_ID] =
                -std::numeric_limits<float>::infinity();
        }

        if (BOS_ID < adjustedLogits.size()) {
            adjustedLogits[BOS_ID] =
                -std::numeric_limits<float>::infinity();
        }

        // -----------------------------------------------------
        // TEMPERATURE
        // -----------------------------------------------------

        for (auto& logit : adjustedLogits) {

            logit /= temperature;
        }

        // -----------------------------------------------------
        // TOP-K
        // -----------------------------------------------------

        std::vector<std::size_t> candidates(
            adjustedLogits.size()
        );

        std::iota(
            candidates.begin(),
            candidates.end(),
            0
        );

        const std::size_t k =
            std::min(
                topK,
                candidates.size()
            );

        std::partial_sort(
            candidates.begin(),
            candidates.begin() + k,
            candidates.end(),
            [&adjustedLogits](
                std::size_t a,
                std::size_t b
            ) {
                return adjustedLogits[a]
                    > adjustedLogits[b];
            }
        );

        candidates.resize(k);

        if (candidates.empty()) {
            break;
        }

        // -----------------------------------------------------
        // SOFTMAX NOS CANDIDATOS
        // -----------------------------------------------------

        const float maxLogit =
            *std::max_element(
                candidates.begin(),
                candidates.end(),
                [&adjustedLogits](
                    std::size_t a,
                    std::size_t b
                ) {
                    return adjustedLogits[a]
                        < adjustedLogits[b];
                }
            );

        std::vector<double> probabilities(
            candidates.size()
        );

        double probabilitySum = 0.0;

        for (
            std::size_t i = 0;
            i < candidates.size();
            ++i
        ) {

            const std::size_t tokenId =
                candidates[i];

            const double probability =
                std::exp(
                    static_cast<double>(
                        adjustedLogits[tokenId]
                        - maxLogit
                    )
                );

            probabilities[i] =
                probability;

            probabilitySum +=
                probability;
        }

        if (probabilitySum <= 0.0) {
            break;
        }

        for (auto& probability :
             probabilities) {

            probability /=
                probabilitySum;
        }

        // -----------------------------------------------------
        // TOP-P
        // -----------------------------------------------------

        std::vector<std::size_t> order(
            candidates.size()
        );

        std::iota(
            order.begin(),
            order.end(),
            0
        );

        std::sort(
            order.begin(),
            order.end(),
            [&probabilities](
                std::size_t a,
                std::size_t b
            ) {
                return probabilities[a]
                    > probabilities[b];
            }
        );

        std::vector<std::size_t> nucleus;

        nucleus.reserve(
            candidates.size()
        );

        double cumulativeProbability =
            0.0;

        for (const auto index : order) {

            nucleus.push_back(index);

            cumulativeProbability +=
                probabilities[index];

            if (
                cumulativeProbability >=
                static_cast<double>(topP)
            ) {
                break;
            }
        }

        if (nucleus.empty()) {
            break;
        }

        // -----------------------------------------------------
        // RENORMALIZA TOP-P
        // -----------------------------------------------------

        double nucleusSum = 0.0;

        for (const auto index : nucleus) {

            nucleusSum +=
                probabilities[index];
        }

        if (nucleusSum <= 0.0) {
            break;
        }

        std::vector<double> weights;

        weights.reserve(
            nucleus.size()
        );

        for (const auto index : nucleus) {

            weights.push_back(
                probabilities[index]
                / nucleusSum
            );
        }

        // -----------------------------------------------------
        // RANDOM SAMPLING
        // -----------------------------------------------------

        std::discrete_distribution<std::size_t>
            distribution(
                weights.begin(),
                weights.end()
            );

        const std::size_t selected =
            distribution(rng);

        const std::size_t candidateIndex =
            nucleus[selected];

        const std::size_t nextToken =
            candidates[candidateIndex];

        // -----------------------------------------------------
        // EOS
        // -----------------------------------------------------

        if (nextToken == EOS_ID) {
            break;
        }

        // -----------------------------------------------------
        // ADICIONA TOKEN
        // -----------------------------------------------------

        generatedIds.push_back(
            nextToken
        );

        contextIds.push_back(
            nextToken
        );
    }

    // =========================================================
    // RESULTADO
    // =========================================================

    if (generatedIds.empty()) {
        return {};
    }

    return tokenizer_.decode(
        generatedIds
    );
}
