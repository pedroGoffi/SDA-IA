#include "training/Sampling.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace training {

Sampler::Sampler(unsigned int seed)
    : generator_(seed)
{
}

auto Sampler::sample(
    const std::vector<float>& logits,
    const SamplingConfig& config
) -> std::size_t
{
    if (logits.empty()) {
        throw std::invalid_argument(
            "Sampler received empty logits"
        );
    }

    if (config.temperature <= 0.0F) {
        throw std::invalid_argument(
            "Sampling temperature must be greater than zero"
        );
    }

    // =========================================================
    // 1. Temperatura
    //
    // Dividir os logits por T > 1 achata a distribuição
    // (mais aleatório); T < 1 a deixa mais pontiaguda
    // (mais determinístico, mais próximo de argmax).
    // =========================================================

    std::vector<float> scaled(logits.size());

    for (std::size_t i = 0; i < logits.size(); ++i) {
        scaled[i] = logits[i] / config.temperature;
    }

    // =========================================================
    // 2. Softmax numericamente estável
    // =========================================================

    const float maximum =
        *std::max_element(scaled.begin(), scaled.end());

    std::vector<float> probabilities(scaled.size());

    float sum = 0.0F;

    for (std::size_t i = 0; i < scaled.size(); ++i) {
        probabilities[i] = std::exp(scaled[i] - maximum);
        sum += probabilities[i];
    }

    if (sum <= 0.0F) {
        throw std::runtime_error(
            "Sampling softmax produced invalid sum"
        );
    }

    for (auto& probability : probabilities) {
        probability /= sum;
    }

    // =========================================================
    // 3. Rankear tokens por probabilidade (decrescente)
    // =========================================================

    std::vector<std::size_t> ranked(probabilities.size());
    std::iota(ranked.begin(), ranked.end(), 0);

    std::sort(
        ranked.begin(),
        ranked.end(),
        [&probabilities](std::size_t a, std::size_t b) {
            return probabilities[a] > probabilities[b];
        }
    );

    // =========================================================
    // 4. Filtro top-K
    // =========================================================

    if (config.topK > 0 && config.topK < ranked.size()) {
        ranked.resize(config.topK);
    }

    // =========================================================
    // 5. Filtro top-P (nucleus sampling)
    //
    // Mantém o menor prefixo (dentro do que sobrou do top-K)
    // cuja soma de probabilidades atinge topP.
    // =========================================================

    if (config.topP > 0.0F && config.topP < 1.0F) {

        float cumulative = 0.0F;
        std::size_t cutoff = ranked.size();

        for (std::size_t i = 0; i < ranked.size(); ++i) {
            cumulative += probabilities[ranked[i]];

            if (cumulative >= config.topP) {
                cutoff = i + 1;
                break;
            }
        }

        ranked.resize(cutoff);
    }

    // =========================================================
    // 6. Renormalizar sobre os candidatos restantes e amostrar
    // =========================================================

    std::vector<float> candidateWeights;
    candidateWeights.reserve(ranked.size());

    for (const auto index : ranked) {
        candidateWeights.push_back(probabilities[index]);
    }

    std::discrete_distribution<std::size_t> distribution(
        candidateWeights.begin(),
        candidateWeights.end()
    );

    const auto choice = distribution(generator_);

    return ranked[choice];
}

}
