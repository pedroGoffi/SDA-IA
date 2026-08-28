#include "training/CrossEntropy.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace training {

auto CrossEntropy::softmax(
    const std::vector<float>& logits
) -> std::vector<float>
{
    if (logits.empty()) {
        throw std::invalid_argument(
            "Logits cannot be empty"
        );
    }

    const float maximum =
        *std::max_element(
            logits.begin(),
            logits.end()
        );

    std::vector<float> probabilities(
        logits.size()
    );

    float sum = 0.0F;

    for (std::size_t i = 0;
         i < logits.size();
         ++i) {

        probabilities[i] =
            std::exp(
                logits[i] - maximum
            );

        sum += probabilities[i];
    }

    if (sum <= 0.0F) {
        throw std::runtime_error(
            "Softmax produced invalid sum"
        );
    }

    for (auto& probability : probabilities) {
        probability /= sum;
    }

    return probabilities;
}

auto CrossEntropy::forward(
    const Matrix& logits,
    const std::vector<std::size_t>& targets
) -> float
{
    if (logits.empty()) {
        throw std::invalid_argument(
            "Logits cannot be empty"
        );
    }

    if (logits.size() != targets.size()) {
        throw std::invalid_argument(
            "Logits and targets size mismatch"
        );
    }

    const std::size_t vocabularySize =
        logits.front().size();

    if (vocabularySize == 0) {
        throw std::invalid_argument(
            "Vocabulary size cannot be zero"
        );
    }

    float totalLoss = 0.0F;

    for (std::size_t position = 0;
         position < logits.size();
         ++position) {

        const auto& row =
            logits[position];

        if (row.size() != vocabularySize) {
            throw std::invalid_argument(
                "Inconsistent logits dimensions"
            );
        }

        const auto target =
            targets[position];

        if (target >= vocabularySize) {
            throw std::out_of_range(
                "Target token ID outside vocabulary"
            );
        }

        const float maximum =
            *std::max_element(
                row.begin(),
                row.end()
            );

        float sumExp = 0.0F;

        for (const auto value : row) {
            sumExp +=
                std::exp(
                    value - maximum
                );
        }

        const float logSumExp =
            maximum +
            std::log(sumExp);

        totalLoss +=
            logSumExp -
            row[target];
    }

    return totalLoss /
        static_cast<float>(
            logits.size()
        );
}

auto CrossEntropy::backward(
    const Matrix& logits,
    const std::vector<std::size_t>& targets
) -> Matrix
{
    if (logits.empty()) {
        throw std::invalid_argument(
            "Logits cannot be empty"
        );
    }

    if (logits.size() != targets.size()) {
        throw std::invalid_argument(
            "Logits and targets size mismatch"
        );
    }

    const std::size_t vocabularySize =
        logits.front().size();

    if (vocabularySize == 0) {
        throw std::invalid_argument(
            "Vocabulary size cannot be zero"
        );
    }

    Matrix gradients(
        logits.size(),
        std::vector<float>(
            vocabularySize,
            0.0F
        )
    );

    const float scale =
        1.0F /
        static_cast<float>(
            logits.size()
        );

    for (std::size_t position = 0;
         position < logits.size();
         ++position) {

        if (logits[position].size() != vocabularySize) {
            throw std::invalid_argument(
                "Inconsistent logits dimensions"
            );
        }

        const auto target =
            targets[position];

        if (target >= vocabularySize) {
            throw std::out_of_range(
                "Target token ID outside vocabulary"
            );
        }

        const auto probabilities =
            softmax(
                logits[position]
            );

        for (std::size_t token = 0;
             token < vocabularySize;
             ++token) {

            gradients[position][token] =
                probabilities[token] * scale;
        }

        gradients[position][target] -=
            scale;
    }

    return gradients;
}

}