#include "training/Attention.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <stdexcept>

namespace training {

CausalSelfAttention::CausalSelfAttention(
    std::size_t dimension
)
    : dimension_(dimension),
      queryWeights_(
          dimension,
          std::vector<float>(dimension)
      ),
      keyWeights_(
          dimension,
          std::vector<float>(dimension)
      ),
      valueWeights_(
          dimension,
          std::vector<float>(dimension)
      )
{
    if (dimension == 0) {
        throw std::invalid_argument(
            "Attention dimension must be greater than zero"
        );
    }

    std::mt19937 generator(42);

    const float limit =
        std::sqrt(
            6.0F /
            static_cast<float>(
                dimension_ + dimension_
            )
        );

    std::uniform_real_distribution<float> distribution(
        -limit,
        limit
    );

    for (auto& row : queryWeights_) {
        for (auto& value : row) {
            value = distribution(generator);
        }
    }

    for (auto& row : keyWeights_) {
        for (auto& value : row) {
            value = distribution(generator);
        }
    }

    for (auto& row : valueWeights_) {
        for (auto& value : row) {
            value = distribution(generator);
        }
    }
}

auto CausalSelfAttention::linear(
    const Matrix& input,
    const Matrix& weights
) const -> Matrix
{
    if (weights.size() != dimension_) {
        throw std::invalid_argument(
            "Invalid weight matrix"
        );
    }

    Matrix output(
        input.size(),
        std::vector<float>(dimension_, 0.0F)
    );

    for (std::size_t row = 0; row < input.size(); ++row) {

        if (input[row].size() != dimension_) {
            throw std::invalid_argument(
                "Input dimension mismatch"
            );
        }

        for (std::size_t outputDimension = 0;
             outputDimension < dimension_;
             ++outputDimension) {

            float sum = 0.0F;

            for (std::size_t dimension = 0;
                 dimension < dimension_;
                 ++dimension) {

                sum +=
                    input[row][dimension] *
                    weights[dimension][outputDimension];
            }

            output[row][outputDimension] = sum;
        }
    }

    return output;
}

auto CausalSelfAttention::attentionScores(
    const Matrix& query,
    const Matrix& key
) const -> Matrix
{
    if (query.size() != key.size()) {
        throw std::invalid_argument(
            "Query and key sequence lengths differ"
        );
    }

    const auto sequenceLength =
        query.size();

    Matrix scores(
        sequenceLength,
        std::vector<float>(
            sequenceLength,
            0.0F
        )
    );

    const float scale =
        std::sqrt(
            static_cast<float>(dimension_)
        );

    for (std::size_t i = 0;
         i < sequenceLength;
         ++i) {

        for (std::size_t j = 0;
             j < sequenceLength;
             ++j) {

            float dotProduct = 0.0F;

            for (std::size_t dimension = 0;
                 dimension < dimension_;
                 ++dimension) {

                dotProduct +=
                    query[i][dimension] *
                    key[j][dimension];
            }

            scores[i][j] =
                dotProduct / scale;
        }
    }

    return scores;
}

auto CausalSelfAttention::applyCausalMask(
    Matrix& scores
) -> void
{
    const float negativeInfinity =
        -std::numeric_limits<float>::infinity();

    for (std::size_t row = 0;
         row < scores.size();
         ++row) {

        for (std::size_t column = row + 1;
             column < scores[row].size();
             ++column) {

            scores[row][column] =
                negativeInfinity;
        }
    }
}

auto CausalSelfAttention::softmax(
    std::vector<float>& values
) -> void
{
    if (values.empty()) {
        return;
    }

    float maximum =
        -std::numeric_limits<float>::infinity();

    for (const auto value : values) {
        maximum = std::max(
            maximum,
            value
        );
    }

    float sum = 0.0F;

    for (auto& value : values) {
        value =
            std::exp(value - maximum);

        sum += value;
    }

    if (sum == 0.0F) {
        throw std::runtime_error(
            "Softmax produced zero sum"
        );
    }

    for (auto& value : values) {
        value /= sum;
    }
}

auto CausalSelfAttention::forward(
    const Matrix& input
) const -> Matrix
{
    if (input.empty()) {
        return {};
    }

    for (const auto& row : input) {
        if (row.size() != dimension_) {
            throw std::invalid_argument(
                "Attention input dimension mismatch"
            );
        }
    }

    // X -> Q
    const Matrix query =
        linear(
            input,
            queryWeights_
        );

    // X -> K
    const Matrix key =
        linear(
            input,
            keyWeights_
        );

    // X -> V
    const Matrix value =
        linear(
            input,
            valueWeights_
        );

    // QK^T / sqrt(d_k)
    Matrix scores =
        attentionScores(
            query,
            key
        );

    // Prevent looking into the future.
    applyCausalMask(scores);

    // Softmax each attention row.
    for (auto& row : scores) {
        softmax(row);
    }

    // Attention × V
    Matrix output(
        input.size(),
        std::vector<float>(
            dimension_,
            0.0F
        )
    );

    for (std::size_t i = 0;
         i < input.size();
         ++i) {

        for (std::size_t j = 0;
             j < input.size();
             ++j) {

            const float attention =
                scores[i][j];

            for (std::size_t dimension = 0;
                 dimension < dimension_;
                 ++dimension) {

                output[i][dimension] +=
                    attention *
                    value[j][dimension];
            }
        }
    }

    return output;
}

auto CausalSelfAttention::backward(
    const Matrix& input,
    const Matrix& gradient
) const -> BackwardResult
{
    if (input.size() != gradient.size()) {
        throw std::invalid_argument(
            "Attention backward sequence length mismatch"
        );
    }

    if (input.empty()) {
        return {};
    }

    const std::size_t sequenceLength =
        input.size();

    for (const auto& row : input) {
        if (row.size() != dimension_) {
            throw std::invalid_argument(
                "Attention backward input dimension mismatch"
            );
        }
    }

    for (const auto& row : gradient) {
        if (row.size() != dimension_) {
            throw std::invalid_argument(
                "Attention backward gradient dimension mismatch"
            );
        }
    }

    // =========================================================
    // FORWARD RECOMPUTATION
    // =========================================================

    const Matrix query =
        linear(
            input,
            queryWeights_
        );

    const Matrix key =
        linear(
            input,
            keyWeights_
        );

    const Matrix value =
        linear(
            input,
            valueWeights_
        );

    Matrix scores =
        attentionScores(
            query,
            key
        );

    applyCausalMask(
        scores
    );

    for (auto& row : scores) {
        softmax(row);
    }

    // =========================================================
    // INITIALIZE GRADIENTS
    // =========================================================

    Matrix dInput(
        sequenceLength,
        std::vector<float>(
            dimension_,
            0.0F
        )
    );

    Matrix dQuery(
        sequenceLength,
        std::vector<float>(
            dimension_,
            0.0F
        )
    );

    Matrix dKey(
        sequenceLength,
        std::vector<float>(
            dimension_,
            0.0F
        )
    );

    Matrix dValue(
        sequenceLength,
        std::vector<float>(
            dimension_,
            0.0F
        )
    );

    Matrix dScores(
        sequenceLength,
        std::vector<float>(
            sequenceLength,
            0.0F
        )
    );

    // =========================================================
    // OUTPUT = ATTENTION * VALUE
    //
    // output[i][d] =
    //     sum_j attention[i][j] * value[j][d]
    // =========================================================

    for (std::size_t i = 0;
         i < sequenceLength;
         ++i) {

        for (std::size_t j = 0;
             j < sequenceLength;
             ++j) {

            float attention =
                scores[i][j];

            for (std::size_t d = 0;
                 d < dimension_;
                 ++d) {

                // dValue
                dValue[j][d] +=
                    attention *
                    gradient[i][d];

                // dAttention
                dScores[i][j] +=
                    gradient[i][d] *
                    value[j][d];
            }
        }
    }

    // =========================================================
    // SOFTMAX BACKWARD
    //
    // softmax derivative:
    //
    // dx_j =
    //     y_j * (dy_j - sum_k(dy_k * y_k))
    //
    // =========================================================

    for (std::size_t i = 0;
         i < sequenceLength;
         ++i) {

        float dot =
            0.0F;

        for (std::size_t j = 0;
             j <= i;
             ++j) {

            dot +=
                dScores[i][j] *
                scores[i][j];
        }

        for (std::size_t j = 0;
             j <= i;
             ++j) {

            dScores[i][j] =
                scores[i][j] *
                (
                    dScores[i][j] -
                    dot
                );
        }

        // Future positions are masked.
        for (std::size_t j = i + 1;
             j < sequenceLength;
             ++j) {

            dScores[i][j] = 0.0F;
        }
    }

    // =========================================================
    // SCORES = QK^T / sqrt(dimension)
    // =========================================================

    const float scale =
        std::sqrt(
            static_cast<float>(
                dimension_
            )
        );

    for (std::size_t i = 0;
         i < sequenceLength;
         ++i) {

        for (std::size_t j = 0;
             j < sequenceLength;
             ++j) {

            const float scoreGradient =
                dScores[i][j] / scale;

            // dQ[i]
            for (std::size_t d = 0;
                 d < dimension_;
                 ++d) {

                dQuery[i][d] +=
                    scoreGradient *
                    key[j][d];

                // dK[j]
                dKey[j][d] +=
                    scoreGradient *
                    query[i][d];
            }
        }
    }

    // =========================================================
    // Q = XWq
    // K = XWk
    // V = XWv
    // =========================================================

    Matrix dQueryWeights(
        dimension_,
        std::vector<float>(
            dimension_,
            0.0F
        )
    );

    Matrix dKeyWeights(
        dimension_,
        std::vector<float>(
            dimension_,
            0.0F
        )
    );

    Matrix dValueWeights(
        dimension_,
        std::vector<float>(
            dimension_,
            0.0F
        )
    );

    // =========================================================
    // BACKPROP THROUGH Q/K/V LINEAR LAYERS
    // =========================================================

    for (std::size_t row = 0;
         row < sequenceLength;
         ++row) {

        for (std::size_t inputDimension = 0;
             inputDimension < dimension_;
             ++inputDimension) {

            // -------------------------------------------------
            // Query
            // -------------------------------------------------

            for (std::size_t outputDimension = 0;
                 outputDimension < dimension_;
                 ++outputDimension) {

                dQueryWeights[
                    inputDimension
                ][
                    outputDimension
                ] +=
                    input[row][inputDimension] *
                    dQuery[row][outputDimension];

                dInput[row][inputDimension] +=
                    dQuery[row][outputDimension] *
                    queryWeights_[
                        inputDimension
                    ][
                        outputDimension
                    ];
            }

            // -------------------------------------------------
            // Key
            // -------------------------------------------------

            for (std::size_t outputDimension = 0;
                 outputDimension < dimension_;
                 ++outputDimension) {

                dKeyWeights[
                    inputDimension
                ][
                    outputDimension
                ] +=
                    input[row][inputDimension] *
                    dKey[row][outputDimension];

                dInput[row][inputDimension] +=
                    dKey[row][outputDimension] *
                    keyWeights_[
                        inputDimension
                    ][
                        outputDimension
                    ];
            }

            // -------------------------------------------------
            // Value
            // -------------------------------------------------

            for (std::size_t outputDimension = 0;
                 outputDimension < dimension_;
                 ++outputDimension) {

                dValueWeights[
                    inputDimension
                ][
                    outputDimension
                ] +=
                    input[row][inputDimension] *
                    dValue[row][outputDimension];

                dInput[row][inputDimension] +=
                    dValue[row][outputDimension] *
                    valueWeights_[
                        inputDimension
                    ][
                        outputDimension
                    ];
            }
        }
    }

    return BackwardResult{
        dInput,
        dQueryWeights,
        dKeyWeights,
        dValueWeights
    };
}

auto CausalSelfAttention::queryWeights() noexcept
    -> Matrix&
{
    return queryWeights_;
}

auto CausalSelfAttention::keyWeights() noexcept
    -> Matrix&
{
    return keyWeights_;
}

auto CausalSelfAttention::valueWeights() noexcept
    -> Matrix&
{
    return valueWeights_;
}

auto CausalSelfAttention::queryWeights() const noexcept
    -> const Matrix&
{
    return queryWeights_;
}

auto CausalSelfAttention::keyWeights() const noexcept
    -> const Matrix&
{
    return keyWeights_;
}

auto CausalSelfAttention::valueWeights() const noexcept
    -> const Matrix&
{
    return valueWeights_;
}
}