#include "training/TransformerBlock.hpp"

#include <cstddef>
#include <stdexcept>

namespace training {

TransformerBlock::TransformerBlock(
    std::size_t dimension,
    std::size_t hiddenDimension
)
    : attention_(dimension),
      attentionNorm_(dimension),
      feedForward_(
          dimension,
          hiddenDimension
      ),
      feedForwardNorm_(dimension)
{
}

auto TransformerBlock::forward(
    const Matrix& input
) const -> Matrix
{
    const Matrix attention =
        attention_.forward(input);

    if (attention.size() != input.size()) {
        throw std::runtime_error(
            "Attention changed sequence length"
        );
    }

    Matrix residualAttention = input;

    for (std::size_t row = 0;
         row < input.size();
         ++row) {

        for (std::size_t column = 0;
             column < input[row].size();
             ++column) {

            residualAttention[row][column] +=
                attention[row][column];
        }
    }

    const Matrix normalizedAttention =
        attentionNorm_.forward(
            residualAttention
        );

    const Matrix feedForward =
        feedForward_.forward(
            normalizedAttention
        );

    Matrix residualFeedForward =
        normalizedAttention;

    for (std::size_t row = 0;
         row < residualFeedForward.size();
         ++row) {

        for (std::size_t column = 0;
             column < residualFeedForward[row].size();
             ++column) {

            residualFeedForward[row][column] +=
                feedForward[row][column];
        }
    }

    return feedForwardNorm_.forward(
        residualFeedForward
    );
}

auto TransformerBlock::backward(
    const Matrix& input,
    const Matrix& gradient
) const -> BackwardResult
{
    if (input.size() != gradient.size()) {
        throw std::invalid_argument(
            "TransformerBlock backward sequence length mismatch"
        );
    }

    if (input.empty()) {
        return {};
    }

    // =========================================================
    // RECONSTRUIR FORWARD
    // =========================================================

    const Matrix attention =
        attention_.forward(input);

    Matrix residualAttention = input;

    for (std::size_t row = 0;
         row < input.size();
         ++row) {

        for (std::size_t column = 0;
             column < input[row].size();
             ++column) {

            residualAttention[row][column] +=
                attention[row][column];
        }
    }

    const Matrix normalizedAttention =
        attentionNorm_.forward(
            residualAttention
        );

    const Matrix feedForward =
        feedForward_.forward(
            normalizedAttention
        );

    Matrix residualFeedForward =
        normalizedAttention;

    for (std::size_t row = 0;
         row < normalizedAttention.size();
         ++row) {

        for (std::size_t column = 0;
             column < normalizedAttention[row].size();
             ++column) {

            residualFeedForward[row][column] +=
                feedForward[row][column];
        }
    }

    // =========================================================
    // FINAL LAYERNORM BACKWARD
    // =========================================================

    const Matrix dResidualFeedForward =
        feedForwardNorm_.backward(
            residualFeedForward,
            gradient
        );

    // =========================================================
    // RESIDUAL 2
    //
    // residualFeedForward =
    //     normalizedAttention + feedForward
    //
    // Portanto o mesmo gradiente segue para os dois caminhos.
    // =========================================================

    const Matrix dNormalizedFromResidual =
        dResidualFeedForward;

    const Matrix dFeedForward =
        dResidualFeedForward;

    // =========================================================
    // FEED FORWARD BACKWARD
    // =========================================================

    const auto feedForwardGradients =
        feedForward_.backward(
            normalizedAttention,
            dFeedForward
        );

    // =========================================================
    // SOMAR GRADIENTES DO RESIDUAL
    // =========================================================

    Matrix dNormalizedAttention =
        dNormalizedFromResidual;

    for (std::size_t row = 0;
         row < dNormalizedAttention.size();
         ++row) {

        for (std::size_t column = 0;
             column < dNormalizedAttention[row].size();
             ++column) {

            dNormalizedAttention[row][column] +=
                feedForwardGradients.input[row][column];
        }
    }

    // =========================================================
    // FIRST LAYERNORM BACKWARD
    // =========================================================

    const Matrix dResidualAttention =
        attentionNorm_.backward(
            residualAttention,
            dNormalizedAttention
        );

    // =========================================================
    // RESIDUAL 1
    //
    // residualAttention =
    //     input + attention
    // =========================================================

    const Matrix dInputFromResidual =
        dResidualAttention;

    const Matrix dAttention =
        dResidualAttention;

    // =========================================================
    // ATTENTION BACKWARD
    // =========================================================

    const auto attentionGradients =
        attention_.backward(
            input,
            dAttention
        );

    // =========================================================
    // FINAL INPUT GRADIENT
    // =========================================================

    Matrix dInput =
        dInputFromResidual;

    for (std::size_t row = 0;
         row < dInput.size();
         ++row) {

        for (std::size_t column = 0;
             column < dInput[row].size();
             ++column) {

            dInput[row][column] +=
                attentionGradients.input[row][column];
        }
    }

    // =========================================================
    // RESULT
    // =========================================================

    return BackwardResult{
        dInput,

        attentionGradients.queryWeights,
        attentionGradients.keyWeights,
        attentionGradients.valueWeights,

        feedForwardGradients.inputWeights,
        feedForwardGradients.outputWeights,

        feedForwardGradients.inputBias,
        feedForwardGradients.outputBias
    };
}

auto TransformerBlock::attention()
    -> CausalSelfAttention&
{
    return attention_;
}

auto TransformerBlock::feedForward()
    -> FeedForward&
{
    return feedForward_;
}

auto TransformerBlock::attentionNorm()
    -> LayerNorm&
{
    return attentionNorm_;
}

auto TransformerBlock::feedForwardNorm()
    -> LayerNorm&
{
    return feedForwardNorm_;
}
}