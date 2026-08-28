#pragma once

#include "training/Attention.hpp"
#include "training/FeedForward.hpp"
#include "training/LayerNorm.hpp"

#include <cstddef>

namespace training {

class TransformerBlock {
public:
  TransformerBlock(
        std::size_t dimension,
        std::size_t hiddenDimension
    );

    TransformerBlock(const TransformerBlock&) = delete;
    TransformerBlock& operator=(const TransformerBlock&) = delete;

    TransformerBlock(TransformerBlock&&) noexcept = default;
    TransformerBlock& operator=(TransformerBlock&&) noexcept = default;
    
    [[nodiscard]]
    auto forward(
        const Matrix& input
    ) const -> Matrix;

    struct BackwardResult {
        Matrix input;

        Matrix queryWeights;
        Matrix keyWeights;
        Matrix valueWeights;

        Matrix feedForwardInputWeights;
        Matrix feedForwardOutputWeights;

        std::vector<float> feedForwardInputBias;
        std::vector<float> feedForwardOutputBias;
    };

    [[nodiscard]]
    auto backward(
        const Matrix& input,
        const Matrix& gradient
    ) const -> BackwardResult;

    [[nodiscard]]
    auto attention() -> CausalSelfAttention&;

    [[nodiscard]]
    auto feedForward() -> FeedForward&;

    [[nodiscard]]
    auto attentionNorm() -> LayerNorm&;

    [[nodiscard]]
    auto feedForwardNorm() -> LayerNorm&;
private:
    CausalSelfAttention attention_;
    LayerNorm attentionNorm_;

    FeedForward feedForward_;
    LayerNorm feedForwardNorm_;
};

}