#pragma once

#include <cstddef>
#include <vector>

namespace training {

using Matrix = std::vector<std::vector<float>>;

class CausalSelfAttention {
public:
    explicit CausalSelfAttention(
        std::size_t dimension
    );

    [[nodiscard]]
    auto forward(
        const Matrix& input
    ) const -> Matrix;

    struct BackwardResult {
        Matrix input;

        Matrix queryWeights;
        Matrix keyWeights;
        Matrix valueWeights;
    };

    [[nodiscard]]
    auto backward(
        const Matrix& input,
        const Matrix& gradient
    ) const -> BackwardResult;

    public:

    [[nodiscard]]
    auto queryWeights() noexcept
        -> Matrix&;

    [[nodiscard]]
    auto keyWeights() noexcept
        -> Matrix&;

    [[nodiscard]]
    auto valueWeights() noexcept
        -> Matrix&;

    [[nodiscard]]
    auto queryWeights() const noexcept
        -> const Matrix&;

    [[nodiscard]]
    auto keyWeights() const noexcept
        -> const Matrix&;

    [[nodiscard]]
    auto valueWeights() const noexcept
        -> const Matrix&;
private:
    std::size_t dimension_;

    Matrix queryWeights_;
    Matrix keyWeights_;
    Matrix valueWeights_;

    [[nodiscard]]
    auto linear(
        const Matrix& input,
        const Matrix& weights
    ) const -> Matrix;

    [[nodiscard]]
    auto attentionScores(
        const Matrix& query,
        const Matrix& key
    ) const -> Matrix;

    static auto softmax(
        std::vector<float>& values
    ) -> void;

    static auto applyCausalMask(
        Matrix& scores
    ) -> void;    
};


}