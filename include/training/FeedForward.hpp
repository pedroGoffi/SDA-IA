#pragma once

#include "backend/backend.hpp"

#include <cstddef>
#include <mutex>
#include <vector>

namespace training {

using Matrix = std::vector<std::vector<float>>;

class FeedForward {
public:
    FeedForward(
        std::size_t dimension,
        std::size_t hiddenDimension
    );

    ~FeedForward();

    FeedForward(const FeedForward&) = delete;
    auto operator=(const FeedForward&) -> FeedForward& = delete;

    FeedForward(FeedForward&&) = delete;
    auto operator=(FeedForward&&) -> FeedForward& = delete;

    [[nodiscard]]
    auto forward(
        const Matrix& input
    ) const -> Matrix;

    struct Gradients {
        Matrix input;

        Matrix inputWeights;
        Matrix outputWeights;

        std::vector<float> inputBias;
        std::vector<float> outputBias;
    };

    [[nodiscard]]
    auto backward(
        const Matrix& input,
        const Matrix& gradOutput
    ) const -> Gradients;

    [[nodiscard]]
    auto inputWeights() noexcept
        -> Matrix&;

    [[nodiscard]]
    auto outputWeights() noexcept
        -> Matrix&;

    [[nodiscard]]
    auto inputBias() noexcept
        -> std::vector<float>&;

    [[nodiscard]]
    auto outputBias() noexcept
        -> std::vector<float>&;

    [[nodiscard]]
    auto inputWeights() const noexcept
        -> const Matrix&;

    [[nodiscard]]
    auto outputWeights() const noexcept
        -> const Matrix&;

    [[nodiscard]]
    auto inputBias() const noexcept
        -> const std::vector<float>&;

    [[nodiscard]]
    auto outputBias() const noexcept
        -> const std::vector<float>&;

private:
    std::size_t dimension_;
    std::size_t hiddenDimension_;

    Matrix inputWeights_;
    Matrix outputWeights_;

    std::vector<float> inputBias_;
    std::vector<float> outputBias_;

    mutable Backend backend_;
    mutable std::mutex mutex_;

    // Buffers de pesos residentes na GPU. Alocados uma única vez e
    // reaproveitados; só são re-subidos quando weightsDirty_ = true.
    mutable float* deviceInputWeights_ = nullptr;
    mutable float* deviceOutputWeights_ = nullptr;
    mutable bool weightsDirty_ = true;

    // Pressupõe que mutex_ já está travado pelo chamador.
    auto ensureWeightsOnDevice() const -> void;

    auto markWeightsDirty() noexcept -> void;
};

}