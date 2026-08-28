#pragma once

#include "backend/backend.hpp"
#include <cstddef>
#include <mutex>
#include <vector>

namespace training {

using Matrix = std::vector<std::vector<float>>;

class LMHead {
public:
    LMHead(
        std::size_t inputDimension,
        std::size_t vocabularySize
    );
    
    ~LMHead();
    LMHead(const LMHead&) = delete;
    LMHead& operator=(const LMHead&) = delete;

    LMHead(LMHead&&) noexcept = default;
    LMHead& operator=(LMHead&&) noexcept = default;
    [[nodiscard]]
    auto forward(
        const Matrix& input
    ) const -> Matrix;

    struct Gradients {
        Matrix input;
        Matrix weights;
        std::vector<float> bias;
    };

    [[nodiscard]]
    auto backward(
        const Matrix& input,
        const Matrix& gradOutput
    ) const -> Gradients;

    [[nodiscard]]
    auto weights() -> Matrix&;

    [[nodiscard]]
    auto bias() -> std::vector<float>&;

private:
    std::size_t inputDimension_;
    std::size_t vocabularySize_;

    Matrix weights_;
    std::vector<float> bias_;

    mutable Backend backend_;
    mutable std::mutex mutex_;

    mutable float* deviceWeights_ = nullptr;
    mutable float* deviceBias_ = nullptr;
    mutable bool weightsDirty_ = true;

    // Pressupõe que mutex_ já está travado pelo chamador.
    auto ensureWeightsOnDevice() const -> void;

    auto markWeightsDirty() noexcept -> void;
};

}