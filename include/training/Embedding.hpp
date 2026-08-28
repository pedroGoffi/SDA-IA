#pragma once

#include <cstddef>
#include <vector>

namespace training {

using Matrix = std::vector<std::vector<float>>;

struct EmbeddingGradients {
    Matrix weights;
};

class Embedding {
public:
    Embedding(
        std::size_t vocabularySize,
        std::size_t embeddingDimension
    );

    [[nodiscard]]
    auto dimension() const noexcept
        -> std::size_t;

    [[nodiscard]]
    auto vocabularySize() const noexcept
        -> std::size_t;

    [[nodiscard]]
    auto lookup(std::size_t tokenId) const
        -> const std::vector<float>&;

    [[nodiscard]]
    auto encode(
        const std::vector<std::size_t>& tokenIds
    ) const
        -> Matrix;

    /*
     * Backward do Embedding.
     *
     * tokenIds:
     *   tokens usados no forward.
     *
     * outputGradient:
     *   dLoss/dEmbeddingOutput
     *
     * Retorna:
     *   dLoss/dEmbeddingWeights
     */
    [[nodiscard]]
    auto backward(
        const std::vector<std::size_t>& tokenIds,
        const Matrix& outputGradient
    ) const
        -> EmbeddingGradients;

    [[nodiscard]]
    auto weights() -> Matrix&;

    [[nodiscard]]
    auto weights() const -> const Matrix&;
private:
    std::size_t vocabularySize_;
    std::size_t embeddingDimension_;

    Matrix weights_;
};

}