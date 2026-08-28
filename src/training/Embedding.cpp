#include "training/Embedding.hpp"

#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>

namespace training {

Embedding::Embedding(
    std::size_t vocabularySize,
    std::size_t embeddingDimension
)
    : vocabularySize_(vocabularySize),
      embeddingDimension_(embeddingDimension),
      weights_(
          vocabularySize,
          std::vector<float>(
              embeddingDimension,
              0.0F
          )
      )
{
    if (vocabularySize == 0) {
        throw std::invalid_argument(
            "Embedding vocabulary size must be greater than zero"
        );
    }

    if (embeddingDimension == 0) {
        throw std::invalid_argument(
            "Embedding dimension must be greater than zero"
        );
    }

    /*
     * Inicialização determinística.
     *
     * Isso facilita os testes porque cada execução
     * produz os mesmos embeddings.
     */
    std::mt19937 generator(42);

    const float limit =
        std::sqrt(
            6.0F /
            static_cast<float>(
                vocabularySize_ +
                embeddingDimension_
            )
        );

    std::uniform_real_distribution<float> distribution(
        -limit,
        limit
    );

    for (auto& row : weights_) {
        for (auto& value : row) {
            value = distribution(generator);
        }
    }
}

auto Embedding::dimension() const noexcept
    -> std::size_t
{
    return embeddingDimension_;
}

auto Embedding::vocabularySize() const noexcept
    -> std::size_t
{
    return vocabularySize_;
}

auto Embedding::lookup(
    std::size_t tokenId
) const
    -> const std::vector<float>&
{
    if (tokenId >= vocabularySize_) {
        throw std::out_of_range(
            "Embedding token ID out of range"
        );
    }

    return weights_[tokenId];
}

auto Embedding::encode(
    const std::vector<std::size_t>& tokenIds
) const
    -> Matrix
{
    Matrix output;

    output.reserve(
        tokenIds.size()
    );

    for (const auto tokenId : tokenIds) {

        output.push_back(
            lookup(tokenId)
        );
    }

    return output;
}

auto Embedding::backward(
    const std::vector<std::size_t>& tokenIds,
    const Matrix& outputGradient
) const
    -> EmbeddingGradients
{
    if (tokenIds.size() != outputGradient.size()) {
        throw std::invalid_argument(
            "Embedding backward sequence length mismatch"
        );
    }

    /*
     * O gradiente possui exatamente o mesmo formato
     * da saída do Embedding:
     *
     * sequenceLength x embeddingDimension
     */
    for (const auto& row : outputGradient) {

        if (row.size() != embeddingDimension_) {
            throw std::invalid_argument(
                "Embedding backward dimension mismatch"
            );
        }
    }

    /*
     * Gradiente dos pesos:
     *
     * dLoss/dW[tokenId] += dLoss/dOutput[position]
     *
     * Se o mesmo token aparecer várias vezes na sequência,
     * os gradientes são acumulados.
     */
    Matrix weightGradients(
        vocabularySize_,
        std::vector<float>(
            embeddingDimension_,
            0.0F
        )
    );

    for (
        std::size_t position = 0;
        position < tokenIds.size();
        ++position
    ) {

        const std::size_t tokenId =
            tokenIds[position];

        if (tokenId >= vocabularySize_) {
            throw std::out_of_range(
                "Embedding backward token ID out of range"
            );
        }

        for (
            std::size_t dimension = 0;
            dimension < embeddingDimension_;
            ++dimension
        ) {

            weightGradients[tokenId][dimension] +=
                outputGradient[position][dimension];
        }
    }

    return EmbeddingGradients{
        std::move(weightGradients)
    };
}

auto Embedding::weights()
    -> Matrix&
{
    return weights_;
}

auto Embedding::weights() const
    -> const Matrix&
{
    return weights_;
}

}