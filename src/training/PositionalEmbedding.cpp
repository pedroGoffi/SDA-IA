#include "training/PositionalEmbedding.hpp"

#include <cstddef>
#include <random>
#include <stdexcept>

namespace training {

PositionalEmbedding::PositionalEmbedding(
    std::size_t sequenceLength,
    std::size_t embeddingDimension
)
    : sequenceLength_(sequenceLength),
      embeddingDimension_(embeddingDimension),
      positions_(
          sequenceLength,
          std::vector<float>(embeddingDimension)
      )
{
    if (sequenceLength == 0) {
        throw std::invalid_argument(
            "Sequence length must be greater than zero"
        );
    }

    if (embeddingDimension == 0) {
        throw std::invalid_argument(
            "Embedding dimension must be greater than zero"
        );
    }

    std::mt19937 generator(42);

    const float limit =
        1.0F /
        static_cast<float>(embeddingDimension_);

    std::uniform_real_distribution<float> distribution(
        -limit,
        limit
    );

    for (auto& position : positions_) {
        for (auto& value : position) {
            value = distribution(generator);
        }
    }
}

auto PositionalEmbedding::encode(
    const std::vector<std::vector<float>>& embeddings
) const
    -> std::vector<std::vector<float>>
{
    if (embeddings.size() > sequenceLength_) {
        throw std::invalid_argument(
            "Input sequence exceeds positional embedding length"
        );
    }

    std::vector<std::vector<float>> result =
        embeddings;

    for (std::size_t position = 0;
         position < embeddings.size();
         ++position) {

        if (embeddings[position].size() !=
            embeddingDimension_) {

            throw std::invalid_argument(
                "Embedding dimension mismatch"
            );
        }

        for (std::size_t dimension = 0;
             dimension < embeddingDimension_;
             ++dimension) {

            result[position][dimension] +=
                positions_[position][dimension];
        }
    }

    return result;
}

}