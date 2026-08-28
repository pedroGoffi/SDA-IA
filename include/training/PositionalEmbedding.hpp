#pragma once
#include <cstddef>
#include <vector>
namespace training {

class PositionalEmbedding {
public:
    PositionalEmbedding(
        std::size_t sequenceLength,
        std::size_t embeddingDimension
    );

    auto encode(
        const std::vector<std::vector<float>>& embeddings
    ) const
        -> std::vector<std::vector<float>>;

private:
    std::size_t sequenceLength_;
    std::size_t embeddingDimension_;

    std::vector<std::vector<float>> positions_;
};

}