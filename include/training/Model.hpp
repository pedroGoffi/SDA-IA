#include "training/Attention.hpp"
#include "training/Embedding.hpp"
#include "training/PositionalEmbedding.hpp"
#include "training/LMHead.hpp"
#include "training/TransformerBlock.hpp"
#include <cstddef>
namespace training {

class Model {
public:
    Model(
        std::size_t vocabularySize,
        std::size_t embeddingDimension,
        std::size_t feedForwardDimension,
        std::size_t sequenceLength
    );

    [[nodiscard]]
    auto forward(
        const std::vector<std::size_t>& input
    ) const -> Matrix;

private:
    Embedding embedding_;
    PositionalEmbedding positionalEmbedding_;
    TransformerBlock transformer_;
    LMHead lmHead_;
};

}