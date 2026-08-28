#include "training/Model.hpp"

namespace training {
auto Model::forward(
    const std::vector<std::size_t>& input
) const -> Matrix
{
    const auto tokenEmbeddings =
        embedding_.encode(input);

    const auto positioned =
        positionalEmbedding_.encode(
            tokenEmbeddings
        );

    const auto transformed =
        transformer_.forward(
            positioned
        );

    return lmHead_.forward(
        transformed
    );
}
}