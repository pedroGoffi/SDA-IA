#pragma once

#include <cstddef>
#include <vector>

namespace training {

using Matrix = std::vector<std::vector<float>>;

class CrossEntropy {
public:
    [[nodiscard]]
    static auto forward(
        const Matrix& logits,
        const std::vector<std::size_t>& targets
    ) -> float;

    [[nodiscard]]
    static auto backward(
        const Matrix& logits,
        const std::vector<std::size_t>& targets
    ) -> Matrix;

private:
    [[nodiscard]]
    static auto softmax(
        const std::vector<float>& logits
    ) -> std::vector<float>;
};

}