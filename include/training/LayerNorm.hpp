#pragma once

#include <cstddef>
#include <vector>

namespace training {

using Matrix = std::vector<std::vector<float>>;

class LayerNorm {
public:
    explicit LayerNorm(
        std::size_t dimension,
        float epsilon = 1e-5F
    );

    [[nodiscard]]
    auto forward(
        const Matrix& input
    ) const -> Matrix;

    [[nodiscard]]
    auto backward(
        const Matrix& input,
        const Matrix& gradient
    ) const -> Matrix;

private:
    std::size_t dimension_;
    float epsilon_;

    std::vector<float> gamma_;
    std::vector<float> beta_;
};

}