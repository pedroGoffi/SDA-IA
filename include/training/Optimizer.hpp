#pragma once

#include <vector>

namespace training {

using Vector = std::vector<float>;
using Matrix = std::vector<std::vector<float>>;

class SGD {
public:
    explicit SGD(
        float learningRate
    );

    auto step(
        Vector& parameters,
        const Vector& gradients
    ) -> void;

    auto step(
        Matrix& parameters,
        const Matrix& gradients
    ) -> void;

private:
    float learningRate_;
};

}