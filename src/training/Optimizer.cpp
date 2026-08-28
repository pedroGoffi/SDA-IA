#include "training/Optimizer.hpp"

#include <stdexcept>

namespace training {

SGD::SGD(
    float learningRate
)
    : learningRate_(learningRate)
{
    if (learningRate <= 0.0F) {
        throw std::invalid_argument(
            "Learning rate must be greater than zero."
        );
    }
}

auto SGD::step(
    Vector& parameters,
    const Vector& gradients
) -> void
{
    if (parameters.size() != gradients.size()) {
        throw std::invalid_argument(
            "Parameter and gradient sizes do not match."
        );
    }

    for (
        std::size_t i = 0;
        i < parameters.size();
        ++i
    ) {
        parameters[i] -=
            learningRate_ * gradients[i];
    }
}

auto SGD::step(
    Matrix& parameters,
    const Matrix& gradients
) -> void
{
    if (parameters.size() != gradients.size()) {
        throw std::invalid_argument(
            "Parameter and gradient row counts do not match."
        );
    }

    for (
        std::size_t row = 0;
        row < parameters.size();
        ++row
    ) {
        if (
            parameters[row].size()
            != gradients[row].size()
        ) {
            throw std::invalid_argument(
                "Parameter and gradient dimensions do not match."
            );
        }

        for (
            std::size_t column = 0;
            column < parameters[row].size();
            ++column
        ) {
            parameters[row][column] -=
                learningRate_
                * gradients[row][column];
        }
    }
}

}