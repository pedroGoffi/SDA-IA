#include "training/LayerNorm.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace training {

LayerNorm::LayerNorm(
    std::size_t dimension,
    float epsilon
)
    : dimension_(dimension),
      epsilon_(epsilon),
      gamma_(dimension, 1.0F),
      beta_(dimension, 0.0F)
{
    if (dimension == 0) {
        throw std::invalid_argument(
            "LayerNorm dimension must be greater than zero"
        );
    }
}

auto LayerNorm::forward(
    const Matrix& input
) const -> Matrix
{
    Matrix output(
        input.size(),
        std::vector<float>(dimension_)
    );

    for (std::size_t rowIndex = 0;
         rowIndex < input.size();
         ++rowIndex) {

        const auto& row = input[rowIndex];

        if (row.size() != dimension_) {
            throw std::invalid_argument(
                "LayerNorm input dimension mismatch"
            );
        }

        float mean = 0.0F;

        for (const auto value : row) {
            mean += value;
        }

        mean /= static_cast<float>(dimension_);

        float variance = 0.0F;

        for (const auto value : row) {
            const float difference =
                value - mean;

            variance +=
                difference * difference;
        }

        variance /=
            static_cast<float>(dimension_);

        const float inverseStd =
            1.0F /
            std::sqrt(
                variance + epsilon_
            );

        for (std::size_t i = 0;
             i < dimension_;
             ++i) {

            output[rowIndex][i] =
                gamma_[i] *
                (row[i] - mean) *
                inverseStd +
                beta_[i];
        }
    }

    return output;
}

auto LayerNorm::backward(
    const Matrix& input,
    const Matrix& gradient
) const -> Matrix
{
    if (input.size() != gradient.size()) {
        throw std::invalid_argument(
            "LayerNorm backward row count mismatch"
        );
    }

    Matrix output(
        input.size(),
        std::vector<float>(dimension_, 0.0F)
    );

    const float dimension =
        static_cast<float>(dimension_);

    for (std::size_t rowIndex = 0;
         rowIndex < input.size();
         ++rowIndex) {

        const auto& x = input[rowIndex];
        const auto& dy = gradient[rowIndex];

        if (x.size() != dimension_) {
            throw std::invalid_argument(
                "LayerNorm backward input dimension mismatch"
            );
        }

        if (dy.size() != dimension_) {
            throw std::invalid_argument(
                "LayerNorm backward gradient dimension mismatch"
            );
        }

        // ---------------------------------------------------------
        // Mean
        // ---------------------------------------------------------

        float mean = 0.0F;

        for (const float value : x) {
            mean += value;
        }

        mean /= dimension;

        // ---------------------------------------------------------
        // Variance
        // ---------------------------------------------------------

        float variance = 0.0F;

        for (const float value : x) {
            const float difference =
                value - mean;

            variance +=
                difference * difference;
        }

        variance /= dimension;

        const float inverseStd =
            1.0F /
            std::sqrt(
                variance + epsilon_
            );

        // ---------------------------------------------------------
        // Normalized input
        // ---------------------------------------------------------

        std::vector<float> normalized(
            dimension_
        );

        for (std::size_t i = 0;
             i < dimension_;
             ++i) {

            normalized[i] =
                (x[i] - mean) *
                inverseStd;
        }

        // ---------------------------------------------------------
        // Somas utilizadas pela derivada
        // ---------------------------------------------------------

        float sumGradient = 0.0F;
        float sumGradientNormalized = 0.0F;

        for (std::size_t i = 0;
             i < dimension_;
             ++i) {

            const float dxHat =
                dy[i] * gamma_[i];

            sumGradient += dxHat;

            sumGradientNormalized +=
                dxHat * normalized[i];
        }

        // ---------------------------------------------------------
        // Derivada do LayerNorm
        // ---------------------------------------------------------

        for (std::size_t i = 0;
             i < dimension_;
             ++i) {

            const float dxHat =
                dy[i] * gamma_[i];

            output[rowIndex][i] =
                (inverseStd / dimension) *
                (
                    dimension * dxHat
                    - sumGradient
                    - normalized[i] *
                      sumGradientNormalized
                );
        }
    }

    return output;
}

}