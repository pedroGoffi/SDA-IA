#include "training/LMHead.hpp"

#include <cstddef>
#include <mutex>
#include <random>
#include <stdexcept>
#include <utility>

namespace training {

LMHead::LMHead(
    std::size_t inputDimension,
    std::size_t vocabularySize
)
    : inputDimension_(inputDimension),
      vocabularySize_(vocabularySize),
      weights_(
          inputDimension,
          std::vector<float>(vocabularySize)
      ),
      bias_(
          vocabularySize,
          0.0F
      )
{
    if (
        inputDimension == 0 ||
        vocabularySize == 0
    ) {
        throw std::invalid_argument(
            "LMHead dimensions must be greater than zero"
        );
    }

    backend_.initialize();

    std::mt19937 generator(42);

    std::uniform_real_distribution<float> distribution(
        -0.02F,
        0.02F
    );

    for (auto& row : weights_) {
        for (auto& value : row) {
            value = distribution(generator);
        }
    }
}

LMHead::~LMHead()
{
    if (deviceWeights_ != nullptr) {
        backend_.deallocate(deviceWeights_);
    }

    if (deviceBias_ != nullptr) {
        backend_.deallocate(deviceBias_);
    }
}

auto LMHead::ensureWeightsOnDevice() const -> void
{
    if (deviceWeights_ == nullptr) {
        deviceWeights_ =
            backend_.allocate(
                inputDimension_ * vocabularySize_
            );

        deviceBias_ =
            backend_.allocate(
                vocabularySize_
            );
    }

    if (weightsDirty_) {
        backend_.upload(weights_, deviceWeights_);
        backend_.upload(bias_, deviceBias_);

        weightsDirty_ = false;
    }
}

auto LMHead::markWeightsDirty() noexcept -> void
{
    weightsDirty_ = true;
}

auto LMHead::forward(
    const Matrix& input
) const -> Matrix
{
    if (input.empty()) {
        throw std::invalid_argument(
            "LMHead input cannot be empty"
        );
    }

    for (const auto& row : input) {
        if (row.size() != inputDimension_) {
            throw std::invalid_argument(
                "LMHead input dimension mismatch"
            );
        }
    }

    std::lock_guard<std::mutex> lock(mutex_);

    ensureWeightsOnDevice();

    const std::size_t rows = input.size();

    float* deviceInput =
        backend_.allocate(rows * inputDimension_);

    float* deviceOutput =
        backend_.allocate(rows * vocabularySize_);

    try {

        backend_.upload(input, deviceInput);

        backend_.matmul(
            deviceInput,
            deviceWeights_,
            deviceOutput,
            rows,
            vocabularySize_,
            inputDimension_
        );

        backend_.synchronize();

        Matrix output(
            rows,
            std::vector<float>(vocabularySize_, 0.0F)
        );

        backend_.download(deviceOutput, output);

        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t token = 0; token < vocabularySize_; ++token) {
                output[row][token] += bias_[token];
            }
        }

        backend_.deallocate(deviceInput);
        backend_.deallocate(deviceOutput);

        return output;
    }
    catch (...) {

        backend_.deallocate(deviceInput);
        backend_.deallocate(deviceOutput);

        throw;
    }
}

auto LMHead::backward(
    const Matrix& input,
    const Matrix& gradOutput
) const -> Gradients
{
    if (input.size() != gradOutput.size()) {
        throw std::invalid_argument(
            "LMHead backward sequence mismatch"
        );
    }

    if (input.empty()) {
        throw std::invalid_argument(
            "LMHead backward input cannot be empty"
        );
    }

    for (const auto& row : input) {
        if (row.size() != inputDimension_) {
            throw std::invalid_argument(
                "LMHead input dimension mismatch"
            );
        }
    }

    for (const auto& row : gradOutput) {
        if (row.size() != vocabularySize_) {
            throw std::invalid_argument(
                "LMHead gradient dimension mismatch"
            );
        }
    }

    std::lock_guard<std::mutex> lock(mutex_);

    ensureWeightsOnDevice();

    const std::size_t rows = input.size();

    float* deviceInput =
        backend_.allocate(rows * inputDimension_);

    float* deviceGradOutput =
        backend_.allocate(rows * vocabularySize_);

    float* deviceGradInput =
        backend_.allocate(rows * inputDimension_);

    float* deviceGradWeights =
        backend_.allocate(inputDimension_ * vocabularySize_);

    try {

        backend_.upload(input, deviceInput);
        backend_.upload(gradOutput, deviceGradOutput);

        backend_.matmulTransposeB(
            deviceGradOutput,
            deviceWeights_,
            deviceGradInput,
            rows,
            inputDimension_,
            vocabularySize_
        );

        backend_.matmulTransposeA(
            deviceInput,
            deviceGradOutput,
            deviceGradWeights,
            inputDimension_,
            vocabularySize_,
            rows
        );

        backend_.synchronize();

        Matrix gradInput(
            rows,
            std::vector<float>(inputDimension_, 0.0F)
        );

        Matrix gradWeights(
            inputDimension_,
            std::vector<float>(vocabularySize_, 0.0F)
        );

        backend_.download(deviceGradInput, gradInput);
        backend_.download(deviceGradWeights, gradWeights);

        std::vector<float> gradBias(vocabularySize_, 0.0F);

        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t token = 0; token < vocabularySize_; ++token) {
                gradBias[token] += gradOutput[row][token];
            }
        }

        backend_.deallocate(deviceInput);
        backend_.deallocate(deviceGradOutput);
        backend_.deallocate(deviceGradInput);
        backend_.deallocate(deviceGradWeights);

        return {
            std::move(gradInput),
            std::move(gradWeights),
            std::move(gradBias)
        };
    }
    catch (...) {

        backend_.deallocate(deviceInput);
        backend_.deallocate(deviceGradOutput);
        backend_.deallocate(deviceGradInput);
        backend_.deallocate(deviceGradWeights);

        throw;
    }
}

auto LMHead::weights() -> Matrix&
{
    markWeightsDirty();
    return weights_;
}

auto LMHead::bias() -> std::vector<float>&
{
    return bias_;
}

}