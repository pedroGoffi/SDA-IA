#include "training/FeedForward.hpp"

#include <cstddef>
#include <mutex>
#include <random>
#include <stdexcept>
#include <utility>

namespace training {

FeedForward::FeedForward(
    std::size_t dimension,
    std::size_t hiddenDimension
)
    : dimension_(dimension),
      hiddenDimension_(hiddenDimension),
      inputWeights_(
          dimension,
          std::vector<float>(hiddenDimension)
      ),
      outputWeights_(
          hiddenDimension,
          std::vector<float>(dimension)
      ),
      inputBias_(
          hiddenDimension,
          0.0F
      ),
      outputBias_(
          dimension,
          0.0F
      )
{
    if (
        dimension == 0 ||
        hiddenDimension == 0
    ) {
        throw std::invalid_argument(
            "FeedForward dimensions must be greater than zero"
        );
    }

    backend_.initialize();

    std::mt19937 generator(42);

    const float limit =
        std::sqrt(
            6.0F /
            static_cast<float>(
                dimension + hiddenDimension
            )
        );

    std::uniform_real_distribution<float> distribution(
        -limit,
        limit
    );

    for (auto& row : inputWeights_) {
        for (auto& value : row) {
            value = distribution(generator);
        }
    }

    for (auto& row : outputWeights_) {
        for (auto& value : row) {
            value = distribution(generator);
        }
    }
}

FeedForward::~FeedForward()
{
    if (deviceInputWeights_ != nullptr) {
        backend_.deallocate(deviceInputWeights_);
    }

    if (deviceOutputWeights_ != nullptr) {
        backend_.deallocate(deviceOutputWeights_);
    }
}

auto FeedForward::ensureWeightsOnDevice() const -> void
{
    if (deviceInputWeights_ == nullptr) {
        deviceInputWeights_ =
            backend_.allocate(
                dimension_ * hiddenDimension_
            );

        deviceOutputWeights_ =
            backend_.allocate(
                hiddenDimension_ * dimension_
            );
    }

    if (weightsDirty_) {
        backend_.upload(
            inputWeights_,
            deviceInputWeights_
        );

        backend_.upload(
            outputWeights_,
            deviceOutputWeights_
        );

        weightsDirty_ = false;
    }
}

auto FeedForward::markWeightsDirty() noexcept -> void
{
    weightsDirty_ = true;
}

auto FeedForward::forward(
    const Matrix& input
) const -> Matrix
{
    if (input.empty()) {
        return {};
    }

    for (const auto& row : input) {
        if (row.size() != dimension_) {
            throw std::invalid_argument(
                "FeedForward input dimension mismatch"
            );
        }
    }

    std::lock_guard<std::mutex> lock(mutex_);

    ensureWeightsOnDevice();

    const std::size_t rows = input.size();

    float* deviceInput =
        backend_.allocate(rows * dimension_);

    float* deviceHiddenLinear =
        backend_.allocate(rows * hiddenDimension_);

    float* deviceHiddenActivated =
        backend_.allocate(rows * hiddenDimension_);

    float* deviceOutput =
        backend_.allocate(rows * dimension_);

    try {

        backend_.upload(input, deviceInput);

        // hidden = input x inputWeights   [rows x hidden]
        backend_.matmul(
            deviceInput,
            deviceInputWeights_,
            deviceHiddenLinear,
            rows,
            hiddenDimension_,
            dimension_
        );

        backend_.synchronize();

        // O bias é somado na CPU (custo O(rows*hidden), desprezível
        // perto do matmul) e reenviado para a GPU antes do GELU, para
        // que o kernel veja exatamente o mesmo valor que o backward
        // vai recomputar depois.
        Matrix hiddenLinear(
            rows,
            std::vector<float>(hiddenDimension_, 0.0F)
        );

        backend_.download(deviceHiddenLinear, hiddenLinear);

        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t h = 0; h < hiddenDimension_; ++h) {
                hiddenLinear[row][h] += inputBias_[h];
            }
        }

        backend_.upload(hiddenLinear, deviceHiddenLinear);

        backend_.gelu(
            deviceHiddenLinear,
            deviceHiddenActivated,
            rows * hiddenDimension_
        );

        backend_.synchronize();

        // output = hiddenActivated x outputWeights   [rows x dim]
        backend_.matmul(
            deviceHiddenActivated,
            deviceOutputWeights_,
            deviceOutput,
            rows,
            dimension_,
            hiddenDimension_
        );

        backend_.synchronize();

        Matrix output(
            rows,
            std::vector<float>(dimension_, 0.0F)
        );

        backend_.download(deviceOutput, output);

        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t d = 0; d < dimension_; ++d) {
                output[row][d] += outputBias_[d];
            }
        }

        backend_.deallocate(deviceInput);
        backend_.deallocate(deviceHiddenLinear);
        backend_.deallocate(deviceHiddenActivated);
        backend_.deallocate(deviceOutput);

        return output;
    }
    catch (...) {

        backend_.deallocate(deviceInput);
        backend_.deallocate(deviceHiddenLinear);
        backend_.deallocate(deviceHiddenActivated);
        backend_.deallocate(deviceOutput);

        throw;
    }
}

auto FeedForward::backward(
    const Matrix& input,
    const Matrix& gradOutput
) const -> Gradients
{
    if (input.size() != gradOutput.size()) {
        throw std::invalid_argument(
            "FeedForward backward sequence mismatch"
        );
    }

    if (input.empty()) {
        return {};
    }

    for (const auto& row : input) {
        if (row.size() != dimension_) {
            throw std::invalid_argument(
                "FeedForward input dimension mismatch"
            );
        }
    }

    for (const auto& row : gradOutput) {
        if (row.size() != dimension_) {
            throw std::invalid_argument(
                "FeedForward gradient dimension mismatch"
            );
        }
    }

    std::lock_guard<std::mutex> lock(mutex_);

    ensureWeightsOnDevice();

    const std::size_t rows = input.size();

    float* deviceInput =
        backend_.allocate(rows * dimension_);

    float* deviceHiddenLinear =
        backend_.allocate(rows * hiddenDimension_);

    float* deviceHiddenActivated =
        backend_.allocate(rows * hiddenDimension_);

    float* deviceGradOutput =
        backend_.allocate(rows * dimension_);

    float* deviceGradOutputWeights =
        backend_.allocate(hiddenDimension_ * dimension_);

    float* deviceGradHiddenActivated =
        backend_.allocate(rows * hiddenDimension_);

    float* deviceGradHiddenLinear =
        backend_.allocate(rows * hiddenDimension_);

    float* deviceGradInputWeights =
        backend_.allocate(dimension_ * hiddenDimension_);

    float* deviceGradInput =
        backend_.allocate(rows * dimension_);

    try {

        // =====================================================
        // RECOMPUTAÇÃO DO FORWARD
        // =====================================================

        backend_.upload(input, deviceInput);

        backend_.matmul(
            deviceInput,
            deviceInputWeights_,
            deviceHiddenLinear,
            rows,
            hiddenDimension_,
            dimension_
        );

        backend_.synchronize();

        Matrix hiddenLinear(
            rows,
            std::vector<float>(hiddenDimension_, 0.0F)
        );

        backend_.download(deviceHiddenLinear, hiddenLinear);

        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t h = 0; h < hiddenDimension_; ++h) {
                hiddenLinear[row][h] += inputBias_[h];
            }
        }

        backend_.upload(hiddenLinear, deviceHiddenLinear);

        backend_.gelu(
            deviceHiddenLinear,
            deviceHiddenActivated,
            rows * hiddenDimension_
        );

        backend_.upload(gradOutput, deviceGradOutput);

        backend_.synchronize();

        // =====================================================
        // SEGUNDA CAMADA
        //
        // dOutputWeights = hiddenActivated^T x gradOutput
        // dHiddenActivated = gradOutput x outputWeights^T
        // =====================================================

        backend_.matmulTransposeA(
            deviceHiddenActivated,
            deviceGradOutput,
            deviceGradOutputWeights,
            hiddenDimension_,
            dimension_,
            rows
        );

        backend_.matmulTransposeB(
            deviceGradOutput,
            deviceOutputWeights_,
            deviceGradHiddenActivated,
            rows,
            hiddenDimension_,
            dimension_
        );

        backend_.synchronize();

        // =====================================================
        // GELU BACKWARD (elementwise, direto na GPU)
        // =====================================================

        backend_.geluBackward(
            deviceHiddenLinear,
            deviceGradHiddenActivated,
            deviceGradHiddenLinear,
            rows * hiddenDimension_
        );

        backend_.synchronize();

        // =====================================================
        // PRIMEIRA CAMADA
        //
        // dInputWeights = input^T x gradHiddenLinear
        // dInput = gradHiddenLinear x inputWeights^T
        // =====================================================

        backend_.matmulTransposeA(
            deviceInput,
            deviceGradHiddenLinear,
            deviceGradInputWeights,
            dimension_,
            hiddenDimension_,
            rows
        );

        backend_.matmulTransposeB(
            deviceGradHiddenLinear,
            deviceInputWeights_,
            deviceGradInput,
            rows,
            dimension_,
            hiddenDimension_
        );

        backend_.synchronize();

        // =====================================================
        // DOWNLOAD
        // =====================================================

        Matrix gradOutputWeights(
            hiddenDimension_,
            std::vector<float>(dimension_, 0.0F)
        );

        backend_.download(deviceGradOutputWeights, gradOutputWeights);

        Matrix gradInputWeights(
            dimension_,
            std::vector<float>(hiddenDimension_, 0.0F)
        );

        backend_.download(deviceGradInputWeights, gradInputWeights);

        Matrix gradInput(
            rows,
            std::vector<float>(dimension_, 0.0F)
        );

        backend_.download(deviceGradInput, gradInput);

        Matrix gradHiddenLinear(
            rows,
            std::vector<float>(hiddenDimension_, 0.0F)
        );

        backend_.download(deviceGradHiddenLinear, gradHiddenLinear);

        // =====================================================
        // BIASES (reduções baratas, feitas na CPU)
        // =====================================================

        std::vector<float> gradOutputBias(dimension_, 0.0F);

        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t d = 0; d < dimension_; ++d) {
                gradOutputBias[d] += gradOutput[row][d];
            }
        }

        std::vector<float> gradInputBias(hiddenDimension_, 0.0F);

        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t h = 0; h < hiddenDimension_; ++h) {
                gradInputBias[h] += gradHiddenLinear[row][h];
            }
        }

        backend_.deallocate(deviceInput);
        backend_.deallocate(deviceHiddenLinear);
        backend_.deallocate(deviceHiddenActivated);
        backend_.deallocate(deviceGradOutput);
        backend_.deallocate(deviceGradOutputWeights);
        backend_.deallocate(deviceGradHiddenActivated);
        backend_.deallocate(deviceGradHiddenLinear);
        backend_.deallocate(deviceGradInputWeights);
        backend_.deallocate(deviceGradInput);

        return Gradients{
            std::move(gradInput),
            std::move(gradInputWeights),
            std::move(gradOutputWeights),
            std::move(gradInputBias),
            std::move(gradOutputBias)
        };
    }
    catch (...) {

        backend_.deallocate(deviceInput);
        backend_.deallocate(deviceHiddenLinear);
        backend_.deallocate(deviceHiddenActivated);
        backend_.deallocate(deviceGradOutput);
        backend_.deallocate(deviceGradOutputWeights);
        backend_.deallocate(deviceGradHiddenActivated);
        backend_.deallocate(deviceGradHiddenLinear);
        backend_.deallocate(deviceGradInputWeights);
        backend_.deallocate(deviceGradInput);

        throw;
    }
}

auto FeedForward::inputWeights() noexcept -> Matrix&
{
    markWeightsDirty();
    return inputWeights_;
}

auto FeedForward::outputWeights() noexcept -> Matrix&
{
    markWeightsDirty();
    return outputWeights_;
}

auto FeedForward::inputBias() noexcept -> std::vector<float>&
{
    return inputBias_;
}

auto FeedForward::outputBias() noexcept -> std::vector<float>&
{
    return outputBias_;
}

auto FeedForward::inputWeights() const noexcept -> const Matrix&
{
    return inputWeights_;
}

auto FeedForward::outputWeights() const noexcept -> const Matrix&
{
    return outputWeights_;
}

auto FeedForward::inputBias() const noexcept -> const std::vector<float>&
{
    return inputBias_;
}

auto FeedForward::outputBias() const noexcept -> const std::vector<float>&
{
    return outputBias_;
}

}