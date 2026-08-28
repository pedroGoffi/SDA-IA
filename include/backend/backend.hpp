#pragma once

#include "training/Attention.hpp"

#include <CL/cl.h>

#include <cstddef>
#include <string>
#include <vector>

namespace training {

class Backend {
public:
    Backend();

    ~Backend();

    Backend(const Backend&) = delete;
    auto operator=(const Backend&) -> Backend& = delete;

    Backend(Backend&&) = delete;
    auto operator=(Backend&&) -> Backend& = delete;

    // =========================================================
    // Device
    // =========================================================

    void initialize();

    void synchronize();

    void clear();

    // =========================================================
    // Memory
    // =========================================================

    auto allocate(
        std::size_t elements
    ) -> float*;

    void deallocate(
        float* device
    );

    void upload(
        const Matrix& host,
        float* device
    );

    void download(
        const float* device,
        Matrix& host
    );

    void upload(
        const std::vector<float>& host,
        float* device
    );

    void download(
        const float* device,
        std::vector<float>& host
    );

    void upload(
        const std::vector<std::size_t>& host,
        std::size_t* device
    );

    // =========================================================
    // Matrix operations
    // =========================================================

    void matmul(
        const float* A,
        const float* B,
        float* C,
        std::size_t M,
        std::size_t N,
        std::size_t K
    );

    void matmulTransposeB(
        const float* A,
        const float* B,
        float* C,
        std::size_t M,
        std::size_t N,
        std::size_t K
    );

    void matmulTransposeA(
        const float* A,
        const float* B,
        float* C,
        std::size_t M,
        std::size_t N,
        std::size_t K
    );

    // =========================================================
    // Element-wise
    // =========================================================

    void add(
        const float* A,
        const float* B,
        float* output,
        std::size_t elements
    );

    void multiply(
        const float* A,
        const float* B,
        float* output,
        std::size_t elements
    );

    void scale(
        float* data,
        float value,
        std::size_t elements
    );

    // =========================================================
    // Activation
    // =========================================================

    void gelu(
        const float* input,
        float* output,
        std::size_t elements
    );

    void geluBackward(
        const float* input,
        const float* gradient,
        float* output,
        std::size_t elements
    );

    // =========================================================
    // Softmax / Cross Entropy
    // =========================================================

    void softmax(
        const float* logits,
        float* probabilities,
        std::size_t rows,
        std::size_t vocabularySize
    );

    auto crossEntropy(
        const float* logits,
        const std::size_t* targets,
        std::size_t rows,
        std::size_t vocabularySize
    ) -> float;

    void crossEntropyBackward(
        const float* logits,
        const std::size_t* targets,
        float* gradients,
        std::size_t rows,
        std::size_t vocabularySize
    );

    // =========================================================
    // Attention
    // =========================================================

    void causalMask(
        float* scores,
        std::size_t sequenceLength
    );

    void attentionSoftmax(
        float* scores,
        std::size_t sequenceLength
    );

    // =========================================================
    // Embedding
    // =========================================================

    void embeddingLookup(
        const float* weights,
        const std::size_t* tokenIds,
        float* output,
        std::size_t sequenceLength,
        std::size_t embeddingDimension
    );

    void embeddingBackward(
        const std::size_t* tokenIds,
        const float* outputGradient,
        float* weightGradients,
        std::size_t sequenceLength,
        std::size_t vocabularySize,
        std::size_t embeddingDimension
    );

    // =========================================================
    // LayerNorm
    // =========================================================

    void layerNorm(
        const float* input,
        const float* gamma,
        const float* beta,
        float* output,
        std::size_t rows,
        std::size_t dimension,
        float epsilon
    );

    void layerNormBackward(
        const float* input,
        const float* gradient,
        const float* gamma,
        float* output,
        std::size_t rows,
        std::size_t dimension,
        float epsilon
    );

    // =========================================================
    // Optimizer
    // =========================================================

    void sgd(
        float* parameters,
        const float* gradients,
        float learningRate,
        std::size_t elements
    );

private:
    void checkError(
        cl_int error,
        const char* operation
    ) const;

    void buildProgram();

    auto createKernel(
        const char* name
    ) -> cl_kernel;

    auto roundUp(
        std::size_t value,
        std::size_t multiple
    ) const -> std::size_t;

private:
    cl_platform_id platform_ = nullptr;
    cl_device_id device_ = nullptr;

    cl_context context_ = nullptr;
    cl_command_queue queue_ = nullptr;
    cl_program program_ = nullptr;

    cl_kernel matmulKernel_ = nullptr;
    cl_kernel matmulTransposeBKernel_ = nullptr;
    cl_kernel matmulTransposeAKernel_ = nullptr;

    cl_kernel addKernel_ = nullptr;
    cl_kernel multiplyKernel_ = nullptr;
    cl_kernel scaleKernel_ = nullptr;

    cl_kernel geluKernel_ = nullptr;
    cl_kernel geluBackwardKernel_ = nullptr;

    cl_kernel softmaxKernel_ = nullptr;
    cl_kernel crossEntropyKernel_ = nullptr;
    cl_kernel crossEntropyBackwardKernel_ = nullptr;

    cl_kernel causalMaskKernel_ = nullptr;
    cl_kernel attentionSoftmaxKernel_ = nullptr;

    cl_kernel embeddingLookupKernel_ = nullptr;
    cl_kernel embeddingBackwardKernel_ = nullptr;

    cl_kernel layerNormKernel_ = nullptr;
    cl_kernel layerNormBackwardKernel_ = nullptr;

    cl_kernel sgdKernel_ = nullptr;

    bool initialized_ = false;
};

} // namespace training