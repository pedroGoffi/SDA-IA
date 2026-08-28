#pragma once

namespace training {

inline constexpr const char* backendKernels = R"CLC(

__kernel void matmul(
    __global const float* A,
    __global const float* B,
    __global float* C,
    ulong M,
    ulong N,
    ulong K
)
{
    const ulong row = get_global_id(0);
    const ulong col = get_global_id(1);

    if (row >= M || col >= N)
        return;

    float sum = 0.0f;

    for (ulong k = 0; k < K; ++k) {
        sum += A[row * K + k]
             * B[k * N + col];
    }

    C[row * N + col] = sum;
}


__kernel void matmul_transpose_b(
    __global const float* A,
    __global const float* B,
    __global float* C,
    ulong M,
    ulong N,
    ulong K
)
{
    const ulong row = get_global_id(0);
    const ulong col = get_global_id(1);

    if (row >= M || col >= N)
        return;

    float sum = 0.0f;

    for (ulong k = 0; k < K; ++k) {
        sum += A[row * K + k]
             * B[col * K + k];
    }

    C[row * N + col] = sum;
}


__kernel void matmul_transpose_a(
    __global const float* A,
    __global const float* B,
    __global float* C,
    ulong M,
    ulong N,
    ulong K
)
{
    const ulong row = get_global_id(0);
    const ulong col = get_global_id(1);

    if (row >= M || col >= N)
        return;

    float sum = 0.0f;

    for (ulong k = 0; k < K; ++k) {
        sum += A[k * M + row]
             * B[k * N + col];
    }

    C[row * N + col] = sum;
}


__kernel void add(
    __global const float* A,
    __global const float* B,
    __global float* output,
    ulong elements
)
{
    const ulong index = get_global_id(0);

    if (index >= elements)
        return;

    output[index] = A[index] + B[index];
}


__kernel void multiply(
    __global const float* A,
    __global const float* B,
    __global float* output,
    ulong elements
)
{
    const ulong index = get_global_id(0);

    if (index >= elements)
        return;

    output[index] = A[index] * B[index];
}


__kernel void scale(
    __global float* data,
    float value,
    ulong elements
)
{
    const ulong index = get_global_id(0);

    if (index >= elements)
        return;

    data[index] *= value;
}


__kernel void gelu(
    __global const float* input,
    __global float* output,
    ulong elements
)
{
    const ulong index = get_global_id(0);

    if (index >= elements)
        return;

    const float x = input[index];

    const float coefficient = 0.044715f;
    const float sqrtTwoOverPi = 0.7978845608f;

    output[index] =
        0.5f * x *
        (
            1.0f +
            tanh(
                sqrtTwoOverPi *
                (
                    x +
                    coefficient * x * x * x
                )
            )
        );
}


__kernel void gelu_backward(
    __global const float* input,
    __global const float* gradient,
    __global float* output,
    ulong elements
)
{
    const ulong index = get_global_id(0);

    if (index >= elements)
        return;

    const float x = input[index];

    const float coefficient = 0.044715f;
    const float sqrtTwoOverPi = 0.7978845608f;

    const float xSquared = x * x;

    const float inner =
        sqrtTwoOverPi *
        (
            x +
            coefficient * x * xSquared
        );

    const float tanhInner = tanh(inner);

    const float derivativeInner =
        sqrtTwoOverPi *
        (
            1.0f +
            3.0f * coefficient * xSquared
        );

    const float derivative =
        0.5f * (1.0f + tanhInner)
        +
        0.5f * x *
        (
            1.0f -
            tanhInner * tanhInner
        ) *
        derivativeInner;

    output[index] = gradient[index] * derivative;
}


__kernel void softmax(
    __global const float* logits,
    __global float* probabilities,
    ulong rows,
    ulong vocabularySize
)
{
    const ulong row = get_global_id(0);

    if (row >= rows)
        return;

    const ulong offset =
        row * vocabularySize;

    float maximum = -INFINITY;

    for (ulong i = 0; i < vocabularySize; ++i) {
        maximum = fmax(
            maximum,
            logits[offset + i]
        );
    }

    float sum = 0.0f;

    for (ulong i = 0; i < vocabularySize; ++i) {
        const float value =
            exp(logits[offset + i] - maximum);

        probabilities[offset + i] = value;
        sum += value;
    }

    for (ulong i = 0; i < vocabularySize; ++i) {
        probabilities[offset + i] /= sum;
    }
}


__kernel void cross_entropy(
    __global const float* logits,
    __global const ulong* targets,
    __global float* losses,
    ulong rows,
    ulong vocabularySize
)
{
    const ulong row = get_global_id(0);

    if (row >= rows)
        return;

    const ulong offset =
        row * vocabularySize;

    float maximum = -INFINITY;

    for (ulong i = 0; i < vocabularySize; ++i) {
        maximum = fmax(
            maximum,
            logits[offset + i]
        );
    }

    float sumExp = 0.0f;

    for (ulong i = 0; i < vocabularySize; ++i) {
        sumExp += exp(
            logits[offset + i] - maximum
        );
    }

    const float logSumExp =
        maximum + log(sumExp);

    losses[row] =
        logSumExp -
        logits[offset + targets[row]];
}


__kernel void cross_entropy_backward(
    __global const float* logits,
    __global const ulong* targets,
    __global float* gradients,
    ulong rows,
    ulong vocabularySize
)
{
    const ulong row = get_global_id(0);

    if (row >= rows)
        return;

    const ulong offset =
        row * vocabularySize;

    float maximum = -INFINITY;

    for (ulong i = 0; i < vocabularySize; ++i) {
        maximum = fmax(
            maximum,
            logits[offset + i]
        );
    }

    float sumExp = 0.0f;

    for (ulong i = 0; i < vocabularySize; ++i) {
        sumExp += exp(
            logits[offset + i] - maximum
        );
    }

    const float scale =
        1.0f / (float)rows;

    for (ulong i = 0; i < vocabularySize; ++i) {
        const float probability =
            exp(
                logits[offset + i] - maximum
            ) / sumExp;

        gradients[offset + i] =
            probability * scale;
    }

    gradients[
        offset + targets[row]
    ] -= scale;
}


__kernel void causal_mask(
    __global float* scores,
    ulong sequenceLength
)
{
    const ulong row = get_global_id(0);
    const ulong column = get_global_id(1);

    if (
        row >= sequenceLength ||
        column >= sequenceLength
    )
        return;

    if (column > row) {
        scores[
            row * sequenceLength + column
        ] = -INFINITY;
    }
}


__kernel void attention_softmax(
    __global float* scores,
    ulong sequenceLength
)
{
    const ulong row = get_global_id(0);

    if (row >= sequenceLength)
        return;

    const ulong offset =
        row * sequenceLength;

    float maximum = -INFINITY;

    for (ulong j = 0; j <= row; ++j) {
        maximum = fmax(
            maximum,
            scores[offset + j]
        );
    }

    float sum = 0.0f;

    for (ulong j = 0; j <= row; ++j) {
        const float value =
            exp(scores[offset + j] - maximum);

        scores[offset + j] = value;
        sum += value;
    }

    for (ulong j = 0; j <= row; ++j) {
        scores[offset + j] /= sum;
    }

    for (ulong j = row + 1;
         j < sequenceLength;
         ++j) {

        scores[offset + j] = 0.0f;
    }
}


__kernel void embedding_lookup(
    __global const float* weights,
    __global const ulong* tokenIds,
    __global float* output,
    ulong sequenceLength,
    ulong embeddingDimension
)
{
    const ulong position =
        get_global_id(0);

    const ulong dimension =
        get_global_id(1);

    if (
        position >= sequenceLength ||
        dimension >= embeddingDimension
    )
        return;

    const ulong token =
        tokenIds[position];

    output[
        position * embeddingDimension +
        dimension
    ] =
        weights[
            token * embeddingDimension +
            dimension
        ];
}


__kernel void embedding_backward(
    __global const ulong* tokenIds,
    __global const float* outputGradient,
    __global float* weightGradients,
    ulong sequenceLength,
    ulong embeddingDimension
)
{
    const ulong position =
        get_global_id(0);

    const ulong dimension =
        get_global_id(1);

    if (
        position >= sequenceLength ||
        dimension >= embeddingDimension
    )
        return;

    const ulong token =
        tokenIds[position];

    weightGradients[
        token * embeddingDimension +
        dimension
    ] +=
        outputGradient[
            position * embeddingDimension +
            dimension
        ];
}

__kernel void layer_norm(
    __global const float* input,
    __global const float* gamma,
    __global const float* beta,
    __global float* output,
    ulong rows,
    ulong dimension,
    float epsilon
)
{
    const ulong row =
        get_global_id(0);

    if (row >= rows)
        return;

    const ulong offset =
        row * dimension;

    float mean = 0.0f;

    for (ulong i = 0; i < dimension; ++i) {
        mean += input[offset + i];
    }

    mean /= (float)dimension;

    float variance = 0.0f;

    for (ulong i = 0; i < dimension; ++i) {
        const float difference =
            input[offset + i] - mean;

        variance +=
            difference * difference;
    }

    variance /= (float)dimension;

    const float inverseStd =
        1.0f / sqrt(
            variance + epsilon
        );

    for (ulong i = 0; i < dimension; ++i) {
        const float normalized =
            (
                input[offset + i] -
                mean
            ) * inverseStd;

        output[offset + i] =
            gamma[i] *
            normalized +
            beta[i];
    }
}


__kernel void layer_norm_backward(
    __global const float* input,
    __global const float* gradient,
    __global const float* gamma,
    __global float* output,
    ulong rows,
    ulong dimension,
    float epsilon
)
{
    const ulong row =
        get_global_id(0);

    if (row >= rows)
        return;

    const ulong offset =
        row * dimension;

    float mean = 0.0f;

    for (ulong i = 0; i < dimension; ++i) {
        mean += input[offset + i];
    }

    mean /= (float)dimension;

    float variance = 0.0f;

    for (ulong i = 0; i < dimension; ++i) {
        const float difference =
            input[offset + i] - mean;

        variance +=
            difference * difference;
    }

    variance /= (float)dimension;

    const float inverseStd =
        1.0f / sqrt(
            variance + epsilon
        );

    float sumGradient = 0.0f;
    float sumGradientNormalized = 0.0f;

    for (ulong i = 0; i < dimension; ++i) {

        const float normalized =
            (
                input[offset + i] -
                mean
            ) * inverseStd;

        const float dxHat =
            gradient[offset + i] *
            gamma[i];

        sumGradient += dxHat;

        sumGradientNormalized +=
            dxHat * normalized;
    }

    const float scale =
        1.0f / (float)dimension;

    for (ulong i = 0; i < dimension; ++i) {

        const float normalized =
            (
                input[offset + i] -
                mean
            ) * inverseStd;

        const float dxHat =
            gradient[offset + i] *
            gamma[i];

        output[offset + i] =
            scale *
            inverseStd *
            (
                (float)dimension * dxHat
                -
                sumGradient
                -
                normalized *
                sumGradientNormalized
            );
    }
}


__kernel void sgd(
    __global float* parameters,
    __global const float* gradients,
    float learningRate,
    ulong elements
)
{
    const ulong index =
        get_global_id(0);

    if (index >= elements)
        return;

    parameters[index] -=
        learningRate *
        gradients[index];
}

)CLC";

} // namespace training