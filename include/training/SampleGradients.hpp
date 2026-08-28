#pragma once

#include "training/Embedding.hpp"
#include "training/Optimizer.hpp"

namespace training {

struct SampleGradients {

    float loss = 0.0F;

    Matrix embeddingWeights;

    Matrix lmWeights;

    Vector lmBias;

    Matrix queryWeights;

    Matrix keyWeights;

    Matrix valueWeights;

    Matrix feedForwardInputWeights;

    Matrix feedForwardOutputWeights;

    Vector feedForwardInputBias;

    Vector feedForwardOutputBias;
};

}