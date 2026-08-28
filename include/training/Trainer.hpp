#pragma once

#include "training/Embedding.hpp"
#include "training/SampleGradients.hpp"
#include "training/LMHead.hpp"
#include "training/PositionalEmbedding.hpp"
#include "training/Tokenizer.hpp"
#include "training/TrainingDataset.hpp"
#include "training/TransformerBlock.hpp"

#include <cstddef>

namespace training {

class Trainer {
public:
    struct Configuration {
        std::size_t epochs = 1;
        float learningRate = 0.0001F;
        std::size_t logEvery = 1;

        std::size_t batchSize = 16;
        std::size_t workers = 0;
        std::size_t maxSamples = 0;

    };

    Trainer(
        Embedding& embedding,
        TransformerBlock& transformer,
        LMHead& lmHead,
        const Tokenizer& tokenizer,
        std::size_t sequenceLength,
        Configuration configuration
    );

    auto train(
        const TrainingDataset& dataset
    ) -> void;

    auto trainSample(
        const TrainingSample& sample
    ) -> SampleGradients;

    [[nodiscard]]
    std::size_t workerCount() const noexcept;
private:
    Embedding& embedding_;
    TransformerBlock& transformer_;
    LMHead& lmHead_;

    const Tokenizer& tokenizer_;

    std::size_t sequenceLength_;
    Configuration configuration_;
    
    auto applyGradients(
        const std::vector<SampleGradients>& gradients,
        SGD& optimizer
    ) -> void;

    auto probe(
        const std::string& prompt
    ) const -> void;
};

}