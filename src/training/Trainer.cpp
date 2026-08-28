#include "training/Trainer.hpp"

#include "training/CrossEntropy.hpp"
#include "training/Optimizer.hpp"
#include "training/PositionalEmbedding.hpp"
#include "training/SampleGradients.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace training {
std::mutex logMutex;

void validateGradientShape(
    const Matrix& parameters,
    const Matrix& gradients
)
{
    if (parameters.size() != gradients.size()) {
        throw std::runtime_error(
            "Gradient matrix row count mismatch."
        );
    }

    for (std::size_t row = 0; row < parameters.size(); ++row) {

        if (
            parameters[row].size()
            != gradients[row].size()
        ) {
            throw std::runtime_error(
                "Gradient matrix column count mismatch."
            );
        }
    }
}

void validateGradientShape(
    const Vector& parameters,
    const Vector& gradients
)
{
    if (parameters.size() != gradients.size()) {
        throw std::runtime_error(
            "Gradient vector size mismatch."
        );
    }
}

void accumulate(
    Matrix& destination,
    const Matrix& source
)
{
    validateGradientShape(
        destination,
        source
    );

    for (
        std::size_t row = 0;
        row < destination.size();
        ++row
    ) {
        for (
            std::size_t column = 0;
            column < destination[row].size();
            ++column
        ) {
            destination[row][column] +=
                source[row][column];
        }
    }
}

void accumulate(
    Vector& destination,
    const Vector& source
)
{
    validateGradientShape(
        destination,
        source
    );

    for (
        std::size_t index = 0;
        index < destination.size();
        ++index
    ) {
        destination[index] +=
            source[index];
    }
}

void scale(
    Matrix& matrix,
    float factor
)
{
    for (auto& row : matrix) {
        for (auto& value : row) {
            value *= factor;
        }
    }
}

void scale(
    Vector& vector,
    float factor
)
{
    for (auto& value : vector) {
        value *= factor;
    }
}

SampleGradients createZeroGradients(
    const Embedding& embedding,
    TransformerBlock& transformer,
    LMHead& lmHead
)
{
    SampleGradients gradients;

    gradients.embeddingWeights =
        embedding.weights();

    gradients.lmWeights =
        lmHead.weights();

    gradients.lmBias =
        lmHead.bias();

    gradients.queryWeights =
        transformer
            .attention()
            .queryWeights();

    gradients.keyWeights =
        transformer
            .attention()
            .keyWeights();

    gradients.valueWeights =
        transformer
            .attention()
            .valueWeights();

    gradients.feedForwardInputWeights =
        transformer
            .feedForward()
            .inputWeights();

    gradients.feedForwardOutputWeights =
        transformer
            .feedForward()
            .outputWeights();

    gradients.feedForwardInputBias =
        transformer
            .feedForward()
            .inputBias();

    gradients.feedForwardOutputBias =
        transformer
            .feedForward()
            .outputBias();

    // Transformamos tudo em zero.

    scale(
        gradients.embeddingWeights,
        0.0F
    );

    scale(
        gradients.lmWeights,
        0.0F
    );

    scale(
        gradients.lmBias,
        0.0F
    );

    scale(
        gradients.queryWeights,
        0.0F
    );

    scale(
        gradients.keyWeights,
        0.0F
    );

    scale(
        gradients.valueWeights,
        0.0F
    );

    scale(
        gradients.feedForwardInputWeights,
        0.0F
    );

    scale(
        gradients.feedForwardOutputWeights,
        0.0F
    );

    scale(
        gradients.feedForwardInputBias,
        0.0F
    );

    scale(
        gradients.feedForwardOutputBias,
        0.0F
    );

    gradients.loss = 0.0F;

    return gradients;
}

void accumulateGradients(
    SampleGradients& destination,
    const SampleGradients& source
)
{
    destination.loss +=
        source.loss;

    accumulate(
        destination.embeddingWeights,
        source.embeddingWeights
    );

    accumulate(
        destination.lmWeights,
        source.lmWeights
    );

    accumulate(
        destination.lmBias,
        source.lmBias
    );

    accumulate(
        destination.queryWeights,
        source.queryWeights
    );

    accumulate(
        destination.keyWeights,
        source.keyWeights
    );

    accumulate(
        destination.valueWeights,
        source.valueWeights
    );

    accumulate(
        destination.feedForwardInputWeights,
        source.feedForwardInputWeights
    );

    accumulate(
        destination.feedForwardOutputWeights,
        source.feedForwardOutputWeights
    );

    accumulate(
        destination.feedForwardInputBias,
        source.feedForwardInputBias
    );

    accumulate(
        destination.feedForwardOutputBias,
        source.feedForwardOutputBias
    );
}

void averageGradients(
    SampleGradients& gradients,
    float divisor
)
{
    if (divisor <= 0.0F) {
        throw std::invalid_argument(
            "Gradient divisor must be greater than zero."
        );
    }

    gradients.loss /= divisor;

    const float factor =
        1.0F / divisor;

    scale(
        gradients.embeddingWeights,
        factor
    );

    scale(
        gradients.lmWeights,
        factor
    );

    scale(
        gradients.lmBias,
        factor
    );

    scale(
        gradients.queryWeights,
        factor
    );

    scale(
        gradients.keyWeights,
        factor
    );

    scale(
        gradients.valueWeights,
        factor
    );

    scale(
        gradients.feedForwardInputWeights,
        factor
    );

    scale(
        gradients.feedForwardOutputWeights,
        factor
    );

    scale(
        gradients.feedForwardInputBias,
        factor
    );

    scale(
        gradients.feedForwardOutputBias,
        factor
    );
}


Trainer::Trainer(
    Embedding& embedding,
    TransformerBlock& transformer,
    LMHead& lmHead,
    const Tokenizer& tokenizer,
    std::size_t sequenceLength,
    Configuration configuration
)
    : embedding_(embedding)
    , transformer_(transformer)
    , lmHead_(lmHead)
    , tokenizer_(tokenizer)
    , sequenceLength_(sequenceLength)
    , configuration_(configuration)
{
    if (sequenceLength_ == 0) {
        throw std::invalid_argument(
            "Sequence length must be greater than zero."
        );
    }

    if (configuration_.epochs == 0) {
        throw std::invalid_argument(
            "Epoch count must be greater than zero."
        );
    }

    if (configuration_.learningRate <= 0.0F) {
        throw std::invalid_argument(
            "Learning rate must be greater than zero."
        );
    }

    if (configuration_.batchSize == 0) {
        throw std::invalid_argument(
            "Batch size must be greater than zero."
        );
    }
}

auto Trainer::train(
    const TrainingDataset& dataset
) -> void
{
    if (dataset.size() == 0) {
        throw std::invalid_argument(
            "Training dataset is empty."
        );
    }


    std::cout
        << "\n========================================\n"
        << "              TRAINING\n"
        << "========================================\n";

    std::cout
        << "Samples       : "
        << dataset.size()
        << '\n';

    std::cout
        << "Epochs        : "
        << configuration_.epochs
        << '\n';

    std::cout
        << "Learning rate : "
        << configuration_.learningRate
        << '\n';

    std::cout
        << "Batch size    : "
        << configuration_.batchSize
        << '\n';

    std::cout
        << "Workers       : "
        << workerCount()
        << "\n\n";

    const std::size_t workers = workerCount();
    SGD optimizer(
        configuration_.learningRate
    );

    for (
        std::size_t epoch = 0;
        epoch < configuration_.epochs;
        ++epoch
    ) {

        double epochLoss = 0.0;

        std::size_t nextLog = configuration_.logEvery;
        std::size_t processed = 0;

        while (processed < dataset.size()) {

            const std::size_t batchEnd =
                std::min(
                    processed + configuration_.batchSize,
                    dataset.size()
                );

            const std::size_t batchLength = 
                batchEnd - processed;

            /*
             * Gradientes do batch.
             */
            std::vector<SampleGradients> gradients(
                batchLength
            );
            const std::size_t threadCount = 
                std::min(workers, batchLength);

            std::atomic<std::size_t> nextIndex{0};            
            std::vector<std::thread> threads;
            threads.reserve(threadCount);

            for(
                std::size_t threadN = 0;
                threadN < threadCount;
                ++threadN
            ){
                threads.emplace_back(
                    [
                        this, 
                        &dataset, 
                        &gradients, 
                        &nextIndex,                        
                        batchLength, 
                        processed                        
                    ]() {                        

                        while(true){
                            const std::size_t localIndex = 
                                nextIndex.fetch_add(1);
                            
                            if(localIndex >= batchLength){
                                break;
                            }     
                                                    
                        
                            gradients.at(localIndex) = 
                                trainSample(
                                    dataset[processed + localIndex]
                                );                                                                                                                
                        }
                    }
                );
            }


            for(auto& thread : threads){
                thread.join();
            }

            for(const auto& gradient : gradients){
                epochLoss += gradient.loss;
            }

            const auto before = 
                lmHead_.weights()[0][0];
            applyGradients(
                gradients, 
                optimizer
            );

            const auto after = 
                lmHead_.weights()[0][0];

            std::cout
                << "[UPDATE] LM weight[0][0]: "
                << std::setprecision(10)
                << before
                << " -> "
                << after
                << " delta="
                << (after - before)
                << '\n';

            processed = batchEnd;

             if (
                true ||
                configuration_.logEvery > 0
                &&
                (
                    processed >= nextLog
                    || processed == dataset.size()
                )
            ) {
                const auto probes = {
                    "jesus foi ",
                    "moises foi "
                    

                };
                for(const auto & p : probes) {
                    probe(p);
                }




                const double progress = 
                    100.0 *
                    static_cast<double>(processed) /
                    static_cast<double>(dataset.size());

                const double averageLoss =
                    epochLoss /
                    static_cast<double>(processed);

                std::cout
                    << "[TRAIN] "
                    << "epoch=" << (epoch + 1)
                    << '/' << configuration_.epochs
                    << " | "
                    << std::fixed << std::setprecision(2)
                    << progress << '%'
                    << " | sample="
                    << processed
                    << '/' << dataset.size()
                    << " | loss="
                    << std::setprecision(6)
                    << averageLoss
                    << '\n'
                    << std::flush;

                nextLog += configuration_.logEvery;
            }
        }

        const double averageLoss =
            epochLoss
            / static_cast<double>(
                dataset.size()
            );

        std::cout
            << "\n\n[EPOCH "
            << (epoch + 1)
            << "] average loss = "
            << averageLoss
            << "\n\n";
    }

    std::cout
        << "Training completed.\n";
}

auto Trainer::trainSample(
    const TrainingSample& sample
) -> SampleGradients
{
    if (sample.inputIds.empty()) {
        throw std::invalid_argument(
            "Training sample contains no input tokens."
        );
    }

    if (sample.targetIds.empty()) {
        throw std::invalid_argument(
            "Training sample contains no target tokens."
        );
    }

    if (
        sample.inputIds.size()
        != sample.targetIds.size()
    ) {
        throw std::invalid_argument(
            "Input and target sequence lengths differ."
        );
    }

    if (
        sample.inputIds.size()
        > sequenceLength_
    ) {
        throw std::invalid_argument(
            "Training sample exceeds sequence length."
        );
    }

    // =============================================================
    // FORWARD
    // =============================================================

    const auto embeddings =
        embedding_.encode(
            sample.inputIds
        );

    PositionalEmbedding positionalEmbedding(
        embeddings.size(),
        embedding_.dimension()
    );

    const auto positioned =
        positionalEmbedding.encode(
            embeddings
        );

    const auto transformerOutput =
        transformer_.forward(
            positioned
        );

    const auto logits =
        lmHead_.forward(
            transformerOutput
        );
    
    #if DEBUG
    float minL = logits[0][0], maxL = logits[0][0];
    for (auto& row : logits){
        for (auto v : row) { 
            minL = std::min(minL, v); 
            maxL = std::max(maxL, v); 
        }
    }
    std::cout << "logits range: [" << minL << ", " << maxL << "]\n";
    #endif

    // =============================================================
    // LOSS
    // =============================================================

    const float loss =
        CrossEntropy::forward(
            logits,
            sample.targetIds
        );

    // =============================================================
    // BACKWARD
    // =============================================================

    const auto lossGradient =
        CrossEntropy::backward(
            logits,
            sample.targetIds
        );

    const auto lmGradients =
        lmHead_.backward(
            transformerOutput,
            lossGradient
        );

    const auto transformerGradients =
        transformer_.backward(
            positioned,
            lmGradients.input
        );

    const auto embeddingGradients =
        embedding_.backward(
            sample.inputIds,
            transformerGradients.input
        );

    // =============================================================
    // RESULT
    // =============================================================

    SampleGradients result;

    result.loss = loss;

    result.embeddingWeights =
        embeddingGradients.weights;

    result.lmWeights =
        lmGradients.weights;

    result.lmBias =
        lmGradients.bias;

    result.queryWeights =
        transformerGradients.queryWeights;

    result.keyWeights =
        transformerGradients.keyWeights;

    result.valueWeights =
        transformerGradients.valueWeights;

    result.feedForwardInputWeights =
        transformerGradients.feedForwardInputWeights;

    result.feedForwardOutputWeights =
        transformerGradients.feedForwardOutputWeights;

    result.feedForwardInputBias =
        transformerGradients.feedForwardInputBias;

    result.feedForwardOutputBias =
        transformerGradients.feedForwardOutputBias;

    return result;
}

auto Trainer::workerCount() const noexcept
    -> std::size_t
{
    if (configuration_.workers > 0) {
        return configuration_.workers;
    }

    const auto hardware =
        std::thread::hardware_concurrency();

    if (hardware == 0) {
        return 1;
    }

    return static_cast<std::size_t>(
        hardware
    );
}
auto Trainer::applyGradients(
    const std::vector<SampleGradients>& gradients,
    SGD& optimizer
) -> void
{
    if (gradients.empty()) {
        return;
    }

    const auto batchSize =
        static_cast<float>(
            gradients.size()
        );

    auto averageMatrix =
        [batchSize](
            Matrix& destination,
            const Matrix& source
        ) {
            for (
                std::size_t row = 0;
                row < destination.size();
                ++row
            ) {
                for (
                    std::size_t column = 0;
                    column < destination[row].size();
                    ++column
                ) {
                    destination[row][column] +=
                        source[row][column]
                        / batchSize;
                }
            }
        };

    auto averageVector =
        [batchSize](
            Vector& destination,
            const Vector& source
        ) {
            for (
                std::size_t i = 0;
                i < destination.size();
                ++i
            ) {
                destination[i] +=
                    source[i]
                    / batchSize;
            }
        };

    Matrix embeddingGradient =
        embedding_.weights();

    Matrix lmGradient =
        lmHead_.weights();

    Vector lmBiasGradient =
        lmHead_.bias();

    Matrix queryGradient =
        transformer_
            .attention()
            .queryWeights();

    Matrix keyGradient =
        transformer_
            .attention()
            .keyWeights();

    Matrix valueGradient =
        transformer_
            .attention()
            .valueWeights();

    Matrix ffInputGradient =
        transformer_
            .feedForward()
            .inputWeights();

    Matrix ffOutputGradient =
        transformer_
            .feedForward()
            .outputWeights();

    Vector ffInputBiasGradient =
        transformer_
            .feedForward()
            .inputBias();

    Vector ffOutputBiasGradient =
        transformer_
            .feedForward()
            .outputBias();

    /*
     * Zera os acumuladores.
     */
    for (auto& row : embeddingGradient) {
        std::fill(
            row.begin(),
            row.end(),
            0.0F
        );
    }

    for (auto& row : lmGradient) {
        std::fill(
            row.begin(),
            row.end(),
            0.0F
        );
    }

    std::fill(
        lmBiasGradient.begin(),
        lmBiasGradient.end(),
        0.0F
    );

    for (auto& row : queryGradient) {
        std::fill(
            row.begin(),
            row.end(),
            0.0F
        );
    }

    for (auto& row : keyGradient) {
        std::fill(
            row.begin(),
            row.end(),
            0.0F
        );
    }

    for (auto& row : valueGradient) {
        std::fill(
            row.begin(),
            row.end(),
            0.0F
        );
    }

    for (auto& row : ffInputGradient) {
        std::fill(
            row.begin(),
            row.end(),
            0.0F
        );
    }

    for (auto& row : ffOutputGradient) {
        std::fill(
            row.begin(),
            row.end(),
            0.0F
        );
    }

    std::fill(
        ffInputBiasGradient.begin(),
        ffInputBiasGradient.end(),
        0.0F
    );

    std::fill(
        ffOutputBiasGradient.begin(),
        ffOutputBiasGradient.end(),
        0.0F
    );

    /*
     * Acumula todos os gradientes.
     */
    for (const auto& gradient : gradients) {

        averageMatrix(
            embeddingGradient,
            gradient.embeddingWeights
        );

        averageMatrix(
            lmGradient,
            gradient.lmWeights
        );

        averageVector(
            lmBiasGradient,
            gradient.lmBias
        );

        averageMatrix(
            queryGradient,
            gradient.queryWeights
        );

        averageMatrix(
            keyGradient,
            gradient.keyWeights
        );

        averageMatrix(
            valueGradient,
            gradient.valueWeights
        );

        averageMatrix(
            ffInputGradient,
            gradient.feedForwardInputWeights
        );

        averageMatrix(
            ffOutputGradient,
            gradient.feedForwardOutputWeights
        );

        averageVector(
            ffInputBiasGradient,
            gradient.feedForwardInputBias
        );

        averageVector(
            ffOutputBiasGradient,
            gradient.feedForwardOutputBias
        );
    }

    #if DEBUG
    float normLm = 0.0F;
    for (auto& row : lmGradient){
        for (auto v : row) {
            normLm += v * v;
        }
    }

    std::cout << "||lmGradient|| = " << std::sqrt(normLm) << "\n";    
    #endif

    /*
     * Atualiza os parâmetros.
     */
    optimizer.step(
        embedding_.weights(),
        embeddingGradient
    );

    optimizer.step(
        lmHead_.weights(),
        lmGradient
    );

    optimizer.step(
        lmHead_.bias(),
        lmBiasGradient
    );

    optimizer.step(
        transformer_
            .attention()
            .queryWeights(),
        queryGradient
    );

    optimizer.step(
        transformer_
            .attention()
            .keyWeights(),
        keyGradient
    );

    optimizer.step(
        transformer_
            .attention()
            .valueWeights(),
        valueGradient
    );

    optimizer.step(
        transformer_
            .feedForward()
            .inputWeights(),
        ffInputGradient
    );

    optimizer.step(
        transformer_
            .feedForward()
            .outputWeights(),
        ffOutputGradient
    );

    optimizer.step(
        transformer_
            .feedForward()
            .inputBias(),
        ffInputBiasGradient
    );

    optimizer.step(
        transformer_
            .feedForward()
            .outputBias(),
        ffOutputBiasGradient
    );
}

auto Trainer::probe(
    const std::string& prompt
) const -> void
{
    constexpr std::size_t variations = 3;

    constexpr float temperature = 0.8F;
    constexpr std::size_t topK = 40;
    constexpr float topP = 0.90F;
    constexpr float repetitionPenalty = 1.15F;
    constexpr std::size_t maxNewTokens = 32;

    constexpr std::size_t UNK_ID = 0;
    constexpr std::size_t BOS_ID = 1;
    constexpr std::size_t EOS_ID = 2;

    std::cout
        << "[PROBE] \""
        << prompt
        << "\"\n";

    for (
        std::size_t variation = 0;
        variation < variations;
        ++variation
    ) {
        std::random_device randomDevice;
        std::mt19937 rng(randomDevice());

        auto inputIds =
            tokenizer_.encode(prompt);

        if (inputIds.empty()) {
            continue;
        }

        std::vector<std::size_t> generatedIds;

        std::cout
            << "[GENERATED "
            << (variation + 1)
            << "] "
            << prompt;

        for (
            std::size_t step = 0;
            step < maxNewTokens;
            ++step
        ) {

            // =================================================
            // CONTEXTO
            // =================================================

            if (inputIds.size() > sequenceLength_) {

                inputIds.erase(
                    inputIds.begin(),
                    inputIds.begin()
                        + (
                            inputIds.size()
                            - sequenceLength_
                        )
                );
            }

            // =================================================
            // FORWARD
            // =================================================

            const auto embeddings =
                embedding_.encode(inputIds);

            PositionalEmbedding positionalEmbedding(
                embeddings.size(),
                embedding_.dimension()
            );

            const auto positioned =
                positionalEmbedding.encode(
                    embeddings
                );

            const auto transformerOutput =
                transformer_.forward(
                    positioned
                );

            const auto logits =
                lmHead_.forward(
                    transformerOutput
                );

            if (logits.empty()) {
                break;
            }

            const auto& lastLogits =
                logits.back();

            if (lastLogits.empty()) {
                break;
            }

            // =================================================
            // LOGITS
            // =================================================

            std::vector<float> adjustedLogits(
                lastLogits
            );

            // =================================================
            // REPETITION PENALTY
            // =================================================

            for (const auto tokenId : generatedIds) {

                if (tokenId >= adjustedLogits.size()) {
                    continue;
                }

                float& logit =
                    adjustedLogits[tokenId];

                if (logit > 0.0F) {
                    logit /= repetitionPenalty;
                }
                else {
                    logit *= repetitionPenalty;
                }
            }

            // =================================================
            // TOKENS ESPECIAIS
            // =================================================

            if (UNK_ID < adjustedLogits.size()) {
                adjustedLogits[UNK_ID] =
                    -std::numeric_limits<float>::infinity();
            }

            if (BOS_ID < adjustedLogits.size()) {
                adjustedLogits[BOS_ID] =
                    -std::numeric_limits<float>::infinity();
            }

            // =================================================
            // TEMPERATURE
            // =================================================

            for (auto& logit : adjustedLogits) {
                logit /= temperature;
            }

            // =================================================
            // TOP-K
            // =================================================

            std::vector<std::size_t> candidates(
                adjustedLogits.size()
            );

            std::iota(
                candidates.begin(),
                candidates.end(),
                0
            );

            const std::size_t k =
                std::min(
                    topK,
                    candidates.size()
                );

            std::partial_sort(
                candidates.begin(),
                candidates.begin() + k,
                candidates.end(),
                [&adjustedLogits](
                    std::size_t a,
                    std::size_t b
                ) {
                    return adjustedLogits[a]
                        > adjustedLogits[b];
                }
            );

            candidates.resize(k);

            // =================================================
            // SOFTMAX
            // =================================================

            const float maxLogit =
                *std::max_element(
                    candidates.begin(),
                    candidates.end(),
                    [&adjustedLogits](
                        std::size_t a,
                        std::size_t b
                    ) {
                        return adjustedLogits[a]
                            < adjustedLogits[b];
                    }
                );

            std::vector<float> probabilities(
                candidates.size()
            );

            float probabilitySum = 0.0F;

            for (
                std::size_t i = 0;
                i < candidates.size();
                ++i
            ) {

                const auto tokenId =
                    candidates[i];

                probabilities[i] =
                    std::exp(
                        adjustedLogits[tokenId]
                        - maxLogit
                    );

                probabilitySum +=
                    probabilities[i];
            }

            if (probabilitySum <= 0.0F) {
                break;
            }

            for (auto& probability : probabilities) {
                probability /= probabilitySum;
            }

            // =================================================
            // TOP-P
            // =================================================

            std::vector<std::size_t> order(
                candidates.size()
            );

            std::iota(
                order.begin(),
                order.end(),
                0
            );

            std::sort(
                order.begin(),
                order.end(),
                [&probabilities](
                    std::size_t a,
                    std::size_t b
                ) {
                    return probabilities[a]
                        > probabilities[b];
                }
            );

            std::vector<std::size_t> nucleus;

            float cumulativeProbability = 0.0F;

            for (const auto index : order) {

                nucleus.push_back(index);

                cumulativeProbability +=
                    probabilities[index];

                if (
                    cumulativeProbability >= topP
                ) {
                    break;
                }
            }

            // =================================================
            // RENORMALIZA
            // =================================================

            float nucleusSum = 0.0F;

            for (const auto index : nucleus) {
                nucleusSum += probabilities[index];
            }

            if (nucleusSum <= 0.0F) {
                break;
            }

            std::vector<double> weights;

            weights.reserve(
                nucleus.size()
            );

            for (const auto index : nucleus) {

                weights.push_back(
                    static_cast<double>(
                        probabilities[index]
                        / nucleusSum
                    )
                );
            }

            // =================================================
            // SAMPLE
            // =================================================

            std::discrete_distribution<std::size_t>
                distribution(
                    weights.begin(),
                    weights.end()
                );

            const std::size_t selectedIndex =
                distribution(rng);

            const std::size_t candidateIndex =
                nucleus[selectedIndex];

            const std::size_t nextTokenId =
                candidates[candidateIndex];

            // =================================================
            // EOS
            // =================================================

            if (nextTokenId == EOS_ID) {
                break;
            }

            // =================================================
            // ADICIONA
            // =================================================

            generatedIds.push_back(
                nextTokenId
            );

            inputIds.push_back(
                nextTokenId
            );

            const std::string token =
                tokenizer_.decode(
                    std::vector<std::size_t>{
                        nextTokenId
                    }
                );

            if (!token.empty()) {

                std::cout
                    << token
                    << ' '
                    << std::flush;
            }
        }

        std::cout << '\n';
    }
}
}