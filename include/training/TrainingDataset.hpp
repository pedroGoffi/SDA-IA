#pragma once

#include "training/Dataset.hpp"
#include "training/Tokenizer.hpp"
#include "training/TrainingSample.hpp"

#include <cstddef>
#include <vector>

namespace training {

class TrainingDataset {
public:
    TrainingDataset(
        const Dataset& dataset,
        const Tokenizer& tokenizer,
        std::size_t sequenceLength
    );

    // Constrói diretamente a partir de amostras já geradas —
    // usado para concatenar múltiplos TrainingDataset em um só
    // antes de treinar.
    explicit TrainingDataset(
        std::vector<TrainingSample> samples
    );

    [[nodiscard]]
    auto size() const noexcept -> std::size_t;

    [[nodiscard]]
    auto operator[](std::size_t index) const
        -> const TrainingSample&;

    [[nodiscard]]
    auto samples() const noexcept
        -> const std::vector<TrainingSample>&;

private:
    std::vector<TrainingSample> samples_;

    auto build(
        const Dataset& dataset,
        const Tokenizer& tokenizer,
        std::size_t sequenceLength
    ) -> void;
};

}