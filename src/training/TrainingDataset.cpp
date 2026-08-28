#include "training/TrainingDataset.hpp"

#include <cstddef>
#include <utility>
#include <vector>

namespace training {

TrainingDataset::TrainingDataset(
    const Dataset& dataset,
    const Tokenizer& tokenizer,
    std::size_t sequenceLength
)
{
    build(
        dataset,
        tokenizer,
        sequenceLength
    );
}

TrainingDataset::TrainingDataset(
    std::vector<TrainingSample> samples
)
    : samples_(std::move(samples))
{
}

auto TrainingDataset::size() const noexcept
    -> std::size_t
{
    return samples_.size();
}

auto TrainingDataset::operator[](
    std::size_t index
) const -> const TrainingSample&
{
    return samples_.at(index);
}

auto TrainingDataset::samples() const noexcept
    -> const std::vector<TrainingSample>&
{
    return samples_;
}

auto TrainingDataset::build(
    const Dataset& dataset,
    const Tokenizer& tokenizer,
    std::size_t sequenceLength
) -> void
{
    for (const auto& sample : dataset.samples()) {

        const auto ids =
            tokenizer.encode(sample.text);

        if (ids.size() <= sequenceLength) {
            continue;
        }

        for (
            std::size_t start = 0;
            start + sequenceLength < ids.size();
            ++start
        ) {
            TrainingSample trainingSample;

            trainingSample.inputIds.assign(
                ids.begin() + start,
                ids.begin() + start + sequenceLength
            );

            trainingSample.targetIds.assign(
                ids.begin() + start + 1,
                ids.begin() + start + sequenceLength + 1
            );

            samples_.push_back(
                std::move(trainingSample)
            );
        }
    }
}

}