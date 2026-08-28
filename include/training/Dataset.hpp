#pragma once 

#include <string>
#include <vector>
namespace training {
struct Sample {
    std::string text;
};


class Dataset {
    public:
        explicit Dataset(
            const std::string& path
        );

        [[nodiscard]]
        auto size() const noexcept -> std::size_t;

        [[nodiscard]]
        auto operator[](std::size_t index) const -> const Sample&;

        [[nodiscard]]
        auto samples() const noexcept -> const std::vector<Sample>&;

    private:
        std::vector<Sample> samples_;

        auto load(const std::string& path) -> void;
};
}