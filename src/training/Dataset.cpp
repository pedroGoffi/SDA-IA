#include "training/Dataset.hpp"

#include <cstddef>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace training {

Dataset::Dataset(const std::string& path)
{
    load(path);
}

auto Dataset::size() const noexcept
    -> std::size_t
{
    return samples_.size();
}

auto Dataset::operator[](
    std::size_t index
) const -> const Sample&
{
    return samples_.at(index);
}

auto Dataset::samples() const noexcept
    -> const std::vector<Sample>&
{
    return samples_;
}
auto Dataset::load(
    const std::string& path
) -> void
{
    std::ifstream file(path);

    if (!file) {
        throw std::runtime_error(
            "Unable to open dataset: " + path
        );
    }

    std::string line;
    std::string paragraph;

    while (std::getline(file, line)) {
        if(line.length() <= 100){
            continue;
        }
        // =====================================================
        // REMOVE CR DO WINDOWS
        // =====================================================

        if (
            !line.empty() &&
            line.back() == '\r'
        ) {
            line.pop_back();
        }

        // =====================================================
        // IGNORA LINHA VAZIA
        // =====================================================

        const auto first =
            line.find_first_not_of(" \t\r\n");

        if (first == std::string::npos) {

            // Final do parágrafo.
            if (!paragraph.empty()) {

                samples_.emplace_back(
                    std::move(paragraph)
                );

                paragraph.clear();
            }

            continue;
        }

        // =====================================================
        // REMOVE ESPAÇOS NO INÍCIO/FIM
        // =====================================================

        const auto last =
            line.find_last_not_of(" \t\r\n");

        line = line.substr(
            first,
            last - first + 1
        );

        // =====================================================
        // JUNTA LINHAS DO PDF
        // =====================================================

        if (!paragraph.empty()) {
            paragraph += ' ';
        }

        paragraph += line;
    }

    // =========================================================
    // ÚLTIMO PARÁGRAFO
    // =========================================================

    if (!paragraph.empty()) {

        samples_.emplace_back(
            std::move(paragraph)
        );
    }
}
}