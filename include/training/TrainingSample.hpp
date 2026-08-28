#pragma once

#include <cstddef>
#include <vector>

namespace training {

struct TrainingSample {
    std::vector<std::size_t> inputIds;
    std::vector<std::size_t> targetIds;
};

}