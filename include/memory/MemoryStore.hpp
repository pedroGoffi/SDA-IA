#pragma once

#include "memory/Memory.hpp"

#include <vector>

class MemoryStore {
public:
    void remember(Memory memory);

    [[nodiscard]]
    const std::vector<Memory>& all() const;

private:
    std::vector<Memory> memories_;
};