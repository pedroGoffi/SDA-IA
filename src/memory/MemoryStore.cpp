#include "memory/MemoryStore.hpp"
#include <vector>

void MemoryStore::remember(Memory memory)
{
    memories_.push_back(std::move(memory));
}

const std::vector<Memory>& MemoryStore::all() const
{
    return memories_;
}