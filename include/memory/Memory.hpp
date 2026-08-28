#pragma once

#include <string>

struct Memory {
    std::string content;

    double importance = 0.5;
    double emotionalWeight = 0.0;
    double confidence = 1.0;
};