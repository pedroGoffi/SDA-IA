#pragma once

#include "ai/Decision.hpp"
#include "ai/Personality.hpp"
#include "memory/MemoryStore.hpp"
#include "state/State.hpp"

#include <string_view>

class Brain {
public:
    Brain(
        State& state,
        Personality& personality,
        MemoryStore& memory
    );

    [[nodiscard]]
    Decision decide(
        std::string_view input
    ) const;

private:
    State& state_;
    Personality& personality_;
    MemoryStore& memory_;

    // =========================================================
    // INTENT
    // =========================================================

    [[nodiscard]]
    Intent detectIntent(
        std::string_view input
    ) const;

    // =========================================================
    // DETECTION
    // =========================================================

    [[nodiscard]]
    bool isMemoryRequest(
        std::string_view input
    ) const;

    [[nodiscard]]
    bool isQuestion(
        std::string_view input
    ) const;

    [[nodiscard]]
    bool isGreeting(
        std::string_view input
    ) const;

    [[nodiscard]]
    bool isCommand(
        std::string_view input
    ) const;

    [[nodiscard]]
    bool isGenerationRequest(
        std::string_view input
    ) const;

    [[nodiscard]]
    bool isRecallRequest(
        std::string_view input
    ) const;

    // =========================================================
    // SCORING
    // =========================================================

    [[nodiscard]]
    double scoreTalk(
        std::string_view input
    ) const;

    [[nodiscard]]
    double scoreAsk(
        std::string_view input
    ) const;

    [[nodiscard]]
    double scoreRemember(
        std::string_view input
    ) const;

    [[nodiscard]]
    double scoreRecall(
        std::string_view input
    ) const;

    [[nodiscard]]
    double scoreThink(
        std::string_view input
    ) const;

    [[nodiscard]]
    double scoreGenerate(
        std::string_view input
    ) const;

    [[nodiscard]]
    double scoreCommand(
        std::string_view input
    ) const;

    [[nodiscard]]
    double scoreIdle(
        std::string_view input
    ) const;

    // =========================================================
    // ACTION
    // =========================================================

    [[nodiscard]]
    Action actionForIntent(
        Intent intent
    ) const;
};