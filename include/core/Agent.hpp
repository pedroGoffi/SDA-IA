#pragma once

#include "ai/Brain.hpp"
#include "ai/Personality.hpp"
#include "core/LanguageModel.hpp"
#include "memory/MemoryStore.hpp"
#include "state/State.hpp"

#include <string>
#include <string_view>

class Agent {
public:
    explicit Agent(
        LanguageModel& languageModel
    );

    void boot();

    [[nodiscard]]
    std::string process(
        const std::string& input
    );

    [[nodiscard]]
    const State& state() const;

    [[nodiscard]]
    const MemoryStore& memory() const;

private:
    State state_;
    Personality personality_;
    MemoryStore memory_;
    Brain brain_;

    LanguageModel& languageModel_;

    // =========================================================
    // EXECUTION
    // =========================================================

    [[nodiscard]]
    std::string execute(
        std::string_view input,
        const Decision& decision
    );

    // =========================================================
    // ACTIONS
    // =========================================================

    [[nodiscard]]
    std::string talk(
        std::string_view input
    );

    [[nodiscard]]
    std::string ask(
        std::string_view input
    );

    [[nodiscard]]
    std::string remember(
        std::string_view input
    );

    [[nodiscard]]
    std::string think(
        std::string_view input
    );

    // =========================================================
    // CONTEXT
    // =========================================================

    [[nodiscard]]
    std::string buildContext(
        std::string_view input
    ) const;

    // =========================================================
    // STATE
    // =========================================================

    void updateState(
        const Decision& decision
    );
};
