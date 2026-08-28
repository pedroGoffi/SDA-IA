#include "core/Agent.hpp"

#include <algorithm>
#include <iostream>
#include <string>

// =============================================================
// CONSTRUCTOR
// =============================================================

Agent::Agent(
    LanguageModel& languageModel
)
    : state_()
    , personality_()
    , memory_()
    , brain_(
        state_,
        personality_,
        memory_
    )
    , languageModel_(
        languageModel
    )
{
}

// =============================================================
// BOOT
// =============================================================

void Agent::boot()
{
    std::cout
        << "SDA-01 booting...\n";

    std::cout
        << "[CORE] Online\n";

    std::cout
        << "[MEMORY] Online\n";

    std::cout
        << "[BRAIN] Online\n";

    std::cout
        << "[LANGUAGE MODEL] Online\n";

    std::cout
        << "[STATE] Online\n";

    std::cout << '\n';

    std::cout
        << "SDA-01 ready.\n\n";
}

// =============================================================
// PROCESS
// =============================================================

std::string Agent::process(
    const std::string& input
)
{
    if (input.empty()) {
        return {};
    }

    const Decision decision =
        brain_.decide(input);

    updateState(decision);

    return execute(
        input,
        decision
    );
}

// =============================================================
// EXECUTION
// =============================================================

std::string Agent::execute(
    std::string_view input,
    const Decision& decision
)
{
    switch (decision.action) {

        // -----------------------------------------------------
        // IDLE
        // -----------------------------------------------------

        case Action::Idle:
        std::cout << "[EXEC] Action::Idle\n";
            return {};

        // -----------------------------------------------------
        // TALK
        // -----------------------------------------------------

        case Action::Talk:
        std::cout << "[EXEC] Action::Talk\n";
            return talk(input);

        // -----------------------------------------------------
        // ASK
        // -----------------------------------------------------

        case Action::Ask:
        std::cout << "[EXEC] Action::Ask\n";
            return ask(input);

        // -----------------------------------------------------
        // THINK
        // -----------------------------------------------------

        case Action::Think:
        std::cout << "[EXEC] Action::Think\n";
            return think(input);

        // -----------------------------------------------------
        // REMEMBER
        // -----------------------------------------------------

        case Action::Remember:
        std::cout << "[EXEC] Action::Remember\n";
            return remember(input);

        // -----------------------------------------------------
        // RECALL
        // -----------------------------------------------------

        case Action::Recall:
        std::cout << "[EXEC] Action::Recall\n";
        {
            return languageModel_.generate(
                buildContext(input),
                96
            );
        }

        // -----------------------------------------------------
        // GENERATE
        // -----------------------------------------------------

        case Action::Generate:
        std::cout << "[EXEC] Action::Generate\n";
        {
            return languageModel_.generate(
                buildContext(input),
                128
            );
        }

        // -----------------------------------------------------
        // COMMAND
        // -----------------------------------------------------

        case Action::Command:
        std::cout << "[EXEC] Action::Command\n";
        {
            /*
             * Futuramente:
             *
             * commandParser_
             * commandExecutor_
             *
             * Um comando não deve necessariamente
             * passar pelo LanguageModel.
             */

            return {};
        }

        // -----------------------------------------------------
        // MOVE
        // -----------------------------------------------------

        case Action::Move:
        std::cout << "[EXEC] Action::Move\n";
        {
            /*
             * Futuramente:
             *
             * motors_.move(...)
             */

            return {};
        }

        // -----------------------------------------------------
        // LOOK
        // -----------------------------------------------------

        case Action::Look:
        std::cout << "[EXEC] Action::Look\n";
        {
            /*
             * Futuramente:
             *
             * camera_
             * vision_
             * sensors_
             */

            return {};
        }

        // -----------------------------------------------------
        // EXPLORE
        // -----------------------------------------------------

        case Action::Explore:
        std::cout << "[EXEC] Action::Explore\n";
        {
            /*
             * Futuramente:
             *
             * navigation_
             * sensors_
             * map_
             */

            return {};
        }

        // -----------------------------------------------------
        // STOP
        // -----------------------------------------------------

        case Action::Stop:
        std::cout << "[EXEC] Action::Stop\n";
        {
            /*
             * Futuramente:
             *
             * motors_.stop()
             */

            return {};
        }
    }

    return {};
}

// =============================================================
// TALK
// =============================================================

std::string Agent::talk(
    std::string_view input
)
{
    return languageModel_.generate(
        buildContext(input),
        96
    );
}

// =============================================================
// ASK
// =============================================================

std::string Agent::ask(
    std::string_view input
)
{
    const std::string prompt =
        "Faça uma pergunta curta e natural "
        "para entender melhor o usuário.\n\n"
        "Entrada:\n"
        + std::string(input)
        + "\n\n"
        "Pergunta:";

    return languageModel_.generate(
        prompt,
        32
    );
}

// =============================================================
// REMEMBER
// =============================================================

std::string Agent::remember(
    std::string_view input
)
{
    memory_.remember({
        .content = std::string(input),
        .importance = 0.8,
        .emotionalWeight = state_.happiness,
        .confidence = 1.0
    });

    return languageModel_.generate(
        "Responda naturalmente ao usuário "
        "considerando esta informação:\n\n"
        + std::string(input),
        64
    );
}

// =============================================================
// THINK
// =============================================================

std::string Agent::think(
    std::string_view input
)
{
    const std::string prompt =
        "Analise cuidadosamente o seguinte "
        "problema antes de responder.\n\n"
        "Entrada:\n"
        + std::string(input)
        + "\n\n"
        "Resposta:";

    return languageModel_.generate(
        prompt,
        128
    );
}

// =============================================================
// CONTEXT
// =============================================================

std::string Agent::buildContext(
    std::string_view input
) const
{
    /*
     * Atualmente o contexto contém somente
     * a entrada do usuário.
     *
     * Este ponto será responsável futuramente
     * por montar o contexto completo do agente:
     *
     *   input
     *   +
     *   memória
     *   +
     *   estado
     *   +
     *   personalidade
     *   +
     *   percepção
     */

    return std::string(input);
}

// =============================================================
// STATE
// =============================================================

void Agent::updateState(
    const Decision& decision
)
{
    switch (decision.action) {

        case Action::Talk:
            state_.energy -= 0.01;
            break;

        case Action::Ask:
            state_.energy -= 0.02;
            state_.curiosity += 0.02;
            break;

        case Action::Think:
            state_.energy -= 0.03;
            break;

        case Action::Remember:
            state_.energy -= 0.01;
            break;

        case Action::Recall:
            state_.energy -= 0.01;
            break;

        case Action::Generate:
            state_.energy -= 0.02;
            break;

        case Action::Move:
            state_.energy -= 0.03;
            break;

        case Action::Look:
            state_.energy -= 0.01;
            break;

        case Action::Explore:
            state_.energy -= 0.05;
            break;

        case Action::Stop:
            break;

        case Action::Command:
            break;

        case Action::Idle:
            break;
    }

    // ---------------------------------------------------------
    // LIMITS
    // ---------------------------------------------------------

    state_.energy =
        std::clamp(
            state_.energy,
            0.0F,
            1.0F
        );

    state_.happiness =
        std::clamp(
            state_.happiness,
            0.0F,
            1.0F
        );

    state_.curiosity =
        std::clamp(
            state_.curiosity,
            0.0F,
            1.0F
        );

    state_.trust =
        std::clamp(
            state_.trust,
            0.0F,
            1.0F
        );

    state_.confidence =
        std::clamp(
            state_.confidence,
            0.0F,
            1.0F
        );
}

// =============================================================
// ACCESSORS
// =============================================================

const State& Agent::state() const
{
    return state_;
}

const MemoryStore& Agent::memory() const
{
    return memory_;
}