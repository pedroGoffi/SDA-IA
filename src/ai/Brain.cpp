#include "ai/Brain.hpp"
#include "utils/string_utils.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <string>

Brain::Brain(
    State& state,
    Personality& personality,
    MemoryStore& memory
)
    : state_(state),
      personality_(personality),
      memory_(memory)
{
}

// =============================================================
// MEMORY REQUEST
// =============================================================

bool Brain::isMemoryRequest(
    std::string_view input
) const
{
    return utils::containsAny(input, {
        "meu nome é",
        "meu nome e",
        "me chamo",
        "meu trabalho é",
        "meu trabalho e",
        "eu sou",
        "eu gosto",
        "eu moro",
        "lembre",
        "lembra",
        "memorize",
        "guarde",
        "salve isso",
        "não esqueça",
        "nao esqueca"
    });
}

// =============================================================
// RECALL REQUEST
// =============================================================

bool Brain::isRecallRequest(
    std::string_view input
) const
{
    return utils::containsAny(input, {
        "você lembra",
        "voce lembra",
        "lembra de",
        "você sabe quem",
        "voce sabe quem",
        "o que você sabe sobre",
        "o que voce sabe sobre",
        "qual é meu",
        "qual e meu"
    });
}

// =============================================================
// QUESTION
// =============================================================

bool Brain::isQuestion(
    std::string_view input
) const
{
    if (input.contains('?')) {
        return true;
    }

    return utils::containsAny(input, {
        "quem",
        "qual",
        "quando",
        "onde",
        "como",
        "por que",
        "porque",
        "quanto",
        "quantos",
        "quantas",
        "posso",
        "devo",
        "será que",
        "sera que"
    });
}

// =============================================================
// GREETING
// =============================================================

bool Brain::isGreeting(
    std::string_view input
) const
{
    return utils::containsAny(input, {
        "oi",
        "olá",
        "ola",
        "hello",
        "hey",
        "hi",
        "bom dia",
        "boa tarde",
        "boa noite",
        "e ai",
        "e aí"
    });
}

// =============================================================
// COMMAND
// =============================================================

bool Brain::isCommand(
    std::string_view input
) const
{
    return utils::containsAny(input, {
        "execute",
        "executar",
        "rode",
        "rodar",
        "inicie",
        "iniciar",
        "pare",
        "parar",
        "mova",
        "mover",
        "ande",
        "andar",
        "vá",
        "va",
        "olhe",
        "olhar",
        "explore",
        "explorar"
    });
}

// =============================================================
// GENERATION
// =============================================================

bool Brain::isGenerationRequest(
    std::string_view input
) const
{
    return utils::containsAny(input, {
        "escreva",
        "escrever",
        "crie",
        "criar",
        "gere",
        "gerar",
        "faça",
        "faca",
        "implemente",
        "implementar",
        "programe",
        "programar",
        "mostre um exemplo",
        "desenvolva"
    });
}

// =============================================================
// INTENT
// =============================================================

Intent Brain::detectIntent(
    std::string_view input
) const
{
    if (input.empty()) {
        return Intent::Unknown;
    }

    /*
     * Ordem importa.
     *
     * Uma frase como:
     *
     * "Você lembra qual é meu nome?"
     *
     * é simultaneamente pergunta e memória.
     *
     * Para o Brain, memória tem prioridade.
     */

    if (isMemoryRequest(input)) {
        return Intent::Memory;
    }

    if (isRecallRequest(input)) {
        return Intent::Memory;
    }

    if (isCommand(input)) {
        return Intent::Command;
    }

    if (isGenerationRequest(input)) {
        return Intent::Statement;
    }

    if (isGreeting(input)) {
        return Intent::Greeting;
    }

    if (isQuestion(input)) {
        return Intent::Question;
    }

    return Intent::Statement;
}

// =============================================================
// TALK SCORE
// =============================================================

double Brain::scoreTalk(
    std::string_view input
) const
{
    double score = 0.25;

    score += personality_.empathy * 0.25;
    score += state_.happiness * 0.15;
    score += state_.trust * 0.15;

    if (isGreeting(input)) {
        score += 0.45;
    }

    return score;
}

// =============================================================
// ASK SCORE
// =============================================================

double Brain::scoreAsk(
    std::string_view input
) const
{
    double score = 0.15;

    score += personality_.curiosity * 0.35;
    score += state_.confidence * 0.10;

    if (isQuestion(input)) {
        score += 0.50;
    }

    return score;
}

// =============================================================
// REMEMBER SCORE
// =============================================================

double Brain::scoreRemember(
    std::string_view input
) const
{
    double score = 0.05;

    if (isMemoryRequest(input)) {
        score += 1.0;
    }

    return score;
}

// =============================================================
// RECALL SCORE
// =============================================================

double Brain::scoreRecall(
    std::string_view input
) const
{
    double score = 0.05;

    if (isRecallRequest(input)) {
        score += 1.0;
    }

    return score;
}

// =============================================================
// THINK SCORE
// =============================================================

double Brain::scoreThink(
    std::string_view input
) const
{
    double score = 0.15;

    score += state_.curiosity * 0.30;
    score += personality_.caution * 0.20;

    if (input.size() > 80) {
        score += 0.20;
    }

    if (isQuestion(input)) {
        score += 0.15;
    }

    return score;
}

// =============================================================
// GENERATE SCORE
// =============================================================

double Brain::scoreGenerate(
    std::string_view input
) const
{
    double score = 0.05;

    if (isGenerationRequest(input)) {
        score += 1.0;
    }

    return score;
}

// =============================================================
// COMMAND SCORE
// =============================================================

double Brain::scoreCommand(
    std::string_view input
) const
{
    double score = 0.05;

    if (isCommand(input)) {
        score += 1.0;
    }

    return score;
}

// =============================================================
// IDLE SCORE
// =============================================================

double Brain::scoreIdle(
    std::string_view input
) const
{
    if (input.empty()) {
        return 1.0;
    }

    return 0.0;
}

// =============================================================
// ACTION FOR INTENT
// =============================================================

Action Brain::actionForIntent(
    Intent intent
) const
{
    switch (intent) {

        case Intent::Greeting:
            return Action::Talk;

        case Intent::Question:
            return Action::Think;

        case Intent::Statement:
            return Action::Talk;

        case Intent::Command:
            return Action::Command;

        case Intent::Memory:
            return Action::Remember;

        case Intent::Unknown:
            return Action::Talk;
    }

    return Action::Idle;
}

// =============================================================
// DECIDE
// =============================================================

Decision Brain::decide(
    std::string_view input
) const
{
    if (input.empty()) {
        return {
            .action = Action::Idle,
            .intent = Intent::Unknown,
            .score = 1.0
        };
    }

    const Intent intent =
        detectIntent(input);

    /*
     * Primeiro identificamos a intenção.
     *
     * Depois calculamos a ação.
     */

    Action action =
        actionForIntent(intent);

    double score = 0.0;

    switch (action) {

        case Action::Talk:
            score = scoreTalk(input);
            break;

        case Action::Ask:
            score = scoreAsk(input);
            break;

        case Action::Think:
            score = scoreThink(input);
            break;

        case Action::Remember:
            score = scoreRemember(input);
            break;

        case Action::Recall:
            score = scoreRecall(input);
            break;

        case Action::Generate:
            score = scoreGenerate(input);
            break;

        case Action::Command:
            score = scoreCommand(input);
            break;

        case Action::Idle:
            score = scoreIdle(input);
            break;

        default:
            score = 0.0;
            break;
    }

    /*
     * Ajustes comportamentais.
     */

    if (
        action == Action::Talk &&
        state_.energy < 0.10
    ) {
        action = Action::Idle;
        score = 0.5;
    }

    /*
     * Se o usuário pediu explicitamente
     * para lembrar algo, nunca deixamos
     * personalidade sobrescrever isso.
     */

    if (isMemoryRequest(input)) {

        return {
            .action = Action::Remember,
            .intent = Intent::Memory,
            .score = scoreRemember(input)
        };
    }

    if (isRecallRequest(input)) {

        return {
            .action = Action::Recall,
            .intent = Intent::Memory,
            .score = scoreRecall(input)
        };
    }

    if (isCommand(input)) {

        return {
            .action = Action::Command,
            .intent = Intent::Command,
            .score = scoreCommand(input)
        };
    }

    if (isGenerationRequest(input)) {

        return {
            .action = Action::Generate,
            .intent = Intent::Statement,
            .score = scoreGenerate(input)
        };
    }

    return {
        .action = action,
        .intent = intent,
        .score = score
    };
}