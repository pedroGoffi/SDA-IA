#include <cmath>
#include <iomanip>
#include <memory>
#define DEBUG

#include "core/Agent.hpp"
#include "core/SDALanguageModel.hpp"

#include "training/Checkpoint.hpp"
#include "training/Dataset.hpp"
#include "training/Embedding.hpp"
#include "training/LMHead.hpp"
#include "training/Tokenizer.hpp"
#include "training/Trainer.hpp"
#include "training/TrainingDataset.hpp"
#include "training/TransformerBlock.hpp"

#include <cstddef>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace {
std::size_t estimateSampleBytes(
    std::size_t sequenceLength,
    std::size_t embeddingDimension
)
{
    constexpr std::size_t tensorMultiplier = 12;
    constexpr std::size_t bytesPerFloat = sizeof(float);

    return
        sequenceLength
        * embeddingDimension
        * bytesPerFloat
        * tensorMultiplier;
}

// =============================================================
// CONFIGURATION
// =============================================================
struct AppConfig {    
    // =========================================================
    // MODEL
    // =========================================================
    std::size_t modelSize = 56;
    // 64 é funcional, mas bastante limitado.
    std::size_t embeddingDimension = modelSize;

    // Regra comum: ~4x a dimensão do embedding.
    std::size_t feedForwardDimension = modelSize * 4;

    // 16 tokens é muito curto para aprender estrutura de linguagem.
    std::size_t sequenceLength = modelSize / 2;


    // =========================================================
    // TRAINING
    // =========================================================    
    std::size_t epochs = 1;

    // 0.001 é relativamente agressivo para SGD puro.
    std::float_t learningRate = 1;

    // Maior batch = gradiente mais estável.
    std::size_t batchSize = 100;

    // 0 = automático.
    std::size_t workers = 0;

    // Log a cada 500 samples.
    std::size_t logEvery = 500;


    // =========================================================
    // CHECKPOINT
    // =========================================================

    std::string checkpointPath =
        "./checkpoints/sda-01.bin";


    // =========================================================
    // DATASET
    // =========================================================

    std::vector<std::string> datasetPaths = {                
        //"./dataset/biblia.txt",
        //"./dataset/darwin_origem_das_especias.txt",
        //"./dataset/clara_dos_anjos.txt",
        "./dataset/os_sertoes.txt",
        //"./dataset/proust-em-busca-do-tempo-perdido-3-o-caminho-de-guermantes.txt"
    };
};

// =============================================================
// PRINTING HELPERS
// =============================================================

void printSeparator()
{
    std::cout
        << "----------------------------------------\n";
}

void printBanner()
{
    std::cout
        << '\n'
        << "========================================\n"
        << "                 SDA-01\n"
        << "========================================\n\n";
}

void printSectionHeader(const char* title)
{
    std::cout << "\n[" << title << "]\n";
    printSeparator();
}

void printTokenIds(
    const char* name,
    const std::vector<std::size_t>& ids
)
{
    std::cout << name << " : ";

    for (const auto id : ids) {
        std::cout << id << ' ';
    }

    std::cout << '\n';
}
void printMemory(const Agent& agent)
{
    const auto& memories =
        agent.memory().all();

    std::cout
        << '\n'
        << "========================================\n"
        << "                MEMORY\n"
        << "========================================\n";

    if (memories.empty()) {
        std::cout
            << "No memories stored.\n"
            << "========================================\n\n";

        return;
    }

    std::cout
        << "Total memories: "
        << memories.size()
        << "\n\n";

    std::size_t index = 1;

    for (const auto& memory : memories) {

        std::cout
            << '['
            << index++
            << "] "
            << memory.content
            << '\n'

            << "    Importance       : "
            << memory.importance
            << '\n'

            << "    Emotional Weight : "
            << memory.emotionalWeight
            << '\n'

            << "    Confidence       : "
            << memory.confidence
            << '\n'

            << '\n';
    }

    std::cout
        << "========================================\n"
        << '\n';
}

void printState(const Agent& agent)
{
    const auto& state = agent.state();

    std::cout
        << '\n'
        << "========================================\n"
        << "                 STATE\n"
        << "========================================\n"

        << std::fixed
        << std::setprecision(2)

        << "Energy     : " << state.energy << '\n'
        << "Happiness  : " << state.happiness << '\n'
        << "Curiosity  : " << state.curiosity << '\n'
        << "Confidence : " << state.confidence << '\n'
        << "Attention  : " << state.attention << '\n'
        << "Trust      : " << state.trust << '\n'
        << "Fear       : " << state.fear << '\n'
        << "Pain       : " << state.pain << '\n'

        << "Busy       : "
        << (state.busy ? "true" : "false")
        << '\n'

        << "Sleeping   : "
        << (state.sleeping ? "true" : "false")
        << '\n'

        << "========================================\n"
        << '\n';
}

// =============================================================
// DATASET LOADING
// =============================================================

// Carrega todos os datasets em datasetPaths, ignorando os que
// vierem vazios. Lança se nenhum dataset válido for carregado.
std::vector<training::Dataset> loadDatasets(
    const std::vector<std::string>& datasetPaths
)
{
    printSectionHeader("DATASET");

    std::vector<training::Dataset> datasets;
    datasets.reserve(datasetPaths.size());

    std::size_t totalSamples = 0;

    for (std::size_t i = 0; i < datasetPaths.size(); ++i) {

        const auto& path = datasetPaths[i];

        std::cout
            << "[" << (i + 1) << "/" << datasetPaths.size()
            << "] Loading: " << path << '\n';

        training::Dataset dataset(path);

        const auto samples = dataset.size();

        std::cout << "    Samples: " << samples << '\n';

        if (samples == 0) {
            std::cerr << "    WARNING: dataset empty.\n";
            continue;
        }

        totalSamples += samples;

        datasets.emplace_back(std::move(dataset));
    }

    if (datasets.empty()) {
        throw std::runtime_error(
            "No valid datasets loaded."
        );
    }

    std::cout
        << '\n'
        << "Datasets loaded : " << datasets.size() << '\n'
        << "Total samples   : " << totalSamples << '\n';

    return datasets;
}

// =============================================================
// TOKENIZER
// =============================================================

training::Tokenizer buildTokenizer(
    const std::vector<training::Dataset>& datasets
)
{
    printSectionHeader("TOKENIZER");

    training::Tokenizer tokenizer;

    for (const auto& dataset : datasets) {
        tokenizer.train(dataset.samples());
    }

    std::cout << "Vocabulary : " << tokenizer.vocabularySize() << '\n';

    if (tokenizer.vocabularySize() == 0) {
        throw std::runtime_error(
            "Tokenizer vocabulary is empty."
        );
    }

    return tokenizer;
}

void runTokenizerSelfTest(const training::Tokenizer& tokenizer)
{
    const std::string testText =
        "O teste do software é a investigação";

    const auto encoded = tokenizer.encode(testText);

    std::cout << '\n';
    printTokenIds("Encoded", encoded);

    std::cout << "Decoded : " << tokenizer.decode(encoded) << '\n';
}

// =============================================================
// TRAINING DATASET
// =============================================================

// Constrói um TrainingDataset por Dataset e depois concatena
// tudo em um único TrainingDataset, para que o Trainer possa
// treinar sobre o conjunto inteiro com paralelismo de batch.
training::TrainingDataset buildCombinedTrainingDataset(
    const std::vector<training::Dataset>& datasets,
    const training::Tokenizer& tokenizer,
    std::size_t sequenceLength
)
{
    printSectionHeader("TRAINING DATASET");

    std::vector<training::TrainingSample> combinedSamples;

    for (std::size_t i = 0; i < datasets.size(); ++i) {

        training::TrainingDataset trainingDataset(
            datasets[i],
            tokenizer,
            sequenceLength
        );

        const auto size = trainingDataset.size();

        std::cout
            << "Dataset " << (i + 1) << " : "
            << size << " training samples\n";

        if (size == 0) {
            continue;
        }

        const auto& samples = trainingDataset.samples();

        combinedSamples.insert(
            combinedSamples.end(),
            samples.begin(),
            samples.end()
        );
    }

    if (combinedSamples.empty()) {
        throw std::runtime_error(
            "No training samples generated."
        );
    }

    std::cout
        << "Total training samples : "
        << combinedSamples.size() << '\n';

    return training::TrainingDataset(
        std::move(combinedSamples)
    );
}

// =============================================================
// MODEL
// =============================================================

struct ModelComponents {
    std::unique_ptr<training::Embedding> embedding;
    std::unique_ptr<training::TransformerBlock> transformer;
    std::unique_ptr<training::LMHead> lmHead;
};

ModelComponents buildModel(
    const training::Tokenizer& tokenizer,
    const AppConfig& config
)
{
    printSectionHeader("MODEL");

    std::cout << "[EMBEDDING] Initializing...\n";

    auto embedding =
        std::make_unique<training::Embedding>(
            tokenizer.vocabularySize(),
            config.embeddingDimension
        );

    std::cout
        << "[EMBEDDING] "
        << tokenizer.vocabularySize()
        << " x "
        << config.embeddingDimension
        << '\n';

    std::cout << "[TRANSFORMER] Initializing...\n";

    auto transformer =
        std::make_unique<training::TransformerBlock>(
            config.embeddingDimension,
            config.feedForwardDimension
        );

    std::cout
        << "[TRANSFORMER] dimension="
        << config.embeddingDimension
        << " hidden="
        << config.feedForwardDimension
        << '\n';

    std::cout << "[LM HEAD] Initializing...\n";

    auto lmHead =
        std::make_unique<training::LMHead>(
            config.embeddingDimension,
            tokenizer.vocabularySize()
        );

    std::cout
        << "[LM HEAD] Vocabulary="
        << tokenizer.vocabularySize()
        << '\n';

    return ModelComponents{
        std::move(embedding),
        std::move(transformer),
        std::move(lmHead)
    };
}

// =============================================================
// CHECKPOINT
// =============================================================

bool tryLoadCheckpoint(
    const std::string& checkpointPath,
    training::Embedding& embedding,
    training::TransformerBlock& transformer,
    training::LMHead& lmHead
)
{
    printSectionHeader("CHECKPOINT");

    const bool loaded =
        training::Checkpoint::load(
            checkpointPath,
            embedding,
            transformer,
            lmHead
        );

    if (loaded) {
        std::cout
            << "Loaded weights from " << checkpointPath
            << " — skipping training.\n";
    }
    else {
        std::cout
            << "No usable checkpoint found at " << checkpointPath
            << " — training from scratch.\n";
    }

    return loaded;
}

void saveCheckpoint(
    const std::string& checkpointPath,
    const training::Embedding& embedding,
    training::TransformerBlock& transformer,
    training::LMHead& lmHead
)
{
    std::cout
        << "[CHECKPOINT] Saving to " << checkpointPath << "...\n";

    training::Checkpoint::save(
        checkpointPath,
        embedding,
        transformer,
        lmHead
    );

    std::cout << "[CHECKPOINT] Saved.\n\n";
}

// =============================================================
// TRAINER
// =============================================================

training::Trainer::Configuration buildTrainerConfiguration(
    const AppConfig& config,
    std::size_t totalTrainingSamples
)
{
    training::Trainer::Configuration configuration;

    configuration.epochs = config.epochs;
    configuration.learningRate = config.learningRate;
    configuration.logEvery = config.logEvery;
    configuration.batchSize = config.batchSize;
    configuration.workers = config.workers;

    // Sem limite artificial de amostras: usa o total gerado a
    // partir de todos os datasets combinados.
    configuration.maxSamples = totalTrainingSamples;

    return configuration;
}

void printTrainerConfiguration(
    const training::Trainer::Configuration& configuration
)
{
    std::cout
        << "Learning rate : " << configuration.learningRate << '\n'
        << "Epochs        : " << configuration.epochs << '\n'
        << "Batch size    : " << configuration.batchSize << '\n'
        << "Workers       : " << configuration.workers << '\n'
        << "Max samples   : " << configuration.maxSamples << '\n';
}

// Treina o modelo (usa o Trainer::train já paralelizado por
// batch) e salva o checkpoint resultante ao final.
void trainAndCheckpoint(
    training::Trainer& trainer,
    const training::TrainingDataset& trainingDataset,
    const std::string& checkpointPath,
    training::Embedding& embedding,
    training::TransformerBlock& transformer,
    training::LMHead& lmHead
)
{
    std::cout
        << "\n========================================\n"
        << "              TRAINING\n"
        << "========================================\n";

    trainer.train(trainingDataset);

    std::cout
        << "\n========================================\n"
        << "          TRAINING COMPLETE\n"
        << "========================================\n\n";

    saveCheckpoint(
        checkpointPath,
        embedding,
        transformer,
        lmHead
    );
}

// =============================================================
// LANGUAGE MODEL / AGENT
// =============================================================

SDALanguageModel buildLanguageModel(
    const training::Tokenizer& tokenizer,
    training::Embedding& embedding,
    training::TransformerBlock& transformer,
    training::LMHead& lmHead,
    std::size_t sequenceLength
)
{
    printSectionHeader("LANGUAGE MODEL");

    SDALanguageModel languageModel(
        tokenizer,
        embedding,
        transformer,
        lmHead,
        sequenceLength
    );

    std::cout << "[LANGUAGE MODEL] Online.\n";

    return languageModel;
}

Agent buildAgent(SDALanguageModel& languageModel)
{
    printSectionHeader("AGENT");

    Agent agent(languageModel);
    agent.boot();

    return agent;
}

// =============================================================
// CHAT LOOP
// =============================================================

void runChat(Agent& agent)
{
    std::cout
        << '\n'
        << "========================================\n"
        << "                  CHAT\n"
        << "========================================\n"
        << "Commands:\n"
        << "  /exit    - shutdown\n"
        << "  /state   - show agent state\n"
        << "  /memory  - show memory status\n"
        << "  /clear   - clear terminal\n"
        << "========================================\n\n";

    std::string input;

    while (true) {

        std::cout << "You: " << std::flush;

        if (!std::getline(std::cin, input)) {
            break;
        }

        if (input.empty()) {
            continue;
        }

        if (input == "/exit") {
            std::cout << "\nSDA-01 shutting down...\n";
            break;
        }

        if (input == "/state") {
            printState(agent);
            continue;
        }

        if (input == "/memory") {
            printMemory(agent);
            continue;
        }

        if (input == "/clear") {
            std::cout << "\033[2J\033[H";
            continue;
        }

        try {
            const auto response = agent.process(input);
            std::cout << "SDA: " << response << "\n\n";
        }
        catch (const std::exception& exception) {
            std::cerr
                << "[AGENT ERROR] " << exception.what() << "\n\n";
        }
    }
}

// =============================================================
// APPLICATION ENTRY POINT
// =============================================================

int runApplication()
{
    const AppConfig config;

    printBanner();

    const auto datasets = loadDatasets(config.datasetPaths);

    const auto tokenizer = buildTokenizer(datasets);

    runTokenizerSelfTest(tokenizer);

    const auto trainingDataset =
        buildCombinedTrainingDataset(
            datasets,
            tokenizer,
            config.sequenceLength
        );

    auto model = buildModel(tokenizer, config);

    const bool loadedFromCheckpoint =
        tryLoadCheckpoint(
            config.checkpointPath,
            *model.embedding,
            *model.transformer,
            *model.lmHead
        );

    printSectionHeader("TRAINER");

    const auto trainerConfiguration =
        buildTrainerConfiguration(
            config,
            trainingDataset.size()
        );

    printTrainerConfiguration(trainerConfiguration);

    training::Trainer trainer(
        *model.embedding,
        *model.transformer,
        *model.lmHead,
        tokenizer,
        config.sequenceLength,
        trainerConfiguration
    );

    if (!loadedFromCheckpoint) {
        trainAndCheckpoint(
            trainer,
            trainingDataset,
            config.checkpointPath,
            *model.embedding,
            *model.transformer,
            *model.lmHead
        );
    }

    auto languageModel =
        buildLanguageModel(
            tokenizer,
            *model.embedding,
            *model.transformer,
            *model.lmHead,
            config.sequenceLength
        );

    auto agent = buildAgent(languageModel);

    runChat(agent);

    std::cout << "\nSDA-01 offline.\n";

    return 0;
}

} // namespace

int main()
{
    try {
        return runApplication();
    }
    catch (const std::exception& exception) {
        std::cerr
            << "\n[FATAL ERROR] " << exception.what() << '\n';

        return 1;
    }
}