#include "training/Checkpoint.hpp"

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <utility>

namespace training {

namespace {

constexpr std::uint32_t kMagic = 0x31414453; // "SDA1" em little-endian
constexpr std::uint32_t kVersion = 1;

void writeMatrix(std::ofstream& file, const Matrix& matrix)
{
    const std::uint64_t rows = matrix.size();
    const std::uint64_t cols = rows > 0 ? matrix.front().size() : 0;

    file.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
    file.write(reinterpret_cast<const char*>(&cols), sizeof(cols));

    for (const auto& row : matrix) {
        file.write(
            reinterpret_cast<const char*>(row.data()),
            static_cast<std::streamsize>(row.size() * sizeof(float))
        );
    }
}

void writeVector(std::ofstream& file, const std::vector<float>& vector)
{
    const std::uint64_t size = vector.size();

    file.write(reinterpret_cast<const char*>(&size), sizeof(size));

    file.write(
        reinterpret_cast<const char*>(vector.data()),
        static_cast<std::streamsize>(vector.size() * sizeof(float))
    );
}

// Lê para um buffer novo. Retorna false se o stream acabar no meio
// da leitura (arquivo truncado/corrompido).
bool readMatrix(std::ifstream& file, Matrix& outMatrix)
{
    std::uint64_t rows = 0;
    std::uint64_t cols = 0;

    file.read(reinterpret_cast<char*>(&rows), sizeof(rows));
    file.read(reinterpret_cast<char*>(&cols), sizeof(cols));

    if (!file) {
        return false;
    }

    Matrix matrix(
        rows,
        std::vector<float>(cols)
    );

    for (auto& row : matrix) {
        file.read(
            reinterpret_cast<char*>(row.data()),
            static_cast<std::streamsize>(cols * sizeof(float))
        );

        if (!file) {
            return false;
        }
    }

    outMatrix = std::move(matrix);
    return true;
}

bool readVector(std::ifstream& file, std::vector<float>& outVector)
{
    std::uint64_t size = 0;

    file.read(reinterpret_cast<char*>(&size), sizeof(size));

    if (!file) {
        return false;
    }

    std::vector<float> vector(size);

    file.read(
        reinterpret_cast<char*>(vector.data()),
        static_cast<std::streamsize>(size * sizeof(float))
    );

    if (!file) {
        return false;
    }

    outVector = std::move(vector);
    return true;
}

bool shapeMatches(const Matrix& stored, const Matrix& current)
{
    if (stored.size() != current.size()) {
        return false;
    }

    if (stored.empty()) {
        return true;
    }

    return stored.front().size() == current.front().size();
}

bool shapeMatches(
    const std::vector<float>& stored,
    const std::vector<float>& current
)
{
    return stored.size() == current.size();
}

} // namespace

auto Checkpoint::save(
    const std::string& path,
    const Embedding& embedding,
    TransformerBlock& transformer,
    LMHead& lmHead
) -> void
{
    std::ofstream file(path, std::ios::binary);

    if (!file) {
        throw std::runtime_error(
            "Unable to open checkpoint for writing: " + path
        );
    }

    file.write(reinterpret_cast<const char*>(&kMagic), sizeof(kMagic));
    file.write(reinterpret_cast<const char*>(&kVersion), sizeof(kVersion));

    writeMatrix(file, embedding.weights());

    writeMatrix(file, transformer.attention().queryWeights());
    writeMatrix(file, transformer.attention().keyWeights());
    writeMatrix(file, transformer.attention().valueWeights());

    writeMatrix(file, transformer.feedForward().inputWeights());
    writeMatrix(file, transformer.feedForward().outputWeights());
    writeVector(file, transformer.feedForward().inputBias());
    writeVector(file, transformer.feedForward().outputBias());

    writeMatrix(file, lmHead.weights());
    writeVector(file, lmHead.bias());

    if (!file) {
        throw std::runtime_error(
            "Failed while writing checkpoint: " + path
        );
    }
}

auto Checkpoint::load(
    const std::string& path,
    Embedding& embedding,
    TransformerBlock& transformer,
    LMHead& lmHead
) -> bool
{
    std::ifstream file(path, std::ios::binary);

    if (!file) {
        // Ainda não existe checkpoint — não é erro, só não há
        // nada para carregar.
        return false;
    }

    std::uint32_t magic = 0;
    std::uint32_t version = 0;

    file.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    file.read(reinterpret_cast<char*>(&version), sizeof(version));

    if (!file || magic != kMagic || version != kVersion) {
        return false;
    }

    Matrix embeddingWeights;
    Matrix queryWeights;
    Matrix keyWeights;
    Matrix valueWeights;
    Matrix ffInputWeights;
    Matrix ffOutputWeights;
    std::vector<float> ffInputBias;
    std::vector<float> ffOutputBias;
    Matrix lmWeights;
    std::vector<float> lmBias;

    const bool readOk =
        readMatrix(file, embeddingWeights) &&
        readMatrix(file, queryWeights) &&
        readMatrix(file, keyWeights) &&
        readMatrix(file, valueWeights) &&
        readMatrix(file, ffInputWeights) &&
        readMatrix(file, ffOutputWeights) &&
        readVector(file, ffInputBias) &&
        readVector(file, ffOutputBias) &&
        readMatrix(file, lmWeights) &&
        readVector(file, lmBias);

    if (!readOk) {
        return false;
    }

    // Recusa carregar um checkpoint cujas dimensões não batem com
    // o modelo recém-construído (ex.: embeddingDimension ou
    // vocabulário mudaram desde que foi salvo). Sem essa checagem,
    // um std::vector::operator= com tamanho diferente ainda
    // funcionaria silenciosamente, mas deixaria o modelo com pesos
    // de um vocabulário/dimensão errados.
    const bool shapesOk =
        shapeMatches(embeddingWeights, embedding.weights()) &&
        shapeMatches(queryWeights, transformer.attention().queryWeights()) &&
        shapeMatches(keyWeights, transformer.attention().keyWeights()) &&
        shapeMatches(valueWeights, transformer.attention().valueWeights()) &&
        shapeMatches(ffInputWeights, transformer.feedForward().inputWeights()) &&
        shapeMatches(ffOutputWeights, transformer.feedForward().outputWeights()) &&
        shapeMatches(ffInputBias, transformer.feedForward().inputBias()) &&
        shapeMatches(ffOutputBias, transformer.feedForward().outputBias()) &&
        shapeMatches(lmWeights, lmHead.weights()) &&
        shapeMatches(lmBias, lmHead.bias());

    if (!shapesOk) {
        return false;
    }

    embedding.weights() = std::move(embeddingWeights);

    transformer.attention().queryWeights() = std::move(queryWeights);
    transformer.attention().keyWeights() = std::move(keyWeights);
    transformer.attention().valueWeights() = std::move(valueWeights);

    transformer.feedForward().inputWeights() = std::move(ffInputWeights);
    transformer.feedForward().outputWeights() = std::move(ffOutputWeights);
    transformer.feedForward().inputBias() = std::move(ffInputBias);
    transformer.feedForward().outputBias() = std::move(ffOutputBias);

    lmHead.weights() = std::move(lmWeights);
    lmHead.bias() = std::move(lmBias);

    return true;
}

}
