#pragma once

#include <cstddef>
#include <random>
#include <vector>

namespace training {

/*
 * Configuração de amostragem para geração de texto.
 *
 * temperature : escala os logits antes do softmax.
 *               < 1.0 = mais conservador/determinístico
 *               > 1.0 = mais aleatório/criativo
 *
 * topK        : mantém apenas os K tokens mais prováveis antes de
 *               amostrar. 0 desativa o filtro (considera todo o
 *               vocabulário).
 *
 * topP        : nucleus sampling — mantém o menor conjunto de
 *               tokens (em ordem decrescente de probabilidade)
 *               cuja massa de probabilidade acumulada atinge
 *               topP. Um valor >= 1.0 desativa o filtro.
 */
struct SamplingConfig
{
    float temperature = 0.8F;
    std::size_t topK = 40;
    float topP = 0.9F;
};

class Sampler
{
public:
    explicit Sampler(unsigned int seed = std::random_device{}());

    // Recebe os logits de uma única posição (vocabularySize valores)
    // e retorna o id do token amostrado.
    auto sample(
        const std::vector<float>& logits,
        const SamplingConfig& config
    ) -> std::size_t;

private:
    std::mt19937 generator_;
};

}
