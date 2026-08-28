#pragma once

#include "training/Embedding.hpp"
#include "training/LMHead.hpp"
#include "training/TransformerBlock.hpp"

#include <string>

namespace training {

/*
 * Serialização binária simples dos pesos treináveis:
 * Embedding, atenção (Q/K/V), feed-forward (W1/b1/W2/b2) e LMHead.
 *
 * Não inclui os embeddings posicionais nem gamma/beta do
 * LayerNorm — nenhum dos dois é atualizado pelo otimizador hoje
 * (ver observações no documento de fundamentos matemáticos), então
 * checkpointá-los não teria efeito prático ainda.
 */
class Checkpoint
{
public:
    static auto save(
        const std::string& path,
        const Embedding& embedding,
        TransformerBlock& transformer,
        LMHead& lmHead
    ) -> void;

    // Retorna false (e não altera nada) se o arquivo não existir,
    // estiver corrompido, ou se as dimensões salvas não baterem
    // com o modelo atual (ex.: embeddingDimension ou vocabulário
    // mudaram desde que o checkpoint foi salvo).
    static auto load(
        const std::string& path,
        Embedding& embedding,
        TransformerBlock& transformer,
        LMHead& lmHead
    ) -> bool;
};

}
