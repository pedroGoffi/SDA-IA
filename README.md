# SDA — Serial Designation A

> Um estudo pessoal sobre como construir, do zero, um sistema inspirado em um cérebro artificial.

O **SDA (Serial Designation A)** nasceu de uma motivação simples: eu assisti *Murder Drones* e fiquei curioso com a ideia de robôs que possuem personalidade, memória, emoções, percepção e capacidade de tomar decisões.

Em vez de apenas utilizar uma API ou uma LLM pronta, decidi tentar construir minha própria arquitetura para estudar **como esses sistemas poderiam funcionar por dentro**.

O projeto não tem como objetivo reproduzir uma inteligência artificial comercial ou criar uma AGI.

É um **projeto experimental e educacional**, desenvolvido para aprender mais sobre programação, inteligência artificial, matemática e arquitetura de sistemas.

---

## Objetivo

A ideia do SDA é estudar como diferentes componentes podem trabalhar juntos para formar algo que se aproxime de um "cérebro artificial".

A arquitetura atualmente explora conceitos como:

* processamento de linguagem;
* tokenização;
* embeddings;
* redes neurais;
* Transformer;
* atenção;
* treinamento;
* backpropagation;
* otimização;
* memória;
* estado interno;
* personalidade;
* emoções;
* tomada de decisão;
* execução de ações;
* processamento em GPU.

A intenção é entender **cada camada**, em vez de simplesmente tratar a inteligência artificial como uma caixa-preta.

---

## Arquitetura

A arquitetura do projeto está sendo construída aproximadamente desta forma:

```text
                    ┌─────────────────┐
                    │      INPUT      │
                    │    Usuário      │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │      BRAIN      │
                    │                 │
                    │ percepção       │
                    │ memória         │
                    │ estado          │
                    │ personalidade   │
                    │ decisão         │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │   PROCESSING    │
                    │                 │
                    │ Tokenization    │
                    │ Embeddings      │
                    │ Attention       │
                    │ Neural Network  │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │     OUTPUT      │
                    │                 │
                    │ resposta        │
                    │ ação            │
                    │ memória         │
                    │ mudança estado  │
                    └─────────────────┘
```

O objetivo é evoluir essa arquitetura gradualmente, adicionando novas capacidades sem transformar o projeto em uma única classe responsável por tudo.

---

## Brain

O `Brain` é o núcleo da arquitetura.

Ele é responsável por receber uma entrada e determinar o que deve acontecer a partir dela.

Por exemplo:

```text
Entrada
   │
   ▼
┌──────────────┐
│    Brain     │
└──────┬───────┘
       │
       ├── Pergunta
       ├── Conversa
       ├── Memória
       ├── Comando
       ├── Geração
       ├── Recall
       └── Pensamento
```

A intenção é que o `Brain` deixe de ser apenas um classificador baseado em regras e evolua para um sistema onde as decisões sejam influenciadas pelo estado interno, memória, personalidade e processamento neural.

---

## Estado

O SDA possui um estado interno que representa algumas variáveis do sistema:

```cpp
struct State {
    float energy = 1.0F;

    float happiness = 0.5F;
    float curiosity = 0.5F;
    float confidence = 0.5F;
    float attention = 0.5F;
    float trust = 0.5F;
    float fear = 0.0F;
    float pain = 0.0F;

    bool busy = false;
    bool sleeping = false;
};
```

Esses valores não representam emoções humanas reais.

São apenas uma forma experimental de estudar como **variáveis internas podem influenciar o comportamento de um agente**.

---

## Memória

O sistema possui uma camada de memória capaz de armazenar informações relevantes:

```cpp
struct Memory {
    std::string content;

    double importance = 0.5;
    double emotionalWeight = 0.0;
    double confidence = 1.0;
};
```

A ideia futura é fazer a memória participar do processo de decisão, recuperação de contexto e formação do comportamento.

---

## Neural Network

Uma das partes mais importantes do estudo é implementar uma pequena rede neural sem depender diretamente de frameworks completos de deep learning.

O projeto possui componentes como:

```text
Embedding
    │
    ▼
Positional Embedding
    │
    ▼
Attention
    │
    ▼
Feed Forward
    │
    ▼
Layer Normalization
    │
    ▼
Transformer Block
    │
    ▼
Output
```

Isso permite estudar diretamente conceitos matemáticos utilizados em modelos modernos.

---

## Training

O treinamento também está sendo implementado no próprio projeto.

Entre os componentes estudados estão:

* Forward propagation
* Backpropagation
* Gradientes
* Cross Entropy
* SGD
* Softmax
* GELU
* Layer Normalization
* Attention

A intenção não é competir com frameworks como PyTorch ou TensorFlow.

O objetivo é entender **o que esses frameworks estão fazendo por baixo**.

---

## GPU

Como parte do estudo de performance, o SDA possui um backend utilizando **OpenCL**.

A ideia é mover operações matemáticas pesadas para a GPU, como:

```text
Matrix Multiplication
        │
        ├── Forward
        ├── Backward
        ├── Attention
        ├── Embedding
        ├── LayerNorm
        └── Optimization
```

Isso também permite estudar programação paralela e computação heterogênea.

---

## Dataset

Para os experimentos de linguagem, o projeto utiliza textos públicos/literários para formar datasets de treinamento.

Entre os textos utilizados nos experimentos estão:

* Bíblia
* A Origem das Espécies — Charles Darwin
* Clara dos Anjos — Lima Barreto
* Os Sertões — Euclides da Cunha
* Em Busca do Tempo Perdido — Marcel Proust

Esses datasets são utilizados principalmente para experimentação com tokenização, treinamento e geração de texto.

---

## Estrutura

```text
SDA/
│
├── include/
│   │
│   ├── ai/
│   ├── backend/
│   ├── core/
│   ├── memory/
│   ├── state/
│   ├── training/
│   └── utils/
│
├── src/
│   │
│   ├── ai/
│   ├── backend/
│   ├── core/
│   ├── memory/
│   ├── state/
│   ├── training/
│   └── utils/
│
├── dataset/
│
├── CMakeLists.txt
└── README.md
```

---

## Tecnologias

* C++
* CMake
* OpenCL
* Linux
* Programação concorrente
* Álgebra linear
* Probabilidade
* Cálculo
* Redes neurais
* Transformers

---

## Por que C++?

Uma das decisões do projeto foi utilizar C++ para poder trabalhar mais próximo da implementação.

Isso permite estudar diretamente:

* gerenciamento de memória;
* estruturas de dados;
* performance;
* paralelismo;
* GPU;
* representação numérica;
* execução de operações matriciais;
* arquitetura de software.

A ideia é evitar abstrações desnecessárias durante a fase de aprendizado.

---

## O que estou estudando com o projeto

O SDA acabou se tornando muito mais do que um projeto sobre inteligência artificial.

Ele está sendo utilizado para estudar:

```text
Matemática
    │
    ├── Álgebra Linear
    ├── Probabilidade
    ├── Estatística
    ├── Cálculo
    └── Otimização
          │
          ▼
Computação
    │
    ├── C++
    ├── CPU
    ├── GPU
    ├── OpenCL
    └── Paralelismo
          │
          ▼
Inteligência Artificial
    │
    ├── Redes Neurais
    ├── Attention
    ├── Transformers
    ├── Embeddings
    └── Treinamento
          │
          ▼
Agentes
    │
    ├── Memória
    ├── Estado
    ├── Personalidade
    └── Decisão
```

---

## Estado atual

O SDA ainda está em desenvolvimento.

Algumas partes já funcionam individualmente, enquanto outras ainda estão sendo implementadas e refinadas.

O projeto está sendo desenvolvido de forma incremental:

```text
Regras
  ↓
Brain
  ↓
Estado
  ↓
Memória
  ↓
Rede Neural
  ↓
Treinamento
  ↓
GPU
  ↓
Integração
  ↓
Agente
```

Muitos componentes ainda são experimentais.

E isso faz parte do objetivo.

---

## Inspiração

A inspiração principal para o projeto veio de **Murder Drones**.

O nome **SDA — Serial Designation A** é uma referência direta à série.

A ideia não é recriar nenhum personagem específico, mas utilizar a ficção como motivação para explorar uma pergunta que achei interessante:

> **Como seria tentar construir, do zero, algo que tenha memória, estado interno, personalidade e capacidade de tomar decisões?**

O projeto é minha tentativa de estudar essa pergunta através de código e matemática.

---

## Aviso

Este projeto é **experimental e educacional**.

Não é uma AGI, não possui consciência e não pretende reproduzir uma inteligência humana.

O objetivo é aprender construindo.

---

## License

Projeto pessoal para estudos e experimentação.
