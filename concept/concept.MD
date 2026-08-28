\documentclass[11pt]{article}
\usepackage[a4paper,margin=2.5cm]{geometry}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb}
\usepackage{mathtools}
\usepackage{xcolor}
\usepackage{titlesec}
\usepackage{enumitem}
\usepackage{hyperref}
\usepackage{fancyhdr}
\usepackage{booktabs}
\usepackage{array}

\definecolor{headcolor}{HTML}{1a2a4a}
\definecolor{rulecolor}{HTML}{4a6fa5}

\titleformat{\section}{\large\bfseries\color{headcolor}}{\thesection}{0.6em}{}
\titleformat{\subsection}{\normalsize\bfseries\color{headcolor}}{\thesubsection}{0.6em}{}
\renewcommand{\arraystretch}{1.3}

\pagestyle{fancy}
\fancyhf{}
\renewcommand{\headrulewidth}{0.4pt}
\fancyhead[L]{\small\textit{Transformer do zero em C++ — Fundamentos Matemáticos}}
\fancyhead[R]{\small\thepage}

\hypersetup{colorlinks=true, linkcolor=rulecolor, urlcolor=rulecolor}

\newcommand{\R}{\mathbb{R}}
\newcommand{\vect}[1]{\mathbf{#1}}
\newcommand{\mat}[1]{\mathbf{#1}}

\title{\vspace{-2cm}\textcolor{headcolor}{\Huge\textbf{Fundamentos Matemáticos do\\Modelo de Linguagem (\texttt{training/})}}\\[0.5em]
\large Análise do código C++ — Attention, Feed-Forward, LayerNorm,\\Embeddings, Cross-Entropy e Backpropagation}
\author{Documento técnico gerado a partir da base de código}
\date{Agosto de 2026}

\begin{document}
\maketitle
\thispagestyle{empty}

\begin{abstract}
\noindent Este documento descreve a matemática por trás da implementação de um modelo de linguagem estilo GPT (decoder-only Transformer) encontrada no código C++ fornecido — módulos \texttt{Embedding}, \texttt{PositionalEmbedding}, \texttt{CausalSelfAttention}, \texttt{FeedForward}, \texttt{LayerNorm}, \texttt{LMHead}, \texttt{CrossEntropy}, \texttt{Trainer} e \texttt{SGD}. Para cada componente é apresentado (1) o forward pass, (2) a derivação do backward pass tal como implementado, e (3) observações sobre correção numérica. Ao final, uma seção de melhorias futuras cobre otimização, arquitetura, paralelismo e qualidade de treinamento.
\end{abstract}

\newpage
\tableofcontents
\newpage

% ============================================================
\section{Visão geral da arquitetura}

O pipeline implementado é um Transformer decoder-only autoregressivo, análogo em estrutura ao GPT-1/GPT-2, mas com uma única camada de bloco Transformer (\texttt{TransformerBlock}). O fluxo de dados é:

\[
\text{tokens} \xrightarrow{\text{Tokenizer}} \text{IDs} \xrightarrow{\text{Embedding}} \vect{E} \xrightarrow{\text{+ Positional}} \vect{X}_0 \xrightarrow{\text{TransformerBlock}} \vect{X}_1 \xrightarrow{\text{LMHead}} \text{logits} \xrightarrow{\text{softmax}} P(\text{próximo token})
\]

Cada amostra de treino é uma sequência de comprimento $T$ (\texttt{sequenceLength}) com dimensão de embedding $d$ (\texttt{dimension}). Denotamos a matriz de entrada por $\vect{X} \in \R^{T \times d}$, onde cada linha $\vect{x}_i \in \R^d$ representa a posição $i$ da sequência.

O treinamento usa \emph{teacher forcing}: para uma sequência de entrada $(t_0, \dots, t_{T-1})$, o alvo em cada posição $i$ é o próximo token $t_{i+1}$ (ver \texttt{TrainingDataset::build}, que desliza uma janela sobre os IDs tokenizados).

% ============================================================
\section{Embeddings}

\subsection{Embedding de token}

A camada \texttt{Embedding} mantém uma matriz de pesos $\vect{W}_{emb} \in \R^{V \times d}$, onde $V$ é o tamanho do vocabulário. O \emph{lookup} é simplesmente a seleção de linha:

\[
\vect{e}_i = \vect{W}_{emb}[\,\text{id}_i,\, :\,]
\]

Isso é matematicamente equivalente a multiplicar um vetor \emph{one-hot} $\vect{o}_i \in \{0,1\}^V$ pela matriz: $\vect{e}_i = \vect{o}_i^\top \vect{W}_{emb}$. Essa equivalência é o que justifica o gradiente implementado em \texttt{Embedding::backward}:

\[
\frac{\partial \mathcal{L}}{\partial \vect{W}_{emb}[\text{id}_i,:]} \mathrel{+}= \frac{\partial \mathcal{L}}{\partial \vect{e}_i}
\]

Ou seja, o gradiente que chega em cada posição é simplesmente \emph{acumulado} na linha correspondente ao token — exatamente o que o código faz ao iterar `tokenIds` e somar em `weightGradients[tokenId]`. Quando o mesmo token aparece várias vezes na sequência, os gradientes de todas as ocorrências se somam (regra da cadeia sobre uma função com múltiplos usos da mesma variável).

\subsection{Inicialização (Xavier/Glorot uniforme)}

As três projeções de atenção, os embeddings e a primeira camada do feed-forward usam:

\[
\vect{W}_{ij} \sim \mathcal{U}\!\left(-\ell,\, \ell\right), \qquad \ell = \sqrt{\dfrac{6}{n_{in} + n_{out}}}
\]

Essa é a inicialização de \textbf{Glorot/Xavier} \cite{glorot2010}. A justificativa: se as ativações de entrada têm variância $\sigma_x^2$, para uma camada linear $y = Wx$ com pesos i.i.d.\ de variância $\sigma_w^2$, a variância da saída é $\text{Var}(y) \approx n_{in}\,\sigma_w^2\,\sigma_x^2$. Escolhendo $\sigma_w^2 = \frac{2}{n_{in}+n_{out}}$ (que corresponde ao limite $\ell$ de uma uniforme, pois $\text{Var}(\mathcal{U}(-\ell,\ell)) = \ell^2/3$) mantém a variância aproximadamente estável entre camadas, tanto no forward quanto no backward, evitando gradientes que explodem ou desaparecem. O \texttt{LMHead}, porém, usa uma faixa fixa $\mathcal{U}(-0.02, 0.02)$ — convenção herdada do GPT-2, independente da dimensão.

A semente fixa \texttt{std::mt19937 generator(42)} é usada para reprodutibilidade, comum em código pedagógico/experimental, mas significa que \emph{todas} as camadas do mesmo tamanho recebem a mesma sequência de números pseudoaleatórios caso o gerador seja reconstruído com a mesma semente — algo a observar em futuras refatorações.

\subsection{Positional Embedding}

A camada \texttt{PositionalEmbedding} soma, posição a posição, um vetor aprendível ao embedding do token:

\[
\vect{x}_i = \vect{e}_i + \vect{p}_i, \qquad \vect{p}_i \in \R^d \text{ é a linha } i \text{ de uma matriz treinável } \vect{P} \in \R^{T_{max}\times d}
\]

Isso é o esquema de \textbf{posições aprendidas} (como no GPT-2), em contraste com as codificações senoidais fixas do Transformer original \cite{vaswani2017}. Note que, no código atual, $\vect{P}$ é instanciada \emph{a cada chamada} de `Trainer::trainSample` (uma nova `PositionalEmbedding` local), o que significa que os pesos posicionais são reinicializados aleatoriamente a cada amostra e \textbf{nunca são atualizados pelo otimizador} — não há gradiente de volta para $\vect{P}$ em nenhum lugar do `Trainer` ou do `TransformerBlock::backward`. Do ponto de vista matemático, o modelo está efetivamente somando ruído fixo (por chamada) às posições, sem aprender codificação posicional real. Isso é discutido na seção de melhorias.

% ============================================================
\section{Self-Attention Causal}

\subsection{Projeções lineares}

Para uma entrada $\vect{X}\in\R^{T\times d}$, calculam-se três projeções lineares (sem bias):

\[
\vect{Q} = \vect{X}\vect{W}_Q,\qquad \vect{K} = \vect{X}\vect{W}_K,\qquad \vect{V} = \vect{X}\vect{W}_V, \qquad \vect{W}_Q,\vect{W}_K,\vect{W}_V \in \R^{d\times d}
\]

implementado em \texttt{CausalSelfAttention::linear} como uma multiplicação matricial padrão: $\text{output}[r][o] = \sum_k \text{input}[r][k]\cdot\text{weights}[k][o]$.

Este código implementa \textbf{single-head attention} — não há divisão de $d$ em múltiplas cabeças, diferente do Transformer original.

\subsection{Scores de atenção e escala}

\[
\vect{S} = \frac{\vect{Q}\vect{K}^\top}{\sqrt{d}} \in \R^{T\times T}, \qquad S_{ij} = \frac{\vect{q}_i \cdot \vect{k}_j}{\sqrt{d}}
\]

A divisão por $\sqrt{d}$ (\emph{scaled dot-product attention} \cite{vaswani2017}) evita que o produto escalar cresça em magnitude com a dimensão $d$: se as componentes de $\vect{q}_i,\vect{k}_j$ são i.i.d.\ com variância 1, $\text{Var}(\vect{q}_i\cdot\vect{k}_j) = d$, então dividir por $\sqrt d$ normaliza a variância de volta a 1, mantendo os logits do softmax numa faixa razoável e evitando gradientes quase nulos por saturação.

\subsection{Máscara causal}

\texttt{applyCausalMask} define $S_{ij} = -\infty$ para $j > i$. Isso impõe a restrição autoregressiva: a posição $i$ só pode "ver" posições $j \le i$. Formalmente, é a aplicação de uma máscara triangular inferior:

\[
S_{ij} \leftarrow
\begin{cases}
S_{ij} & j \le i\\
-\infty & j > i
\end{cases}
\]

Após o softmax, $-\infty \Rightarrow e^{-\infty}=0$, ou seja, peso de atenção zero para posições futuras — preservando a propriedade autoregressiva necessária para o treinamento tipo GPT (previsão do próximo token sem "vazamento" de informação futura).

\subsection{Softmax por linha}

Para cada linha $\vect{s}_i$ da matriz de scores:

\[
\text{softmax}(\vect{s}_i)_j = \frac{e^{s_{ij}}}{\sum_{k} e^{s_{ik}}}
\]

O código subtrai o máximo da linha antes de exponenciar (\texttt{value = std::exp(value - maximum)}) — o truque padrão de \textbf{estabilidade numérica do softmax}: como $\text{softmax}(\vect{s}) = \text{softmax}(\vect{s} - c)$ para qualquer constante $c$ (a subtração se cancela na razão), subtrair o máximo garante que o maior expoente seja $0$, evitando overflow de \texttt{float} ao calcular $e^{s_{ij}}$ para valores grandes.

\subsection{Combinação com Value}

\[
\text{output}_i = \sum_{j=1}^{T} A_{ij}\, \vect{v}_j, \qquad \vect{A} = \text{softmax}(\vect{S})
\]

Ou seja, cada posição de saída é uma média ponderada dos vetores de valor, com pesos dados pela relevância (score de atenção) entre a posição atual e as anteriores.

\subsection{Backward da atenção}

O \texttt{backward} recomputa o forward (Q, K, V, scores, softmax) e então propaga o gradiente na ordem inversa das operações — a técnica clássica de \emph{backpropagation via regra da cadeia}, aplicada estágio por estágio:

\paragraph{1. Output = Attention·V.} Dado $\frac{\partial \mathcal L}{\partial \text{output}_i} = \vect{g}_i$:

\[
\frac{\partial \mathcal L}{\partial \vect{v}_j} = \sum_i A_{ij}\,\vect{g}_i, \qquad
\frac{\partial \mathcal L}{\partial A_{ij}} = \vect{g}_i \cdot \vect{v}_j
\]

Exatamente as linhas `dValue[j][d] += attention * gradient[i][d]` e `dScores[i][j] += gradient[i][d] * value[j][d]`.

\paragraph{2. Softmax backward.} Para $\vect{y}=\text{softmax}(\vect{s})$, a derivada de Jacobiano completo é $\frac{\partial y_j}{\partial s_k} = y_j(\delta_{jk}-y_k)$. Quando propagamos um vetor de gradiente de saída $\vect{dy}$, o gradiente de entrada correspondente é:

\[
dx_j = y_j\Big(dy_j - \sum_k dy_k\, y_k\Big)
\]

que é exatamente a fórmula usada no comentário do código e implementada como \texttt{dot = $\sum_j$ dScores[i][j]*scores[i][j]}; \texttt{dScores[i][j] = scores[i][j]*(dScores[i][j] - dot)}. Essa é uma forma fechada e eficiente de multiplicar pelo Jacobiano do softmax sem construir a matriz $T\times T$ completa. As posições futuras ($j>i$), mascaradas no forward, recebem gradiente zero no backward — consistente, pois não contribuíram para a saída.

\paragraph{3. Scores = QK$^\top/\sqrt d$.} Como $S_{ij} = \frac{1}{\sqrt d}\sum_k Q_{ik}K_{jk}$:

\[
\frac{\partial \mathcal L}{\partial Q_{id}} = \sum_j \frac{dS_{ij}}{\sqrt d}\,K_{jd}, \qquad
\frac{\partial \mathcal L}{\partial K_{jd}} = \sum_i \frac{dS_{ij}}{\sqrt d}\,Q_{id}
\]

\paragraph{4. Camadas lineares Q, K, V.} Para $\vect{Q}=\vect{X}\vect{W}_Q$, a regra da cadeia de multiplicação matricial dá:

\[
\frac{\partial \mathcal L}{\partial \vect{W}_Q} = \vect{X}^\top \frac{\partial \mathcal L}{\partial \vect{Q}}, \qquad
\frac{\partial \mathcal L}{\partial \vect{X}}\Big|_{\text{via }Q} = \frac{\partial \mathcal L}{\partial \vect{Q}}\,\vect{W}_Q^\top
\]

e simetricamente para $K$ e $V$. Como $\vect{X}$ alimenta as três projeções, o gradiente total em $\vect{X}$ é a \textbf{soma} das três contribuições — o que o código faz corretamente acumulando em \texttt{dInput[row][inputDimension]} dentro do mesmo laço para Query, Key e Value.

% ============================================================
\section{Feed-Forward e GELU}

\subsection{Rede de duas camadas}

\[
\vect{h} = \text{GELU}(\vect{x}\vect{W}_1 + \vect{b}_1), \qquad \vect{y} = \vect{h}\vect{W}_2 + \vect{b}_2
\]

com $\vect{W}_1\in\R^{d\times d_{ff}}$, $\vect{W}_2\in\R^{d_{ff}\times d}$. Essa é a sub-rede \emph{position-wise feed-forward} do Transformer, aplicada independentemente a cada posição da sequência, expandindo para uma dimensão oculta maior ($d_{ff}$, tipicamente $4d$) e depois projetando de volta.

\subsection{Aproximação tanh do GELU}

O código usa a aproximação popularizada pelo GPT-2/BERT:

\[
\text{GELU}(x) \approx \frac{x}{2}\left[1+\tanh\!\Big(\sqrt{\tfrac{2}{\pi}}\,(x+0.044715\,x^3)\Big)\right]
\]

Essa é uma aproximação da definição exata $\text{GELU}(x) = x\,\Phi(x)$, onde $\Phi$ é a função de distribuição acumulada da normal padrão — interpretável como "a entrada $x$ multiplicada pela probabilidade de que uma variável gaussiana seja menor que $x$", uma forma suave de \emph{gating} estocástico que generaliza o ReLU (que é o "gate" determinístico $\mathbb{1}[x>0]$) \cite{hendrycks2016}.

\subsection{Derivada do GELU}

A implementação de \texttt{geluDerivative} deriva a aproximação tanh analiticamente. Escrevendo $u(x) = \sqrt{2/\pi}\,(x+0.044715x^3)$ e $t=\tanh(u)$:

\[
\text{GELU}(x) = \frac{x}{2}(1+t)
\]

Pela regra do produto:

\[
\text{GELU}'(x) = \frac{1}{2}(1+t) + \frac{x}{2}\cdot(1-t^2)\cdot u'(x), \qquad u'(x)=\sqrt{\tfrac{2}{\pi}}\big(1+3\cdot0.044715\,x^2\big)
\]

que corresponde exatamente às variáveis `tanhInner`, `derivativeInner` e à expressão de retorno no código.

\subsection{Backward da camada feed-forward}

Segue a regra da cadeia padrão para MLP de duas camadas:
\begin{enumerate}[itemsep=2pt]
  \item $\frac{\partial \mathcal L}{\partial \vect{W}_2} = \vect{h}^\top \vect{dy}$, $\frac{\partial \mathcal L}{\partial \vect{b}_2}=\sum_{\text{linhas}} \vect{dy}$, $\frac{\partial \mathcal L}{\partial \vect{h}} = \vect{dy}\,\vect{W}_2^\top$
  \item $\frac{\partial \mathcal L}{\partial (\vect{x}\vect{W}_1+\vect{b}_1)} = \frac{\partial \mathcal L}{\partial \vect{h}} \odot \text{GELU}'(\vect{x}\vect{W}_1+\vect{b}_1)$ (produto de Hadamard — aplicação elemento a elemento da regra da cadeia sobre uma não linearidade)
  \item $\frac{\partial \mathcal L}{\partial \vect{W}_1} = \vect{x}^\top\,(\text{gradiente acima})$, e propagação para $\vect{x}$ de forma análoga à camada 2.
\end{enumerate}

% ============================================================
\section{Layer Normalization}

\subsection{Forward}

Para cada linha (posição) $\vect{x}\in\R^d$:

\[
\mu = \frac{1}{d}\sum_{i=1}^d x_i, \qquad
\sigma^2 = \frac{1}{d}\sum_{i=1}^d (x_i-\mu)^2, \qquad
\hat x_i = \frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}}, \qquad
y_i = \gamma_i\,\hat x_i + \beta_i
\]

Diferente de Batch Normalization, a normalização ocorre \emph{ao longo da dimensão de features}, independentemente para cada posição da sequência e cada amostra — por isso funciona bem com sequências de comprimento variável e batch sizes pequenos, sendo a escolha padrão em Transformers \cite{ba2016}. $\epsilon$ evita divisão por zero quando $\sigma^2\approx 0$.

\subsection{Backward}

Esta é a derivada mais intrincada do código porque $\mu$ e $\sigma^2$ dependem de \emph{todas} as componentes de $\vect{x}$ simultaneamente. Definindo $dx\hat{}_i = dy_i\cdot\gamma_i$ (gradiente em relação a $\hat x_i$), a derivada fechada padrão de LayerNorm é:

\[
\frac{\partial \mathcal L}{\partial x_i} = \frac{1}{d\cdot\sqrt{\sigma^2+\epsilon}}\left[d\cdot dx\hat{}_i - \sum_{k} dx\hat{}_k - \hat x_i \sum_k dx\hat{}_k\,\hat x_k\right]
\]

que é exatamente a expressão implementada com \texttt{sumGradient} $=\sum_k dx\hat{}_k$ e \texttt{sumGradientNormalized} $=\sum_k dx\hat{}_k\,\hat x_k$. Intuitivamente, os três termos correspondem a: (i) o gradiente direto, (ii) a correção pela dependência da média $\mu$, e (iii) a correção pela dependência da variância $\sigma^2$ — ambos $\mu$ e $\sigma^2$ são funções de todos os $x_i$, então a regra da cadeia precisa "distribuir de volta" essas dependências cruzadas.

Nota: o código atual \textbf{não calcula} $\partial \mathcal L/\partial\gamma$ nem $\partial \mathcal L/\partial\beta$ — apenas propaga o gradiente para a entrada $\vect x$. Isso significa que $\gamma$ e $\beta$ permanecem fixos nos valores de inicialização ($\gamma=1,\beta=0$) durante todo o treinamento, isto é, a camada de normalização não tem parâmetros aprendíveis efetivos. É apontado como melhoria futura.

% ============================================================
\section{Bloco Transformer: conexões residuais}

\texttt{TransformerBlock::forward} implementa a arquitetura \textbf{Post-LN} (normalização após a soma residual, como no Transformer original, em vez do Pre-LN usado no GPT-2):

\[
\vect{X}_1 = \text{LayerNorm}\big(\vect{X}_0 + \text{Attention}(\vect{X}_0)\big), \qquad
\vect{X}_2 = \text{LayerNorm}\big(\vect{X}_1 + \text{FFN}(\vect{X}_1)\big)
\]

As \textbf{conexões residuais} ($\vect{X}+\text{Sublayer}(\vect{X})$) permitem que o gradiente flua diretamente através da soma (derivada da identidade é 1), mitigando o desaparecimento de gradiente em redes profundas \cite{he2016}. No backward, isso aparece como a soma de dois gradientes: o que retorna pela sub-camada mais o gradiente "direto" vindo do atalho residual — implementado literalmente em \texttt{dInputFromResidual + attentionGradients.input} e de forma análoga para a segunda conexão residual.

% ============================================================
\section{Camada de saída e função de perda}

\subsection{LM Head}

Projeção linear final de $\R^d$ para $\R^V$ (logits sobre o vocabulário):

\[
\text{logits} = \vect{X}\vect{W}_{lm} + \vect{b}_{lm}
\]

\subsection{Cross-Entropy com log-sum-exp estável}

A perda para uma posição com alvo $t$ é:

\[
\mathcal L = -\log \text{softmax}(\vect z)_t = -\Big(z_t - \log\sum_k e^{z_k}\Big) = \underbrace{\log\sum_k e^{z_k}}_{\text{LSE}} - z_t
\]

O código calcula o \textbf{log-sum-exp} de forma numericamente estável subtraindo o máximo:

\[
\text{LSE}(\vect z) = m + \log\sum_k e^{z_k - m}, \qquad m=\max_k z_k
\]

evitando overflow em $e^{z_k}$. A perda total é a média sobre as posições da sequência (\texttt{totalLoss / logits.size()}).

\subsection{Gradiente da Cross-Entropy}

Uma das identidades mais elegantes de deep learning: o gradiente da composição softmax + cross-entropy tem forma fechada extremamente simples:

\[
\frac{\partial \mathcal L}{\partial z_k} = p_k - \mathbb{1}[k=t], \qquad \vect p = \text{softmax}(\vect z)
\]

Isso é exatamente `gradients[position][token] = probabilities[token]`, com a subtração de 1 no índice do alvo (`gradients[position][target] -= scale`), tudo escalado por $1/T$ pela média sobre a sequência. Essa simplicidade decorre do cancelamento entre a derivada do softmax e a derivada do log — não é uma coincidência de implementação, mas uma propriedade matemática da família exponencial.

% ============================================================
\section{Otimização: SGD e o laço de treinamento}

\subsection{Gradiente Descendente Estocástico}

\[
\theta \leftarrow \theta - \eta\,\frac{\partial \mathcal L}{\partial \theta}
\]

implementado de forma direta em \texttt{SGD::step} para vetores e matrizes de parâmetros, com $\eta$ = \texttt{learningRate}.

\subsection{Treinamento em mini-batch}

O \texttt{Trainer} calcula, para cada amostra do batch, o gradiente completo (forward + backward), e então \textbf{promedia} os gradientes antes de aplicar um único passo de otimização:

\[
\bar g_\theta = \frac{1}{B}\sum_{b=1}^{B} g_\theta^{(b)}
\]

Isso é o \emph{mini-batch gradient descent} clássico: promediar reduz a variância da estimativa do gradiente verdadeiro (sobre toda a distribuição de dados) em comparação com SGD amostra-a-amostra, ao custo de mais computação por passo.

\subsection{Backpropagation Through Time / Structure}

Note que cada bloco de código (\texttt{Attention}, \texttt{FeedForward}, \texttt{LayerNorm}, \texttt{Embedding}) \emph{recomputa o forward} dentro do seu próprio \texttt{backward}, em vez de reutilizar ativações já calculadas (não há um "cache" de ativações intermediárias passado explicitamente entre forward e backward). Isso é o padrão \textbf{recompute-on-backward}: simplifica a interface (cada módulo é auto-contido), mas dobra o custo computacional do forward em relação a uma implementação que armazena ativações (\emph{activation caching}), como fazem frameworks de produção (PyTorch, TensorFlow).

% ============================================================
\section{Amostragem (geração de texto)}

\texttt{TextGenerator::generate} usa \textbf{decodificação gulosa} (\emph{greedy decoding}):

\[
\text{próximo token} = \arg\max_k\; \text{logits}_{T-1,k}
\]

isto é, sempre escolhe o token de maior probabilidade, de forma determinística. Isso é simples e reprodutível, mas tende a gerar texto repetitivo e sem diversidade, pois não há amostragem estocástica nem busca (beam search).

% ============================================================
\newpage
\section{Melhorias futuras}

\subsection{Correção de bugs matemáticos}

\begin{itemize}[itemsep=4pt]
  \item \textbf{Positional embeddings não treináveis:} hoje \texttt{PositionalEmbedding} é recriada e reinicializada aleatoriamente a cada chamada de \texttt{trainSample}, e seu gradiente nunca é propagado nem usado num passo de otimizador. A correção matemática é tratá-la como um parâmetro persistente do modelo (como \texttt{Embedding}), computar $\partial\mathcal L/\partial\vect P$ e atualizá-la via SGD, ou substituí-la por codificação posicional \textbf{senoidal fixa} (sem parâmetros), que já funciona corretamente sem gradiente.
  \item \textbf{$\gamma,\beta$ do LayerNorm não são atualizados:} o \texttt{backward} não retorna $\partial\mathcal L/\partial\gamma$ e $\partial\mathcal L/\partial\beta$. As fórmulas corretas são $\frac{\partial \mathcal L}{\partial \gamma_i}=\sum_{\text{posições}} dy_i\,\hat x_i$ e $\frac{\partial \mathcal L}{\partial \beta_i}=\sum_{\text{posições}} dy_i$. Sem isso, o modelo perde parte da sua capacidade expressiva (LayerNorm efetivamente vira normalização pura, sem afinamento aprendido).
  \item \textbf{Nenhum bias na atenção nem gradiente dos pesos de saída da atenção após projeção:} adicionar termos de bias nas projeções $Q,K,V$ (opcional, mas comum) e considerar uma matriz de projeção de saída $\vect W_O$ (atualmente ausente — a saída da atenção vai direto para a soma residual).
\end{itemize}

\subsection{Arquitetura}

\begin{itemize}[itemsep=4pt]
  \item \textbf{Multi-Head Attention:} dividir $d$ em $h$ cabeças de dimensão $d/h$, calculando atenção em paralelo em subespaços diferentes e concatenando: $\text{MHA}(\vect X)=\text{Concat}(\text{head}_1,\dots,\text{head}_h)\vect W_O$. Isso permite capturar diferentes tipos de relação (sintática, posicional, semântica) simultaneamente \cite{vaswani2017}.
  \item \textbf{Pre-LN em vez de Post-LN:} mover a normalização para \emph{antes} da sub-camada ($\vect X + \text{Sublayer}(\text{LN}(\vect X))$) estabiliza o treinamento de redes profundas e permite dispensar \emph{warm-up} agressivo de learning rate.
  \item \textbf{Empilhar múltiplos \texttt{TransformerBlock}:} atualmente há apenas um bloco; modelos reais empilham $N$ blocos (ex.\ 12, 24, 96) para aumentar a capacidade representacional.
  \item \textbf{Positional encoding relativo / RoPE:} substituir embeddings posicionais absolutos por \emph{Rotary Position Embeddings} (RoPE) ou por atenção com posições relativas, melhorando a generalização para sequências mais longas que as vistas em treino.
  \item \textbf{Dropout} nas sub-camadas de atenção e feed-forward, como regularização contra overfitting.
  \item \textbf{Tokenização em subpalavras (BPE/Unigram)} em vez do tokenizador atual baseado em espaços/pontuação — reduz o tamanho efetivo do vocabulário e trata melhor palavras raras/fora do vocabulário.
\end{itemize}

\subsection{Otimização}

\begin{itemize}[itemsep=4pt]
  \item \textbf{Adam / AdamW} em vez de SGD puro: mantém médias móveis do primeiro e segundo momento do gradiente,
  \[
  m_t=\beta_1 m_{t-1}+(1-\beta_1)g_t,\quad v_t=\beta_2 v_{t-1}+(1-\beta_2)g_t^2,\quad \theta \leftarrow \theta - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
  \]
  convergindo de forma muito mais estável para Transformers do que SGD puro.
  \item \textbf{Learning rate scheduling}: warm-up linear seguido de decaimento cosseno, técnica padrão em treinamento de Transformers.
  \item \textbf{Gradient clipping} (norma global), para evitar explosão de gradiente em treinos mais profundos.
  \item \textbf{Weight decay} (regularização $L_2$) para reduzir overfitting em vocabulários pequenos.
\end{itemize}

\subsection{Engenharia e desempenho}

\begin{itemize}[itemsep=4pt]
  \item \textbf{Cache de ativações forward} entre \texttt{forward} e \texttt{backward} para evitar recomputação total (hoje cada \texttt{backward} refaz o \texttt{forward} inteiro).
  \item \textbf{Paralelismo real de batch}: a classe já expõe \texttt{Configuration::workers}, mas o laço de treinamento atual processa amostras sequencialmente antes de agregar — introduzir um pool de threads (\texttt{std::thread}/\texttt{std::async}) para paralelizar o forward+backward de cada amostra do batch.
  \item \textbf{Vetorização/BLAS}: substituir os laços `for` manuais de multiplicação de matriz por uma biblioteca otimizada (Eigen, BLAS) ou ao menos por técnicas de \emph{tiling} e SIMD, já que hoje a complexidade é $O(T^2 d + T d^2)$ por camada implementada de forma ingênua tripla-aninhada.
  \item \textbf{Precisão mista (fp16/bf16)} para treinar modelos maiores mais rápido, mantendo acumuladores em fp32 para estabilidade.
  \item \textbf{KV-cache na geração}: em \texttt{TextGenerator}, cada novo token recomputa o forward completo sobre toda a sequência; cachear $\vect K,\vect V$ das posições já processadas tornaria a geração incremental $O(T)$ em vez de $O(T^2)$ acumulado.
\end{itemize}

\subsection{Qualidade de geração}

\begin{itemize}[itemsep=4pt]
  \item Substituir \emph{greedy decoding} por \textbf{amostragem com temperatura}, \textbf{top-k} ou \textbf{top-p (nucleus sampling)}, e opcionalmente \emph{beam search}, para gerar texto mais diverso e natural.
  \item \textbf{Repetition penalty} para evitar loops de tokens repetidos, comum em modelos pequenos com decodificação gulosa.
\end{itemize}

% ============================================================
\newpage
\begin{thebibliography}{9}

\bibitem{vaswani2017} Vaswani, A. et al. \textit{Attention Is All You Need}. NeurIPS, 2017.
\bibitem{glorot2010} Glorot, X., Bengio, Y. \textit{Understanding the difficulty of training deep feedforward neural networks}. AISTATS, 2010.
\bibitem{hendrycks2016} Hendrycks, D., Gimpel, K. \textit{Gaussian Error Linear Units (GELUs)}. arXiv:1606.08415, 2016.
\bibitem{ba2016} Ba, J. L., Kiros, J. R., Hinton, G. E. \textit{Layer Normalization}. arXiv:1607.06450, 2016.
\bibitem{he2016} He, K. et al. \textit{Deep Residual Learning for Image Recognition}. CVPR, 2016.

\end{thebibliography}

\end{document}