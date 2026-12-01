# Estrutura Sequencial e "Bacias" no BasinRAG

As "bacias" no BasinRAG estruturam a **vizinhança de contexto** (briefing) a partir de segmentação sequencial contígua por queda de cosseno. Em corpora flat (1 documento = 1 nó), cada nó forma uma seção unitária com $h(v)=0$. Protocolo e resultados empíricos: [BENCHMARKS](../BENCHMARKS.md) e [EVAL](EVAL.md).

Este documento descreve com precisão o que o código implementa (sem extrapolar afirmações teóricas além do código) e por que a estrutura sequencial é usada como mapa de briefing em vez de substituir o ranking híbrido padrão.

## 1. Motivação: Ruído de Hubs em Grafos de Co-ocorrência

Grafos construídos livremente a partir de co-ocorrência lexical ou entidades extraídas tendem a criar hubs de grau muito alto em termos frequentes (ex.: identificadores utilitários em código ou termos genéricos em artigos). Caminhadas multi-hop não controladas sobre esses hubs tendem a dispersar a ativação para trechos pouco relacionados (*hub congestion*).

Para evitar depender de extração probabilística de grafos via LLM na indexação, o BasinRAG adota uma partição determinística e barata derivada da própria ordem sequencial dos chunks do documento.

## 2. O que as "Bacias" Realmente São no Código

Em `basinrag/core/functional_graph.py`, cada documento é representado por uma sequência ordenada de chunks $v_0, v_1, \dots, v_{m-1}$.

### 2.1 Segmentação Sequencial Contígua por Queda de Cosseno ($\phi$)

O operador de predecessor $\phi: V \to V \cup \{\emptyset\}$ define uma segmentação sequencial contígua (equivalente a TextTiling / chunking semântico em 1D):

- Começa-se uma nova seção no primeiro chunk ($i = 0$) ou sempre que a similaridade de cosseno entre embeddings consecutivos cai abaixo do limiar $\theta_{\text{sim}} = 0.55$ (respeitando o tamanho mínimo de seção $L_{\min} = 3$ chunks) ou quando o comprimento da seção atinge $L_{\max} = 30$ chunks.
- Para o primeiro chunk de cada seção (a âncora / "atrator" $A_i$), $\phi(A_i) = \emptyset$.
- Para os demais chunks da seção, $\phi(v_i) = v_{i-1}$.

Como cada nó tem no máximo um predecessor e no máximo um sucessor na cadeia sequencial (grau de saída $\le 1$ e grau de entrada $\le 1$), cada "bacia" $B(A_i)$ é geometricamente um **caminho linear contíguo de 3 a 30 chunks** pertencentes ao mesmo documento, e a árvore reversa ($\rho$-tree) é a cadeia invertida enraizada no início da seção $A_i$.

### 2.2 Deslocamento na Seção ($h(v)$) e Confinamento de Briefing

A profundidade $h(v)$ é simplesmente o **deslocamento 0-based** do chunk $v$ dentro da sua fatia contígua ($h(A_i) = 0$ no início da seção). No modo de produção `hybrid_rrf`, $h(v)$ **não altera o score das sementes**: depois que BM25 + FAISS + RRF elegem as sementes, o `brief()` hidrata os irmãos da mesma fatia contígua (ordenados por `hops` crescente e coesão decrescente, sujeitos ao orçamento do `SubmodularBudgetPacker` e à deduplicação `prune_redundant_texts()`).

## 3. Heurísticas Topológicas Opt-in (Fora do Padrão de Produção)

> [!NOTE]
> Os mecanismos abaixo são **opt-in** (`experimental_topology` ou `hybrid_topo_rrf`). Nas ablações controladas no QASPER (`docs/EVAL.md`), nenhum deles atingiu o critério pré-registrado de ganho `+0.01` nDCG@10 sobre `hybrid_rrf`, e o ranking padrão permanece BM25 + FAISS RRF.

### 3.1 Peso Exponencial de Deslocamento (`experimental_topology`)

No modo experimental (`apply_hop_prior`), os scores RRF recebem uma atenuação heurística pelo deslocamento $h(v)$ dentro da seção:

$$ S_{\text{exp}}(v) = S_{\text{RRF}}(v) \cdot \left( \omega_{\min} + (1 - \omega_{\min}) \cdot \exp(-h(v) \cdot \lambda) \right) $$

com piso $\omega_{\min} = 0.70$ e decaimento $\lambda = 0.35$. Trata-se de uma **ponderação heurística de posição na seção** (não de um prior bayesiano formal): ela favorece levemente chunks próximos ao início da fatia enquanto preserva um piso de 70% para evidências no final da seção. Em corpora flat ($h(v) = 0$), o fator reduz-se à identidade `1.0`. No mesmo modo experimental, `multi_signal_drf` combina sinais normalizados por uma função `tanh` monótona limitada (`0.5 + 0.5 * tanh(x - 0.5)`).

### 3.2 Ativação BFS 3-Hop Penalizada por Grau (`hybrid_topo_rrf`)

O modo opt-in `hybrid_topo_rrf` acrescenta um 3º canal RRF (`TopoFeatureEncoder`, peso $\beta = 0.15$) combinando:
- deslocamento na seção ($h$),
- coesão da bacia,
- **`compute_hub_penalized_flux`**: uma **ativação por espalhamento BFS de até 3 saltos penalizada por grau** ($1/\sqrt{\deg}$ por salto, ignorando atalhos `virtual-edge` — **não** é difusão espectral nem operador Laplaciano), e
- similaridade com o embedding do resumo L3 da bacia quando existente (com fallback explícito para o embedding L0 da âncora da seção quando L3 está ausente).

No modo `local`, `TopologicalLocalSearch` executa Personalized PageRank (15 iterações de método das potências) confinado ao subgrafo das top-3 bacias das sementes.

## 4. Complexidade Real de Construção

- **Detecção de atratores (`detect_attractors`):** DFS iterativo de 3 estados em tempo **$O(|V|)$** e espaço **$O(|V|)$** (não Floyd $O(1)$-espaço), com quebra determinística de ciclos.
- **Partição em bacias e $\rho$-trees (`partition_into_basins` / `rho_parent_child`):** cada bacia itera estritamente sobre o próprio conjunto de membros `member_set` com lookup direto no mapa `successor`, garantindo complexidade total **$O(N)$** no número de chunks (tanto em corpora fatiados quanto em corpora flat com $B = N$ bacias).
- **Custo dominante de indexação:** em CPU local, a geração de embeddings densos (`BAAI/bge-base-en-v1.5`) domina amplamente o tempo de ingestão (>95% do wall-clock em testes de 1M tokens); a construção da partição sequencial e do BM25 CSR representa uma fração pequena e linear no número de chunks.
