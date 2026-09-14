# Ranking e briefing

Contrato de produção do BasinRAG 1.1.0. Números e como medir: [EVAL.md](EVAL.md) e [BENCHMARKS.md](../BENCHMARKS.md).

O ranking padrão é **`hybrid_rrf`**: BM25 + FAISS fundidos por RRF. Bacias **particionam o índice** e o `brief()` hidrata irmãos da árvore ρ **depois** das sementes (ordem hop↑, coesão↓, cap por documento). Hop e DRF **não** reordenam as sementes nesse modo.

## Modos

| Modo | Quando usar |
|---|---|
| `hybrid_rrf` (padrão) | Produção e gate. Topologia não muda a ordem das sementes. |
| `experimental_topology` | Opt-in. Hop/DRF/expand no pool RRF. Só após ablação no mesmo pool de candidatos. Nunca substitui as sementes por topologia local/global. |
| `hybrid_topo_rrf` | Opt-in. 3º canal RRF com `TopoFeatureEncoder` (ρ-hops, coesão, PPR, L3 se existir). **No-op em índices flat** (SciFact). Não liga hop/DRF/expand. |

`BASINRAG_RANKING_MODE` / `ranking_mode` selecionam o modo. `experimental_topology` e `hybrid_topo_rrf` não são o default.

Flags aditivas:

| Env | Efeito |
|---|---|
| `BASINRAG_EXPAND_GRAPH=true` | Só `expand_graph` no híbrido (sem hop/DRF). No-op em flat. |
| `BASINRAG_TOPO_CHANNEL_BETA=0.15` | Peso β do 3º canal quando `ranking_mode=hybrid_topo_rrf` (clamp `[0, 0.3]`). |

## Dois caminhos de índice

O retriever escolhe constantes a partir da geometria do índice (`index_is_flat`): um nó por documento versus folhas fatiadas.

| | Flat (SciFact) | Long-doc (QASPER / papers) |
|---|---|---|
| Unidade | 1 documento = 1 nó | Folhas sentence-window (~1–2 sentenças); overflow por caracteres |
| α RRF | `0.15` | `0.40` (congelado; grelha no QASPER val **não** é ciclo de GO — [EVAL.md](EVAL.md)) |
| Pool | `max(50, top_k×5)` | `max(200, top_k×10)` |
| BM25 no RRF | Só vota dentro do pool denso | União denso ∪ expansão RM3 ∪ BM25@10 no membership |
| Rescue só-BM25 | Não | Até 2 papers, inserção na 3ª posição |
| Cross-encoder | Sempre ignorado | Só se `use_rerank=True` |
| Bacias no briefing | 1:1; não acrescentam contexto | Irmãos ρ hidratados após as sementes RRF |
| `hybrid_topo_rrf` | Idêntico a `hybrid_rrf` | 3º canal no pool RRF |

Ingestão de produto é **adaptativa** (`chunk_policy_version=2`): documentos curtos (`len <= 4000` caracteres) usam o splitter legado **512 / 128**; documentos longos usam as mesmas folhas sentence-window **256 / 32** que o gate QASPER (`split_document_chunks` / `split_sentence_leaves`). Reindex é obrigatório para fontes longas já indexadas na política v1.

Código (SWE): `CodeRepoIngestor` usa símbolos AST (módulo/classe/função) e arestas `contains`/`import` além das sequenciais.

O gate usa o mesmo kernel de pool: agrega **documentos** sobre o `candidate_k` / união BM25 (não corta nós em `top_k` antes), depois `rescue` e o corte de saída. `top_k` é o número de papers; `candidate_k` vem de `HybridSearch.resolve_candidate_k`. Cross-encoder no gate também é ignorado em índices flat. Sistema aditivo `hybrid_min_topo_rrf` valida o 3º canal sem remapear `hybrid_min`.

## Cross-encoder

Desligado por padrão (`use_rerank=False`, `BASINRAG_USE_RERANK=false`).

Ligue só com flag explícita. Mesmo ligado, índices flat não rerankam. Modelo: `BAAI/bge-reranker-v2-m3`, só após o pool híbrido em índices fatiados.

## Bacias (mapa, não score)

1. Grafo funcional φ: cada chunk tem no máximo um sucessor estrutural.
2. Atratores e bacias \(B(A_i)\) particionam o corpus.
3. Árvore ρ dá hops até o atrator. Em corpus flat, \(h(v)=0\).

Isso define **vizinhança para o LLM** (hubs, irmãos, L3 opcional). Não é a métrica de ranking em `hybrid_rrf`. A fórmula de prior \(S_{\text{RRF}}\cdot(\omega_{\min}+\cdots)\) em [THEORY.md](THEORY.md) aplica-se ao modo **experimental**, não ao ranking de produção. Em `hybrid_topo_rrf` a topologia entra como **lista ordenada** no RRF (peso β), não como multiplicador de hop.

## Ablação go/no-go (canal topo)

1. Smoke amostrado → SciFact full (|ΔnDCG@10| vs `hybrid_min` **< 0.005**) → QASPER smoke → gate completo.
2. QASPER: ganho ≥ **0.01** nDCG@10 vs `hybrid_min` para `CONTINUE_B`.
3. Nunca promover `hybrid_topo_rrf` a default só com este gate — decisão de contrato explícita.

## Router

`search_type`: `auto`, `hybrid`, `local`, `global`. Prefira `hybrid` para a referência BM25 + FAISS. `local`/`global` expandem contexto de briefing; no modo padrão não substituem a ordem RRF das sementes.
