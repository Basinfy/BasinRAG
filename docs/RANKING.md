# Ranking e briefing

Contrato de produção do BasinRAG 1.1.0+. Números, latências E2E e protocolo: [EVAL.md](EVAL.md) e [BENCHMARKS.md](../BENCHMARKS.md).

O ranking padrão é **`hybrid_rrf`**: BM25 CSR vetorizado + FAISS persistido fundidos por RRF ponderado. "Bacias" (fatias contíguas de 3–30 chunks geradas por segmentação sequencial por queda de cosseno em $O(N)$) **particionam o índice** e o `brief()` hidrata o `parent_span` e irmãos da seção **depois** das sementes (ordem hop↑, coesão↓, cap por documento). Hop e DRF **não** reordenam as sementes nesse modo.

## Modos

| Modo | Quando usar |
|---|---|
| `hybrid_rrf` (padrão) | Produção e gate. Topologia não muda a ordem das sementes. |
| `experimental_topology` | Opt-in. Hop prior exponencial e DRF (com normalizador `tanh` monótono) no pool RRF + sinapses kNN virtuais. Só após ablação pré-registrada no mesmo pool de candidatos. Nunca substitui as sementes por topologia local/global. |
| `hybrid_topo_rrf` | Opt-in. 3º canal RRF com `TopoFeatureEncoder` (deslocamento na seção, coesão, ativação por espalhamento BFS 3-hop penalizada por grau e similaridade L3 — usando o embedding do resumo L3 quando presente, com fallback explícito para o embedding L0 do atrator). **No-op em índices flat** (SciFact). Não liga hop/DRF/expand. |

`BASINRAG_RANKING_MODE` / `ranking_mode` selecionam o modo. `experimental_topology` e `hybrid_topo_rrf` não são o default (nenhum dos dois atingiu o limiar pré-registrado de `+0.01` nDCG@10 no QASPER).

Flags aditivas:

| Env | Efeito |
|---|---|
| `BASINRAG_EXPAND_GRAPH=true` | Só `expand_graph` no híbrido (sem hop/DRF). No-op em flat. |
| `BASINRAG_TOPO_CHANNEL_BETA=0.15` | Peso β do 3º canal quando `ranking_mode=hybrid_topo_rrf` (clamp `[0, 0.3]`). |
| `BASINRAG_DOC_AGG_ALPHA=0.50` | Padrão (`0.50`). Agregação multi-chunk por documento (`aggregate_document_scores`, top-$m=3$); `1.0` restaura `max` legado. No-op em índices flat (SciFact). **Ressalva:** selecionado sobre o split `validation` do QASPER (e smoke `n=3` Flask); pendente confirmação em holdout independente. |
| `BASINRAG_USE_DIFF_PRF=false` | Opt-in (`true` ativa PRF direcional denso sem LLM via `diff_reformulate()` sobre top-$K$ denso mantendo `confidence` na query original). |

## Dois caminhos de índice

O retriever escolhe constantes a partir da geometria do índice via `index_is_flat()` (cacheado em **$O(1)$** no `TopologyEngine`): um nó por documento versus folhas fatiadas. `hybrid_rrf` e `hybrid_topo_rrf` compartilham exatamente os mesmos artefatos de snapshot (`basins/basins.json` único + `faiss.index` persistido), mantendo `experimental_topology` isolado.

| | Flat (SciFact) | Long-doc (QASPER / papers) |
|---|---|---|
| Unidade | 1 documento = 1 nó | Folhas sentence-window (~1–2 sentenças); overflow por caracteres; PDF preserva `page` via correspondência normalizada |
| Léxico (BM25) | CSR vetorizado NumPy (`np.argpartition`) + `camelCase`/`snake_case` simétrico | CSR vetorizado + **expansão léxica TF\*IDF por pseudo-relevância** (não RM3 probabilístico) e `camelCase`/`snake_case` |
| α RRF | `0.15` | `0.40` (congelado; grelha no QASPER val **não** é ciclo de GO — [EVAL.md](EVAL.md)) |
| Pool | `max(50, top_k×5)` | `max(200, top_k×10)` |
| BM25 no RRF | Só vota dentro do pool denso | União denso ∪ expansão léxica TF\*IDF ∪ BM25@10 no membership |
| Rescue só-BM25 | Não | Até 2 papers, inserção na 3ª posição |
| Cross-encoder | Sempre ignorado | Só se `use_rerank=True` (sobre sementes; no gate, `ce_pool_size=50` habilita re-ranking sobre o pool completo) |
| Bacias no briefing | 1:1; não acrescentam contexto | Irmãos de seção hidratados após as sementes + `interleave_by_mass` + `SubmodularBudgetPacker` |
| `hybrid_topo_rrf` | Idêntico a `hybrid_rrf` | 3º canal no pool RRF (ativação BFS 3-hop penalizada por grau `compute_hub_penalized_flux`, não difusão espectral; sem atalho `virtual-edge`) |

Em expansão de grafo (`expand_graph=True`), `_expand_graph_candidates` ignora nós de trânsito com grau ≥ `compute_hub_threshold()` (`max(50, p99)`, cacheado por estado do grafo) e limita a ramificação a $\lfloor\sqrt{N}\rfloor$. Quando `document_pool=False`, múltiplos chunks do mesmo documento são preservados via `diversify_by_document()` com agregação multi-chunk `aggregate_document_scores(..., doc_agg_alpha=0.50, doc_agg_top_m=3)` (`1.0` restaura máximo puro) e desempate determinístico por `(score, doc_id)`.

Em pré-filtragem (`filters={"doc_id"|"source"|"file_path"|"kind": ...}`), `resolve_allowed_node_ids()` aplica AND entre chaves **uma única vez** por query em `base.py` e repassa `allowed_ids` pré-resolvido para `HybridSearch.search_nodes()`, BM25, busca densa filtrada vetorizada (`E @ q`) e hidratação do `brief()`.

Ingestão de produto é **adaptativa** (`chunk_policy_version=2`): documentos curtos (`len <= 4000` caracteres) usam o splitter legado **512 / 128**; documentos longos usam folhas sentence-window **256 / 32** (`split_document_chunks` / `split_sentence_leaves`), respeitando `chunk_size_tokens` quando configurado.

Código (`.py` nativo e SWE-bench): `BasinIngestor` aceita arquivos `.py` nativamente via `code_ast.extract_python_symbols()` (`python-ast-symbols-v2`, com fallback gracioso para texto plano em erros de sintaxe), preservando `@decorator` nos spans (módulo, blocos intersticiais/finais, classe, função) e arestas `contains`/`import`/`calls` anti-hub (exclusão de builtins e alvos ligados apenas quando $\le 3$ definições no repo) além das sequenciais; `bm25_node_text()` indexa `file_path`, `symbol`, `parent_symbol`, `title` e `section` sem alterar `doc_id` flat; `apply_code_mention_prior()` aplica bônus determinístico restrito a nós com metadados de código.

## Alocação de orçamento de contexto e citações

- `BriefingPacket.as_context()` executa ativamente packing submodular (`SubmodularBudgetPacker`), remoção de quase-duplicatas (`prune_redundant_texts()`), compactação AST assinatura+docstring (`compact_code_signature()`) ao estourar o orçamento em código, avanço sobre itens excedentes até o piso residual (`< 12` tokens) e truncamento exato via busca binária (`truncate_to_token_budget()`).
- `BasinRAG._budgeted_rag_prompts_with_refs()` também aplica `prune_redundant_texts()` em produção antes da alocação em duas passagens, garantindo que citações `[ref:...]` não contenham trechos quase duplicados.
- `BasinRAGRetriever` hidrata `_parent_context_text()` somente uma vez por intervalo pai (sem duplicar janelas nos vizinhos) e isola o cache de embeddings por `(encoder_revision, query_prompt, text)`.
- No WebSocket `/chat`, `_budgeted_rag_prompts_with_refs()` é executado **uma única vez** por turno e as referências emitidas / `allowed_refs` refletem exatamente o conjunto incluído no prompt orçamentado.

O gate usa o mesmo kernel de pool: agrega **documentos** sobre o `candidate_k` / união BM25 (não corta nós em `top_k` antes), depois `rescue` e o corte de saída. `top_k` é o número de papers; `candidate_k` vem de `HybridSearch.resolve_candidate_k`. Cross-encoder no gate também é ignorado em índices flat; em índices fatiados, `GateSearcher(..., ce_pool_size=50)` permite avaliar o CE sobre o pool completo de 50 documentos únicos.

## Cross-encoder

Desligado por padrão (`use_rerank=False`, `BASINRAG_USE_RERANK=false`).

Ligue só com flag explícita. Mesmo ligado, índices flat não rerankam. Modelo: `BAAI/bge-reranker-v2-m3`, somente após o pool híbrido em índices fatiados.

## Bacias (mapa de contexto, não score)

1. Segmentação sequencial contígua $\phi$: dentro de cada documento, cada chunk aponta para o predecessor imediato até a similaridade de cosseno cair abaixo de `0.55` (mínimo 3, máximo 30 chunks), produzindo caminhos lineares construídos em $O(N)$.
2. Âncoras de início de seção ("atratores") e fatias contíguas $B(A_i)$ particionam o corpus.
3. A árvore linear reversa $\rho$ dá o deslocamento $h(v)$ (0-based dentro da seção). Em corpus flat, $h(v)=0$.

Isso define **vizinhança para o LLM** (hubs, irmãos, L3 opcional). Não é a métrica de ranking em `hybrid_rrf`. A fórmula heurística de decaimento exponencial em [THEORY.md](THEORY.md) aplica-se apenas ao modo **experimental**, não ao ranking de produção. Em `hybrid_topo_rrf` a topologia entra como **lista ordenada** no RRF (peso β), não como multiplicador de hop.

## Ablação go/no-go (canal topo)

1. Smoke amostrado → SciFact full (|ΔnDCG@10| vs `hybrid_min` **< 0.005**) → QASPER smoke → gate completo com relatório de latência E2E (`encode_ms + search_ms = total_e2e_ms`, `p50_ms`, `p95_ms`).
2. QASPER: ganho ≥ **0.01** nDCG@10 vs `hybrid_min` para `CONTINUE_B` (até o momento, todas as variantes topológicas ficaram em `+0.003`–`+0.006`, falhando o critério).
3. Nunca promover `hybrid_topo_rrf` a default só com este gate — decisão de contrato explícita + confirmação em holdout independente.

## Router

`search_type`: `auto`, `hybrid`, `local`, `global`. Prefira `hybrid` para a referência BM25 + FAISS. `local` executa PPR intra-bacia nas top-3 bacias; `global` executa busca vetorizada sobre bacias/atratores. No modo padrão `hybrid_rrf`, não substituem a ordem RRF das sementes.
