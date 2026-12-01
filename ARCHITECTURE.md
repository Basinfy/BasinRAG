# Arquitetura do BasinRAG

BasinRAG é um RAG híbrido **BM25 + FAISS** com seções sequenciais contíguas ("bacias") usadas como **mapa de briefing** (vizinhança de contexto para o LLM). Ranking de produção: [`docs/RANKING.md`](docs/RANKING.md). Protocolo e medições: [`BENCHMARKS.md`](BENCHMARKS.md) e [`docs/EVAL.md`](docs/EVAL.md).

## 1. Visão geral

Documentos são segmentados sequencialmente por queda de similaridade de cosseno em fatias contíguas de 3–30 chunks ("bacias"), representadas como caminhos lineares de predecessores; a recuperação combina lexical (BM25 CSR) e denso (FAISS persistido). A estrutura de bacias confina e hidrata **contexto** no briefing; o ranking padrão em `hybrid_rrf` não usa hop/DRF.

```mermaid
graph TD
    subgraph Indexação
        A[PDF / MD / TXT / PY AST] --> B[Chunk adaptativo + embed]
        B --> C[Segmentação sequencial φ — O(N)]
        C --> D[FAISS persistido — faiss.index]
        C --> E[BM25 CSR vetorizado]
        C --> F[basins/basins.json único — mapa de briefing]
    end
    subgraph Query
        Q[Query] --> R[Router global / hybrid / local]
        R --> S1[BM25 CSR + argpartition]
        R --> S2[FAISS + prompt BGE]
        S1 --> T[RRF ponderado — hybrid_rrf]
        S2 --> T
        T --> U[CE opt-in — só índice fatiado]
        U --> V[BriefingPacket + SubmodularBudgetPacker + dedup]
        F -. irmãos da seção .-> V
    end
```

## 2. Estrutura sequencial ("bacias") no produto

### 2.1 Segmentação sequencial contígua ($\phi$)

Dentro de cada documento, chunks consecutivos $v_0, v_1, \dots, v_{m-1}$ formam um caminho linear de predecessores $\phi: V \to V \cup \{\emptyset\}$ (grau de saída $\le 1$ e grau de entrada $\le 1$): inicia-se uma nova seção ("bacia") quando a similaridade de cosseno entre chunks adjacentes cai abaixo de `0.55` (respeitando tamanho mínimo de `3` chunks) ou quando o tamanho da seção atinge `30` chunks.

### 2.2 Âncoras de seção ("atratores"), bacias e deslocamento ($h$)

O chunk inicial de cada fatia contígua é o sumidouro/âncora $A_i$; todos os chunks da fatia apontam em cadeia para $A_i$, formando a partição disjunta $B(A_i)$ e a árvore linear reversa ($\rho$-tree). A profundidade $h(v)$ é o deslocamento 0-based do chunk a partir do início da seção. A detecção de atratores executa DFS iterativo de 3 estados em $O(|V|)$ tempo e espaço, e a construção das bacias e $\rho$-trees indexa membros por bacia em tempo estritamente **$O(N)$**.

Em corpora **flat** (1 documento = 1 nó, caso SciFact), cada nó é sua própria seção unitária com $h(v)=0$, e o cache `index_is_flat()` responde em **$O(1)$**.

### 2.3 Backbone sequencial vs. arestas auxiliares

1. **Backbone primário:** arestas sequenciais (e, em código `.py`, arestas estruturais `contains`/`import`/`calls` anti-hub).
2. **Sinapses virtuais (kNN semântico cross-basin):** desligadas no caminho padrão; criadas apenas quando `ranking_mode="experimental_topology"`.

## 3. Pipeline de indexação

* **Ingestão & Split (`basinrag/indexer/ingestor.py`, `code_ast.py`):** suporta `.txt`, `.md`/`.markdown`, `.pdf` e `.py`. Documentos curtos ($\le 4000$ chars) usam `512 / 128` caracteres; longos usam folhas sentence-window (`256 / 32`, `parent_span = ±3`, respeitando `chunk_size_tokens` quando configurado). PDFs usam correspondência normalizada por espaços em branco para preservar `page` mesmo em chunks sentence-window multilinha. Arquivos `.py` são ingeridos nativamente via AST (`extract_python_symbols`, preservando `@decorator`, `symbol`, `kind`, `start_line`, `end_line`, `calls`), com fallback para texto plano em erros de sintaxe. IDs são determinísticos (SHA-256).
* **Esparso (`basinrag/indexer/bm25.py`):** BM25 vetorizado em CSR NumPy ($k_1=1.2$, $b=0.75$) sem duplicar `postings` em dicionários Python redundantes quando compilado em CSR, usando `np.argpartition` para seleção top-$k$ e tokenização multilíngue + subtokens simétricos de código (`camelCase`/`snake_case`). Em índices long-doc, executa expansão léxica por **pseudo-relevância TF\*IDF** (não RM3 probabilístico).
* **Denso (`basinrag/core/vector_index.py`):** `BAAI/bge-base-en-v1.5` (768d, L2), FAISS `FlatIP` se $N \le 2048$, senão `IndexHNSWFlat` (`M=32`, `efConstruction=80`, `efSearch=256`). O índice FAISS é **persistido em disco** (`faiss.index` + `faiss_ids.json`) no snapshot e carregado diretamente no boot (com fallback automático de reconstrução em snapshots legados).
* **Níveis de contexto:** L0 texto do chunk; L1 top keywords; L2 primeira sentença ($\le 280$ chars); L3 resumos opcionais de bacia gerados por LLM em background (`BASINRAG_ENABLE_BACKGROUND_L3=false` por padrão; timeout configurável via `BASINRAG_LLM_TIMEOUT`).
* **Persistência compacta (`basinrag/core/persistence.py`):** snapshots imutáveis em `storage_dir/builds/<build_id>/` contendo `graph.json`, `embeddings.npz`, `faiss.index`, `faiss_ids.json`, `bm25.json`, arquivo único compacto `basins/basins.json` (eliminando milhares de arquivos `basins/*.json` e duplicação de texto em disco; mantém leitura retrocompatível de builds v3 legados), stores SQLite (`DiskKVStore`) com paginação keyset e manifesto SHA-256 publicado atomicamente via `os.replace` em `current.json`. `load_topology()` valida checksums e desserializa em **passagem única**.

## 4. Pipeline de recuperação

Contrato detalhado: [`docs/RANKING.md`](docs/RANKING.md).

```mermaid
graph TD
    Q[Query] --> IR{Router}
    IR -->|hybrid| C[BM25 CSR + FAISS corpus-wide]
    IR -->|global| G[Busca vetorizada em bacias/atratores]
    IR -->|local| L[PPR intra-bacia nas top-3 bacias]
    C --> RRF[RRF ponderado]
    G --> Pack
    L --> Pack
    RRF --> RR[CE opt-in se índice fatiado]
    RR --> Pack[BriefingPacket + SubmodularBudgetPacker + dedup]
```

**Default (`hybrid_rrf`):** RRF ponderado (`alpha=0.15` flat, `0.40` long-doc), agregação multi-chunk `doc_agg_alpha=0.50` em long-doc (`1.0` como opt-out legado). Hop/DRF não reordenam sementes. `brief()` hidrata o `parent_span` e irmãos da seção depois das sementes. Índices flat 1:1 não acrescentam contexto de bacia.

**Opt-in (`hybrid_topo_rrf` / `experimental_topology`):** `hybrid_topo_rrf` adiciona 3º canal RRF (`TopoFeatureEncoder`, peso $\beta=0.15$) combinando distância na seção, coesão, ativação BFS 3-hop penalizada por grau (`compute_hub_penalized_flux`, não difusão espectral) e similaridade L3 (embedding do resumo L3 quando disponível, com fallback explícito para o embedding L0 do atrator). `experimental_topology` habilita hop prior exponencial e DRF com normalizador `tanh` monótono. Ambos são desligados por padrão.

- **Router:** regex + centroides → `global` / `hybrid` / `local` (instanciado preguiçosamente apenas quando `search_type="auto"`).
- **Pré-filtragem e busca vetorizada:** `resolve_allowed_node_ids()` executa **uma única vez** por query filtrada e é repassado a `HybridSearch.search_nodes()`; `_exact_filtered_hits` usa multiplicação matricial NumPy (`E @ q`), e `TopologicalGlobalSearch.search_structured` opera vetorizado sobre embeddings de bacias.
- **Expansão & Hubs:** limiar de hub `compute_hub_threshold()` (`max(50, p99)`) é cacheado por estado do grafo; `_expand_graph_candidates` limita ramificação a $\lfloor\sqrt{N}\rfloor$ e `compute_hub_penalized_flux` aplica ativação por espalhamento BFS 3-hop penalizada por grau $1/\sqrt{\deg}$ (não difusão espectral/Laplaciana).
- **Cross-encoder:** desligado por padrão (`use_rerank=False`). Se habilitado, `BAAI/bge-reranker-v2-m3` roda somente em índices fatiados.
- **Briefing e Chat:** `BriefingPacket.as_context()` invoca ativamente `SubmodularBudgetPacker` e `prune_redundant_texts()` dentro do orçamento de tokens; `_budgeted_rag_prompts_with_refs()` também aplica `prune_redundant_texts()` mantendo citações `[ref:...]` sincronizadas; no WebSocket `/chat`, o prompt orçamentado é montado **uma única vez** por turno.

## 5. Sumarização L3 em background

Daemon opcional Draft → Critique → Refine para L3 (`BASINRAG_ENABLE_BACKGROUND_L3=false` por padrão), assíncrono, sem bloquear a busca. Egress remoto exige também `BASINRAG_ALLOW_REMOTE_L3_EGRESS=true`.

## 6. Persistência, incrementalidade e concorrência

* **Snapshots atômicos:** gravação em staging dentro de `builds/<build_id>/`, validação integral de checksums SHA-256 e promoção via `os.replace` em `current.json` (seguro em Windows + SQLite, retendo a geração anterior para rollback).
* **Incrementalidade real:** `ingest()` e `sync()` reutilizam nós, embeddings e arestas de documentos inalterados, re-processando somente arquivos adicionados, modificados ou removidos (via `remove_sources()`), sem reconstruir embeddings do corpus inteiro. `reindex(path)` reconstrói do zero em geração limpa.
* **Concorrência:** semáforo assíncrono configurável via `BASINRAG_MAX_CONCURRENCY` (padrão `max(2, min(8, cpu_count))`, mínimo `1`). O processo continua projetado para implantação **single-worker** (`--workers 1`), com grafo NetworkX e índice FAISS residentes em memória.

## 7. Complexidade (ordem de grandeza)

* **Construção de bacias / $\rho$-trees:** estritamente **$O(N)$** no número de chunks (segmentação linear + DFS 3-estados $O(N)$ + indexação direta de membros por bacia).
* **Boot / cold-start:** carregamento em passagem única de `graph.json`, `basins/basins.json`, `bm25.json` e `faiss.index` persistido (sem reconstrução HNSW no startup).
* **Query:** `index_is_flat()` em $O(1)$ cacheado; BM25 CSR com `np.argpartition`; FAISS `FlatIP`/`HNSW`; fusão RRF sobre `candidate_k`; pré-filtragem vetorizada em passagem única. O custo dominante em CPU continua sendo o forward pass do encoder denso (~37–46 ms/query em `bge-base-en-v1.5`).
