# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Breaking changes
- Identificador de pacote planejado: `1.1.0`. Apesar do número minor solicitado, o formato interno do snapshot e a API foram alterados. Rotas públicas não usam prefixo de versão (`GET /livez`, `GET /readyz`, `POST /query`, `WS /chat`); o diretório padrão é `.basinrag`. Reindexe fontes originais em destino novo e vazio, mantendo o root antigo para rollback.
- Authentication uses `Authorization: Bearer`, and query output is structured. Public routes are unversioned (`/livez`, `/readyz`, `/query`, `/chat`).

### Security and persistence
- Require API keys except explicitly opted-in local development on loopback; validate WebSocket Origin and bound message size, time, connections, and concurrent generations. Use trusted-proxy-resolved client IPs (`_rate_client_ip` / `_http_rate_address`), Python 3.10-compatible WebSocket generation timeouts (`asyncio.wait_for`), sanitized public `/readyz` errors, and citation gating synchronized with `_budgeted_rag_prompts_with_refs()`.
- Publish snapshots only after manifest, checksum, graph, vector, BM25, and SQLite validation; eliminate duplicate archive/checksum reads in `load_topology()`, switch `DiskKVStore` iterators (`iter_keys`, `iter_items`, `iter_values`) to deterministic keyset pagination, allow `backup_to()` on read-only stores, and close SQLite connections explicitly in `BasinSummarizer`.
- Compact atomic persistence & cold-load optimizations (`basinrag/core/vector_index.py`, `basinrag/core/persistence.py`, `basinrag/core/kv_store.py`, `basinrag/factory.py`):
  - Persist FAISS vector indexes (`faiss.index` + `faiss_ids.json`, SHA-256 checksummed in `meta.json`) inside atomic build snapshots via `VectorIndex` (with `clone_and_add()` for pure additive updates and safe rebuild fallback on absent/legacy snapshots), avoiding HNSW cold-start rebuilds.
  - Replace per-basin `basins/<hash>.json` file explosion and disk text duplication with a single compact `basins/basins.json` (`compact-basins-v1`) rehydrated losslessly from `graph.json`, while retaining full backward compatibility for legacy v3 `basins/*.json` directories.
  - Refactor `BasinPersistence.load_topology()`, `_validate_artifact_checksums()`, and `_validate_build()` into a single-pass verified raw-byte cache load.
  - Implement true incremental `BasinRAG.ingest()` and `BasinRAG.sync()` via `_build_candidate_incrementally()` (preserving untouched documents' nodes, sequential edges, basins, and additive FAISS vectors), fix a stale `last_ingest_status` bug in `_sync_locked()`, close superseded `old_engine` SQLite handles on snapshot swap + add `DiskKVStore.__del__()` to prevent Windows `[WinError 32]` pruning locks, and make async query/chat concurrency configurable via `BASINRAG_MAX_CONCURRENCY` / `BasinRAGConfig.max_concurrency`.
- Remove `trust_remote_code=True` fallback from `qasper_evidence` in favor of checksum-verified `_load_official_qasper_v03()` and add explicit network timeouts to `eval/beir.py` and `eval/datasets.py`.
- Make L3 opt-in; remote excerpt egress requires a second explicit opt-in and LLM summaries live in a separate sidecar.

### Performance & algorithmic complexity
- Fix $O(B \cdot N) = O(N^2)$ basin construction (`basinrag/core/functional_graph.py`, `basinrag/core/topology.py`): `rho_parent_child()` and `partition_into_basins()` now run strictly in $O(N)$ time; added `BasinTopologyEngine.remove_sources()` incremental mutation helper and $O(1)$ cached `BasinTopologyEngine.is_flat()` / `index_is_flat()` with `invalidate_caches()` synced to `graph._basinrag_version`.
- Eliminate steady-state `BM25Index` Python `postings`/`doc_len` RAM duplication (`basinrag/indexer/bm25.py`): CSR NumPy arrays are now the sole primary representation (with lazy `.postings`/`.doc_len` compatibility properties, `from_dict()`, `add_document()`, and `np.argpartition` top-$k$ selection preserving deterministic `(-score, doc_id)` tie-breaking).
- Vectorize dense & topological search (`basinrag/retriever/global_search.py`, `basinrag/retriever/local_search.py`): `TopologicalGlobalSearch.search_structured()` uses cached L2-normalized matrix multiplication + `np.argpartition`, `_exact_filtered_hits()` uses batched NumPy matrix multiply (`mat @ q / norms`) + `np.partition`, and `compute_hub_threshold()` caches per-graph thresholds in a thread-safe `WeakKeyDictionary`.
- Update `TopoFeatureEncoder._l3_similarity()` (`basinrag/retriever/topo_features.py`) to prefer real L3 summary embeddings (with explicit L0 attractor fallback and vectorized scoring), and align all docstrings with true math/algorithms (removing inaccurate Floyd $O(1)$-space, Bakhshali Brake, probabilistic RM3, and spectral/Laplacian diffusion claims across `functional_graph.py`, `fusion.py`, `bm25.py`, and `local_search.py`).

### Retrieval, ingestion & runtime
- Keep `hybrid_rrf` as default and preserve compatibility with opt-in `hybrid_topo_rrf` without eager encoder loading; hop/DRF ranking remains `experimental_topology`. Bacias still partition the index and the default briefing hydrates rho-tree siblings after RRF seeds. Flat 1:1 basins add no extra context. Gate decisions require complete, provenance-compatible SciFact and QASPER runs; partial MTEB runs do not publish official means.
- Port BasinMind retrieval & briefing improvements while preserving SciFact flat invariance (`HNSW_THRESHOLD = 2048`):
  - Symmetrical `camelCase` / `PascalCase` / `snake_case` code tokenization (`basinrag.core.ids.tokenize`, `extract_code_identifiers`, `extract_dotted_paths`) preserving biomedical hyphenated tokens and CJK segmentation.
  - Vectorized NumPy CSR BM25 index (`_compile_csr` in `basinrag/indexer/bm25.py`), script/indicator-aware `detect_language()`, and short-query stemming fallback to `corpus_lang`.
  - Hub-skip expansion guard (`max(50, p99)` degree cutoff + $\lfloor\sqrt{N}\rfloor$ branching cap) and degree-penalized 3-hop BFS spreading activation (`compute_hub_threshold`, `compute_hub_penalized_flux`, non-spectral), excluding `virtual-edge` shortcuts from geodesic hop counts.
  - Multi-chunk per-document preservation when `document_pool=False`, deterministic document tie-breaking in `diversify_by_document()`, lazy `IntelligentQueryRouter` instantiation (`strategy == "auto"`), thread-safe `(encoder_revision, query_prompt, text)` query cache isolation, and non-duplicated neighbor parent-span hydration.
  - Two-pass measured token budgeting (`BriefingPacket.as_context()`, `truncate_to_token_budget()`, `BasinRAG._budgeted_rag_prompts_with_refs()`), `SubmodularBudgetPacker`, and mass-weighted basin interleaving (`interleave_by_mass()`).
- Code, PDF & runtime pipeline wiring (`basinrag/indexer/ingestor.py`, `basinrag/indexer/code_ast.py`, `basinrag/retriever/base.py`, `basinrag/retriever/hybrid_search.py`, `basinrag/retriever/briefing.py`, `basinrag/api/server.py`, `basinrag/factory.py`):
  - Enable native `.py` AST ingestion in `BasinIngestor` (`_CODE_EXTS`, `extract_python_symbols()`, `collect_import_targets()`, token-capacity capping, graceful fallback on `SyntaxError`/symbol-less modules), unify `_SUPPORTED_EXTS` / `_SKIP_DIRS` in `BasinRAG._inventory_sync_sources()` for `ingest(dir)`/`sync(dir)`, and resolve cross-file `import`/`calls` edges with suffix matching against absolute paths in `resolve_structural_links()`.
  - Fix multiline sentence-window PDF `page` mapping via whitespace-normalized span matching (`_normalize_whitespace()`, `_locate_chunk_offset()`).
  - Eliminate duplicate per-query `resolve_allowed_node_ids()` metadata filter scans by passing pre-resolved `allowed_ids` from `BasinRAGRetriever.brief()` into `HybridSearch.search_nodes()`.
  - Wire `SubmodularBudgetPacker.pack()` actively into `BriefingPacket.as_context(..., use_submodular=True)` and wire `prune_redundant_texts()` into `BasinRAG._budgeted_rag_prompts_with_refs()` while keeping `[ref:...]` `allowed_refs` synchronized.
  - Eliminate duplicate `_budgeted_rag_prompts_with_refs()` execution per turn in `WS /chat` by reusing `(sys_prompt, user_prompt, included_refs)` and streaming via `live._ensure_llm().chat_stream()`.
- Code & long-document indexing improvements: interstitial/trailing top-level blocks and relative imports in `code_ast.py`, full-graph `_link_structural_edges()` rebuild in `merge_graph()`, `chunk_size_tokens` / `max_content_tokens` enforcement on long documents, and `page` metadata preservation across long PDFs (`ingestor.py`).
- Eval rigor, baselines & latency reporting (`basinrag/eval/graphrag_baseline.py`, `basinrag/eval/compare_graphrag.py`, `basinrag/eval/gate.py`, `scripts/benchmark_beam_1m.py`):
  - Rename `GraphRAGBaseline` to `LexicalEntityGraphBaseline` (explicitly documenting it as a lightweight regex+spaCy lexical co-occurrence baseline with zero embeddings/LLM, NOT Microsoft GraphRAG; keeping `GraphRAGBaseline` as a deprecated alias) and enforce strict shared-chunk parity in `compare_graphrag.py` via `collect_shared_code_chunks()` + `ingest_shared_chunks_into_basinrag()`.
  - Add `latency_quantiles_ms()`, `summarize_e2e_latency()` (`encode_ms`, `search_ms`, `total_e2e_ms`, `p50_ms`, `p95_ms`), `GateSearcher.search_with_timing()` (preserving uncached encode cost on cache hits), `evaluate_system(..., include_latency=True)`, and opt-in full-pool cross-encoder reranking via `GateSearcher(..., ce_pool_size=50)`.
  - Existing eval hardening: exact fractional recall in `compare_graphrag.py` and `swebench.py`, lazy `spacy` import in `graphrag_baseline.py`, CLI revision flags in `failure_audit.py`, and accurate `m3`/`large`/`base` `embed_dim` reporting in `mteb_wrapper.py`.
- ArXiv-derived retrieval & briefing upgrades (`WPs 1–5`, validated in `results/runs/validation-arxiv-upgrades-20261125-104646/benchmark.json`):
  - **AST Call Graph & Decorators (`WP1`)**: `code_ast.py` preserves `@decorator` spans cleanly via `textwrap.dedent`, filters builtins, adds bounded anti-hub `calls` edges in `resolve_structural_links()`, bumps `CODE_CHUNKER_REVISION = "python-ast-symbols-v2"`, and expands `"calls"` edges in `HybridSearch._expand_graph_candidates()`.
  - **Field-Enriched BM25 & Code Priors (`WP2`)**: `bm25_node_text()` indexes `file_path`/`symbol`/`parent_symbol`/`title`/`section` while leaving flat SciFact texts unchanged, `BM25Index.score()` adds weighted `term_weights` and pre-`top_k` `allowed_doc_ids`, and `apply_code_mention_prior()` applies bounded deterministic boosts on code nodes.
  - **Directional Dense PRF (`WP3`, opt-in `BASINRAG_USE_DIFF_PRF=false`)**: added pure-NumPy `diff_reformulate()` in `basinrag/retriever/diff_prf.py` preserving original `query_emb` for abstention confidence; kept opt-in after benchmarking showed slight regressions on SciFact (`0.74513 -> 0.74460`) and QASPER (`0.44711 -> 0.44443`).
  - **Multi-Chunk Document Aggregation (`WP4`, promoted `DOC_AGG_DEFAULT_ALPHA = 0.50`)**: `aggregate_document_scores()` combines max chunk score with zero-padded top-3 mean inside `rank_documents_first_chunk()` and `diversify_by_document()`; selected on the QASPER `validation` split (pending independent held-out confirmation) after preserving exact SciFact invariance (`0.74513`), boosting QASPER 1,005q (`0.44711 -> 0.46099` nDCG@10, `+0.01646` MRR@10), and lifting a `pallets/flask` `n = 3` smoke subset Hit@5 (`66.7% -> 100.0%`, MRR `0.5667`), with `doc_agg_alpha=1.0` opt-out preserved.
  - **Hardened Code Briefing & Pre-Retrieval Metadata Filtering (`WP5`)**: added `prune_redundant_texts()`, `compact_code_signature()`, skip-oversized packing in `BriefingPacket.as_context()` and `_budgeted_rag_prompts_with_refs()`, and `filters` (`doc_id`, `source`, `file_path`, `kind`) across `HybridSearch`, `TopologicalLocalSearch.dense_hits()`, `BasinRAG`, and `QueryRequest`.
- Existing benchmark artifacts and papers are historical records, not current release claims. This changelog does not approve quantitative claims.
- Dense-led RRF: BM25 votes only inside the dense/expanded pool; `HYBRID_ALPHA` 0.15 on flat indexes. Chunked long-doc indexes use sentence-window leaves (~1–2 sentences), `LONGDOC_HYBRID_ALPHA` 0.40, `max(200, top_k*10)` candidates, TF\*IDF pseudo-relevance lexical expansion (not probabilistic RM3) without an LLM, document round-robin, BM25@10 membership, and a quota of 2 BM25-only papers spliced at rank 3. Cross-encoder rerank is opt-in (`use_rerank` / `BASINRAG_USE_RERANK`); when enabled it runs after that pool on chunked indexes only. SciFact stays on the flat path without CE. The MTEB wrapper writes snapshot metadata v3 and does not pass MTEB `top_k=1000` into `configure()`.
- SciFact MTEB on `c1da17e` (`results/runs/mteb-20260913-173459`, unarchived historical reference not stored locally; no rerank, `BAAI/bge-base-en-v1.5`): nDCG@10 0.74389. Single-task measurement only; not a five-task or twelve-task release mean.

### Documentation, benchmarks & tests
- Synchronized EN/PT documentation (`README.md`, `README_pt.md`, `ARCHITECTURE.md`, `BENCHMARKS.md`, `.env.example`, and `docs/{API_REFERENCE,DEPLOYMENT,EVAL,QUICKSTART,RANKING,THEORY}.md`) to match the $O(N)$ basin build, `basins/basins.json` + persisted `faiss.index`, `BASINRAG_MAX_CONCURRENCY`, native `.py` AST ingestion, active `SubmodularBudgetPacker` + `prune_redundant_texts()`, full CPU E2E latency (`encode_ms + search_ms = total_e2e_ms`, `p50_ms`, `p95_ms`), `n = 3` vs `n = 250` SWE-bench caveats, and accurate math/algorithm labels.
- Added and fixed `scripts/benchmark_beam_1m.py` with accurate Win64 `get_peak_rss_bytes()` (`psutil` + `ctypes` `HANDLE` / `GetProcessMemoryInfo`), real incremental Mode B (`BasinRAG.ingest()` + `BasinRAG.sync()`), E2E latency quantiles, real term-recall / Hit@k / MRR quality metrics, and removal of invalid cross-paradigm remote-LLM-API speedup multipliers.
- Added regression & integration suites (`tests/test_perf_and_complexity.py`, `tests/test_storage_and_incremental.py`, `tests/test_ingest_and_runtime.py`, `tests/test_eval_integrity.py`, `tests/test_cross_branch_integration.py`) and expanded CI per-module coverage tests (`tests/test_api.py`, `tests/test_convert_c.py`, `tests/test_gate.py`).
- Ranking and eval contracts live in `docs/RANKING.md` and `docs/EVAL.md`. Public docs no longer treat hop/CE as production defaults. Unused marketing JPEGs and the petroleum-basin placeholder page were removed.
- Added `pythonpath = ["."]` to `pyproject.toml`, normalized LF line endings via `.gitattributes`, stripped UTF-8 BOM from `logging_config.py`, and enabled `push`/`pull_request` triggers in `.github/workflows/ci.yml`.

## [1.0.4] - 2026-09-09

### Mathematical Alignment & Formal Rigor
- **Formalização do Operador de Contração/Predecessor $\phi$**: Ajustada a nomenclatura e a definição formal no paper LaTeX (`basinrag_paper.tex` e `basinrag_paper_pt.tex`) para caracterizar $\phi$ explicitamente como operador estrutural retrógrado de antecessor em direção ao atrator raiz da seção textual.
- **Harmonização do Prior Topológico Exponencial**: Alinhada a formulação teórica em `docs/THEORY.md` com a cota convexa amortecida $\omega_{\min} = 0.70$ e taxa de decaimento $\lambda = 0.35$ estritamente congruente com o código-fonte (`retriever/fusion.py`).
- **Extirpação de Jargão Espúrio ("Projeção de Cauchy")**: Removidas referências incorretas a Projeções e Atratores de Cauchy em `docs/BENCHMARK_COMPARISON_pt.md`, substituindo-as pelas definições matemáticas reais de representações métricas $L_2$ e particionamento determinístico por grafos funcionais.
- **Formalização da Calibração Afim RRF & Mistura Afim PPR**: Documentadas formalmente nos papers a transformação afim de escala ($60 \times$) para o intervalo $[0, 1]$ e a combinação convexa pós-PPR ($0.6 \cdot \text{sim} + 0.4 \cdot \mathbf{p}$) aplicada às sementes antes do amortecimento por hops.
- **Padronização MTEB / BEIR**: Atualização dos metadados de submissão oficial para `Basinfy/BasinRAG` e consolidação das diretrizes de publicação pública.

---

## [1.0.3] - 2026-09-08

### Multilingual & Global Expansion (Top 10 Languages)
- **Tokenização Abrangente Unicode & CJK**: Regex nativa em `basinrag.core.ids.tokenize` para processar caracteres latinos, cirílicos e ideogramas/sílabas CJK (Hanzi, Hiragana, Katakana, Hangul) sem dependências pesadas em C++ (`jieba`/`mecab`).
- **Indexador Lexical BM25 Multilíngue**: Detecção automática de idioma e suporte a stemmers do NLTK Snowball para os 10 principais idiomas de desenvolvimento global (EN, PT, ES, ZH, JA, DE, FR, RU, KO, IT) com pass-through seguro para idiomas CJK em `basinrag.indexer.bm25`.
- **Roteador Inteligente de Consultas Multilíngue**: Expansão de frases e termos de intenção de visão geral e comparação em `basinrag.retriever.router.IntelligentQueryRouter` para os 10 idiomas, com centroides semânticos multilíngues calibrados.
- **Preservação de Idioma no Summarizer L3**: Diretivas de language-awareness nos prompts de Draft, Critique e Refine em `basinrag.indexer.summarizer.BasinSummarizer`, garantindo resumos no idioma de origem.
- **Documentação de Arquitetura Multilíngue**: Atualização completa de `docs/MULTILINGUAL.md` com a matriz técnica dos 10 idiomas.
- **Suíte de Testes Multilíngues**: Criação de `tests/test_multilingual.py` com 6 novos cenários cobrindo todos os 10 idiomas (56 testes aprovados).

---

## [1.0.2] - 2026-09-08

### Security & Hardening
- **Neutralização de RCE via Pickle**: Removida a flag insegura `allow_pickle=True` no carregamento de embeddings em `basinrag.core.persistence.BasinPersistence`, forçando desserialização nativa segura.
- **Sanitização de CORS na API FastAPI**: Ajustado o `CORSMiddleware` em `basinrag.api.server` para dinamicamente desligar credenciais (`allow_credentials=False`) quando `origins == ["*"]`, eliminando o `AssertionError` do Starlette no startup.
- **Gestão Segura de File Descriptors**: Fechamento automático de descritores de arquivo `.npz` via gerenciadores de contexto `with np.load(...) as data:`.

### Resilience & Data Integrity
- **Salvamento Atômico Transacional de Topologia**: O método `save_topology` em `persistence.py` realiza a substituição atômica completa do diretório de armazenamento via `safe_replace_dir(tmp, self.storage_dir)`, impedindo corrupção de índices em paradas abruptas.
- **Preservação de Subdiretórios em Fallback**: Corrigido o fallback de `safe_replace_dir` com `shutil.copytree(dirs_exist_ok=True)`, garantindo integridade de pastas aninhadas.
- **Tratamento de Exceções de Background**: Registro explícito em log de exceções assíncronas não capturadas no encerramento da task de background em `server.py`.

### Performance & Scaling
- **Streaming Paginado no DiskKVStore**: Implementados os iteradores paginados `iter_keys()`, `iter_items()` e `iter_values()` em lotes no SQLite com liberação de lock entre lotes, além de refatorar `__iter__` para streaming, prevenindo picos de memória (OOM).
- **Otimização de RAM no BM25Index**: O método `load` consome estruturas massivas via `pop()` e `del`, liberando imediatamente memória transitória no boot.
- **Estabilidade no LLM**: Substituído retorno mascarado de string por exceptions formais (`RuntimeError`, `ValueError`) em `basinrag.core.llm.UniversalLLM`, habilitando a política de retries exponenciais.

### CLI & UX
- **Flag de Versão**: Adicionado argumento `basinrag --version` no CLI.
- **Encoding UTF-8**: Reconfiguração explícita de `sys.stdin` e `sys.stdout` para UTF-8.
- **Licenciamento Open-Source (Apache 2.0)**: Migração oficial da licença para **Apache License, Version 2.0**, assegurando concessão e proteção de patentes para a comunidade e viabilizando o modelo de expansão Open-Core.
- **Testes de Regressão**: Inclusão de `tests/test_audit_fixes.py` cobrindo 100% dos novos comportamentos (50 testes aprovados).

---

## [1.0.1] - 2026-09-06

### Fixed & Hardened
- **Sincronização de IDs no Re-ranking Cross-Encoder**: Corrigido desalinhamento em `basinrag.retriever.base.BasinRAGRetriever`: `packet.node_ids` agora é estritamente mapeado com a ordem reordenada pelo Cross-Encoder.
- **Streaming SQLite no DiskKVStore**: Substituída a serialização redundante do SQLite inteiro no `meta.json` pelo utilitário nativo `sqlite3.Connection.backup`.
- **Tratamento de Exceções no Summarizer**: Corrigido import de logger no bloco `except Exception` de `basinrag.indexer.summarizer.AgenticSummarizer`.
- **Suporte Bilíngue PT/EN no BM25**: Implementada detecção de idioma e stemmers correspondentes (`RSLPStemmer` / `SnowballStemmer`) em `basinrag.indexer.bm25` e `projector.py`.
- **Normalização L2 de Centroides**: Adicionada normalização vetorial explícita no roteador de consultas para distâncias válidas.
- **Normalização Relativa no PageRank Personalizado**: Substituído min-max scaling por normalização relativa ao escore máximo ($score / max\_score$), evitando divisão por zero.
- **Operações Bulk no Motor Topológico**: Gravações em lote via `DiskKVStore.set_many()`.

---

## [1.0.0] - 2026-09-06

### Added
- **Primeiro Release Estável do BasinRAG**: Lançamento oficial do motor de RAG topológico de alta performance.
- **Topologia de Bacias em 2 Níveis (Meta-Basins)**: Agrupamento hierárquico de bacias funcionalmente correlatas via `AgglomerativeClustering` no espaço de atratores.
- **Difusão Espectral Local por Personalized PageRank (PPR)**: Difusão espectral analítica com Power Iteration sobre subgrafo induzido da bacia.
- **Fusão Canônica Min-Max RRF**: Normalização unificada de escores densos (FAISS) e esparsos (BM25 CSR).
- **Suíte Oficial de Avaliação e Benchmarks**:
  - Integração com BEIR/MTEB (SciFact). O número de 50 queries foi recolhido; ver gate CONVERT_C.
  - Avaliação no SWE-bench Lite (Hit@1 30.8%).
  - MTEB Hugging Face (SciFact 300 queries — NDCG@10 0.650, Recall@1000 98.7%).
- **Infraestrutura Aberta**: Documentação completa (`ARCHITECTURE.md`, `BENCHMARKS.md`, `CONTRIBUTING.md`). A licença nesta tag era MIT; a partir de [1.0.3] o projeto passou a Apache 2.0.

---

## [1.0.0-rc.1] - 2026-09-01

### Added
- **Pré-release Candidate**: Fundação inicial da arquitetura BasinRAG.
- **Grafo Funcional Sequencial $\phi$**: Bacias de atração como partição natural de índices documentais.
- **Índice Híbrido**: BM25 CSR bilíngue + embeddings vetoriais densos via FAISS (Flat/HNSW).
- **API FastAPI e CLI**: Endpoints REST `/query`, WebSocket `/chat` com streaming e interface de linha de comando `basinrag`.
- **Ingestão Multiformato**: Suporte nativo para documentos Markdown, PDF e texto simples.
