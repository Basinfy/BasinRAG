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
- Remove `trust_remote_code=True` fallback from `qasper_evidence` in favor of checksum-verified `_load_official_qasper_v03()` and add explicit network timeouts to `eval/beir.py` and `eval/datasets.py`.
- Make L3 opt-in; remote excerpt egress requires a second explicit opt-in and LLM summaries live in a separate sidecar.

### Retrieval and evaluation
- Keep `hybrid_rrf` as default and preserve compatibility with opt-in `hybrid_topo_rrf` without eager encoder loading; hop/DRF ranking remains `experimental_topology`. Bacias still partition the index and the default briefing hydrates rho-tree siblings after RRF seeds. Flat 1:1 basins add no extra context. Gate decisions require complete, provenance-compatible SciFact and QASPER runs; partial MTEB runs do not publish official means.
- Port BasinMind retrieval & briefing improvements while preserving SciFact flat invariance (`HNSW_THRESHOLD = 2048`):
  - Symmetrical `camelCase` / `PascalCase` / `snake_case` code tokenization (`basinrag.core.ids.tokenize`, `extract_code_identifiers`, `extract_dotted_paths`) preserving biomedical hyphenated tokens and CJK segmentation.
  - Vectorized NumPy CSR BM25 index (`_compile_csr` in `basinrag/indexer/bm25.py`), script/indicator-aware `detect_language()`, and short-query stemming fallback to `corpus_lang`.
  - Hub-skip expansion guard (`max(50, p99)` degree cutoff + $\lfloor\sqrt{N}\rfloor$ branching cap) and Hub-Penalized Flux (`compute_hub_threshold`, `compute_hub_penalized_flux`), excluding `virtual-edge` shortcuts from geodesic hop counts.
  - Multi-chunk per-document preservation when `document_pool=False`, deterministic document tie-breaking in `diversify_by_document()`, lazy `IntelligentQueryRouter` instantiation (`strategy == "auto"`), thread-safe `(encoder_revision, query_prompt, text)` query cache isolation, and non-duplicated neighbor parent-span hydration.
  - Two-pass measured token budgeting (`BriefingPacket.as_context()`, `truncate_to_token_budget()`, `BasinRAG._budgeted_rag_prompts_with_refs()`), `SubmodularBudgetPacker`, and mass-weighted basin interleaving (`interleave_by_mass()`).
- Code & long-document indexing improvements: interstitial/trailing top-level blocks and relative imports in `code_ast.py`, full-graph `_link_structural_edges()` rebuild in `merge_graph()`, `chunk_size_tokens` / `max_content_tokens` enforcement on long documents, and `page` metadata preservation across long PDFs (`ingestor.py`).
- Eval hardening: exact fractional recall in `compare_graphrag.py` and `swebench.py`, lazy `spacy` import in `graphrag_baseline.py`, CLI revision flags in `failure_audit.py`, and accurate `m3`/`large`/`base` `embed_dim` reporting in `mteb_wrapper.py`.
- ArXiv-derived retrieval & briefing upgrades (`WPs 1–5`, validated in `results/runs/validation-arxiv-upgrades-20261125-104646/benchmark.json`):
  - **AST Call Graph & Decorators (`WP1`)**: `code_ast.py` preserves `@decorator` spans cleanly via `textwrap.dedent`, filters builtins, adds bounded anti-hub `calls` edges in `resolve_structural_links()`, bumps `CODE_CHUNKER_REVISION = "python-ast-symbols-v2"`, and expands `"calls"` edges in `HybridSearch._expand_graph_candidates()`.
  - **Field-Enriched BM25 & Code Priors (`WP2`)**: `bm25_node_text()` indexes `file_path`/`symbol`/`parent_symbol`/`title`/`section` while leaving flat SciFact texts unchanged, `BM25Index.score()` adds weighted `term_weights` and pre-`top_k` `allowed_doc_ids`, and `apply_code_mention_prior()` applies bounded deterministic boosts on code nodes.
  - **Directional Dense PRF (`WP3`, opt-in `BASINRAG_USE_DIFF_PRF=false`)**: added pure-NumPy `diff_reformulate()` in `basinrag/retriever/diff_prf.py` preserving original `query_emb` for abstention confidence; kept opt-in after benchmarking showed slight regressions on SciFact (`0.74513 -> 0.74460`) and QASPER (`0.44711 -> 0.44443`).
  - **Multi-Chunk Document Aggregation (`WP4`, promoted `DOC_AGG_DEFAULT_ALPHA = 0.50`)**: `aggregate_document_scores()` combines max chunk score with zero-padded top-3 mean inside `rank_documents_first_chunk()` and `diversify_by_document()`; promoted to default after preserving exact SciFact invariance (`0.74513`), boosting QASPER 1,005q (`0.44711 -> 0.46099` nDCG@10, `+0.01646` MRR@10), and lifting live SWE-bench `pallets/flask` Hit@5 (`66.7% -> 100.0%`, MRR `0.5667`), with `doc_agg_alpha=1.0` opt-out preserved.
  - **Hardened Code Briefing & Pre-Retrieval Metadata Filtering (`WP5`)**: added `prune_redundant_texts()`, `compact_code_signature()`, skip-oversized packing in `BriefingPacket.as_context()` and `_budgeted_rag_prompts_with_refs()`, and `filters` (`doc_id`, `source`, `file_path`, `kind`) across `HybridSearch`, `TopologicalLocalSearch.dense_hits()`, `BasinRAG`, and `QueryRequest`.
- Existing benchmark artifacts and papers are historical records, not current release claims. This changelog does not approve quantitative claims.
- Dense-led RRF: BM25 votes only inside the dense/expanded pool; `HYBRID_ALPHA` 0.15 on flat indexes. Chunked long-doc indexes use sentence-window leaves (~1–2 sentences), `LONGDOC_HYBRID_ALPHA` 0.40, `max(200, top_k*10)` candidates, RM3-style lexical expansion without an LLM, document round-robin, BM25@10 membership, and a quota of 2 BM25-only papers spliced at rank 3. Cross-encoder rerank is opt-in (`use_rerank` / `BASINRAG_USE_RERANK`); when enabled it runs after that pool on chunked indexes only. SciFact stays on the flat path without CE. The MTEB wrapper writes snapshot metadata v3 and does not pass MTEB `top_k=1000` into `configure()`.
- SciFact MTEB on `c1da17e` (`results/runs/mteb-20260913-173459`, no rerank, `BAAI/bge-base-en-v1.5`): nDCG@10 0.74389. Single-task measurement only; not a five-task or twelve-task release mean.

### Documentation & Tooling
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
