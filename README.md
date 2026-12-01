# BasinRAG

<div align="center">

🌐 **[English](README.md)** | **[Português](README_pt.md)**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

**Basinfy’s local hybrid retrieval system:** BM25 + FAISS, with contiguous document sections ("basins") used as a structured briefing map for an LLM.

</div>

## What BasinRAG does

BasinRAG indexes PDF, Markdown, TXT, and Python (`.py`, AST symbol-aware) documents locally. Its default retrieval ranking (`hybrid_rrf`) fuses vectorized NumPy CSR BM25 and persisted FAISS dense search with weighted reciprocal rank fusion (RRF), plus TF\*IDF pseudo-relevance query expansion on chunked long-document indexes. Sequential cosine-drop segmentation groups contiguous 3–30 chunk slices ("basins", linear paths built in $O(N)$ time) to expand and pack context around retrieved seeds via `SubmodularBudgetPacker` and `prune_redundant_texts()`; topology does not reorder default seeds.

| Capability | Role |
| :--- | :--- |
| Local hybrid retrieval | Vectorized CSR BM25 finds exact terms and code identifiers; persisted FAISS (`FlatIP` / `HNSW`) finds semantic matches; weighted RRF fuses their ranks. |
| Briefing structure | Contiguous section slices ("basins") supply ordered sibling context around retrieved seeds, compacted to token budgets via `SubmodularBudgetPacker` and deduplication. |
| Local incremental indexing | Zero LLM calls required at index time. `ingest()` and `sync()` update only added, modified, or removed sources while reusing untouched nodes and embeddings. |
| Compact atomic snapshots | Immutable generations under `.basinrag/builds/<build_id>/` store a single `basins/basins.json`, persisted `faiss.index`, and SHA-256 manifests published via `current.json` and loaded in a single pass. |

`experimental_topology` and `hybrid_topo_rrf` are opt-in ranking modes. Neither is the production default; on controlled QASPER ablations, topology did not clear the project's pre-registered `+0.01` nDCG@10 gate threshold.

## Architecture

```mermaid
graph TD
    subgraph Ingest
        A[PDF / MD / TXT / PY AST] --> B[Adaptive chunk + embed]
        B --> C[Sequential cosine-drop segments — O(N)]
        C --> D[Persisted FAISS index]
        C --> E[Vectorized CSR BM25]
        C --> F[Single-file basins/basins.json — briefing map]
    end
    subgraph Query
        Q[Query] --> R[BM25 + FAISS — single filter pass]
        R --> S[Weighted RRF — default ranking]
        S --> T[Optional reranker — opt-in, chunked indexes only]
        T --> U[Retrieved seeds]
        U --> V[Optional basin sibling hydration + submodular/dedup packing]
        V --> W[BriefingPacket → LLM]
    end
```

## Install

From a source checkout, install the extras you intend to use:

```bash
python -m pip install ".[api,ollama]"
```

For development and evaluation, install `.[dev,api,eval]`. Ollama and OpenAI integrations are optional; install `.[ollama]` or `.[openai]` for the selected provider.

## Quickstart

```python
from basinrag import BasinRAG, BasinRAGConfig

rag = BasinRAG(BasinRAGConfig(storage_dir=".basinrag"))
rag.ingest("./my_documents")
docs = rag.query("What is the core working principle?", top_k=5)
```

The current reader supports both the compact single-file `basins/basins.json` + persisted `faiss.index` v3 builds and legacy v3 `basins/*.json` snapshots (with automatic FAISS rebuild fallback if absent). Pre-v3 legacy indexes are left untouched; rebuild from original sources into a new, empty `.basinrag` directory before switching over:

```bash
basinrag reindex ./my_documents --storage-dir ./.basinrag
```

`ingest` is additive and incremental: new sources are added without re-encoding untouched files, unchanged sources are no-ops, and changed/removed sources are reflected via `sync`. A failed or racing read does not publish a partial snapshot.

```bash
basinrag ingest ./docs
basinrag sync ./docs
basinrag query "What are the main findings?" --type hybrid --top-k 5
basinrag chat
basinrag serve --host 127.0.0.1 --port 8000
```

To call the ASGI application directly, use `uvicorn basinrag.api.server:app`. Public clients require `BASINRAG_API_KEY`; the CLI also refuses a non-loopback bind without a key. Keep the service behind a TLS-terminating reverse proxy when exposing it to a network.

## HTTP API

| Route | Role |
|---|---|
| `GET /livez` | Process is up |
| `GET /readyz` | Snapshot and query dependencies are ready |
| `POST /query` | Retrieval (`Authorization: Bearer`) |
| `WS /chat` | Streaming chat (same-origin cookie or Bearer) |

There is no `/v2` prefix. Details: [API reference](docs/API_REFERENCE.md) and [deployment](docs/DEPLOYMENT.md).

## Configuration

`BasinRAGConfig` accepts explicit values. Configuration precedence is **explicit constructor/CLI arguments > process environment > `.env` > class defaults**. The process environment wins over values loaded from `.env`.

| Environment variable | Default | Description |
|---|---|---|
| `BASINRAG_STORAGE_DIR` | `.basinrag` | Index and build storage root. |
| `BASINRAG_ENCODER_MODEL` | `BAAI/bge-base-en-v1.5` | Dense encoder. Reindex after changing the encoder. |
| `BASINRAG_RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | Optional cross-encoder model. |
| `BASINRAG_LLM_PROVIDER` | `ollama` | `ollama` or `openai`; chat/L3 only. |
| `BASINRAG_LLM_MODEL` | `qwen2.5` | Chat/L3 model name. |
| `BASINRAG_SEARCH_TYPE` | `auto` | Default retrieval mode (`auto`, `hybrid`, `local`, `global`). |
| `BASINRAG_RANKING_MODE` | `hybrid_rrf` | `hybrid_rrf` (default), `hybrid_topo_rrf`, or `experimental_topology` (opt-in). |
| `BASINRAG_EXPAND_GRAPH` | `false` | Graph expansion without hop/DRF (no-op on flat indexes). |
| `BASINRAG_TOPO_CHANNEL_BETA` | `0.15` | 3rd-channel weight when `ranking_mode=hybrid_topo_rrf` (`[0, 0.3]`). |
| `BASINRAG_DOC_AGG_ALPHA` | `0.50` | Multi-chunk document score aggregation (`1.0` restores legacy max; selected on QASPER val, pending held-out confirmation). |
| `BASINRAG_USE_DIFF_PRF` | `false` | Opt-in directional dense PRF (`diff_reformulate()`, no LLM). |
| `BASINRAG_USE_RERANK` | `false` | Opt in to the cross-encoder after retrieval on chunked indexes. |
| `BASINRAG_MAX_CONCURRENCY` | `max(2, min(8, cpu_count))` | Configurable async concurrency limit for query/chat execution (`>= 1`). |
| `BASINRAG_LLM_TIMEOUT` | unset | Optional request timeout (seconds) for Ollama / OpenAI clients. |
| `BASINRAG_CHUNK_SIZE` | `512` | Legacy chunk size in characters (short docs `<= 4000` chars). |
| `BASINRAG_CHUNK_OVERLAP` | `128` | Legacy overlap in characters. |
| `BASINRAG_CHUNK_SIZE_TOKENS` | unset | Optional token-based chunk limit, bounded by encoder capacity. |
| `BASINRAG_CHUNK_OVERLAP_TOKENS` | unset | Optional token overlap; requires token chunk size. |
| `BASINRAG_EMBEDDING_BATCH_SIZE` | `64` | Number of texts encoded per batch. |
| `BASINRAG_MIN_CONFIDENCE` | `0.15` | Current chat abstention threshold; confidence is not a calibrated probability. |
| `BASINRAG_QUERY_PROMPT` | BGE search instruction | Encoder query prefix. |
| `BASINRAG_API_KEY` | unset | Required for API startup except explicit keyless local development. |
| `BASINRAG_CORS_ORIGINS` | localhost origins | Comma-separated allowed browser origins. |
| `BASINRAG_ENV` | `production` | `local_dev` only with explicit keyless opt-in and loopback bind. |
| `BASINRAG_ENABLE_BACKGROUND_L3` | `false` | Enable background summarization. |
| `BASINRAG_ALLOW_REMOTE_L3_EGRESS` | `false` | Separately opt in to sending excerpts to a remote LLM for L3. |
| `BASINRAG_BM25_STEMMING` | `false` | Optional BM25 stemming; recorded in the snapshot manifest. |
| `BASINRAG_CONTEXT_WINDOW_TOKENS` | `8192` | Chat context window. |
| `BASINRAG_GENERATION_RESERVE_TOKENS` | `1024` | Tokens reserved for generation. |

The `.env.example` file lists these settings. Legacy character-based chunk arguments remain supported; chunks that exceed the encoder’s token capacity are automatically split again, and token settings are additive. Existing indexes are not silently rewritten when chunk settings change.

## Security notes

Retrieved documents are untrusted input. They can contain misleading instructions or prompt-injection text. BasinRAG retrieval is not a sanitizer and does not guarantee that a connected LLM will ignore those instructions. Keep source collections trusted, delimit retrieved passages in application prompts, and require the generator to treat them as evidence rather than instructions.

The API requires a key at startup unless `BASINRAG_ENV=local_dev` and `BASINRAG_ALLOW_KEYLESS_LOCAL=true` are both set with a loopback bind. Forwarded IP headers only affect rate limiting when the direct peer is in `BASINRAG_TRUSTED_PROXIES`; they never authenticate. L3 is off by default, and remote excerpt egress requires both L3 opt-ins.

## Evaluation

**No official quantitative release score is declared for this revision.** Historical benchmark artifacts and manuscripts in `paper/` predate the current implementation and must not be cited as current release scores. Re-run each evaluation into a fresh output directory with revision, model, corpus/split, configuration, requested/completed tasks, and **both search-only and end-to-end latency including query encoding** (`encode_ms`, `search_ms`, `total_e2e_ms`, `p50_ms`, `p95_ms`). Never aggregate stale task files or report an incomplete run as a complete mean.

See [BENCHMARKS.md](BENCHMARKS.md) for the reproduction protocol and [docs/EVAL.md](docs/EVAL.md) for gate commands, latency breakdowns (including CPU query encoding: `50.9 ms/q` SciFact, `55.2 ms/q` QASPER `hybrid_rrf`, `68.1 ms/q` QASPER `hybrid_topo_rrf`), and SWE-bench retrieval measurements (noting that file-retrieval metrics are **not** SWE-bench `% Resolved` — `0%` patches have been executed in the official Docker harness — and that the bundled `LexicalEntityGraphBaseline` / deprecated alias `GraphRAGBaseline` is a lightweight regex+spaCy lexical co-occurrence baseline, **not** Microsoft GraphRAG).

## Documentation

- [Ranking (flat vs long-doc)](docs/RANKING.md)
- [Evaluation](docs/EVAL.md)
- [Benchmark protocol](BENCHMARKS.md)
- [Architecture](ARCHITECTURE.md)
- [API reference](docs/API_REFERENCE.md)
- [Deployment](docs/DEPLOYMENT.md)
- [Contributing](CONTRIBUTING.md)
- [Security policy](SECURITY.md)
- [Portuguese README](README_pt.md)
- [Docs index](docs/INDEX.md)

## Citation

```bibtex
@software{martins2026basinrag,
  author       = {Alex Martins},
  title        = {BasinRAG: Hybrid Retrieval with Dynamical Basins as Briefing Maps},
  year         = {2026},
  publisher    = {Basinfy},
  version      = {v1.1.0},
  doi          = {10.5281/zenodo.22664948},
  url          = {https://doi.org/10.5281/zenodo.22664948}
}
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).
