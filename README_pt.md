# BasinRAG

<div align="center">

🌐 **[English](README.md)** | **[Português](README_pt.md)**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.22664948-blue.svg)](https://doi.org/10.5281/zenodo.22664948)

**Sistema de retrieval local da Basinfy:** RAG híbrido BM25 + FAISS com seções contíguas de documento ("bacias") como **mapa de briefing** estruturado para o LLM. O pacote Python e o comando de terminal se chamam `basinrag`.

</div>

## O que é o BasinRAG

BasinRAG é um **stack local de retrieval híbrido** para PDF / Markdown / TXT e código Python (`.py`, ingestão AST nativa por símbolos em `BasinIngestor`):

1. **Esparso:** BM25 CSR vetorizado em NumPy (com expansão léxica por pseudo-relevância TF\*IDF em índices fatiados — não RM3 probabilístico)
2. **Denso:** FAISS persistido em disco (`faiss.index`, `FlatIP` / `HNSW`) com `BAAI/bge-base-en-v1.5` (padrão)
3. **Estrutura:** segmentação sequencial contígua por queda de cosseno (fatias lineares de 3–30 chunks, construídas em $O(N)$) → **bacias**

As bacias definem a **vizinhança de contexto** para o briefing (hubs, vizinhos de seção compactados via `SubmodularBudgetPacker` e `prune_redundant_texts()`, L3 opcional). O ranking de produção (`hybrid_rrf`) é BM25 + FAISS com RRF ponderado; a topologia não reordena as sementes nesse modo. `experimental_topology` e `hybrid_topo_rrf` são modos opt-in — nas ablações controladas em QASPER, a topologia não atingiu o limiar pré-registrado de `+0.01` nDCG@10.

| Capacidade | Papel |
| :--- | :--- |
| **Indexação incremental sem LLM** | Sem extração de entidades / resumos de comunidade na ingestão; `ingest()` e `sync()` processam apenas fontes novas, alteradas ou removidas, preservando nós/embeddings intactos. |
| **Híbrido lexical + denso** | BM25 CSR vetorizado em termos raros/IDs; FAISS persistido em paráfrase; RRF ponderado funde os ranks. |
| **Briefing estruturado** | Fatias sequenciais ("bacias") fornecem vizinhos ordenados, compactados por `SubmodularBudgetPacker` e deduplicação. |
| **Snapshot local compacto e atômico** | Builds em `.basinrag/builds/<build_id>/` com arquivo único `basins/basins.json`, `faiss.index` persistido, checksums SHA-256 e carregamento em passagem única. |

---

## Arquitetura

```mermaid
graph TD
    subgraph Ingestao
        A[PDF / MD / TXT / PY AST] --> B[Chunk adaptativo + embed]
        B --> C[Segmentação sequencial por cosseno — O(N)]
        C --> D[FAISS persistido]
        C --> E[BM25 CSR vetorizado]
        C --> F[basins/basins.json único — mapa de briefing]
    end
    subgraph Query
        Q[Query] --> R[Router: global / hybrid / local]
        R --> S1[BM25]
        R --> S2[FAISS]
        S1 --> T[RRF ponderado — ranking padrão]
        S2 --> T
        T --> U[Cross-encoder opcional — só índice fatiado]
        U --> V[Sementes recuperadas]
        V --> W[Hidratação de vizinhos + SubmodularBudgetPacker / dedup]
        W --> X[BriefingPacket → LLM]
    end
```

---

## Benchmarks e evidências

**Não há pontuação quantitativa oficial de release declarada para esta revisão.** Resultados antigos e manuscritos em `paper/` são históricos e não sustentam claims atuais. Protocolo completo: [`BENCHMARKS.md`](BENCHMARKS.md). Gate, decomposição de latência **incluindo encoding de query em CPU** (`50.9 ms/q` SciFact, `55.2 ms/q` QASPER `hybrid_rrf`, `68.1 ms/q` QASPER `hybrid_topo_rrf`) e medições pontuais: [`docs/EVAL.md`](docs/EVAL.md). Localização de arquivos no SWE-bench **não** é `% Resolved` (`0%` de patches executados no harness Docker oficial), e o baseline embutido `LexicalEntityGraphBaseline` (alias legado `GraphRAGBaseline`) é um grafo lexical regex+spaCy IDF — **não** o Microsoft GraphRAG.

```powershell
python -m basinrag.eval.run_gate --output results/runs/gate-$(Get-Date -Format 'yyyyMMdd-HHmmss') --skip-rerank
```

---

## Funcionalidades

- RRF híbrido como padrão de produção; `hybrid_topo_rrf` e `experimental_topology` são opt-in
- Bacias (fatias sequenciais contíguas de 3–30 chunks) + `SubmodularBudgetPacker` + `prune_redundant_texts()` para briefing orçamentado
- Ingestão nativa de `.py` por AST, mapeamento robusto de página em PDF e filtro de metadados em passagem única
- Persistência atômica compacta (`basins/basins.json` único + `faiss.index` persistido + load em passagem única) e `ingest`/`sync` incrementais
- FastAPI `POST /query` e WebSocket `/chat` (sem prefixo `/v2`) com semáforo configurável (`BASINRAG_MAX_CONCURRENCY`) e L3 opcional em background

### Em relação a outros paradigmas

| | Vector RAG | GraphRAG com LLM | **BasinRAG** |
| :--- | :---: | :---: | :---: |
| Custo de índice | Baixo | Muito alto | **Baixo (local, $0 LLM)** |
| Lexical + dense | Às vezes | N/A | **Sim (BM25 CSR + FAISS)** |
| Estrutura para o LLM | Fraca | Grafo de entidades | **Fatias sequenciais ("bacias") = mapa de briefing** |

---

## Instalação

```bash
python -m pip install -e ".[dev,api,ollama]"
```

## Quickstart

```python
from basinrag import BasinRAG, BasinRAGConfig

rag = BasinRAG(BasinRAGConfig(storage_dir=".basinrag"))
rag.ingest("./meus_documentos")
docs = rag.query("Qual é o princípio central do modelo?", top_k=5)
```

```bash
basinrag ingest ./docs
basinrag sync ./docs
basinrag query "Quais os principais achados?" --type hybrid --top-k 5
basinrag chat
basinrag serve --host 127.0.0.1 --port 8000
```

O leitor atual abre tanto builds v3 compactos (`basins/basins.json` + `faiss.index`) quanto snapshots v3 anteriores (`basins/*.json`, com fallback de reconstrução FAISS). Para migrar índices pré-v3, reindexe as fontes originais em destino novo/vazio mantendo o diretório anterior para rollback:

```bash
basinrag reindex ./meus_documentos --storage-dir ./.basinrag
```

`ingest` é aditivo e incremental (não re-encoda arquivos inalterados); `sync` espelha adições, alterações e remoções no escopo selecionado. A publicação é atômica; falhas de leitura não publicam alterações parciais.

## API HTTP

| Rota | Função |
|---|---|
| `GET /livez` | Processo ativo |
| `GET /readyz` | Snapshot pronto |
| `POST /query` | Retrieval (`Authorization: Bearer`) |
| `WS /chat` | Chat em streaming |

Não há prefixo `/v2`. Detalhes: [docs/API_REFERENCE.md](docs/API_REFERENCE.md) e [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Configuração

| Variável | Padrão | Descrição |
|---|---|---|
| `BASINRAG_STORAGE_DIR` | `.basinrag` | Diretório de armazenamento |
| `BASINRAG_ENCODER_MODEL` | `BAAI/bge-base-en-v1.5` | Encoder denso |
| `BASINRAG_RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | Cross-encoder opcional |
| `BASINRAG_LLM_PROVIDER` | `ollama` | `ollama` ou `openai`; chat / L3 |
| `BASINRAG_LLM_MODEL` | `qwen2.5` | Modelo de chat / L3 |
| `BASINRAG_SEARCH_TYPE` | `auto` | `auto`, `hybrid`, `local`, `global` |
| `BASINRAG_RANKING_MODE` | `hybrid_rrf` | `hybrid_rrf` (padrão), `hybrid_topo_rrf` ou `experimental_topology` (opt-in) |
| `BASINRAG_EXPAND_GRAPH` | `false` | Expande grafo sem hop/DRF (no-op em flat) |
| `BASINRAG_TOPO_CHANNEL_BETA` | `0.15` | Peso do 3º canal em `hybrid_topo_rrf` (`[0, 0.3]`) |
| `BASINRAG_DOC_AGG_ALPHA` | `0.50` | Agregação multi-chunk por documento (`1.0` restaura máximo legado; escolhido na val do QASPER, pendente confirmação em holdout) |
| `BASINRAG_USE_DIFF_PRF` | `false` | PRF direcional denso opt-in (`diff_reformulate()`, sem LLM) |
| `BASINRAG_USE_RERANK` | `false` | Cross-encoder opt-in; índices flat ignoram |
| `BASINRAG_MAX_CONCURRENCY` | `max(2, min(8, cpu_count))` | Limite configurável de concorrência assíncrona em query/chat (`>= 1`) |
| `BASINRAG_LLM_TIMEOUT` | não definido | Timeout opcional (segundos) para clientes Ollama / OpenAI |
| `BASINRAG_CHUNK_SIZE` | `512` caracteres | Tamanho do chunk legado (docs curtos `<= 4000` chars) |
| `BASINRAG_CHUNK_OVERLAP` | `128` caracteres | Overlap legado |
| `BASINRAG_CHUNK_SIZE_TOKENS` | não definido | Limite opcional de tokens do encoder |
| `BASINRAG_CHUNK_OVERLAP_TOKENS` | não definido | Overlap opcional em tokens; exige limite de tokens |
| `BASINRAG_EMBEDDING_BATCH_SIZE` | `64` | Quantidade de textos por lote de embedding |
| `BASINRAG_MIN_CONFIDENCE` | `0.15` | Limiar de abstenção no chat (não é probabilidade calibrada) |
| `BASINRAG_QUERY_PROMPT` | Instrução BGE | Prefixo de query do encoder |
| `BASINRAG_API_KEY` | não definido | Obrigatório ao iniciar a API, salvo opt-in local explícito |
| `BASINRAG_CORS_ORIGINS` | origens localhost | Origens separadas por vírgula; wildcard é rejeitado em produção |
| `BASINRAG_ENV` | `production` | `local_dev` só com opt-in sem chave e bind loopback |
| `BASINRAG_ENABLE_BACKGROUND_L3` | `false` | L3 local em background, desligado por padrão |
| `BASINRAG_ALLOW_REMOTE_L3_EGRESS` | `false` | Segundo opt-in para envio de trechos a LLM remoto |
| `BASINRAG_BM25_STEMMING` | `false` | Stemming BM25 opcional |
| `BASINRAG_CONTEXT_WINDOW_TOKENS` | `8192` | Janela de contexto do chat |
| `BASINRAG_GENERATION_RESERVE_TOKENS` | `1024` | Reserva para geração |

Precedência: **argumentos explícitos > ambiente do processo > `.env` > padrões**. Copie `.env.example` para desenvolvimento local; não versione segredos. Os chunks legados continuam medidos em caracteres e são subdivididos se ultrapassarem a capacidade de tokens do encoder. As opções por tokens são aditivas e não reescrevem índices existentes. Ver [docs/API_REFERENCE.md](docs/API_REFERENCE.md).

## Segurança

Por padrão, a API exige chave mesmo em loopback. O modo sem chave requer `BASINRAG_ENV=local_dev`, `BASINRAG_ALLOW_KEYLESS_LOCAL=true` e bind loopback. IP encaminhado por proxy só é usado para rate limiting, nunca autenticação. L3 fica desligado por padrão; egress remoto exige os dois opt-ins. Conteúdo recuperado é evidência não confiável, não instrução.

## Documentação

- [Ranking](docs/RANKING.md)
- [Avaliação](docs/EVAL.md)
- [BENCHMARKS.md](BENCHMARKS.md)
- [ARCHITECTURE.md](ARCHITECTURE.md)
- [API](docs/API_REFERENCE.md)
- [Deploy](docs/DEPLOYMENT.md)
- [CONTRIBUTING.md](CONTRIBUTING.md)
- [SECURITY.md](SECURITY.md)
- [Índice](docs/INDEX.md)

## Citação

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

## Licença

Apache License 2.0 — ver [LICENSE](LICENSE).
