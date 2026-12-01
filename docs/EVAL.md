# Avaliação

Como medir o BasinRAG sem misturar runs, omitir latência de encoding nem publicar média incompleta. Protocolo longo: [BENCHMARKS.md](../BENCHMARKS.md). Ranking de produção: [RANKING.md](RANKING.md).

**Não há pontuação oficial de release** até SciFact **e** QASPER passarem no mesmo commit, com provenance compatível (todas as decisões registradas até hoje em `results/runs/` são `GATE_INVALID`). Artefatos em `results/` são históricos ou locais e estão gitignored (exceto `results/gate/README.md`).

## Gate (SciFact + QASPER)

```powershell
$run = "results/runs/gate-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
python -m basinrag.eval.run_gate --output $run --skip-rerank
```

- SciFact é o controle **flat** (1 doc = 1 nó; 5.183 bacias unitárias, `mean_hops = 0.0`). QASPER é o long-doc oficial (tarball v0.3; `dataset_revision` é o SHA-256 do tarball quando `qasper_source=official_v0.3_json`).
- Gate e produto compartilham o mesmo pool (`candidate_k` via `resolve_candidate_k`) e a mesma regra de CE (skip em índice flat).
- `qasper_complete` exige os mesmos controles que SciFact: `hybrid_min`, `hybrid_min_topo` e `encoder_pure` no conjunto completo de queries.
- Sistema aditivo `hybrid_min_topo_rrf` valida o 3º canal RRF (`TopoFeatureEncoder`, usando ativação BFS 3-hop penalizada por grau `compute_hub_penalized_flux` — não difusão espectral) sem remapear `hybrid_min`. Em SciFact deve permanecer inerte (|ΔnDCG@10| < 0.005).
- `--skip-rerank` é o caminho de produto. Cross-encoder no gate é ablação (`hybrid_min_rerank`), não o default; para re-ranking justo de 2º estágio em long-doc, use `GateSearcher(..., ce_pool_size=50)` em `basinrag/eval/gate.py` (evitando truncar para ~10 folhas antes do CE).
- Latência obrigatória: use `GateSearcher.search_with_timing()` / `evaluate_system(..., include_latency=True)` e `summarize_e2e_latency()` para reportar `encode_ms`, `search_ms`, `total_e2e_ms` (`encode_ms + search_ms`), `p50_ms` e `p95_ms`.
- ArXiv long-doc é experimento separado e **não** substitui QASPER.
- Cada run usa diretório novo. Não mescle JSONs de commits diferentes.

### Ablação do canal topológico (ordem barata)

```powershell
$SCIFACT = "d56462d0"  # completar hash do manifesto SciFact do projeto
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"

# Smoke
$run = "results/runs/ablation-topo-smoke-$stamp"
python -m basinrag.eval.run_gate --output $run --skip-rerank `
  --systems "hybrid_min,hybrid_min_topo,hybrid_min_topo_rrf" `
  --max-scifact-queries 50 --max-papers 40 --max-long-queries 80

# SciFact kill-switch (flat)
$run = "results/runs/ablation-scifact-$stamp"
python -m basinrag.eval.run_gate --output $run --skip-rerank --skip-longdoc `
  --systems "encoder_pure,bm25_pure,hybrid_min,hybrid_min_topo,hybrid_min_topo_rrf"

# Gate completo (não promove hybrid_topo_rrf a default)
$run = "results/runs/gate-topo-$stamp"
python -m basinrag.eval.run_gate --output $run --skip-rerank `
  --systems "encoder_pure,bm25_pure,hybrid_min,hybrid_min_topo,hybrid_min_topo_rrf"
```

Go/no-go: SciFact |Δ| < 0.005; QASPER gain ≥ 0.01 nDCG@10 vs `hybrid_min` para `CONTINUE_B`. Detalhe: [RANKING.md](RANKING.md).

### Teto de pool (não LTR)

Um reranker de 2ª fase só reordena papers que já estão no pool híbrido. Antes de treinar LTR / MiniLM / LoRA, meça o teto oráculo no QASPER **validation** (leitura única):

```powershell
$run = "results/runs/pool-ceiling-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
python -m basinrag.eval.pool_ceiling --output $run `
  --qasper-revision a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a
```

O script corre `hybrid.search_nodes` com `document_pool=True` (pool RRF colapsado a paper **antes** de diversify / rescue / `[:top_k]`), depois nDCG@10 se um oráculo colocasse os golds no topo do pool truncado a 50 e a 100 documentos. Baseline congelada: `hybrid_min` 0.439 (chunk 256/32).

Interpretação: se o teto @50 for **< hybrid_min + 0.01**, LTR de 2ª fase está morto neste corpus até o pool (recall) mudar. O kernel de produto agrega documentos sobre `candidate_k` e só então corta `top_k` papers; SciFact flat permanece `order[:top_k]` sem union extra.

Medido em 2026-09-14 no mesmo índice QASPER (`results/runs/ablation-qasper-20260914-191043/indices/qasper`, 281 papers, 1005 queries, chunk 256/32) e no SciFact `d56462d0e63a25450459c4f213e49ffdb866f7f9`:

| | nDCG@10 | vs protocolo anterior |
|---|---|---|
| SciFact `hybrid_min` | 0.74622 | Δ 0.000 (inerte; |Δ| < 0.005) |
| SciFact `encoder_pure` | 0.74039 | Δ 0.000 |
| QASPER `hybrid_min` (pool-fix) | 0.438 | −0.001 vs 0.439; **não** ≥ +0.01 |
| QASPER `encoder_pure` | 0.404 | inerte |
| Oráculo pool@50 | 0.719 | headroom +0.28 vs `hybrid_min` |
| Oráculo pool@100 | 0.803 | hit@100 = 0.803 |

O teto @50 **não** mata um 2º estágio por falta de recall no pool largo (golds estão em 72% dos pools@50). O pool-fix de 1ª fase **não** moveu `hybrid_min`. Um 2º estágio (CE ou reranker) só é justo quando reranqueia o pool único de 50 papers (`GateSearcher(..., ce_pool_size=50)`), não as ~10 folhas já cortadas.

### Grelha de α RRF: REJECT como ciclo de GO

Não varrer `LONGDOC_HYBRID_ALPHA` no QASPER **validation** para declarar CONTINUE_B. Revisão de protocolo: **REJECT**.

Motivos congelados:

- Hop-prior (+0.001) e `hybrid_min_topo_rrf` (+0.003–0.006) já varreram a mesma família RRF no mesmo pool e falharam o limiar `+0.01`.
- α reordena o pool (denso ∪ BM25@10); não cria recall. O teto 0.719@50 é folga de *ordem*, não evidência de que ±0.2 em α bata +0.01.
- O pool-fix já falhou o mesmo GO (0.439 → 0.438). Repetir varreduras sobre a `validation` já observada é maldição do vencedor / p-hacking: o val é o teste.
- Split 50/50 da val depois de a ter observado não é holdout.

`LONGDOC_HYBRID_ALPHA` permanece **0.40**. SciFact permanece **0.15** (`index_is_flat`; nunca passar `alpha=` no controle).

## MTEB

```powershell
$run = "results/runs/mteb-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
python -m basinrag.eval.run_mteb --no-rerank --tasks SciFact,NFCorpus,FiQA2018,ArguAna,SCIDOCS --output $run
```

Se alguma tarefa falhar, reporte o status parcial. **Não** publique a média como resultado de cinco tarefas.

## Baselines comparativos (paridade e honestidade)

- `basinrag/eval/graphrag_baseline.py` implementa **`LexicalEntityGraphBaseline`** (exportando `GraphRAGBaseline` apenas como alias legado depreciado): um grafo bipartido lexical regex+spaCy (`text[:1500]`) com ativação IDF 2-hop, sem embeddings densos nem LLM — **não** o Microsoft GraphRAG.
- `basinrag/eval/compare_graphrag.py` usa `collect_shared_code_chunks()` + `ingest_shared_chunks_into_basinrag()` para garantir **paridade estrita de chunking** entre BasinRAG e `LexicalEntityGraphBaseline` (sem vantagem assimétrica de AST apenas para um lado).

## Medições pontuais (não são release)

Encoder em todos os números abaixo: `BAAI/bge-base-en-v1.5` (`dd9f42942e0729b6c53632f3c23b0e801f236569`). Sem hop no ranking de produção. **Todas as latências reportam explicitamente tempo de busca isolado E latência E2E em CPU (incluindo encoding da query).**

### Referências históricas (diretórios não arquivados localmente)

| Referência histórica (não arquivada localmente) | Corpus / protocolo | nDCG@10 | Recall@10 | Nota |
|---|---|---:|---:|---|
| `mteb-20260913-173459` (commit `c1da17e`, unarchived) | SciFact MTEB test, 300q, `hybrid_rrf`, sem CE | 0.74389 | 0.87589 | Medição pontual antiga; diretório local não arquivado |
| `ablation-qasper-ce-20260914-103858` (unarchived) | QASPER val, 1.005q, sentence-window 256/32, expansão TF\*IDF (não RM3), sem CE vs. CE | 0.430 vs. 0.421 | 0.542 vs. 0.545 | CE reranqueou apenas ~10 folhas truncadas (não pool@50); diretório local não arquivado |

### Upgrades arXivRetrieval (Run `results/runs/validation-arxiv-upgrades-20261125-104646/benchmark.json`)

Encoder `BAAI/bge-base-en-v1.5` (`dd9f42942e0729b6c53632f3c23b0e801f236569`), CE desligado (`use_rerank=False`), CPU (vetores de chunk congelados de 2026-09-14):

| Corpus & Sistema | `doc_agg_alpha` | nDCG@10 | MRR@10 | Recall@10 | Busca (ms/q) | Query Encode CPU (ms/q) | **Total E2E CPU (ms/q)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| SciFact `bm25_pure` (300q) | — | 0.67090 | 0.63965 | 0.79950 | 2.72 | 0.00 | **2.72** |
| SciFact `hybrid_rrf` (`hybrid_min`, 300q) | `0.50` / `1.0` | 0.74513 | 0.70859 | 0.87839 | 5.40 | 45.50 | **50.90** |
| SciFact `hybrid_topo_rrf` (300q, inerte em flat) | `0.50` / `1.0` | 0.74513 | 0.70859 | 0.87839 | 5.36 | 45.50 | **50.86** |
| QASPER `hybrid_min` (1.005q, legado) | `1.00` | 0.44204 | 0.40436 | 0.56617 | 17.38 | 37.47 | **54.85** |
| QASPER `hybrid_topo_rrf` (1.005q, legado) | `1.00` | 0.44711 | 0.41077 | 0.56716 | 28.66 | 37.47 | **66.13** |
| **QASPER `hybrid_rrf` (`hybrid_min`, padrão)** | **`0.50`** | **0.45479** | 0.41994 | 0.56816 | 17.68 | 37.47 | **55.15** |
| QASPER `hybrid_topo_rrf` (1.005q, opt-in) | `0.50` | 0.46099 | 0.42723 | 0.57114 | 30.61 | 37.47 | **68.08** |

- **Ressalva crítica sobre `doc_agg_alpha=0.50`:** o ganho `+0.01275` (`0.44204 → 0.45479`) foi observado em uma varredura de 6 configurações (`doc_agg_alpha ∈ {1.0, 0.70, 0.50} × use_diff_prf ∈ {False, True}`) **sobre o split `validation` já observado do QASPER**; requer confirmação em conjunto holdout independente.
- **Topologia permanece abaixo do gate (`+0.01`):** `hybrid_topo_rrf` adicionou `+0.00620` em `alpha=0.50` com custo de busca `+73.2%` (`17.68 → 30.61 ms/q`; `55.15 → 68.08 ms/q` E2E).
- **`use_diff_prf=True` permanece opt-in:** reduziu nDCG@10 tanto em SciFact (`0.74513 → 0.74460`) quanto em QASPER (`0.45479 → 0.45034` em `hybrid_min`; `0.46099 → 0.45607` em `hybrid_topo_rrf`) e elevou latência.
- **Briefing (`50q`, `max_tokens=400`) e pré-filtro:** `50/50` dentro do orçamento (`387.44` tokens médios, `5.0` hubs, `5.0` neighbors, `0` duplicatas exatas); sanidade de `filters={"doc_id": "1912.01214"}` na query `9a05a5f4351db75da371f7ac12eb0b03607c4b87` retornou `5/5` hits do documento-alvo e briefing de `390` tokens `100%` compatível com o filtro.
- **SWE-bench Lite (localização de arquivos apenas — `0%` patch execution / NÃO é `% Resolved`):**
  - **Checkpoint amplo `n = 250` (de 300; parcial, 12 repositórios)** — `results/runs/swe-lite-20260914/checkpoint.jsonl` (`python-ast-symbols-v1`, `hybrid_rrf`): `Hit@1 = 34.4%`, `Hit@5 = 57.2%`, `Hit@10 = 71.6%`, `Recall@10 = 71.6%`, **`MRR = 0.4443`**.
  - **Smoke subset `n = 3` (`pallets/flask` `4045`, `4992`, `5063`, `python-ast-symbols-v2`)** — `benchmark.json`: arestas `calls` limitadas (`max_out_degree = 26–29`, média não-nula `3.54–3.65`); `doc_agg_alpha=0.50` elevou `Hit@5` de `66.7%` (`2/3`, `MRR = 0.5476`) para **`100.0%`** (`3/3`, `MRR = 0.5667` — **apenas 1 issue**, `flask-5063`, subiu do rank 7 para o rank 5), mantendo `brief()` em `380` tokens `<= 400` com compactação AST. **Não extrapole um smoke `n=3` como resultado de benchmark completo.**

## Claims permitidos em PRs

- Cite commit, comando, diretório de run (com artefatos arquivados), encoder/revisão, corpus/split, tamanho amostral `n`, se o CE estava ligado e **latência busca + encoding = E2E (`p50`/`p95`)**.
- Não misture SciFact com QASPER numa média.
- Não trate paper LaTeX, `docs/archive/`, `docs/BENCHMARK_COMPARISON_pt.md` ou baselines lexicais regex+spaCy como score vigente ou comparativo SOTA.
