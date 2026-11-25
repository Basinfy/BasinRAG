# Avaliação

Como medir o BasinRAG sem misturar runs nem publicar média incompleta. Protocolo longo: [BENCHMARKS.md](../BENCHMARKS.md). Ranking de produção: [RANKING.md](RANKING.md).

**Não há pontuação oficial de release** até SciFact **e** QASPER passarem no mesmo commit, com provenance compatível. Artefatos em `results/` são históricos ou locais e estão gitignored (exceto este guia em `results/gate/README.md`).

## Gate (SciFact + QASPER)

```powershell
$run = "results/runs/gate-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
python -m basinrag.eval.run_gate --output $run --skip-rerank
```

- SciFact é o controle **flat** (1 doc = 1 nó). QASPER é o long-doc oficial (tarball v0.3; `dataset_revision` é o SHA-256 do tarball quando `qasper_source=official_v0.3_json`).
- Gate e produto compartilham o mesmo pool (`candidate_k` via `resolve_candidate_k`) e a mesma regra de CE (skip em índice flat).
- `qasper_complete` exige os mesmos controlos que SciFact: `hybrid_min`, `hybrid_min_topo` e `encoder_pure` no conjunto completo de queries.
- Sistema aditivo `hybrid_min_topo_rrf` valida o 3º canal RRF (`TopoFeatureEncoder`) sem remapear `hybrid_min`. Em SciFact deve permanecer inerte (|ΔnDCG@10| < 0.005).
- `--skip-rerank` é o caminho de produto. Cross-encoder no gate é ablação (`hybrid_min_rerank`), não o default.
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

Remedir o pool-fix (sem rerank, sem canal topo):

```powershell
$run = "results/runs/pool-fix-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
python -m basinrag.eval.run_gate --output $run --skip-rerank `
  --systems "encoder_pure,hybrid_min" `
  --scifact-revision d56462d0e63a25450459c4f213e49ffdb866f7f9 `
  --qasper-revision a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a
```

Go: QASPER nDCG@10 ≥ +0.01 vs o `hybrid_min` deste protocolo. SciFact |Δ| < 0.005. Se o ganho vier só do teto/oráculo e o pool-fix não mover o `hybrid_min`, **parar** — não pivotar para um linear.

Medido em 2026-09-14 no mesmo índice QASPER (`results/runs/ablation-qasper-20260914-191043/indices/qasper`, 281 papers, 1005 queries, chunk 256/32) e no SciFact `d56462d0e63a25450459c4f213e49ffdb866f7f9`:

| | nDCG@10 | vs protocolo anterior |
|---|---|---|
| SciFact `hybrid_min` | 0.74622 | Δ 0.000 (inerte; |Δ| < 0.005) |
| SciFact `encoder_pure` | 0.74039 | Δ 0.000 |
| QASPER `hybrid_min` (pool-fix) | 0.438 | −0.001 vs 0.439; **não** ≥ +0.01 |
| QASPER `encoder_pure` | 0.404 | inerte |
| Oráculo pool@50 | 0.719 | headroom +0.28 vs `hybrid_min` |
| Oráculo pool@100 | 0.803 | hit@100 = 0.803 |

O teto @50 **não** mata LTR por falta de recall no pool largo (golds estão em 72% dos pools@50). O pool-fix de 1ª fase **não** moveu `hybrid_min`. Neste ciclo: **parar**, sem linear / MiniLM / LoRA. Um 2º estágio futuro só faria sentido se reranqueasse o pool único de 50 papers, não as ~10 hits já cortadas.

### Grelha de α RRF: REJECT como ciclo de GO

Não varrer `LONGDOC_HYBRID_ALPHA` no QASPER **validation** para declarar CONTINUE_B. Revisão de protocolo: **REJECT**.

Motivos congelados:

- Hop-prior (+0.001) e `hybrid_min_topo_rrf` (+0.003) já varreram a mesma família RRF no mesmo pool. Grelhar α é o corte 1D do linear que já foi rejeitado (colinear com α).
- α reordena o pool (denso ∪ BM25@10); não cria recall. O teto 0.719@50 é folga de *ordem*, não evidência de que ±0.2 em α bata +0.01.
- O pool-fix já falhou o mesmo GO (0.439 → 0.438). Cinco pontos correlatos + um shot no val é maldição do vencedor / p-hacking: o val é o teste.
- Split 50/50 da val depois de a ter observado (hop, topo, CE, pool-fix) não é holdout.

`LONGDOC_HYBRID_ALPHA` permanece **0.40**. SciFact permanece **0.15** (`index_is_flat`; nunca passar `alpha=` no controle). Sem pivotar para LTR / MiniLM / LoRA, sem alargar `candidate_k` / union / rescue “para ver”, sem promover `hybrid_topo_rrf`.

Fechar a pergunta “α=0.40 nunca foi escolhido fora do val” só seria lícito com grelha **pré-registrada no train oficial** (`qasper-train-v0.3.json`, papers disjuntos), val intocada até α\* congelado, baseline 0.40 no mesmo shot confirmatório, e STOP absoluto no no-go. Isso **não** é um ciclo de produto; o valor esperado de Δ é ~0.002–0.008. Não está agendado.

## MTEB

```powershell
$run = "results/runs/mteb-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
python -m basinrag.eval.run_mteb --no-rerank --tasks SciFact,NFCorpus,FiQA2018,ArguAna,SCIDOCS --output $run
```

Se alguma tarefa falhar, reporte o status parcial. **Não** publique a média como resultado de cinco tarefas. SWE-bench de localização de arquivo **não** é `% Resolved`.

## Medições pontuais (não são release)

Encoder em todos os números abaixo: `BAAI/bge-base-en-v1.5` (`dd9f42942e0729b6c53632f3c23b0e801f236569`). Sem hop no ranking de produção.

### SciFact (flat, 300 queries, MTEB test)

| Sistema | nDCG@10 | Nota |
|---|---|---|
| Híbrido `hybrid_rrf`, sem CE | 0.74389 | Commit `c1da17e`, artefato `results/runs/mteb-20260913-173459`. Só SciFact. |

### QASPER (long-doc, 1005 queries, validation oficial)

Sentence-window (256/32), RM3, BM25@10, rescue m=2.

| Sistema | nDCG@10 | Recall@10 | Nota |
|---|---|---|---|
| Híbrido sem CE | 0.430 | 0.542 | Melhor ranking medido neste corpus |
| Híbrido + CE (`bge-reranker-v2-m3`) | 0.421 | 0.545 | Ablação `results/runs/ablation-qasper-ce-20260914-103858`; CE piorou nDCG |

Por isso o produto deixa o cross-encoder **opt-in**.

### Upgrades arXivRetrieval (Run `results/runs/validation-arxiv-upgrades-20261125-104646/benchmark.json`)

Encoder `BAAI/bge-base-en-v1.5` (`dd9f42942e0729b6c53632f3c23b0e801f236569`), CE desligado (`use_rerank=False`):

- **SciFact (`test`, 300 queries, índice flat congelado)**: invariância exata com `doc_agg_alpha` em `0.50` ou `1.0` (`bm25_pure=0.67090`, `hybrid_min = hybrid_min_topo = hybrid_min_topo_rrf = 0.74513`, $\Delta=0.00000$). Com `use_diff_prf=True`: `nDCG@10 = 0.74460`.
- **QASPER (`validation` oficial, 1.005 queries, 281 papers, índice 256/32 congelado)**:
  - `baseline (alpha=1.0)`: `hybrid_min = 0.44204` (`17.38 ms/q`), `hybrid_min_topo_rrf = 0.44711` (`MRR@10 = 0.41077`, `Recall@10 = 0.56716`, `28.66 ms/q`).
  - **`doc_agg_alpha=0.50` (promovido a padrão)**: `hybrid_min = 0.45479` (+0.01275 nDCG@10, `17.68 ms/q`), `hybrid_min_topo_rrf = 0.46099` (+0.01388 nDCG@10, `MRR@10 = 0.42723`, `Recall@10 = 0.57114`, `30.61 ms/q`).
  - `use_diff_prf=True` permanece **opt-in** por reduzir `nDCG@10` neste corpus (`0.45607` em `alpha=0.50` vs `0.46099` sem DIFF) e elevar latência.
- **Briefing (`50q`, `max_tokens=400`) e pré-filtro**: `50/50` dentro do orçamento (`387.44` tokens médios, `5.0` hubs, `5.0` neighbors, `0` duplicatas exatas); sanidade de `filters={"doc_id": "1912.01214"}` na query `9a05a5f4351db75da371f7ac12eb0b03607c4b87` retornou `5/5` hits do documento-alvo e briefing de `390` tokens `100%` compatível com o filtro.
- **SWE-bench Lite `pallets/flask` (`4045`, `4992`, `5063`, `python-ast-symbols-v2`)**: arestas `calls` limitadas (`max_out_degree = 26–29`, média não-nula `3.54–3.65`); `doc_agg_alpha=0.50` elevou `Hit@5` de `66.7%` (`MRR = 0.5476` em `alpha=1.0`, `0.5370` antes de WP1/WP2) para **`100.0%`** (`Hit@10 = 100.0%`, **`MRR = 0.5667`**), mantendo o `brief()` em `380` tokens `<= 400` com compactação AST.

## Claims permitidos em PRs

- Cite commit, comando, diretório de run, encoder/revisão, corpus/split e se o CE estava ligado.
- Não misture SciFact com QASPER numa média.
- Não trate paper LaTeX, `docs/archive/` ou `docs/BENCHMARK_COMPARISON_pt.md` como score vigente.
