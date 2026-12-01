# Protocolo de benchmarks do BasinRAG

## Estado das evidências

Os resultados em `results/gate/`, `results/mteb*/` e `results/qasper*/` são artefatos históricos. Parte deles antecede o código e as alterações locais em avaliação; nenhum `decision.json` em `results/runs/` atingiu um gate completo válido (`GATE_INVALID` por execução isolada de cada split ou provenance incompleta). Também não publique a média dos arquivos MTEB existentes como se todos tivessem sido produzidos pela mesma execução.

Até a arena de cinco tarefas MTEB e o gate conjunto SciFact+QASPER desta revisão concluírem no mesmo commit com provenance compatível, **não há pontuação atual de release declarada neste documento**. Os números abaixo são medições pontuais ou ablações controladas registradas com suas limitações explícitas.

### SciFact (flat, controle negativo; não é release)

- **Referência histórica não arquivada localmente:** `results/runs/mteb-20260913-173459` (commit `c1da17e`, diretório local não arquivado no repositório): SciFact MTEB test, 300 queries, `hybrid_rrf`, sem rerank, `BAAI/bge-base-en-v1.5` (`dd9f4294…`), dataset `d56462d0…` → `nDCG@10 = 0.74389`, `Recall@10 = 0.87589`, `MRR@10 = 0.70717`.
- **Medição arquivada localmente (`results/runs/validation-arxiv-upgrades-20261125-104646/benchmark.json`, `300` queries, índice flat congelado de 2026-09-14, CE desligado, CPU):**

| Sistema (SciFact test, 300q) | nDCG@10 | Recall@10 | MRR@10 | Latência busca (ms/q) | Encoding query CPU (ms/q) | Latência E2E CPU (ms/q) |
|---|---:|---:|---:|---:|---:|---:|
| `bm25_pure` | 0.67090 | 0.79950 | 0.63965 | 2.72 | 0.00 | **2.72** |
| `encoder_pure` (`validation-20261125-094843`) | 0.74039 | 0.87422 | 0.70339 | 1.15 | 38.31 | **39.46** |
| `hybrid_rrf` (`hybrid_min`) | 0.74513 | 0.87839 | 0.70859 | 5.40 | 45.50 | **50.90** |
| `hybrid_topo_rrf` (inerte em flat) | 0.74513 | 0.87839 | 0.70859 | 5.36 | 45.50 | **50.86** |

> [!NOTE]
> Em SciFact (1 documento = 1 nó, 5.183 bacias unitárias, `mean_hops = 0.0`), a topologia é estritamente inerte. Além disso, o split test do SciFact foi observado em ciclos anteriores de ajuste (`docs/archive/AUDIT_REPORT_v1.0.4.md`). Não publique este número como média BEIR nem como score de release.

### QASPER (long-doc validation, 281 papers, 1.005 queries; não é release)

- **Ablação CE histórica (referência histórica não arquivada localmente):** `results/runs/ablation-qasper-ce-20260914-103858` (diretório local não arquivado no repositório): híbrido sem CE `0.430` vs. com CE `bge-reranker-v2-m3` `0.421` — esse teste ranqueou apenas as ~10 folhas curtas já truncadas em vez do pool de 50 papers (`oracle@50 = 0.719`, `results/runs/pool-ceiling-20260914/pool_ceiling.json`). Para reavaliar CE sem handicap, use `GateSearcher(..., ce_pool_size=50)` em `basinrag/eval/gate.py`. O produto mantém o cross-encoder opt-in.
- **Ablação controlada arquivada (`results/runs/validation-arxiv-upgrades-20261125-104646/benchmark.json`, `BAAI/bge-base-en-v1.5` `@dd9f4294…`, CE desligado, CPU, vetores de chunk reutilizados de 2026-09-14):**

| Sistema (QASPER val, 1.005q) | `doc_agg_alpha` | nDCG@10 | Recall@10 | MRR@10 | Latência busca (ms/q) | Encoding query CPU (ms/q) | Latência E2E CPU (ms/q) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `encoder_pure` (`validation-20261125-094843`) | — | 0.40304 | 0.51642 | 0.36806 | 1.37 | 32.84 | **34.21** |
| `hybrid_rrf` (`hybrid_min`, legado) | `1.00` | 0.44204 | 0.56617 | 0.40436 | 17.38 | 37.47 | **54.85** |
| `hybrid_topo_rrf` (opt-in, legado) | `1.00` | 0.44711 | 0.56716 | 0.41077 | 28.66 | 37.47 | **66.13** |
| **`hybrid_rrf` (`hybrid_min`, padrão atual)** | **`0.50`** | **0.45479** | 0.56816 | 0.41994 | 17.68 | 37.47 | **55.15** |
| `hybrid_topo_rrf` (opt-in) | `0.50` | 0.46099 | 0.57114 | 0.42723 | 30.61 | 37.47 | **68.08** |

> [!WARNING]
> **Ressalvas metodológicas obrigatórias:**
> 1. **`doc_agg_alpha=0.50` foi escolhido sobre o split `validation` já observado do QASPER** em uma varredura de 6 configurações (`doc_agg_alpha ∈ {1.0, 0.70, 0.50} × use_diff_prf ∈ {False, True}`) e 3 instâncias Flask. Requer confirmação em conjunto holdout independente antes de ser citado como ganho generalizado.
> 2. **A topologia não passou no gate `+0.01`:** o ganho de `hybrid_topo_rrf` sobre `hybrid_min` foi `+0.00507` (`alpha=1.0`) e `+0.00620` (`alpha=0.50`), ambos abaixo do limiar pré-registrado (`>= +0.01`) e elevando o tempo de busca em `+65%–73%` (`55.2 → 68.1 ms/q` E2E). O salto principal (`+0.01275`) veio da agregação multi-chunk `doc_agg_alpha=0.50`, não das bacias.
> 3. **Sem quantis p50/p95 nesse arquivo legado:** os tempos acima são médias por query; novas execuções devem usar `GateSearcher.search_with_timing()` e `summarize_e2e_latency()` (`encode_ms`, `search_ms`, `total_e2e_ms`, `p50_ms`, `p95_ms`).

## Protocolo reproduzível

Execute cada avaliação com um diretório de saída novo e exclusivo. Não reutilize nem mescle diretórios de runs anteriores. Grave a revisão do código (commit SHA + estado `dirty`), versão de Python e dependências, encoder/tokenizer, corpus e split, parâmetros, tarefas solicitadas e concluídas, e o hardware usado. Um score agregado só representa uma bateria completa se todas as tarefas esperadas concluírem com sucesso nesta mesma execução.

No PowerShell:

```powershell
$run = "results/runs/gate-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
python -m basinrag.eval.run_gate --output $run --skip-rerank

$run = "results/runs/mteb-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
python -m basinrag.eval.run_mteb `
  --no-rerank `
  --tasks SciFact,NFCorpus,FiQA2018,ArguAna,SCIDOCS `
  --output $run
```

O relatório MTEB deve apontar somente os artefatos das tarefas concluídas na execução registrada e usar caminhos relativos ao diretório do run. Se qualquer tarefa falhar ou for pulada, mostre o status parcial e não apresente a média como resultado completo de cinco tarefas. Para evitar mistura, use outro diretório se precisar repetir uma execução.

## Métricas de retrieval e baselines justos

Compare encoder denso, BM25, RRF e modos topológicos separadamente, usando o mesmo corpus, split, consultas, chunking, candidatos e parâmetros de avaliação. Registre obrigatoriamente:

- Qualidade: `nDCG@10`, `Recall@10`, `MRR@10`, ordem dos IDs recuperados e intervalos de confiança / testes pareados quando reportar deltas pequenos.
- Latência completa: `encode_ms`, `search_ms`, `total_e2e_ms` (`encode_ms + search_ms`), `p50_ms`, `p95_ms` e latência de cold-start (via `basinrag.eval.gate.summarize_e2e_latency`). **Nunca** publique latência somente de busca sem reportar o custo de encoding da consulta ao lado.
- Recursos: tempo de ingestão (com decomposição por etapa), pico de memória RSS real (nunca `0.0 MB` silencioso) e espaço em disco + contagem de arquivos.
- Baselines externos: o módulo `basinrag/eval/graphrag_baseline.py` implementa **`LexicalEntityGraphBaseline`** (alias legado `GraphRAGBaseline`), um grafo lexical leve regex+spaCy IDF sem embeddings nem LLM — **não é o Microsoft GraphRAG**. Comparações competitivas devem usar chunking compartilhado (`collect_shared_code_chunks`) e incluir baselines SOTA reais (ex.: BM25+CE no pool completo de 50 documentos, BGE/E5+CE, ColBERT, SPLADE, HippoRAG 2, LightRAG).

O modo `hybrid_rrf` é a referência de produção. O `experimental_topology` e o `hybrid_topo_rrf` só devem ser promovidos após ablação pré-registrada em holdout; o controle sem topologia precisa ser invariável às bacias, hops e arestas virtuais. Em validações fixas, os limites definidos pelo projeto são: não aceitar regressão superior a `0.005` em nDCG@10 nem `0.01` em Recall@10. Sem SLA explícito, só chamar uma alteração de otimização de desempenho se melhorar pelo menos 10% uma métrica medida sem ultrapassar esses limites de qualidade.

`confidence` não é uma probabilidade calibrada. Para avaliar abstenção, use um conjunto de validação independente e reporte calibração, falsos aceites e falsas abstenções; não interprete o score de ordenação como confiança calibrada.

## SWE-bench (localização de arquivos — não `% Resolved`)

O benchmark de código do BasinRAG mede exclusivamente **localização/recuperação de arquivos** (Hit@k, Recall@k, MRR). **0% de patches foram gerados ou executados no harness Docker oficial**; portanto, nenhuma métrica abaixo é `% Resolved`.

| Execução / Escopo | Instâncias (`n`) | Hit@1 | Hit@5 | Hit@10 | Recall@10 | MRR | Observação |
|---|---:|---:|---:|---:|---:|---:|---|
| SWE-bench Lite checkpoint (`results/runs/swe-lite-20260914/checkpoint.jsonl`, `python-ast-symbols-v1`) | **250** (de 300; parcial) | 34.4% | 57.2% | 71.6% | 71.6% | 0.4443 | Cobertura ampla em 12 repositórios; apenas retrieval (`0%` patch execution) |
| Smoke `pallets/flask` (`benchmark.json`, `python-ast-symbols-v2`, `doc_agg_alpha=1.0`) | **3** (smoke subset) | 33.3% | 66.7% | 100.0% | 100.0% | 0.5476 | Apenas 3 issues (`4045`, `4992`, `5063`) |
| Smoke `pallets/flask` (`benchmark.json`, `python-ast-symbols-v2`, `doc_agg_alpha=0.50`) | **3** (smoke subset) | 33.3% | 100.0% | 100.0% | 100.0% | 0.5667 | **Smoke `n=3`**: 1 issue (`flask-5063`) subiu do rank 7 para o rank 5 |

Checkpoints devem corresponder ao mesmo split, protocolo e subconjunto de instâncias; resultados de subconjuntos diferentes não podem ser combinados. Caminhos oficiais são comparados após normalizar separadores e `./`, sem correspondência fuzzy. JSONL de localização sem patch não é evidência de resolução.

## Defaults e configuração registrados

- Encoder padrão: `BAAI/bge-base-en-v1.5` com o prefixo BGE de consulta.
- Ranking padrão: BM25 CSR vetorizado + FAISS persistido com RRF ponderado (`hybrid_rrf`); expansão léxica TF\*IDF em long-doc (não RM3 probabilístico); `doc_agg_alpha=0.50` (`1.0` como opt-out legado; selecionado na val do QASPER, pendente confirmação em holdout); `use_diff_prf=False`, `hybrid_topo_rrf` e `experimental_topology` permanecem opt-in.
- Chunk adaptativo: `512/128` caracteres para docs curtos (`<= 4000` chars), sentence-window `256/32` para long-doc e AST por símbolos para `.py`. Opções de tokens são aditivas e registradas no manifesto.
- Reranking: desligado por padrão (`use_rerank=False`). Para ablações justas de 2º estágio em long-doc, configure `ce_pool_size=50` em `GateSearcher`.
- Persistência e concorrência: arquivo único `basins.json`, `faiss.index` persistido, carregamento em passagem única, `ingest`/`sync` incrementais e `BASINRAG_MAX_CONCURRENCY` configurável.

Não altere limiares de Flat/HNSW ou pesos de ranking com base em um único run. Para avaliar ANN, compare Recall@k contra busca Flat em uma amostra fixa e informe latência E2E, memória e configuração do índice.

## Fontes dos dados

- Gate SciFact/long-document: `basinrag.eval.run_gate` + `basinrag.eval.gate`.
- Tarefas padronizadas MTEB: `basinrag.eval.run_mteb`.
- Avaliação de localização SWE-bench: `basinrag.eval.swebench` (e comparação com chunking idêntico em `basinrag.eval.compare_graphrag` contra `LexicalEntityGraphBaseline`).

Os resultados dependem das versões dos datasets, dependências, modelos e parâmetros. Preserve o manifesto e os arquivos brutos de cada execução junto do relatório.
