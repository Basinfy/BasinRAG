# Referência da API do BasinRAG

BasinRAG combina BM25 CSR e FAISS persistido por RRF no modo padrão `hybrid_rrf`. Em índices flat (1 nó por documento) α=0.15 e pool `max(50, top_k×5)`; o BM25 só vota no RRF dentro do pool denso. Em índices fatiados α=0.40, pool `max(200, top_k×10)`, folhas sentence-window (~1–2 sentenças; ou símbolos AST para `.py`), first-stage por paper, expansão léxica TF\*IDF por pseudo-relevância sem LLM (não RM3 probabilístico), união BM25@10 no membership e até 2 papers só-BM25 inseridos na 3ª posição. O cross-encoder é opt-in (`use_rerank` / `BASINRAG_USE_RERANK`); se ligado, só reordena esse pool em índices fatiados. Índices flat (SciFact) ignoram o rerank. As bacias particionam o índice (arquivo único compacto `basins/basins.json`) e o briefing padrão hidrata irmãos da árvore ρ depois das sementes RRF (com `SubmodularBudgetPacker` e `prune_redundant_texts()`); hop/DRF não reordenam as sementes. `experimental_topology` e `hybrid_topo_rrf` são modos opt-in.

## SDK Python

### `basinrag.factory.BasinRAG`

- **`BasinRAG(config=None)`** — cria a fachada. Sem uma configuração explícita, resolve opções do processo, `.env` e padrões.
- **`BasinRAG.create(**kwargs)`** — aplica as mesmas regras de configuração, cria a instância e tenta carregar o índice existente.
- **`ingest(path)`** — incorpora arquivos novos (`.txt`, `.md`/`.markdown`, `.pdf` e `.py` via AST) de forma incremental, preservando nós/embeddings de fontes inalteradas. Não remove fontes ausentes; use `sync` para sincronizar uma raiz.
- **`sync(path)`** — sincroniza um arquivo ou diretório: substitui os chunks das fontes alteradas e remove, dentro do escopo sincronizado, fontes suportadas que desapareceram. Retorna a quantidade de chunks ingeridos na operação.
- **`reindex(path)`** — constrói um índice novo apenas com o conteúdo de `path`; retorna a quantidade de chunks ingeridos.
- **`query(question, search_type=None, top_k=None, *, filters=None)`** — retorna `langchain_core.documents.Document`. Os overrides valem somente para aquela chamada; `filters` aceita mapeamento opcional (`doc_id`, `source`, `file_path`, `kind`) com semântica AND entre chaves antes do BM25/FAISS.
- **`brief(question, search_type=None, top_k=None, *, filters=None)`** — retorna um `BriefingPacket` com sementes recuperadas, contexto e `node_ids`; `packet.as_context(max_tokens=...)` aplica alocação em duas passagens com poda de duplicatas, compactação AST para código e truncamento medido.
- **`chat(question, *, filters=None)`** — gera uma resposta em streaming com o LLM configurado usando `_budgeted_rag_prompts_with_refs()` para respeitar `context_window_tokens - generation_reserve_tokens` e sincronizar referências citáveis. O limiar `min_confidence` pode levar à abstenção; o valor de confiança atual é uma heurística de similaridade e não uma probabilidade calibrada.

`search_type` aceita `auto`, `hybrid`, `local` ou `global`. Prefira `hybrid` para a referência BM25 + FAISS. A expansão local pode adicionar contexto ao briefing sem alterar a ordem das sementes no modo padrão.

### `basinrag.BasinRAGConfig`

| Atributo | Tipo | Padrão | Descrição |
|---|---|---|---|
| `storage_dir` | `str` | `".basinrag"` | Diretório de armazenamento dos snapshots. |
| `provider` | `str` | `"ollama"` | Provedor de chat/L3 (`ollama` ou `openai`). |
| `model_name` | `str` | `"qwen2.5"` | Modelo de chat e L3. |
| `encoder_model` | `str` | `"BAAI/bge-base-en-v1.5"` | Encoder denso. Trocar o encoder exige `reindex`. |
| `reranker_model` | `str` | `"BAAI/bge-reranker-v2-m3"` | Cross-encoder usado quando o reranking está habilitado. |
| `search_type` | `str` | `"auto"` | Busca padrão: `auto`, `hybrid`, `local` ou `global`. |
| `ranking_mode` | `str` | `"hybrid_rrf"` | `hybrid_rrf` é produção; `experimental_topology` e `hybrid_topo_rrf` são opt-in e requerem ablação. |
| `expand_graph` | `bool` | `False` | Expande candidatos no grafo sem hop/DRF; no-op em flat. |
| `topo_channel_beta` | `float` | `0.15` | Peso do 3º canal RRF quando `ranking_mode=hybrid_topo_rrf` (`[0, 0.3]`). |
| `doc_agg_alpha` | `float` | `0.50` | Agregação multi-chunk por documento (top-3 + max); `1.0` restaura máximo legado; no-op em flat. |
| `use_diff_prf` | `bool` | `False` | Opt-in do DIFF directional dense PRF (2ª passada FAISS sem LLM, mantendo `confidence` original). |
| `chunk_size` | `int` | `512` | Tamanho legado do splitter, em caracteres. |
| `chunk_overlap` | `int` | `128` | Overlap legado do splitter, em caracteres. |
| `chunk_size_tokens` | `int \| None` | `None` | Limite aditivo de tokens, limitado à capacidade do encoder. |
| `chunk_overlap_tokens` | `int \| None` | `None` | Overlap em tokens; requer `chunk_size_tokens`. |
| `embedding_batch_size` | `int` | `64` | Textos enviados ao encoder por lote. |
| `query_prompt` | `str` | Instrução BGE | Prefixo da consulta para o encoder. |
| `use_rerank` | `bool` | `False` | Opt-in do cross-encoder após o pool híbrido em índices fatiados. Índices flat (SciFact) ignoram o rerank. |
| `enable_background_l3` | `bool` | `False` | Habilita sumarização em background. |
| `allow_remote_l3_egress` | `bool` | `False` | Opt-in adicional para enviar trechos a um LLM remoto para sumarização. |
| `min_confidence` | `float` | `0.15` | Limiar heurístico de abstenção; não é confiança calibrada. |
| `max_concurrency` | `int` | `max(2, min(8, cpu_count))` | Limite configurável do semáforo assíncrono em query/chat (`>= 1`). |

As opções legadas `chunk_size` e `chunk_overlap` mantêm a unidade de caracteres da API 1.0.x. A ingestão padrão é adaptativa (`chunking_mode=adaptive`, `chunk_policy_version=2`): documentos curtos usam 512/128; documentos longos (acima de 4000 caracteres) usam folhas sentence-window 256/32, iguais ao gate QASPER; arquivos `.py` são ingeridos nativamente via AST (`extract_python_symbols()`, preservando `@decorator`, `symbol`, `kind`, `calls` e `imports`, com fallback textual em `SyntaxError`). Depois dessa divisão, trechos que excedem a capacidade do encoder são subdivididos pelo tokenizer com margem para tokens especiais. Os novos campos de tokens são opcionais e aditivos; não alteram chunks já persistidos. O manifesto registra metadados do encoder e da política de chunking. Se o modelo/tokenizer persistido não for compatível com a configuração atual, reindexe explicitamente.

### Variáveis de ambiente

Ordem de precedência: **argumentos explícitos > variáveis do processo > `.env` > padrões**. O `.env` é carregado sem sobrescrever valores definidos pelo processo. A API exige `BASINRAG_API_KEY`; acesso sem chave só é permitido em `local_dev`, com opt-in específico e bind loopback.

| Variável | Uso |
|---|---|
| `BASINRAG_STORAGE_DIR` | Diretório de armazenamento. |
| `BASINRAG_ENCODER_MODEL`, `BASINRAG_RERANKER_MODEL` | Modelos de embedding e reranking. |
| `BASINRAG_LLM_PROVIDER`, `BASINRAG_LLM_MODEL` | Provedor e modelo para chat/L3. |
| `BASINRAG_SEARCH_TYPE`, `BASINRAG_RANKING_MODE` | Modo de busca e ranking (`hybrid_rrf` / `experimental_topology` / `hybrid_topo_rrf`). |
| `BASINRAG_EXPAND_GRAPH`, `BASINRAG_TOPO_CHANNEL_BETA` | Expand isolado; peso β do canal topológico. |
| `BASINRAG_DOC_AGG_ALPHA`, `BASINRAG_USE_DIFF_PRF` | Agregação multi-chunk (`0.50`, `1.0` legado); DIFF dense PRF (opt-in). |
| `BASINRAG_USE_RERANK`, `BASINRAG_MIN_CONFIDENCE` | Reranking e limiar de abstenção. |
| `BASINRAG_MAX_CONCURRENCY` | Limite de concorrência assíncrona de query/chat (`>= 1`, padrão `max(2, min(8, cpu_count))`). |
| `BASINRAG_CHUNK_SIZE`, `BASINRAG_CHUNK_OVERLAP` | Opções legadas de chunk em caracteres. |
| `BASINRAG_CHUNK_SIZE_TOKENS`, `BASINRAG_CHUNK_OVERLAP_TOKENS` | Opções aditivas em tokens. |
| `BASINRAG_EMBEDDING_BATCH_SIZE`, `BASINRAG_QUERY_PROMPT` | Lote de embedding e prefixo da consulta. |
| `BASINRAG_LLM_TIMEOUT` | Timeout opcional (em segundos) para chamadas de geração Ollama / OpenAI. |
| `BASINRAG_API_KEY` | Segredo da API. Necessário para clientes remotos e bind público. |
| `BASINRAG_CORS_ORIGINS` | Lista separada por vírgula de origens permitidas. |
| `BASINRAG_ENV`, `BASINRAG_ALLOW_KEYLESS_LOCAL` | Modo de execução e opt-in local sem chave. |
| `BASINRAG_TRUSTED_PROXIES` | Redes confiáveis apenas para IP/rate limit encaminhado. |
| `BASINRAG_ENABLE_BACKGROUND_L3`, `BASINRAG_ALLOW_REMOTE_L3_EGRESS` | Opt-ins independentes para sumarização e envio remoto. |
| `BASINRAG_ENCODER_REVISION`, `BASINRAG_RERANKER_REVISION` | Revisões imutáveis dos modelos. |
| `BASINRAG_SOURCE_ENCODING`, `BASINRAG_BM25_STEMMING` | Override explícito de encoding e stemming opcional. |

### Persistência

O formato do snapshot é versionado internamente para detectar índices incompatíveis sem escrita. Um índice antigo gera `IndexRebuildRequired` sem alterar arquivos. Reindexe as fontes originais para um destino novo/vazio, por padrão `.basinrag`; se esse diretório contiver um índice legado, escolha outro destino vazio e mantenha o root antigo para rollback. Cada geração registra manifesto, revisões, proveniência e checksums, e só troca `current.json` depois das validações. Faça backup/restaure o root como conjunto coerente.

## HTTP e WebSocket

A aplicação FastAPI é `basinrag.api.server:app`. Inicie pela CLI com `basinrag serve --host 127.0.0.1 --port 8000` ou pelo ASGI com `uvicorn basinrag.api.server:app --host 127.0.0.1 --port 8000`.

- **Autenticação HTTP:** somente `Authorization: Bearer <key>`; cookies de sessão não autenticam rotas HTTP. Nunca use credencial em URL.
- **Autenticação WebSocket:** Bearer ou cookie `basinrag_session` same-origin (`SameSite=Lax` ou `Strict`) com Origin na allowlist. A chave é obrigatória no startup, salvo modo local explícito e loopback.
- **`GET /livez`** — processo ativo, sem depender do snapshot.
- **`GET /readyz`** — `{"status": "ready"}` quando o snapshot carrega; 503 caso contrário. Sem `build_id` (detalhe de índice só autenticado).
- **`POST /query`** — corpo JSON com `query`, `search_type` (`auto|local|global|hybrid`), `top_k` (1–50) e `filters` opcional (`doc_id`, `source`, `file_path`, `kind`; máx. 4 chaves, 1–32 valores por chave, até 256 caracteres). Resultados incluem ref, texto, fonte, página, posição e papel, sem caminho absoluto. Sem snapshot válido, responde 503.
- **`WS /chat`** — cada mensagem recaptura o snapshot ativo (swap atômico não deixa a conexão presa ao índice antigo). Mensagens JSON limitadas aceitam `filters` validado na mesma allowlist; eventos incluem request id, tokens, referências, erro e conclusão. Citações são validadas contra referências recuperadas; geração é cancelada ao desconectar.
- **Limites:** corpo WS 8 KiB, até 64 conexões, 8 gerações simultâneas e timeout de 120 s. Configure `BASINRAG_TRUSTED_PROXIES` somente para IP encaminhado; isso nunca autentica.
- **CORS/Origin:** allowlist explícita; wildcard não é aceito. Origem WebSocket também é validada.

Os limites de taxa são locais ao processo. A topologia suportada é um processo em um host; não aumente workers do ASGI sem uma implementação compartilhada de estado e uma estratégia de publicação compatível.
