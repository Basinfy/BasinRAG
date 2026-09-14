"""Oracle nDCG ceiling on the hybrid unique-document pool (QASPER validation).

Reads the RRF candidate pool *before* diversify / rescue / ``top_k`` node cut,
collapses chunks to papers, then reports nDCG@10 if an oracle placed every gold
at the top of that pool truncated to 50 and 100 documents.

Interpretation is frozen: if oracle@50 < hybrid_min + 0.01, a 2nd-stage LTR on
this pool cannot hit the gate until recall (the pool) changes. This module
does not train a ranker.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

try:
    import torch.distributed._tensor as _t
    sys.modules.setdefault("torch.distributed.tensor", _t)
except Exception:
    logging.getLogger(__name__).exception("Falha ao aplicar shim DTensor")

from ..factory import BasinRAG, BasinRAGConfig
from ..retriever.hybrid_search import HybridSearch
from .gate import QUERY_PROMPT, GateSearcher, collapse_to_docs, write_json
from .metrics import hit_rate_at_k, ndcg_at_k, recall_at_k
from .run_gate import index_long_docs, load_qasper

HYBRID_MIN_BASELINE = 0.439
CEILING_DELTA = 0.01
POOL_DOC_CAPS = (50, 100)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def oracle_ranking(pool_docs: Sequence[str], relevant: Set[str]) -> List[str]:
    """Place golds first, preserving relative order of the rest of the pool."""
    golds = [doc for doc in pool_docs if doc in relevant]
    rest = [doc for doc in pool_docs if doc not in relevant]
    return golds + rest


def oracle_ndcg_at_k(
    pool_docs: Sequence[str],
    relevant: Set[str],
    k: int = 10,
) -> float:
    """nDCG@k after an oracle reorders ``pool_docs``. Golds absent from the pool score 0."""
    if not relevant:
        return 0.0
    return ndcg_at_k(oracle_ranking(pool_docs, relevant), relevant, k)


def interpret_ceiling(
    oracle_50: float,
    baseline: float = HYBRID_MIN_BASELINE,
    delta: float = CEILING_DELTA,
) -> Dict[str, Any]:
    """Frozen rule: LTR of 2nd stage is dead if the @50 oracle lacks +0.01 headroom."""
    headroom = float(oracle_50) - float(baseline)
    dead = headroom < float(delta)
    return {
        "oracle_ndcg@10_pool50": float(oracle_50),
        "hybrid_min_baseline": float(baseline),
        "headroom": headroom,
        "delta_required": float(delta),
        "ltr_second_stage_dead": dead,
        "verdict": "LTR_DEAD_UNTIL_POOL_CHANGES" if dead else "POOL_HAS_HEADROOM",
    }


def _pool_docs(
    searcher: GateSearcher,
    query: str,
    candidate_k: int,
    max_docs: int,
) -> List[str]:
    emb = searcher.encode(query)
    hits = searcher.hybrid.search_nodes(
        query,
        emb,
        top_k=10,
        candidate_k=candidate_k,
        use_hop_prior=False,
        use_confidence_gate=False,
        hop_missing="penalty",
        expand_graph=False,
        use_topo_channel=False,
        document_pool=True,
        max_docs=max_docs,
    )
    return collapse_to_docs(searcher.engine, hits, max_docs)


def evaluate_pool_ceiling(
    searcher: GateSearcher,
    queries: Dict[str, str],
    qrels: Dict[str, Set[str]],
    *,
    top_k: int = 10,
    pool_caps: Sequence[int] = POOL_DOC_CAPS,
) -> Dict[str, Any]:
    """Measure hybrid_min vs oracle nDCG on the unique-document RRF pool."""
    usable = {qid: qrels[qid] for qid in queries if qid in qrels and qrels[qid]}
    n = len(usable)
    long_doc = True
    candidate_k = HybridSearch.resolve_candidate_k(top_k, long_doc=long_doc)
    max_cap = max(int(c) for c in pool_caps)
    oracle_sums = {int(c): 0.0 for c in pool_caps}
    hit_sums = {int(c): 0.0 for c in pool_caps}
    recall_sums = {int(c): 0.0 for c in pool_caps}
    hybrid_ndcg = hybrid_hit = hybrid_recall = 0.0
    encoder_ndcg = encoder_hit = encoder_recall = 0.0
    pool_hit = pool_recall = 0.0

    for i, qid in enumerate(usable, 1):
        if i == 1 or i == n or i % 50 == 0:
            print(f"  [pool_ceiling] {i}/{n}", flush=True)
        query = queries[qid]
        relevant = usable[qid]
        pool = _pool_docs(searcher, query, candidate_k, max_cap)
        hybrid_docs = searcher.search(query, "hybrid_min", top_k=top_k)
        encoder_docs = searcher.search(query, "encoder_pure", top_k=top_k)
        hybrid_ndcg += ndcg_at_k(hybrid_docs, relevant, top_k)
        hybrid_hit += hit_rate_at_k(hybrid_docs, relevant, top_k)
        hybrid_recall += recall_at_k(hybrid_docs, relevant, top_k)
        encoder_ndcg += ndcg_at_k(encoder_docs, relevant, top_k)
        encoder_hit += hit_rate_at_k(encoder_docs, relevant, top_k)
        encoder_recall += recall_at_k(encoder_docs, relevant, top_k)
        pool_hit += hit_rate_at_k(pool, relevant, len(pool) or 1)
        pool_recall += recall_at_k(pool, relevant, len(pool) or 1)
        for cap in pool_caps:
            truncated = pool[: int(cap)]
            oracle_sums[int(cap)] += oracle_ndcg_at_k(truncated, relevant, top_k)
            hit_sums[int(cap)] += hit_rate_at_k(truncated, relevant, int(cap))
            recall_sums[int(cap)] += recall_at_k(truncated, relevant, int(cap))

    if n == 0:
        return {"n_queries": 0}

    oracle_metrics = {
        f"oracle_ndcg@10_pool{cap}": oracle_sums[int(cap)] / n for cap in pool_caps
    }
    hit_metrics = {f"hit@{cap}_pool": hit_sums[int(cap)] / n for cap in pool_caps}
    recall_metrics = {f"recall@{cap}_pool": recall_sums[int(cap)] / n for cap in pool_caps}
    hybrid_min = {
        "ndcg@10": hybrid_ndcg / n,
        "hit@10": hybrid_hit / n,
        "recall@10": hybrid_recall / n,
        "n_queries": n,
    }
    encoder_pure = {
        "ndcg@10": encoder_ndcg / n,
        "hit@10": encoder_hit / n,
        "recall@10": encoder_recall / n,
        "n_queries": n,
    }
    ceiling_50 = oracle_metrics[f"oracle_ndcg@10_pool{pool_caps[0]}"]
    # Prefer the hybrid_min measured in this run as the protocol baseline.
    measured_baseline = float(hybrid_min["ndcg@10"])
    verdict = interpret_ceiling(ceiling_50, baseline=measured_baseline)
    frozen = interpret_ceiling(ceiling_50, baseline=HYBRID_MIN_BASELINE)
    return {
        "n_queries": n,
        "candidate_k": candidate_k,
        "pool_caps": list(pool_caps),
        "hybrid_min": hybrid_min,
        "encoder_pure": encoder_pure,
        "oracle": oracle_metrics,
        "pool_hit": hit_metrics,
        "pool_recall": recall_metrics,
        "hit@full_pool": pool_hit / n,
        "recall@full_pool": pool_recall / n,
        "verdict_vs_this_run": verdict,
        "verdict_vs_frozen_hybrid_min": frozen,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="QASPER validation oracle nDCG ceiling on the hybrid document pool"
    )
    p.add_argument("--output", type=str, default="results/pool_ceiling")
    p.add_argument("--encoder", type=str, default="BAAI/bge-base-en-v1.5")
    p.add_argument("--encoder-revision", type=str, default=None)
    p.add_argument("--qasper-revision", type=str, default=None)
    p.add_argument("--index-dir", type=str, default=None, help="Existing long-doc index to load")
    p.add_argument("--force-reindex", action="store_true")
    p.add_argument("--max-papers", type=int, default=None)
    p.add_argument("--max-queries", type=int, default=None)
    p.add_argument("--chunk-size", type=int, default=256)
    p.add_argument("--chunk-overlap", type=int, default=32)
    p.add_argument("--top-k", type=int, default=10)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = _repo_root()
    out = Path(args.output)
    if not out.is_absolute():
        out = root / out
    out.mkdir(parents=True, exist_ok=True)

    corpus, queries, qrels = load_qasper(args.max_papers, args.max_queries, args.qasper_revision)
    index_dir = Path(args.index_dir) if args.index_dir else out / "index"
    if not index_dir.is_absolute():
        index_dir = root / index_dir
    index_dir.mkdir(parents=True, exist_ok=True)

    config = BasinRAGConfig(
        encoder_model=args.encoder,
        encoder_revision=args.encoder_revision,
        use_rerank=False,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        storage_dir=str(index_dir),
        search_type="hybrid",
    )
    rag = BasinRAG(config)
    loaded = False
    if not args.force_reindex:
        loaded = bool(rag.load() and len(rag.engine.graph) > 0)
        if loaded:
            print(f"[pool_ceiling] loaded index ({len(rag.engine.graph)} nodes) from {index_dir}")
    if not loaded:
        index_long_docs(rag, corpus, args.chunk_size, args.chunk_overlap, reranker_enabled=False)
        print(f"[pool_ceiling] built index ({len(rag.engine.graph)} nodes)")

    searcher = GateSearcher(rag, reranker=None, query_prompt=QUERY_PROMPT)
    print(
        f"[pool_ceiling] QASPER val papers={len(corpus)} queries={len(queries)} qrels={len(qrels)}",
        flush=True,
    )
    metrics = evaluate_pool_ceiling(searcher, queries, qrels, top_k=args.top_k)
    payload: Dict[str, Any] = {
        "protocol": {
            "dataset": "QASPER",
            "split": "validation",
            "dataset_revision": getattr(load_qasper, "dataset_revision", args.qasper_revision),
            "dataset_source": getattr(load_qasper, "source", None),
            "encoder": args.encoder,
            "chunk_policy": {"size": args.chunk_size, "overlap": args.chunk_overlap},
            "skip_rerank": True,
            "no_ltr": True,
            "hybrid_min_frozen_baseline": HYBRID_MIN_BASELINE,
            "ceiling_delta": CEILING_DELTA,
        },
        "metrics": metrics,
    }
    write_json(out / "pool_ceiling.json", payload)
    print(payload["metrics"], flush=True)
    print(f"[pool_ceiling] wrote {out / 'pool_ceiling.json'}", flush=True)


if __name__ == "__main__":
    main()
