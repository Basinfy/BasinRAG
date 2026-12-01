"""Fase 0 scientific gate: one harness, frozen protocol, pre-registered decision."""
from __future__ import annotations

import json
import math
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .metrics import ndcg_at_k, mrr_at_k, hit_rate_at_k
from ..retriever.fusion import DOC_AGG_DEFAULT_ALPHA, index_is_flat
from ..retriever.hybrid_search import HybridSearch
from ..retriever.prompts import QUERY_PROMPT as _SHARED_QUERY_PROMPT

SYSTEMS = (
    "encoder_pure",
    "bm25_pure",
    "hybrid_min",
    "hybrid_min_rerank",
    "hybrid_min_topo",
    "hybrid_min_topo_rrf",
    "basinrag_full",
)

SCIFACT_DELTA_MAX = 0.005
LONGDOC_TOPO_GAIN_MIN = 0.01
LONGDOC_ENCODER_SLACK = 0.01
MIN_MEDIAN_BASIN = 3.0
MAX_SINGLETON_FRAC = 0.40
DEFAULT_FULL_POOL_CE_SIZE = 50

QUERY_PROMPT = _SHARED_QUERY_PROMPT


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile in [0, 1] over a pre-sorted sequence."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, float(q))) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def latency_quantiles_ms(samples_ms: Sequence[float]) -> Dict[str, float]:
    """Return mean, p50, p95, and max latency in milliseconds."""
    cleaned = sorted(float(x) for x in samples_ms)
    if not cleaned:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    return {
        "mean_ms": sum(cleaned) / len(cleaned),
        "p50_ms": _percentile(cleaned, 0.50),
        "p95_ms": _percentile(cleaned, 0.95),
        "max_ms": cleaned[-1],
    }


def summarize_e2e_latency(
    encode_ms: Sequence[float],
    search_ms: Sequence[float],
) -> Dict[str, Any]:
    """Summarize end-to-end query latency including query encoding and search.

    Always computes ``total_e2e_ms`` = ``encode_ms + search_ms`` per query along
    with ``p50_ms`` and ``p95_ms`` quantiles so benchmark reports never omit
    query-encoding cost.
    """
    enc = [float(x) for x in encode_ms]
    srch = [float(x) for x in search_ms]
    if len(enc) != len(srch):
        raise ValueError(
            f"encode_ms ({len(enc)}) and search_ms ({len(srch)}) must have equal length"
        )
    if not enc:
        return {
            "n_queries": 0,
            "encode_ms": 0.0,
            "search_ms": 0.0,
            "total_e2e_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "encode_p50_ms": 0.0,
            "encode_p95_ms": 0.0,
            "search_p50_ms": 0.0,
            "search_p95_ms": 0.0,
        }
    totals = [e + s for e, s in zip(enc, srch)]
    enc_q = latency_quantiles_ms(enc)
    srch_q = latency_quantiles_ms(srch)
    tot_q = latency_quantiles_ms(totals)
    return {
        "n_queries": len(enc),
        "encode_ms": enc_q["mean_ms"],
        "search_ms": srch_q["mean_ms"],
        "total_e2e_ms": tot_q["mean_ms"],
        "p50_ms": tot_q["p50_ms"],
        "p95_ms": tot_q["p95_ms"],
        "encode_p50_ms": enc_q["p50_ms"],
        "encode_p95_ms": enc_q["p95_ms"],
        "search_p50_ms": srch_q["p50_ms"],
        "search_p95_ms": srch_q["p95_ms"],
    }


def recall_at_k(retrieved: Sequence[str], relevant: Set[str], k: int = 10) -> float:
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def aggregate_metrics(
    qrels: Dict[str, Set[str]],
    results: Dict[str, List[str]],
    k: int = 10,
) -> Dict[str, float]:
    qids = [qid for qid, rel in qrels.items() if rel]
    if not qids:
        return {"ndcg@10": 0.0, "mrr@10": 0.0, "recall@10": 0.0, "hit@10": 0.0, "n_queries": 0}
    ndcg = mrr = rec = hit = 0.0
    for qid in qids:
        ranked = results.get(qid, [])
        rel = qrels[qid]
        ndcg += ndcg_at_k(ranked, rel, k)
        mrr += mrr_at_k(ranked, rel, k)
        rec += recall_at_k(ranked, rel, k)
        hit += hit_rate_at_k(ranked, rel, k)
    n = len(qids)
    return {
        "ndcg@10": ndcg / n,
        "mrr@10": mrr / n,
        "recall@10": rec / n,
        "hit@10": hit / n,
        "n_queries": n,
    }


def node_doc_id(engine, nid: str) -> str:
    data = engine.graph.nodes[nid]
    meta = data.get("metadata") or {}
    return str(meta.get("doc_id") or data.get("source") or nid)


def collapse_to_docs(engine, hits: Sequence[Dict[str, Any]], top_k: int) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for hit in hits:
        doc_id = node_doc_id(engine, hit["id"])
        if not doc_id or doc_id in seen:
            continue
        seen.add(doc_id)
        out.append(doc_id)
        if len(out) >= top_k:
            break
    return out


def basin_diagnostics(engine) -> Dict[str, Any]:
    sizes = [b.rho_tree.number_of_nodes() for b in engine.basins.values()] if engine.basins else []
    hops: List[int] = []
    for nid, data in engine.graph.nodes(data=True):
        hops.append(int(data.get("hops", 0)))
    sources = {data.get("source") for _, data in engine.graph.nodes(data=True)}
    singleton = sum(1 for s in sizes if s <= 1)
    n_basins = len(sizes)
    return {
        "n_nodes": engine.graph.number_of_nodes(),
        "n_basins": n_basins,
        "n_sources": len(sources),
        "median_members": float(statistics.median(sizes)) if sizes else 0.0,
        "mean_members": float(statistics.mean(sizes)) if sizes else 0.0,
        "max_members": int(max(sizes) if sizes else 0),
        "singleton_frac": (singleton / n_basins) if n_basins else 1.0,
        "mean_hops": float(statistics.mean(hops)) if hops else 0.0,
        "size_histogram": dict(Counter(sizes)),
        "gate_geometry_ok": bool(
            sizes
            and statistics.median(sizes) >= MIN_MEDIAN_BASIN
            and (singleton / n_basins) < MAX_SINGLETON_FRAC
        ),
    }


def decide(
    scifact: Dict[str, Dict[str, float]],
    longdoc: Optional[Dict[str, Dict[str, float]]],
    longdoc_basins: Optional[Dict[str, Any]],
    *,
    scifact_complete: bool = False,
    qasper_complete: bool = False,
    scifact_provenance: Optional[Dict[str, Any]] = None,
    qasper_provenance: Optional[Dict[str, Any]] = None,
    invalid_reasons: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Pre-registered kill switch. Do not edit thresholds after seeing numbers."""
    warnings: List[str] = []
    if invalid_reasons:
        return {
            "DECISION": "GATE_INVALID",
            "reason": "; ".join(invalid_reasons),
            "warnings": warnings,
        }
    if not scifact_complete:
        return {"DECISION": "GATE_INVALID", "reason": "full SciFact control is required", "warnings": warnings}
    if not qasper_complete:
        return {"DECISION": "GATE_INVALID", "reason": "complete QASPER validation is required", "warnings": warnings}
    if not _provenance_valid(scifact_provenance, dataset="SciFact", split="test"):
        return {"DECISION": "GATE_INVALID", "reason": "SciFact provenance is missing, sampled, or incompatible", "warnings": warnings}
    if not _provenance_valid(qasper_provenance, dataset="QASPER", split="validation"):
        return {"DECISION": "GATE_INVALID", "reason": "QASPER provenance is missing, sampled, or incompatible", "warnings": warnings}
    assert scifact_provenance is not None and qasper_provenance is not None
    if _shared_provenance(scifact_provenance) != _shared_provenance(qasper_provenance):
        return {"DECISION": "GATE_INVALID", "reason": "SciFact and QASPER protocol provenance differs", "warnings": warnings}

    scifact_hybrid = _ndcg(scifact, "hybrid_min")
    scifact_topo = _ndcg(scifact, "hybrid_min_topo")
    scifact_topo_rrf = _ndcg(scifact, "hybrid_min_topo_rrf")
    scifact_delta = None
    if scifact_hybrid is None or scifact_topo is None:
        return {"DECISION": "GATE_INVALID", "reason": "SciFact control systems are missing", "warnings": warnings}
    scifact_delta = abs(scifact_topo - scifact_hybrid)
    if scifact_delta >= SCIFACT_DELTA_MAX:
        return {
            "DECISION": "GATE_INVALID",
            "reason": f"SciFact control deviation {scifact_delta:.4f} exceeds < {SCIFACT_DELTA_MAX:.3f}",
            "scifact_delta_ndcg@10": scifact_delta,
            "warnings": warnings,
        }
    if scifact_topo_rrf is not None:
        rrf_delta = abs(scifact_topo_rrf - scifact_hybrid)
        if rrf_delta >= SCIFACT_DELTA_MAX:
            return {
                "DECISION": "GATE_INVALID",
                "reason": (
                    f"SciFact hybrid_min_topo_rrf deviation {rrf_delta:.4f} "
                    f"exceeds < {SCIFACT_DELTA_MAX:.3f}"
                ),
                "scifact_delta_ndcg@10": scifact_delta,
                "scifact_topo_rrf_delta_ndcg@10": rrf_delta,
                "warnings": warnings,
            }

    if not longdoc or not longdoc_basins:
        return {
            "DECISION": "GATE_INVALID",
            "reason": "long-doc corpus missing; gate did not run",
            "scifact_delta_ndcg@10": scifact_delta,
            "warnings": warnings,
        }

    if not longdoc_basins.get("gate_geometry_ok"):
        return {
            "DECISION": "GATE_INVALID",
            "reason": (
                f"median members/basin={longdoc_basins.get('median_members')} "
                f"(need >={MIN_MEDIAN_BASIN}) singleton_frac="
                f"{longdoc_basins.get('singleton_frac')}"
            ),
            "scifact_delta_ndcg@10": scifact_delta,
            "warnings": warnings,
        }

    long_hybrid = _ndcg(longdoc, "hybrid_min")
    long_topo = _ndcg(longdoc, "hybrid_min_topo")
    long_topo_rrf = _ndcg(longdoc, "hybrid_min_topo_rrf")
    long_encoder = _ndcg(longdoc, "encoder_pure")
    if long_hybrid is None or long_topo is None or long_encoder is None:
        return {
            "DECISION": "GATE_INVALID",
            "reason": "long-doc ablation incomplete (need encoder_pure, hybrid_min, hybrid_min_topo)",
            "scifact_delta_ndcg@10": scifact_delta,
            "warnings": warnings,
        }

    topo_gain = long_topo - long_hybrid
    if long_topo_rrf is not None:
        topo_gain = max(topo_gain, long_topo_rrf - long_hybrid)
    candidates: List[float] = []
    for name in ("hybrid_min_topo", "hybrid_min_topo_rrf", "basinrag_full"):
        candidate = _ndcg(longdoc, name)
        if candidate is not None:
            candidates.append(candidate)
    best_basin = max(candidates) if candidates else long_topo
    continue_b = topo_gain >= LONGDOC_TOPO_GAIN_MIN and best_basin >= (long_encoder - LONGDOC_ENCODER_SLACK)
    return {
        "DECISION": "CONTINUE_B" if continue_b else "CONVERT_C",
        "reason": (
            f"longdoc topo-hybrid={topo_gain:+.4f} (need >={LONGDOC_TOPO_GAIN_MIN}), "
            f"best_basin={best_basin:.4f} vs encoder={long_encoder:.4f} "
            f"(slack {LONGDOC_ENCODER_SLACK})"
        ),
        "scifact_delta_ndcg@10": scifact_delta,
        "longdoc_topo_gain_ndcg@10": topo_gain,
        "longdoc_best_basin_ndcg@10": best_basin,
        "longdoc_encoder_ndcg@10": long_encoder,
        "longdoc_topo_rrf_ndcg@10": long_topo_rrf,
        "warnings": warnings,
    }


def _provenance_valid(provenance: Optional[Dict[str, Any]], *, dataset: str, split: str) -> bool:
    if not isinstance(provenance, dict):
        return False
    dataset_revision = str(provenance.get("dataset_revision") or "").lower()
    try:
        n_queries = int(provenance.get("n_queries", 0))
        n_qrels = int(provenance.get("n_qrels", 0))
    except (TypeError, ValueError, OverflowError):
        return False
    return (
        provenance.get("dataset") == dataset
        and provenance.get("split") == split
        and provenance.get("complete") is True
        and provenance.get("sampled") is False
        and bool(provenance.get("encoder"))
        and provenance.get("encoder_revision") not in (None, "", "unresolved", "unknown")
        and len(dataset_revision) in (40, 64)
        and all(char in "0123456789abcdef" for char in dataset_revision)
        and bool(provenance.get("chunk_policy"))
        and bool(provenance.get("protocol_version"))
        and n_queries > 0
        and n_qrels > 0
    )


def _shared_provenance(provenance: Dict[str, Any]) -> tuple:
    return (
        provenance.get("encoder"), provenance.get("encoder_revision"),
        provenance.get("reranker"), provenance.get("reranker_revision"),
        provenance.get("query_prompt"),
        provenance.get("protocol_version"),
    )


def _ndcg(block: Dict[str, Dict[str, float]], system: str) -> Optional[float]:
    row = block.get(system)
    if not row or row.get("skipped"):
        return None
    val = row.get("ndcg@10")
    if val is None:
        return None
    return float(val)


class GateSearcher:
    def __init__(
        self,
        rag,
        reranker=None,
        query_prompt: str = QUERY_PROMPT,
        *,
        use_diff_prf: bool = False,
        doc_agg_alpha: float = DOC_AGG_DEFAULT_ALPHA,
        ce_pool_size: Optional[int] = None,
    ):
        rag._ensure_retriever(search_type="hybrid", top_k=50)
        self.rag = rag
        self.engine = rag.engine
        self.hybrid = rag.retriever._hybrid
        self.local = rag.retriever._local
        self.encoder = rag.ingestor.encoder
        self.bm25 = rag.engine.bm25
        self.reranker = reranker
        self.query_prompt = query_prompt
        self.use_diff_prf = bool(use_diff_prf)
        self.doc_agg_alpha = float(doc_agg_alpha)
        if ce_pool_size is not None and int(ce_pool_size) <= 0:
            raise ValueError("ce_pool_size must be a positive integer")
        self.ce_pool_size: Optional[int] = int(ce_pool_size) if ce_pool_size is not None else None
        self._q_cache: Dict[str, Any] = {}
        self._encode_ms_cache: Dict[str, float] = {}

    def encode(self, query: str):
        key = query
        if key not in self._q_cache:
            t0 = time.perf_counter()
            text = f"{self.query_prompt}{query}" if self.query_prompt else query
            emb = self.encoder.encode(text)
            import numpy as np
            emb = np.asarray(emb, dtype=np.float32)
            n = float((emb ** 2).sum()) ** 0.5
            if n > 0:
                emb = emb / n
            self._encode_ms_cache[key] = (time.perf_counter() - t0) * 1000.0
            self._q_cache[key] = emb
        return self._q_cache[key]

    def encode_latency_ms(self, query: str) -> float:
        """Return measured query-encoding time in ms (encoding first if uncached)."""
        if query not in self._encode_ms_cache:
            self.encode(query)
        return float(self._encode_ms_cache.get(query, 0.0))

    def _run_search(
        self,
        query: str,
        system: str,
        top_k: int,
        emb: Any,
    ) -> List[str]:
        use_hop = system in ("hybrid_min_topo", "basinrag_full")
        use_topo_rrf = system == "hybrid_min_topo_rrf"
        use_rerank = system in ("hybrid_min_rerank", "basinrag_full")
        long_doc = not index_is_flat(self.engine)
        candidate_k = HybridSearch.resolve_candidate_k(top_k, long_doc=long_doc)
        full_pool_ce = (
            use_rerank
            and self.reranker is not None
            and long_doc
            and self.ce_pool_size is not None
        )
        ce_pool_k = max(top_k, self.ce_pool_size) if (full_pool_ce and self.ce_pool_size is not None) else None

        if system == "encoder_pure":
            hits = self.local.dense_hits(emb, top_k=candidate_k)
        elif system == "bm25_pure":
            hits = []
            if self.bm25 is not None:
                for nid, score in self.bm25.score(query, top_k=candidate_k):
                    if nid in self.engine.graph:
                        hits.append({
                            "id": nid,
                            "text": self.engine.graph.nodes[nid].get("text", ""),
                            "score": float(score),
                        })
        else:
            # Gate protocol: hop missing=penalty; no graph expand (avoids kNN leakage on flat SciFact).
            effective_candidate_k = (
                max(candidate_k, HybridSearch.resolve_candidate_k(ce_pool_k, long_doc=True))
                if ce_pool_k is not None
                else candidate_k
            )
            search_kwargs: Dict[str, Any] = {
                "top_k": top_k,
                "candidate_k": effective_candidate_k,
                "use_hop_prior": use_hop,
                "use_confidence_gate": False,
                "hop_missing": "penalty",
                "expand_graph": False,
                "use_topo_channel": use_topo_rrf,
                "topo_channel_beta": 0.15,
            }
            if ce_pool_k is not None:
                # Full-pool CE reranks the unique-document RRF pool (up to ce_pool_size,
                # e.g. 50) instead of truncating to ~10 child leaves first.
                search_kwargs["document_pool"] = True
                search_kwargs["max_docs"] = ce_pool_k
            if self.use_diff_prf:
                search_kwargs["use_diff_prf"] = True
            if self.doc_agg_alpha != DOC_AGG_DEFAULT_ALPHA:
                search_kwargs["doc_agg_alpha"] = self.doc_agg_alpha
            hits = self.hybrid.search_nodes(
                query,
                emb,
                **search_kwargs,
            )

        if use_rerank and self.reranker and hits and long_doc:
            if ce_pool_k is not None:
                hits = self._rerank(
                    query,
                    hits,
                    top_k=min(len(hits), max(ce_pool_k, top_k)),
                    pool_size=ce_pool_k,
                )
            else:
                hits = self._rerank(query, hits, top_k=min(len(hits), max(25, top_k)))
        return collapse_to_docs(self.engine, hits, top_k)

    def search(self, query: str, system: str, top_k: int = 10) -> List[str]:
        if system not in SYSTEMS:
            raise ValueError(f"unknown system {system}")
        emb = None if system == "bm25_pure" else self.encode(query)
        return self._run_search(query, system, top_k, emb)

    def search_with_timing(
        self,
        query: str,
        system: str,
        top_k: int = 10,
    ) -> Tuple[List[str], Dict[str, float]]:
        """Run ``search`` and return per-query encode, search, and total E2E latency (ms)."""
        if system not in SYSTEMS:
            raise ValueError(f"unknown system {system}")
        if system == "bm25_pure":
            emb = None
            encode_ms = 0.0
        else:
            emb = self.encode(query)
            encode_ms = float(self._encode_ms_cache.get(query, 0.0))
        t0 = time.perf_counter()
        docs = self._run_search(query, system, top_k, emb)
        search_ms = (time.perf_counter() - t0) * 1000.0
        return docs, {
            "encode_ms": encode_ms,
            "search_ms": search_ms,
            "total_e2e_ms": encode_ms + search_ms,
        }

    def _rerank(
        self,
        query: str,
        hits: List[Dict[str, Any]],
        top_k: int,
        *,
        pool_size: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        limit = max(int(pool_size), top_k) if pool_size is not None else max(25, top_k)
        rerank_count = min(len(hits), limit)
        head = hits[:rerank_count]
        tail = hits[rerank_count:]
        passages = [h.get("text") or self.engine.graph.nodes[h["id"]].get("text", "") for h in head]
        scores = self.reranker.predict_scores(query, passages)
        ranked = sorted(zip(head, scores), key=lambda x: (-float(x[1]), str(x[0].get("id", ""))))
        if ranked:
            floor = float(ranked[-1][1])
            tail_rows = [
                (hit, floor - (index + 1) * 1e-6)
                for index, hit in enumerate(tail)
            ]
        else:
            tail_rows = []
        return [hit for hit, _ in (ranked + tail_rows)[:top_k]]


def evaluate_system(
    searcher: GateSearcher,
    queries: Dict[str, str],
    qrels: Dict[str, Set[str]],
    system: str,
    top_k: int = 10,
    *,
    include_latency: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, List[str]]]:
    results: Dict[str, List[str]] = {}
    usable = {qid: qrels[qid] for qid in queries if qid in qrels and qrels[qid]}
    total = len(usable)
    encode_samples: List[float] = []
    search_samples: List[float] = []
    for i, qid in enumerate(usable, 1):
        if i == 1 or i == total or i % 50 == 0:
            print(f"  [{system}] {i}/{total}", flush=True)
        if include_latency and hasattr(searcher, "search_with_timing"):
            docs, timing = searcher.search_with_timing(queries[qid], system, top_k=top_k)
            results[qid] = docs
            encode_samples.append(timing["encode_ms"])
            search_samples.append(timing["search_ms"])
        elif include_latency:
            t0 = time.perf_counter()
            results[qid] = searcher.search(queries[qid], system, top_k=top_k)
            encode_samples.append(0.0)
            search_samples.append((time.perf_counter() - t0) * 1000.0)
        else:
            results[qid] = searcher.search(queries[qid], system, top_k=top_k)
    metrics: Dict[str, Any] = dict(aggregate_metrics(usable, results, k=top_k))
    if include_latency:
        metrics["latency"] = summarize_e2e_latency(encode_samples, search_samples)
    return metrics, results


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def join_title_text(title: str, body: str) -> str:
    t = (title or "").strip()
    x = (body or "").strip()
    if t and x:
        return f"{t} {x}"
    return t or x
