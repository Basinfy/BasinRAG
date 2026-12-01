"""Weighted RRF fused on node ids, with optional experimental signals.

Flat indexes (SciFact-style, one node per document) use α=0.15 and a dense
allowlist. Chunked long-doc indexes use α=0.40 and may union BM25@10 documents
into RRF membership; SciFact never does.
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

from ..core.ids import extract_code_identifiers, extract_dotted_paths

CODE_MENTION_PATH_PRIOR = 0.012
CODE_MENTION_SYMBOL_PRIOR = 0.004
DOC_AGG_DEFAULT_ALPHA = 0.50
DOC_AGG_TOP_M = 3

# Dense-led fusion: BM25 is a light lexical vote inside the dense pool.
HYBRID_ALPHA = 0.15
# Frozen production long-doc weight. Sweeping this on QASPER validation is not
# a GO cycle; see docs/EVAL.md (protocol REJECT).
LONGDOC_HYBRID_ALPHA = 0.40
LONGDOC_CANDIDATE_K_MIN = 200
LONGDOC_CANDIDATE_K_MULT = 10
LONGDOC_RESCUE_M = 2
LONGDOC_RESCUE_FROM = 80
LONGDOC_RESCUE_SLOT = 2
LONGDOC_UNION_BM25_DOCS = 10
RRF_K = 60
HOP_LAMBDA = 0.35
# Prefer neutral for production recall: unreachable lexical hits keep seed-tier weight.
DEFAULT_HOP_MISSING = "neutral"

# Multi-signal DRF weights (calibrated from BasinMind architecture)
W_BM25 = 0.40
W_HOPS = 0.20
W_COHESION = 0.15
W_CENTRALITY = 0.15
W_MEMORY = 0.10


def tanh_soft_brake(x: float) -> float:
    """Bounded strictly-monotone tanh normalizer mapping real scores into (0, 1).

    Because tanh is strictly increasing, applying this transform compresses
    scores into (0, 1) without altering relative rank order.
    """
    return 0.5 + 0.5 * math.tanh(x - 0.5)


def weighted_rrf(
    bm25_ids: Sequence[str],
    semantic_ids: Sequence[str],
    alpha: float = HYBRID_ALPHA,
    k: int = RRF_K,
    max_depth: int = 500,
    bm25_allowlist: Optional[Sequence[str]] = None,
    topo_ids: Optional[Sequence[str]] = None,
    beta: float = 0.0,
) -> Dict[str, float]:
    """Reciprocal Rank Fusion between BM25, semantic, and optional topo rankings.

    When ``bm25_allowlist`` is set, BM25 votes only for those ids. Lexical-only
    outsiders cannot enter the fused ranking; they were the SciFact drop vs dense.
    ``beta`` weights the optional topological channel (clamped so α+β < 1).
    """
    allowed = None if bm25_allowlist is None else set(bm25_allowlist)
    beta = max(0.0, min(0.3, float(beta or 0.0)))
    alpha = float(alpha)
    if alpha + beta >= 1.0:
        beta = max(0.0, 1.0 - alpha - 1e-6)
    dense_w = max(0.0, 1.0 - alpha - beta)
    scores: Dict[str, float] = {}
    for rank, nid in enumerate(bm25_ids[:max_depth]):
        if allowed is not None and nid not in allowed:
            continue
        scores[nid] = scores.get(nid, 0.0) + alpha / (k + rank + 1)
    for rank, nid in enumerate(semantic_ids[:max_depth]):
        scores[nid] = scores.get(nid, 0.0) + dense_w / (k + rank + 1)
    if topo_ids and beta > 0:
        for rank, nid in enumerate(list(topo_ids)[:max_depth]):
            scores[nid] = scores.get(nid, 0.0) + beta / (k + rank + 1)
    return scores


def index_is_flat(engine: Any) -> bool:
    """True when each document is a single node (SciFact / MTEB control).

    Uses the O(1) cached ``engine.is_flat()`` lookup on ``BasinTopologyEngine``
    when available, falling back to direct graph inspection for duck-typed
    engines. Every ``chunk_index`` must be 0 and basins ~1:1 with nodes.
    """
    cached_fn = getattr(engine, "is_flat", None)
    if callable(cached_fn):
        return bool(cached_fn())
    graph = getattr(engine, "graph", None)
    if graph is None:
        return True
    n = graph.number_of_nodes()
    if n == 0:
        return True
    n_basins = len(getattr(engine, "basins", None) or {})
    if n_basins < max(1, int(0.9 * n)):
        return False
    for _, data in graph.nodes(data=True):
        if int(data.get("chunk_index", 0) or 0) != 0:
            return False
    return True


def resolve_hybrid_alpha(engine: Any, alpha: Optional[float] = None) -> float:
    """Return the RRF α for this index. Explicit ``alpha`` wins over geometry."""
    if alpha is not None:
        return float(alpha)
    return HYBRID_ALPHA if index_is_flat(engine) else LONGDOC_HYBRID_ALPHA


def apply_hop_prior(
    scores: Dict[str, float],
    hops: Dict[str, int],
    lam: float = HOP_LAMBDA,
    enabled: bool = True,
    missing: str = DEFAULT_HOP_MISSING,
) -> Dict[str, float]:
    """Scale fused scores by hop distance.

    ``missing="penalty" treats nodes the BFS never reached as farther than
    any observed hop (gate SciFact control). ``missing="neutral" (default)
    awards unreachable nodes the same floor as hop-0 so isolated BM25/dense
    hits are not expelled from the top-k.
    """
    if not enabled:
        return dict(scores)
    max_known = max(hops.values(), default=0) if hops else 0
    missing_h = max_known + 1 if missing == "penalty" else 0
    out = {}
    for nid, s in scores.items():
        h = hops[nid] if nid in hops else missing_h
        # Floor at 0.7 so a BM25 hit at the end of a section is not erased.
        out[nid] = s * (0.7 + 0.3 * math.exp(-h * lam))
    return out


def multi_signal_drf(
    rrf_scores: Dict[str, float],
    hops: Dict[str, int],
    cohesion: Optional[Dict[str, float]] = None,
    centrality: Optional[Dict[str, float]] = None,
    memory: Optional[Dict[str, float]] = None,
    enabled: bool = False,
) -> Dict[str, float]:
    """Multi-Signal Deterministic Rank Fusion with bounded monotone tanh normalizer.

    Experimental weighted combination of normalized RRF and available topology
    signals, passed through ``tanh_soft_brake`` (a strictly monotone tanh
    compression into (0, 1) that preserves rank order). Unavailable signals are
    omitted and the remaining weights are renormalized. Not calibrated as a
    probability and disabled by default.
    """
    if not enabled:
        return dict(rrf_scores)
    cohesion = cohesion or {}
    centrality = centrality or {}
    memory = memory or {}
    out = {}
    max_base = max(rrf_scores.values(), default=1.0) or 1.0
    for nid, base_score in rrf_scores.items():
        norm_base = base_score / max_base
        weighted = [(W_BM25, norm_base)]
        if nid in hops:
            weighted.append((W_HOPS, math.exp(-HOP_LAMBDA * max(0, hops[nid]))))
        if nid in cohesion:
            weighted.append((W_COHESION, cohesion[nid]))
        if nid in centrality:
            weighted.append((W_CENTRALITY, centrality[nid]))
        if nid in memory:
            weighted.append((W_MEMORY, memory[nid]))
        weight_sum = sum(weight for weight, _ in weighted)
        raw = sum(weight * signal for weight, signal in weighted) / weight_sum
        out[nid] = tanh_soft_brake(raw)
    return out


def ranked_ids(scores: Dict[str, float], top_k: int) -> List[str]:
    """Return top_k node IDs sorted by descending score."""
    return [nid for nid, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]]


def unique_document_membership(
    engine: Any,
    node_ids: Sequence[str],
    max_docs: int = LONGDOC_UNION_BM25_DOCS,
) -> List[str]:
    """First node of each of the first ``max_docs`` unique documents.

    Long-doc RRF membership may include these BM25@10 papers. Flat indexes
    must not call this into the allowlist.
    """
    if max_docs <= 0:
        return []
    seen: set[str] = set()
    out: List[str] = []
    for nid in node_ids:
        doc = node_document_id(engine, nid)
        if not doc or doc in seen:
            continue
        seen.add(doc)
        out.append(str(nid))
        if len(out) >= max_docs:
            break
    return out


def node_document_id(engine: Any, nid: str) -> str:
    graph = getattr(engine, "graph", None)
    if graph is None or nid not in graph:
        return str(nid)
    data = graph.nodes[nid]
    meta = data.get("metadata") or {}
    return str(meta.get("doc_id") or data.get("source") or nid)


def aggregate_document_scores(
    by_doc: Mapping[str, Sequence[str]],
    scores: Mapping[str, float],
    *,
    alpha: float = DOC_AGG_DEFAULT_ALPHA,
    top_m: int = DOC_AGG_TOP_M,
) -> Dict[str, float]:
    """Score each document via monotone hybrid max + zero-padded top-m mean."""
    a = max(0.0, min(1.0, float(alpha)))
    m = max(1, int(top_m))
    out: Dict[str, float] = {}
    for doc, nids in by_doc.items():
        vals = sorted((max(0.0, float(scores.get(nid, 0.0))) for nid in nids), reverse=True)
        if not vals:
            out[doc] = 0.0
        elif a >= 1.0 or m == 1:
            out[doc] = vals[0]
        else:
            out[doc] = a * vals[0] + (1.0 - a) * (sum(vals[:m]) / m)
    return out


def resolve_allowed_node_ids(
    engine: Any,
    filters: Optional[Mapping[str, Any]],
) -> Optional[Set[str]]:
    """Resolve graph node IDs matching all metadata filter clauses (AND semantics)."""
    if not filters:
        return None
    graph = getattr(engine, "graph", None)
    if graph is None:
        return set()

    normalized_clauses: List[tuple[str, Set[str]]] = []
    for raw_key, raw_val in filters.items():
        key = str(raw_key or "").strip()
        if not key:
            continue
        if isinstance(raw_val, (list, tuple, set, frozenset)):
            vals = {str(v).strip() for v in raw_val if str(v).strip()}
        elif raw_val is not None:
            single = str(raw_val).strip()
            vals = {single} if single else set()
        else:
            vals = set()
        if not vals:
            return set()
        if key in ("source", "file_path"):
            vals = vals | {v.replace("\\", "/") for v in vals}
        normalized_clauses.append((key, vals))

    if not normalized_clauses:
        return None

    allowed: Set[str] = set()
    for nid, data in graph.nodes(data=True):
        meta = data.get("metadata") or {}
        ok = True
        for key, expected in normalized_clauses:
            if key == "doc_id":
                candidate = node_document_id(engine, nid)
            elif key == "source":
                candidate = str(data.get("source") or "").replace("\\", "/")
            elif isinstance(meta, Mapping):
                val = meta.get(key)
                candidate = "" if val is None else str(val)
                if key == "file_path":
                    candidate = candidate.replace("\\", "/")
            else:
                candidate = ""
            if candidate not in expected:
                ok = False
                break
        if ok:
            allowed.add(str(nid))
    return allowed


def rank_documents_first_chunk(
    engine: Any,
    order: Sequence[str],
    scores: Dict[str, float],
    max_docs: Optional[int] = None,
    *,
    doc_agg_alpha: float = DOC_AGG_DEFAULT_ALPHA,
    doc_agg_top_m: int = DOC_AGG_TOP_M,
) -> List[str]:
    """One representative node per document, ranked by multi-chunk doc aggregation.

    Combines max chunk score with top-m mean via ``doc_agg_alpha`` (default 0.50;
    pass ``1.0`` for legacy max-chunk behavior). Walks the full RRF node ``order``
    and does not cut at ``top_k``; flat 1:1 indexes return ``order`` unchanged aside
    from ``max_docs``.
    """
    if not order:
        return []
    by_doc: Dict[str, List[str]] = defaultdict(list)
    for nid in order:
        by_doc[node_document_id(engine, nid)].append(nid)
    if len(by_doc) == len(order) and max_docs is None:
        return list(order)
    doc_score = aggregate_document_scores(
        by_doc,
        scores,
        alpha=doc_agg_alpha,
        top_m=doc_agg_top_m,
    )
    docs_ranked = sorted(doc_score, key=lambda doc: (-doc_score[doc], str(doc)))
    out: List[str] = []
    for doc in docs_ranked:
        out.append(by_doc[doc][0])
        if max_docs is not None and len(out) >= int(max_docs):
            break
    return out


def diversify_by_document(
    engine: Any,
    order: Sequence[str],
    scores: Dict[str, float],
    top_k: int,
    *,
    doc_agg_alpha: float = DOC_AGG_DEFAULT_ALPHA,
    doc_agg_top_m: int = DOC_AGG_TOP_M,
) -> List[str]:
    """Rank documents by aggregated multi-chunk score, then round-robin chunks.

    Uses ``aggregate_document_scores`` (default ``doc_agg_alpha=0.50``, pass ``1.0``
    for legacy max-chunk scoring) so documents with multiple corroborating chunks
    beat isolated false positives. Flat one-node corpora are invariant.
    """
    if top_k <= 0 or not order:
        return []
    by_doc: Dict[str, List[str]] = defaultdict(list)
    for nid in order:
        by_doc[node_document_id(engine, nid)].append(nid)
    doc_score = aggregate_document_scores(
        by_doc,
        scores,
        alpha=doc_agg_alpha,
        top_m=doc_agg_top_m,
    )
    docs_ranked = sorted(doc_score, key=lambda doc: (-doc_score[doc], str(doc)))
    queues = {doc: deque(by_doc[doc]) for doc in docs_ranked}
    out: List[str] = []
    while len(out) < top_k:
        progressed = False
        for doc in docs_ranked:
            if queues[doc]:
                out.append(queues[doc].popleft())
                progressed = True
                if len(out) >= top_k:
                    break
        if not progressed:
            break
    return out


def rescue_lexical_documents(
    engine: Any,
    order: Sequence[str],
    bm25_ids: Sequence[str],
    dense_ids: Sequence[str],
    top_k: int,
    m: int = LONGDOC_RESCUE_M,
    head: int = LONGDOC_RESCUE_FROM,
    slot: int = LONGDOC_RESCUE_SLOT,
) -> List[str]:
    """Splice up to ``m`` BM25-only documents into the ranked list.

    Allowlist still blocks lexical-only ids from RRF. On long-doc corpora the
    stronger BM25 arm would otherwise never reach nDCG@10. Flat indexes must
    not call this. Extras replace the tail so ``top_k`` is unchanged.
    """
    if top_k <= 0 or m <= 0:
        return list(order[:top_k])
    dense = set(dense_ids)
    displayed = list(order[:top_k])
    # Only the displayed unique-doc prefix is "already ranked". Papers that sit
    # deeper in the aggregated pool (or outside RRF) can still be spliced.
    seen_docs = {node_document_id(engine, nid) for nid in displayed}
    extra: List[str] = []
    for nid in bm25_ids[:head]:
        if nid in dense:
            continue
        doc = node_document_id(engine, nid)
        if not doc or doc in seen_docs:
            continue
        extra.append(nid)
        seen_docs.add(doc)
        if len(extra) >= m:
            break
    if not extra:
        return displayed
    extra_set = set(extra)
    kept = [nid for nid in displayed if nid not in extra_set]
    insert_at = min(max(slot, 0), max(0, top_k - len(extra)))
    return (kept[:insert_at] + extra + kept[insert_at:])[:top_k]


def _symbol_short_tail(symbol: str) -> str:
    if not symbol:
        return ""
    base = symbol.split("#part", 1)[0]
    return base.split("::")[-1].split(".")[-1].strip()


def apply_code_mention_prior(
    engine: Any,
    query: str,
    scores: Dict[str, float],
) -> Dict[str, float]:
    """Deterministic Rivet-style prior for explicit path/symbol mentions in code corpora.

    Strictly a no-op for nodes without ``file_path`` or ``symbol`` metadata so
    flat SciFact and QASPER benchmarks remain mathematically invariant.
    """
    if not scores or not query:
        return dict(scores)
    graph = getattr(engine, "graph", None)
    if graph is None:
        return dict(scores)

    code_ids = extract_code_identifiers(query)
    dotted_paths = extract_dotted_paths(query)
    if not code_ids and not dotted_paths:
        return dict(scores)

    path_needles: Set[str] = {p.lower().strip("/") for p in dotted_paths if len(p) >= 3}
    for cid in code_ids:
        low = cid.lower().strip("/")
        if "/" in low or low.endswith((".py", ".ts", ".js", ".go", ".rs", ".java", ".c", ".h", ".cpp")):
            path_needles.add(low)

    exact_syms: Set[str] = {c for c in code_ids if len(c) >= 3}
    lower_syms: Set[str] = {c.lower() for c in code_ids if len(c) >= 4}

    nodes_map = getattr(graph, "nodes", graph)
    out = dict(scores)
    for nid, base_score in scores.items():
        if nid not in nodes_map:
            continue
        node_entry = nodes_map[nid]
        meta = (node_entry.get("metadata") if isinstance(node_entry, Mapping) else {}) or {}
        if not isinstance(meta, Mapping):
            continue
        raw_fp = str(meta.get("file_path") or "").strip()
        raw_sym = str(meta.get("symbol") or "").strip()
        if not raw_fp and not raw_sym:
            continue

        boost = 0.0
        if raw_fp and path_needles:
            fp_low = raw_fp.replace("\\", "/").lower()
            fp_stem = fp_low.rsplit(".", 1)[0]
            for needle in path_needles:
                if (
                    fp_low == needle
                    or fp_low.endswith(f"/{needle}")
                    or fp_stem == needle
                    or fp_stem.endswith(f"/{needle}")
                ):
                    boost += CODE_MENTION_PATH_PRIOR
                    break

        if raw_sym and exact_syms:
            tail = _symbol_short_tail(raw_sym)
            if tail and (tail in exact_syms or (len(tail) >= 4 and tail.lower() in lower_syms)):
                boost += CODE_MENTION_SYMBOL_PRIOR

        if boost > 0.0:
            out[nid] = float(base_score) + boost
    return out
