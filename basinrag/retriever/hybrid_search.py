from __future__ import annotations

from collections import deque
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from ..core.ids import extract_code_identifiers, extract_dotted_paths, tokenize
from ..core.topology import BasinTopologyEngine
from ..indexer.bm25 import BM25Index, bm25_node_text
from .briefing import MIN_CONFIDENCE
from .diff_prf import DIFF_DEFAULT_K, diff_reformulate
from .fusion import (
    DEFAULT_HOP_MISSING,
    DOC_AGG_DEFAULT_ALPHA,
    LONGDOC_CANDIDATE_K_MIN,
    LONGDOC_CANDIDATE_K_MULT,
    LONGDOC_UNION_BM25_DOCS,
    apply_code_mention_prior,
    apply_hop_prior,
    diversify_by_document,
    index_is_flat,
    multi_signal_drf,
    rank_documents_first_chunk,
    ranked_ids,
    rescue_lexical_documents,
    resolve_allowed_node_ids,
    resolve_hybrid_alpha,
    unique_document_membership,
    weighted_rrf,
)
from .local_search import TopologicalLocalSearch, compute_hub_threshold


def union_bm25_hits(
    primary: Sequence[Tuple[str, float]],
    secondary: Sequence[Tuple[str, float]],
    k: int = 60,
) -> List[Tuple[str, float]]:
    """Fuse two BM25 passes by RRF; keep the first pass score when present."""
    scores: Dict[str, float] = {}
    raw: Dict[str, float] = {}
    for rank, (nid, score) in enumerate(primary):
        scores[nid] = scores.get(nid, 0.0) + 1.0 / (k + rank + 1)
        raw[nid] = float(score)
    for rank, (nid, score) in enumerate(secondary):
        scores[nid] = scores.get(nid, 0.0) + 1.0 / (k + rank + 1)
        raw.setdefault(nid, float(score))
    return [(nid, raw[nid]) for nid, _ in sorted(scores.items(), key=lambda item: item[1], reverse=True)]


class HybridSearch:
    """BM25 + topological FAISS fused with weighted RRF on node ids."""

    def __init__(self, engine: BasinTopologyEngine, local_search: TopologicalLocalSearch):
        self.engine = engine
        self.local_search = local_search
        self._bm25: Optional[BM25Index] = getattr(engine, "bm25", None)
        self._code_meta_cache: Optional[Tuple[int, str, bool]] = None

    def _has_code_metadata(self) -> bool:
        graph = getattr(self.engine, "graph", None)
        if graph is None:
            return False
        n = int(graph.number_of_nodes())
        build_id = str(getattr(self.engine, "build_id", "") or "")
        if self._code_meta_cache is not None and self._code_meta_cache[:2] == (n, build_id):
            return self._code_meta_cache[2]
        found = False
        for _, data in graph.nodes(data=True):
            meta = data.get("metadata") or {}
            if isinstance(meta, dict) and (meta.get("file_path") or meta.get("symbol")):
                found = True
                break
        self._code_meta_cache = (n, build_id, found)
        return found

    def _rebuild_bm25(self):
        if self._bm25 is None:
            return
        nodes = list(self.engine.graph.nodes(data=True))
        if not nodes:
            return
        ids = [n[0] for n in nodes]
        texts = [bm25_node_text(n[1]) for n in nodes]
        self._bm25.build(ids, texts)

    @staticmethod
    def resolve_candidate_k(
        top_k: int,
        candidate_k: Optional[int] = None,
        *,
        long_doc: bool = False,
    ) -> int:
        """Flat: max(50, top_k*5). Long-doc: max(200, top_k*10)."""
        if candidate_k is not None:
            return max(1, int(candidate_k))
        if long_doc:
            return max(LONGDOC_CANDIDATE_K_MIN, top_k * LONGDOC_CANDIDATE_K_MULT)
        return max(50, top_k * 5)

    def _expand_graph_candidates(
        self,
        seed_ids: Sequence[str],
        max_extra: int = 100,
        sequential_radius: int = 2,
    ) -> List[str]:
        """Pull new nodes (sequential / basin siblings / virtual-edge) before RRF."""
        if not seed_ids or max_extra <= 0:
            return []
        seeds = [nid for nid in seed_ids if nid in self.engine.graph]
        if not seeds:
            return []

        expanded: List[str] = []
        seen: Set[str] = set(seeds)
        seed_set = set(seeds)
        hub_threshold = compute_hub_threshold(self.engine.graph)
        max_branching = max(5, int(math.isqrt(max(1, self.engine.graph.number_of_nodes()))))

        def _add(nid: str) -> bool:
            if nid in seen or nid not in self.engine.graph:
                return False
            seen.add(nid)
            expanded.append(nid)
            return len(expanded) >= max_extra

        for seed in seeds:
            frontier = {seed}
            for _ in range(max(0, sequential_radius)):
                nxt: Set[str] = set()
                for nid in frontier:
                    if nid not in seed_set and self.engine.graph.degree(nid) >= hub_threshold:
                        continue
                    branched = 0
                    for nbr in self.local_search._neighbors_of_type(nid, "sequential"):
                        if _add(nbr):
                            return expanded
                        nxt.add(nbr)
                        branched += 1
                        if branched >= max_branching:
                            break
                frontier = nxt

        for seed in seeds:
            basin_id = self.engine.basin_id_of(seed)
            if not basin_id or basin_id not in self.engine.basins:
                continue
            for nid in self.engine.basins[basin_id].rho_tree.nodes:
                if _add(nid):
                    return expanded

        fringe_src = list(seeds) + list(expanded)
        for nid in fringe_src:
            if nid not in seed_set and self.engine.graph.degree(nid) >= hub_threshold:
                continue
            for edge_type in ("virtual-edge", "contains", "import", "calls"):
                branched = 0
                for nbr in self.local_search._neighbors_of_type(nid, edge_type):
                    if _add(nbr):
                        return expanded
                    branched += 1
                    if branched >= max_branching:
                        break

        return expanded

    def _lexical_expand_query(
        self,
        query: str,
        bm25_hits: Sequence[Tuple[str, float]],
        n_feedback: int = 3,
    ) -> str:
        expand = getattr(self._bm25, "expansion_terms", None)
        if not callable(expand) or not query or not bm25_hits:
            return query
        texts = []
        for nid, _ in bm25_hits[:n_feedback]:
            if nid not in self.engine.graph:
                continue
            texts.append(str(self.engine.graph.nodes[nid].get("text") or ""))
        terms = expand(query, texts)
        if not terms:
            return query
        return query + " " + " ".join(terms)

    def search_nodes(
        self,
        query: str,
        query_embedding: np.ndarray,
        top_k: int = 5,
        use_hop_prior: bool = False,
        use_multi_signal_drf: bool = False,
        use_confidence_gate: bool = False,
        candidate_k: Optional[int] = None,
        hop_missing: str = DEFAULT_HOP_MISSING,
        expand_graph: bool = False,
        expand_max_extra: int = 100,
        alpha: Optional[float] = None,
        use_topo_channel: bool = False,
        topo_channel_beta: float = 0.15,
        document_pool: bool = False,
        max_docs: Optional[int] = None,
        use_diff_prf: bool = False,
        diff_k: int = DIFF_DEFAULT_K,
        doc_agg_alpha: float = DOC_AGG_DEFAULT_ALPHA,
        filters: Optional[Mapping[str, Any]] = None,
        allowed_ids: Optional[Set[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Fuse BM25 + dense (+ optional topo) and rank nodes.

        Long-doc indexes aggregate to unique documents over the full RRF pool
        before rescue and the ``top_k`` cut. Flat indexes stay ``order[:top_k]``.
        ``document_pool=True`` returns that unique-document pool without rescue
        (ceiling study); ``max_docs`` truncates it.
        """
        if allowed_ids is None and filters is not None:
            allowed_ids = resolve_allowed_node_ids(self.engine, filters)
        if allowed_ids is not None and not allowed_ids:
            return []

        if self._bm25 is None or self._bm25.n == 0:
            hits = (
                self.local_search.dense_hits(query_embedding, top_k=top_k, allowed_ids=allowed_ids)
                if allowed_ids is not None
                else self.local_search.dense_hits(query_embedding, top_k=top_k)
            )
            if use_confidence_gate and (not hits or hits[0]["score"] < MIN_CONFIDENCE):
                return []
            for item in hits:
                dense_score = max(0.0, float(item.get("score", 0.0)))
                item["rank_score"] = float(item.get("score", 0.0))
                item["dense_score"] = dense_score
                item["confidence"] = dense_score
            return hits

        long_doc = not index_is_flat(self.engine)
        # Flat 1:1 graphs without structural edges (e.g. SciFact) must remain strictly
        # invariant to topology flags so negative controls cannot deviate artificially.
        if not long_doc and self.engine.graph.number_of_edges() == 0:
            use_topo_channel = False
            use_hop_prior = False
            use_multi_signal_drf = False
        # Topo channel is a no-op on flat corpora (SciFact control).
        if use_topo_channel and not long_doc:
            use_topo_channel = False
        has_code = self._has_code_metadata()
        term_weights: Optional[Dict[str, float]] = None
        if has_code:
            code_tokens: Set[str] = set()
            for code_item in extract_code_identifiers(query) + extract_dotted_paths(query):
                for tok in tokenize(code_item):
                    if len(tok) >= 2:
                        code_tokens.add(tok)
            if code_tokens:
                term_weights = {tok: 1.5 for tok in code_tokens}

        ck = self.resolve_candidate_k(top_k, candidate_k, long_doc=long_doc)
        bm25_kwargs: Dict[str, Any] = {}
        if term_weights is not None:
            bm25_kwargs["term_weights"] = term_weights
        if allowed_ids is not None:
            bm25_kwargs["allowed_doc_ids"] = allowed_ids
        bm25_hits = (
            self._bm25.score(query, top_k=ck, **bm25_kwargs)
            if bm25_kwargs
            else self._bm25.score(query, top_k=ck)
        )
        if long_doc:
            expanded_query = self._lexical_expand_query(query, bm25_hits)
            if expanded_query != query:
                sec_hits = (
                    self._bm25.score(expanded_query, top_k=ck, **bm25_kwargs)
                    if bm25_kwargs
                    else self._bm25.score(expanded_query, top_k=ck)
                )
                bm25_hits = union_bm25_hits(bm25_hits, sec_hits)
        bm25_ids = [nid for nid, _ in bm25_hits]
        semantic = (
            self.local_search.dense_hits(query_embedding, top_k=ck, allowed_ids=allowed_ids)
            if allowed_ids is not None
            else self.local_search.dense_hits(query_embedding, top_k=ck)
        )
        if use_diff_prf and len(semantic) >= 2 and getattr(self.engine, "graph", None) is not None:
            fb_embs = []
            for item in semantic[: max(2, int(diff_k))]:
                nid = item.get("id")
                if nid in self.engine.graph:
                    emb = self.engine.graph.nodes[nid].get("embedding")
                    if emb is not None:
                        fb_embs.append(emb)
            if len(fb_embs) >= 2:
                q_prime = diff_reformulate(query_embedding, fb_embs)
                if not np.allclose(q_prime, query_embedding, atol=1e-6):
                    semantic = (
                        self.local_search.dense_hits(q_prime, top_k=ck, allowed_ids=allowed_ids)
                        if allowed_ids is not None
                        else self.local_search.dense_hits(q_prime, top_k=ck)
                    )
        semantic_ids = [item["id"] for item in semantic]

        best_dense = semantic[0]["score"] if semantic else 0.0
        best_bm25 = bm25_hits[0][1] if bm25_hits else 0.0
        if use_confidence_gate and best_dense < MIN_CONFIDENCE and best_bm25 < 0.5:
            return []

        # Graph expansion adds nodes that BM25/dense missed (multi-evidence recall).
        seed_pool = list(dict.fromkeys(semantic_ids[:5] + bm25_ids[:5]))
        expanded_ids: List[str] = []
        if expand_graph:
            expanded_ids = self._expand_graph_candidates(
                seed_pool, max_extra=expand_max_extra, sequential_radius=2
            )
            if allowed_ids is not None:
                expanded_ids = [nid for nid in expanded_ids if nid in allowed_ids]

        all_candidate_ids = list(dict.fromkeys(bm25_ids + semantic_ids + expanded_ids))
        candidate_set = set(all_candidate_ids)
        # Expanded-only nodes get weak semantic ranks after the dense list for RRF.
        fused_semantic_ids = list(semantic_ids)
        for nid in expanded_ids:
            if nid not in semantic_ids and nid not in bm25_ids:
                fused_semantic_ids.append(nid)

        seeds = list(dict.fromkeys(semantic_ids[:3] + bm25_ids[:3]))
        seeds = [nid for nid in seeds if nid in candidate_set]
        if not seeds:
            seeds = all_candidate_ids[:3]

        hops: Dict[str, int] = {s: 0 for s in seeds}
        if use_hop_prior or use_multi_signal_drf:
            q_bfs = deque((s, 0) for s in seeds)
            while q_bfs:
                curr, d = q_bfs.popleft()
                if curr in self.engine.graph:
                    for nbr in self.engine.graph.neighbors(curr):
                        if nbr in candidate_set and nbr not in hops:
                            hops[nbr] = d + 1
                            q_bfs.append((nbr, d + 1))

        # Flat: BM25 votes only inside the dense/expanded pool (SciFact).
        # Long-doc: union BM25@10 unique papers into membership as well.
        bm25_allowlist = list(dict.fromkeys(list(semantic_ids) + list(expanded_ids)))
        if long_doc:
            bm25_allowlist = list(dict.fromkeys(
                bm25_allowlist
                + unique_document_membership(
                    self.engine, bm25_ids, LONGDOC_UNION_BM25_DOCS
                )
            ))

        topo_ids: Optional[List[str]] = None
        beta = 0.0
        if use_topo_channel:
            from .topo_features import TopoFeatureEncoder, rank_topo_ids

            dense_map = {item["id"]: max(0.0, float(item["score"])) for item in semantic}
            topo_scores = TopoFeatureEncoder().encode(
                self.engine,
                all_candidate_ids,
                seeds,
                dense_map,
                query_embedding=query_embedding,
            )
            topo_ids = rank_topo_ids(topo_scores)
            beta = float(topo_channel_beta)

        scores = weighted_rrf(
            bm25_ids,
            fused_semantic_ids,
            alpha=resolve_hybrid_alpha(self.engine, alpha),
            bm25_allowlist=bm25_allowlist,
            topo_ids=topo_ids,
            beta=beta,
        )
        if has_code:
            scores = apply_code_mention_prior(self.engine, query, scores)
        if use_hop_prior:
            scores = apply_hop_prior(scores, hops, enabled=True, missing=hop_missing)

        if use_multi_signal_drf:
            cohesion_map = {}
            for nid in all_candidate_ids:
                bid = self.engine.basin_id_of(nid)
                if bid and bid in self.engine.basins:
                    cohesion_map[nid] = self.engine.basins[bid].cohesion
            scores = multi_signal_drf(
                scores, hops, cohesion=cohesion_map, enabled=True
            )

        order = ranked_ids(scores, len(scores))
        if long_doc:
            if document_pool:
                # Ceiling study (`document_pool=True`) returns 1 representative per
                # unique document over the full RRF pool without rescue or top_k cut.
                if float(doc_agg_alpha) != DOC_AGG_DEFAULT_ALPHA:
                    order = rank_documents_first_chunk(
                        self.engine,
                        order,
                        scores,
                        max_docs=max_docs,
                        doc_agg_alpha=doc_agg_alpha,
                    )
                else:
                    order = rank_documents_first_chunk(
                        self.engine, order, scores, max_docs=max_docs
                    )
            else:
                # Production long-doc ranking orders unique documents first by aggregated
                # chunk score, then round-robins additional chunks when top_k
                # exceeds the number of distinct documents (including single-doc).
                if float(doc_agg_alpha) != DOC_AGG_DEFAULT_ALPHA:
                    diversified = diversify_by_document(
                        self.engine,
                        order,
                        scores,
                        max(top_k, len(order)),
                        doc_agg_alpha=doc_agg_alpha,
                    )
                else:
                    diversified = diversify_by_document(
                        self.engine, order, scores, max(top_k, len(order))
                    )
                order = rescue_lexical_documents(
                    self.engine, diversified, bm25_ids, semantic_ids, top_k
                )
        else:
            order = order[:top_k]

        dense_map = {item["id"]: max(0.0, float(item["score"])) for item in semantic}
        bm25_raw_map = {nid: max(0.0, float(score)) for nid, score in bm25_hits}
        max_bm25 = max(bm25_raw_map.values()) if bm25_raw_map else 1.0
        bm25_norm_map = {nid: score / (max_bm25 + 1e-6) for nid, score in bm25_raw_map.items()}

        results = []
        for nid in order:
            if nid not in self.engine.graph:
                continue
            data = self.engine.graph.nodes[nid]
            d_score = dense_map.get(nid, 0.0)
            b_score = bm25_norm_map.get(nid, 0.0)
            rank_score = float(scores.get(nid, 0.0))
            results.append({
                "id": nid,
                "text": data.get("text", ""),
                "hops": hops.get(nid, 0),
                "basin_id": data.get("basin_id", ""),
                "l1": data.get("l1", ""),
                "l2": data.get("l2", ""),
                # Keep the rank score separate from the raw dense-similarity
                # support signal used by the chat abstention heuristic.
                "score": rank_score,
                "rank_score": rank_score,
                "confidence": d_score,
                "dense_score": d_score,
                "bm25_score": b_score,
                "metadata": data.get("metadata") or {},
            })
        return results
