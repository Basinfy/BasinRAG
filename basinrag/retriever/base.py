from collections import deque
import threading
from typing import Any, ClassVar, List, Mapping, Optional
import numpy as np
from pydantic import ConfigDict
from ..contracts import SearchType
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document

from .local_search import TopologicalLocalSearch
from .global_search import TopologicalGlobalSearch
from .hybrid_search import HybridSearch
from .fusion import DOC_AGG_DEFAULT_ALPHA, index_is_flat, resolve_allowed_node_ids
from .reranker import CrossEncoderReranker
from .router import IntelligentQueryRouter
from .briefing import BriefingPacket, cap_satellite, interleave_by_mass
from .prompts import QUERY_PROMPT


class BasinRAGRetriever(BaseRetriever):
    engine: Any
    encoder: Any
    search_type: SearchType = "auto"
    top_k: int = 5
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    query_prompt: str = QUERY_PROMPT
    use_rerank: bool = False
    ranking_mode: str = "hybrid_rrf"
    expand_graph: bool = False
    topo_channel_beta: float = 0.15
    use_diff_prf: bool = False
    doc_agg_alpha: float = DOC_AGG_DEFAULT_ALPHA
    # Max non-seed context nodes from the same document/file in one briefing.
    BASIN_CONTEXT_PER_SOURCE: ClassVar[int] = 2

    _local: Optional[TopologicalLocalSearch] = None
    _global: Optional[TopologicalGlobalSearch] = None
    _hybrid: Optional[HybridSearch] = None
    _reranker: Optional[CrossEncoderReranker] = None
    _router: Optional[IntelligentQueryRouter] = None
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._query_cache = {}
        self._cache_lock = threading.RLock()
        self._rebuild_indexes()

    def _rebuild_indexes(self):
        self._local = TopologicalLocalSearch(self.engine)
        metadata = getattr(self.engine, "index_metadata", {}) or {}
        reranker_revision = metadata.get("reranker_revision")
        if reranker_revision in {None, "", "unresolved", "unknown", "disabled"}:
            reranker_revision = None
        self._global = TopologicalGlobalSearch(
            self.engine,
            self.encoder,
            encoder_revision=str(metadata.get("encoder_revision", "unresolved")),
            query_prompt=self.query_prompt,
        )
        self._hybrid = HybridSearch(self.engine, self._local)
        self._reranker = (
            CrossEncoderReranker(
                model_name=self.reranker_model,
                max_length=512,
                revision=reranker_revision,
            )
            if self.use_rerank
            else None
        )
        self._router = None

    def _ensure_router(self) -> IntelligentQueryRouter:
        with self._cache_lock:
            if self._router is None:
                self._router = IntelligentQueryRouter(self.encoder, query_prompt=self.query_prompt)
            return self._router

    def configure(self, search_type: Optional[SearchType] = None, top_k: Optional[int] = None):
        if search_type is not None:
            if search_type not in {"auto", "local", "global", "hybrid"}:
                raise ValueError("search_type must be one of: auto, local, global, hybrid")
            self.search_type = search_type
        if top_k is not None:
            if not 1 <= int(top_k) <= 50:
                raise ValueError("top_k must be between 1 and 50")
            self.top_k = top_k

    def _encode_query(self, query: str, apply_prompt: bool = True) -> np.ndarray:
        """Encode query; by default prefix the BGE instruction prompt."""
        text = query
        if apply_prompt and self.query_prompt and not query.startswith(self.query_prompt):
            text = f"{self.query_prompt}{query}"
        metadata = getattr(self.engine, "index_metadata", {}) or {}
        enc_rev = str(metadata.get("encoder_revision") or "")
        cache_key = (enc_rev, self.query_prompt, text)
        with self._cache_lock:
            cached = self._query_cache.get(cache_key)
            if cached is not None:
                return cached
        emb = self.encoder.encode(text)
        emb = np.asarray(emb, dtype=np.float32)
        norm = float(np.linalg.norm(emb))
        if norm > 0:
            emb = emb / norm
        with self._cache_lock:
            if len(self._query_cache) >= 512:
                self._query_cache.pop(next(iter(self._query_cache)))
            self._query_cache[cache_key] = emb
        return emb

    def brief(
        self,
        query: str,
        search_type: Optional[SearchType] = None,
        top_k: Optional[int] = None,
        *,
        filters: Optional[Mapping[str, Any]] = None,
    ) -> BriefingPacket:
        strategy = search_type if search_type is not None else self.search_type
        k = top_k if top_k is not None else self.top_k
        if strategy not in {"auto", "local", "global", "hybrid"}:
            raise ValueError("search_type must be one of: auto, local, global, hybrid")
        if not 1 <= int(k) <= 50:
            raise ValueError("top_k must be between 1 and 50")
        allowed_ids = resolve_allowed_node_ids(self.engine, filters) if filters is not None else None
        if allowed_ids is not None and not allowed_ids:
            return BriefingPacket()
        query_emb = self._encode_query(query)
        assert self._local is not None
        assert self._global is not None
        assert self._hybrid is not None
        if strategy == "auto":
            router = self._ensure_router()
            try:
                strategy = router.route_with_embeddings(query, query_emb)
            except TypeError:
                # Compatibility for custom router adapters that accept only query text.
                strategy = router.route_with_embeddings(query)

        packet = BriefingPacket()
        context_nodes: List[dict[str, Any]] = []
        experimental = self.ranking_mode == "experimental_topology"
        use_topo_channel = self.ranking_mode == "hybrid_topo_rrf"
        # Seeds are always hybrid RRF. experimental_topology ORs hop/DRF/expand;
        # expand_graph alone may expand without hop/DRF (no-op on flat);
        # hybrid_topo_rrf adds a 3rd RRF channel on long-doc only.
        expand = bool(experimental or self.expand_graph)
        if self.expand_graph and not experimental and index_is_flat(self.engine):
            expand = False
        search_kwargs: dict[str, Any] = {
            "top_k": max(k * 2, 20),
            "use_confidence_gate": False,
            "use_hop_prior": experimental,
            "use_multi_signal_drf": experimental,
            "expand_graph": expand,
            "use_topo_channel": use_topo_channel,
            "topo_channel_beta": self.topo_channel_beta,
        }
        if self.use_diff_prf:
            search_kwargs["use_diff_prf"] = True
        if float(self.doc_agg_alpha) != DOC_AGG_DEFAULT_ALPHA:
            search_kwargs["doc_agg_alpha"] = float(self.doc_agg_alpha)
        if allowed_ids is not None:
            search_kwargs["filters"] = filters
            search_kwargs["allowed_ids"] = allowed_ids
        try:
            nodes = self._hybrid.search_nodes(
                query,
                query_emb,
                **search_kwargs,
            )
        except TypeError as exc:
            if "allowed_ids" not in str(exc):
                raise
            search_kwargs.pop("allowed_ids", None)
            nodes = self._hybrid.search_nodes(
                query,
                query_emb,
                **search_kwargs,
            )
        if not nodes:
            return packet
        self._fill_from_nodes(
            packet,
            nodes,
            confidence=self._dense_confidence(query_emb, [item["id"] for item in nodes]),
        )

        # Select/rerank final k seeds FIRST (on raw leaf text for parity with GateSearcher),
        # then hydrate route-specific and rho-basin context around only the returned seeds.
        raw_seed_items = [
            (
                nid,
                self.engine.graph.nodes[nid].get("text", "") if nid in self.engine.graph else hub_text,
            )
            for nid, hub_text in zip(packet.node_ids, packet.hubs)
        ]
        expanded_hub_by_id = dict(zip(packet.node_ids, packet.hubs))
        reranker = self._reranker
        if raw_seed_items and self._should_rerank() and reranker is not None:
            ordered = reranker.rerank_items(query, raw_seed_items, top_k=k)
            final_seed_ids = [nid for nid, _ in ordered]
        else:
            final_seed_ids = [nid for nid, _ in raw_seed_items[:k]]
        packet.node_ids = list(final_seed_ids)
        packet.hubs = [expanded_hub_by_id.get(nid, "") for nid in final_seed_ids]

        if strategy == "local":
            # PPR/hops can contribute context, but never replace or
            # reorder the RRF-ranked seed passages.
            context_nodes = self._local.search_nodes(query_emb, top_k=max(k, 1))
        elif strategy == "global":
            parts = self._global_search(query, k, query_emb)
            for part in parts:
                part_nids = list(part.get("node_ids") or [])
                if allowed_ids is not None and not any(nid in allowed_ids for nid in part_nids):
                    continue
                l3 = cap_satellite(part.get("l3") or "")
                if l3 and l3 not in packet.satellites:
                    packet.satellites.append(l3)
                for nid, text in zip(part_nids, part.get("hubs") or []):
                    context_nodes.append({"id": nid, "text": text})

        context_nodes.extend(self._basin_context_nodes(final_seed_ids, max(k, 1)))
        seen = set(packet.node_ids)
        deduped_context: List[dict[str, Any]] = []
        for item in context_nodes:
            nid = item.get("id")
            if not nid or nid in seen or nid not in self.engine.graph:
                continue
            if allowed_ids is not None and nid not in allowed_ids:
                continue
            seen.add(nid)
            deduped_context.append(item)

        if len(deduped_context) > 1:
            basins = getattr(self.engine, "basins", None) or {}
            basin_ids_ordered: List[str] = []
            for item in deduped_context:
                bid = str(item.get("basin_id") or self.engine.graph.nodes[item["id"]].get("basin_id") or "")
                if bid and bid not in basin_ids_ordered:
                    basin_ids_ordered.append(bid)
            if len(basin_ids_ordered) > 1:
                sizes = {
                    bid: max(1, basins[bid].rho_tree.number_of_nodes()) if bid in basins else 1
                    for bid in basin_ids_ordered
                }
                total_sz = sum(sizes.values()) or 1
                shares = {bid: sz / total_sz for bid, sz in sizes.items()}
                deduped_context = interleave_by_mass(
                    deduped_context,
                    basin_ids_ordered,
                    shares,
                    lambda it: str(it.get("basin_id") or self.engine.graph.nodes[it["id"]].get("basin_id") or ""),
                )

        for item in deduped_context:
            nid = str(item["id"])
            raw_text = item.get("text") or self.engine.graph.nodes[nid].get("text", "")
            packet.node_ids.append(nid)
            packet.neighbors.append(self._parent_context_text(nid, raw_text))

        # Abstention uses dense support for the returned seed passages only.
        # Do not let an unused candidate, RRF/PPR score, hop prior, or context
        # expansion raise the confidence of the answer.
        packet.confidence = self._dense_confidence(query_emb, packet.node_ids[: len(packet.hubs)])
        return packet

    def _global_search(self, query: str, top_k_basins: int, query_embedding: np.ndarray):
        assert self._global is not None
        try:
            return self._global.search_structured(
                query, top_k_basins=top_k_basins, query_embedding=query_embedding
            )
        except TypeError as exc:
            if "query_embedding" not in str(exc):
                raise
            return self._global.search_structured(query, top_k_basins=top_k_basins)

    def _should_rerank(self) -> bool:
        """Cross-encoder runs after the hybrid pool on chunked indexes only.

        Flat SciFact-style corpora keep the published dense-led order. Long-doc
        QASPER-style indexes may rerank the RRF seeds only when ``use_rerank`` is on.
        """
        return bool(
            self.use_rerank
            and self._reranker is not None
            and not index_is_flat(self.engine)
        )

    def _basin_context_nodes(self, seed_ids: List[str], limit: int) -> List[dict[str, Any]]:
        """Hydrate rho-tree siblings after RRF seeds. Flat 1:1 basins add nothing.

        Candidates are ordered by ρ-hop ascending, then basin cohesion descending,
        with a per-source/file cap so one document cannot fill the neighbor budget.
        Text includes the sequential parent window via ``_parent_context_text``.
        """
        if limit <= 0 or not seed_ids:
            return []
        seen = set(seed_ids)
        basins = getattr(self.engine, "basins", None) or {}
        basin_id_of = getattr(self.engine, "basin_id_of", None)
        hops_of = getattr(self.engine, "hops_of", None)
        candidates: List[tuple[int, float, str, str, str]] = []
        for nid in seed_ids:
            bid = basin_id_of(nid) if callable(basin_id_of) else None
            if not bid and nid in self.engine.graph:
                bid = self.engine.graph.nodes[nid].get("basin_id") or ""
            basin = basins.get(bid) if bid else None
            tree = getattr(basin, "rho_tree", None)
            if tree is None:
                continue
            cohesion = float(getattr(basin, "cohesion", 1.0) or 1.0)
            for mid in tree.nodes:
                if mid in seen or mid not in self.engine.graph:
                    continue
                seen.add(mid)
                if callable(hops_of):
                    hop = int(hops_of(mid) or 0)
                else:
                    hop = int(self.engine.graph.nodes[mid].get("hops", 0) or 0)
                source = str(
                    self.engine.graph.nodes[mid].get("source")
                    or (self.engine.graph.nodes[mid].get("metadata") or {}).get("file_path")
                    or ""
                )
                candidates.append((hop, -cohesion, mid, source, str(bid)))

        candidates.sort(key=lambda row: (row[0], row[1], row[2]))
        extra: List[dict[str, Any]] = []
        per_source: dict[str, int] = {}
        for _hop, _coh, mid, source, bid in candidates:
            if source:
                used = per_source.get(source, 0)
                if used >= self.BASIN_CONTEXT_PER_SOURCE:
                    continue
                per_source[source] = used + 1
            raw = self.engine.graph.nodes[mid].get("text", "")
            extra.append({"id": mid, "text": raw, "basin_id": bid})
            if len(extra) >= limit:
                break
        return extra

    def _dense_confidence(self, query_embedding: np.ndarray, node_ids) -> float:
        """Best raw dense cosine support; deliberately independent of rank/topology scores."""
        query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        query_norm = float(np.linalg.norm(query))
        if query_norm <= 0:
            return 0.0
        query = query / query_norm
        best = 0.0
        for nid in node_ids:
            if nid not in self.engine.graph:
                continue
            embedding = self.engine.graph.nodes[nid].get("embedding")
            if embedding is None:
                continue
            vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
            if vector.shape != query.shape:
                continue
            norm = float(np.linalg.norm(vector))
            if norm <= 0:
                continue
            score = float(np.dot(query, vector / norm))
            if np.isfinite(score):
                best = max(best, score)
        return max(0.0, best)

    def _fill_from_nodes(self, packet: BriefingPacket, nodes, seed_ids=None, confidence=None):
        seen = set()
        for nid in seed_ids or []:
            if nid in seen or nid not in self.engine.graph:
                continue
            seen.add(nid)
            data = self.engine.graph.nodes[nid]
            packet.hubs.append(data.get("text", ""))
            packet.node_ids.append(nid)
        for item in nodes:
            nid = item["id"]
            if nid in seen:
                continue
            seen.add(nid)
            packet.node_ids.append(nid)
            packet.hubs.append(self._parent_context_text(nid, item.get("text", "")))
            l3 = ""
            basin_id = item.get("basin_id")
            if basin_id and basin_id in self.engine.basins:
                tree = self.engine.basins[basin_id].rho_tree
                if tree.has_node(basin_id):
                    data = tree.nodes[basin_id]
                    l3 = data.get("l3_summary") or data.get("l3_label") or ""
            l3 = cap_satellite(l3)
            if l3 and l3 not in packet.satellites:
                packet.satellites.append(l3)
        if confidence is None:
            # Accept only explicitly named dense-support fields. `score` and
            # `rank_score` may include RRF/PPR/hops and must never gate chat.
            confidence = max(
                (float(item.get("confidence", item.get("dense_score", 0.0)) or 0.0) for item in nodes),
                default=0.0,
            )
        packet.confidence = max(0.0, float(confidence or 0.0))

    def _parent_context_text(self, nid: str, child_text: str) -> str:
        """Retrieve child, surface parent window (± sequential neighbors)."""
        if nid not in self.engine.graph:
            return child_text
        data = self.engine.graph.nodes[nid]
        meta = data.get("metadata") or {}
        span = meta.get("parent_span")
        source = data.get("source")
        idx = int(data.get("chunk_index", 0) or 0)
        if not span:
            parts = [child_text]
            seen = {child_text}
            for nbr in self.engine.graph.neighbors(nid):
                edge = self.engine.graph.edges[nid, nbr]
                if edge.get("type") != "sequential":
                    continue
                txt = self.engine.graph.nodes[nbr].get("text") or ""
                if txt and txt not in seen:
                    seen.add(txt)
                    parts.append(txt)
            if len(parts) == 1:
                return child_text
            return "\n\n".join(parts)

        lo, hi = int(span[0]), int(span[1])
        window = {idx: child_text}
        queued = deque([(nid, idx)])
        seen_ids = {nid}
        while queued:
            cur, _cur_idx = queued.popleft()
            for nbr in self.engine.graph.neighbors(cur):
                if nbr in seen_ids:
                    continue
                edge = self.engine.graph.edges[cur, nbr]
                if edge.get("type") != "sequential":
                    continue
                nd = self.engine.graph.nodes[nbr]
                if source and nd.get("source") != source:
                    continue
                nidx = int(nd.get("chunk_index", 0) or 0)
                if nidx < lo or nidx > hi:
                    continue
                seen_ids.add(nbr)
                txt = nd.get("text") or ""
                if txt:
                    window[nidx] = txt
                queued.append((nbr, nidx))
        ordered: List[str] = []
        seen_text: set[str] = set()
        for nidx in sorted(window):
            txt = window[nidx]
            if txt and txt not in seen_text:
                seen_text.add(txt)
                ordered.append(txt)
        return "\n\n".join(ordered)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        packet = self.brief(query)
        docs = []
        texts = packet.texts_for_rerank()[: self.top_k]
        for i, text in enumerate(texts):
            meta = {}
            if i < len(packet.node_ids):
                nid = packet.node_ids[i]
                if hasattr(self.engine, "graph") and nid in self.engine.graph:
                    node_data = self.engine.graph.nodes[nid]
                    meta = dict(node_data.get("metadata") or {})
                    meta["node_id"] = nid
                    meta["source"] = node_data.get("source", "")
                    meta["doc_id"] = meta.get("doc_id") or node_data.get("source", "")
            docs.append(Document(page_content=text, metadata=meta))
        return docs
