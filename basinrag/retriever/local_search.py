from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Set
import math
import numpy as np
from ..core.topology import BasinTopologyEngine
from ..core.vector_index import build_ip_index
from .fusion import HOP_LAMBDA
from .briefing import MIN_CONFIDENCE


def compute_hub_threshold(graph: Any) -> int:
    """99th-percentile degree floor (min 50) to skip generic transit hubs."""
    if graph is None or graph.number_of_nodes() == 0:
        return 50
    degrees = sorted(int(graph.degree(nid)) for nid in graph.nodes)
    p99_idx = min(len(degrees) - 1, int(len(degrees) * 0.99))
    return max(50, degrees[p99_idx])


def compute_hub_penalized_flux(
    engine: Any,
    seed_ids: Sequence[str],
    allowed_nodes: Optional[set[str]] = None,
    *,
    decay_factor: float = 0.70,
    max_depth: int = 3,
    hub_penalty_exp: float = 0.50,
    min_threshold: float = 0.01,
) -> Dict[str, float]:
    """Hub-Penalized Spectral Flux over structural edges (excluding virtual-edge)."""
    graph = getattr(engine, "graph", None)
    if graph is None or not seed_ids:
        return {}
    seeds = [s for s in seed_ids if s in graph and (allowed_nodes is None or s in allowed_nodes)]
    if not seeds:
        return {}

    scores: Dict[str, float] = {s: 1.0 for s in seeds}
    frontier = set(seeds)
    for depth in range(1, max(1, int(max_depth)) + 1):
        next_frontier: set[str] = set()
        current_decay = decay_factor ** depth
        for curr in frontier:
            curr_score = scores.get(curr, 0.0)
            if curr_score <= 0.0:
                continue
            for nbr in graph.neighbors(curr):
                if allowed_nodes is not None and nbr not in allowed_nodes:
                    continue
                edge = graph.edges[curr, nbr]
                if edge.get("type") == "virtual-edge":
                    continue
                deg = max(1, int(graph.degree(nbr)))
                penalty = 1.0 / (deg ** hub_penalty_exp)
                edge_weight = float(edge.get("weight", 1.0) or 1.0)
                if edge_weight <= 0.0:
                    edge_weight = 1.0
                delta = curr_score * edge_weight * penalty * current_decay
                if delta < min_threshold / 2.0:
                    continue
                prev = scores.get(nbr, 0.0)
                updated = min(1.0, prev + delta)
                if prev == 0.0:
                    next_frontier.add(nbr)
                scores[nbr] = updated
        frontier = next_frontier
        if not frontier:
            break
    return {nid: round(val, 6) for nid, val in scores.items() if val >= min_threshold}


def compute_local_ppr(
    engine: BasinTopologyEngine,
    allowed_nodes: set[str],
    entrypoint_scores: Dict[str, float],
    alpha: float = 0.50,
    max_iter: int = 15,
    tol: float = 1e-5,
) -> Dict[str, float]:
    """Personalized PageRank on the induced subgraph with mass conservation."""
    nodes = list(allowed_nodes)
    n = len(nodes)
    if n == 0:
        return {}
    if n == 1:
        return {nodes[0]: 1.0}

    total_teleport = sum(entrypoint_scores.get(nid, 0.0) for nid in nodes)
    if total_teleport > 0:
        v = {nid: entrypoint_scores.get(nid, 0.0) / total_teleport for nid in nodes}
    else:
        v = {nid: 1.0 / n for nid in nodes}

    adj = {}
    deg = {}
    for u in nodes:
        nbrs = [nbr for nbr in engine.graph.neighbors(u) if nbr in allowed_nodes]
        adj[u] = nbrs
        deg[u] = (
            sum(float(engine.graph.edges[u, nbr].get("weight", 1.0)) for nbr in nbrs)
            if nbrs
            else 0.0
        )

    p = dict(v)
    for _ in range(max_iter):
        p_next = {nid: (1.0 - alpha) * v[nid] for nid in nodes}
        dangling_sum = 0.0

        for u in nodes:
            if deg[u] > 0:
                share = (alpha * p[u]) / deg[u]
                for nbr in adj[u]:
                    w = float(engine.graph.edges[u, nbr].get("weight", 1.0))
                    p_next[nbr] += share * w
            else:
                dangling_sum += alpha * p[u]

        if dangling_sum > 0:
            for nid in nodes:
                p_next[nid] += dangling_sum * v[nid]

        diff = sum(abs(p_next[nid] - p[nid]) for nid in nodes)
        p = p_next
        if diff < tol:
            break

    max_v = max(p.values()) if p else 1.0
    if max_v < 1e-9:
        max_v = 1.0
    return {nid: float(p[nid] / max_v) for nid in nodes}


class TopologicalLocalSearch:
    """FAISS entry points, then hydrate the seed basin plus a one-hop fringe."""

    def __init__(self, engine: BasinTopologyEngine):
        self.engine = engine
        self._index = None
        self._node_ids = None
        self._build_index()

    def _build_index(self):
        nodes = list(self.engine.graph.nodes(data=True))
        if not nodes:
            return
        ids = []
        vectors = []
        for nid, data in nodes:
            emb = data.get("embedding")
            if emb is None:
                continue
            ids.append(nid)
            vectors.append(emb)
        if not ids:
            return
        self._node_ids = ids
        embeddings = np.array(vectors, dtype=np.float32)
        self._index = build_ip_index(embeddings)

    def _faiss_hits(self, query_embedding: np.ndarray, top_k: int):
        import faiss
        if self._index is None or self._index.ntotal == 0:
            return []
        query = np.array([query_embedding], dtype=np.float32)
        faiss.normalize_L2(query)
        k = min(max(1, top_k), self._index.ntotal)
        if k <= 0:
            return []
        D, I = self._index.search(query, k)
        hits = []
        for score, idx in zip(D[0], I[0]):
            if idx < 0:
                continue
            sim = float(score)
            if sim < 0.05 and hits:
                continue
            hits.append((self._node_ids[int(idx)], sim))
        return hits

    def _exact_filtered_hits(
        self, query_embedding: np.ndarray, allowed_ids: Set[str], top_k: int
    ) -> List[tuple[str, float]]:
        q = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q))
        if q_norm <= 0.0 or not allowed_ids:
            return []
        q = q / q_norm
        scored: List[tuple[str, float]] = []
        for nid in allowed_ids:
            if nid not in self.engine.graph:
                continue
            emb = self.engine.graph.nodes[nid].get("embedding")
            if emb is None:
                continue
            vec = np.asarray(emb, dtype=np.float32).reshape(-1)
            if vec.shape != q.shape:
                continue
            v_norm = float(np.linalg.norm(vec))
            if v_norm <= 0.0:
                continue
            sim = float(np.dot(q, vec / v_norm))
            if math.isfinite(sim):
                scored.append((nid, sim))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[: max(1, int(top_k))]

    def dense_hits(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        *,
        allowed_ids: Optional[Set[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Corpus-wide FAISS (or filtered subset) — the hybrid semantic arm."""
        if allowed_ids is not None:
            if not allowed_ids:
                return []
            if len(allowed_ids) <= 2048 or self._index is None:
                raw_pairs = self._exact_filtered_hits(query_embedding, allowed_ids, top_k)
            else:
                oversample = min(self._index.ntotal, max(int(top_k) * 8, 512))
                raw_pairs = [
                    (nid, sim)
                    for nid, sim in self._faiss_hits(query_embedding, oversample)
                    if nid in allowed_ids
                ][:top_k]
                if len(raw_pairs) < top_k:
                    raw_pairs = self._exact_filtered_hits(query_embedding, allowed_ids, top_k)
        else:
            if self._index is None:
                return []
            raw_pairs = self._faiss_hits(query_embedding, top_k)

        results = []
        for nid, sim in raw_pairs:
            data = self.engine.graph.nodes[nid]
            results.append({
                "id": nid,
                "text": data.get("text", ""),
                "hops": int(data.get("hops", 0)),
                "basin_id": data.get("basin_id", ""),
                "l1": data.get("l1", ""),
                "l2": data.get("l2", ""),
                "score": sim,
            })
        return results

    def _neighbors_of_type(self, nid: str, edge_type: str) -> List[str]:
        if nid not in self.engine.graph:
            return []
        out = []
        for nbr in self.engine.graph.neighbors(nid):
            edge = self.engine.graph.edges[nid, nbr]
            if edge.get("type") == edge_type or edge.get(edge_type):
                out.append(nbr)
        return out

    def _compute_local_ppr(
        self,
        allowed_nodes: set[str],
        entrypoint_scores: Dict[str, float],
        alpha: float = 0.50,
        max_iter: int = 15,
        tol: float = 1e-5,
    ) -> Dict[str, float]:
        """Personalized PageRank esparso sobre o subgrafo induzido com conservação de massa."""
        return compute_local_ppr(
            self.engine,
            allowed_nodes,
            entrypoint_scores,
            alpha=alpha,
            max_iter=max_iter,
            tol=tol,
        )

    def search_nodes(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        max_tokens: int = 2000,
    ) -> List[Dict[str, Any]]:
        if self._index is None:
            return []

        raw_hits = self._faiss_hits(query_embedding, min(10, self._index.ntotal))
        if not raw_hits or raw_hits[0][1] < MIN_CONFIDENCE:
            return []
        sim_map = dict(raw_hits)
        entrypoints = [
            nid for nid, sim in raw_hits[:3]
            if sim >= MIN_CONFIDENCE
        ]
        if not entrypoints:
            return []

        allowed = set()
        for ep in entrypoints:
            basin_id = self.engine.basin_id_of(ep)
            if basin_id and basin_id in self.engine.basins:
                allowed.update(self.engine.basins[basin_id].rho_tree.nodes)
            else:
                allowed.add(ep)

        for nid, _sim in raw_hits:
            allowed.add(nid)
            allowed.update(self._neighbors_of_type(nid, "virtual-edge"))

        seq_extra = set()
        for nid in allowed:
            seq_extra.update(self._neighbors_of_type(nid, "sequential"))
        allowed.update(seq_extra)

        # Geodesic dynamic hops from query entrypoints
        dynamic_hops: Dict[str, int] = {ep: 0 for ep in entrypoints if ep in allowed}
        q_bfs = deque((ep, 0) for ep in entrypoints if ep in allowed)
        while q_bfs:
            curr, d = q_bfs.popleft()
            if curr in self.engine.graph:
                for nbr in self.engine.graph.neighbors(curr):
                    if nbr in allowed and nbr not in dynamic_hops:
                        dynamic_hops[nbr] = d + 1
                        q_bfs.append((nbr, d + 1))

        ppr_scores = self._compute_local_ppr(allowed, sim_map)
        scored = []
        for nid in allowed:
            if nid not in self.engine.graph:
                continue
            data = self.engine.graph.nodes[nid]
            hops = dynamic_hops.get(nid, int(data.get("hops", 0)))
            hop_w = 0.7 + 0.3 * math.exp(-hops * HOP_LAMBDA)
            ppr_val = ppr_scores.get(nid, 0.0)
            if nid in sim_map:
                base_score = 0.6 * sim_map[nid] + 0.4 * ppr_val
            else:
                base_score = ppr_val * 0.5
            score = base_score * hop_w
            scored.append({
                "id": nid,
                "text": data.get("text", ""),
                "hops": hops,
                "basin_id": data.get("basin_id", ""),
                "l1": data.get("l1", ""),
                "l2": data.get("l2", ""),
                "score": score,
            })

        scored.sort(key=lambda x: (-x["score"], x["hops"]))

        results = []
        tokens = 0
        for item in scored:
            if len(results) >= top_k:
                break
            cost = max(1, len(item["text"]) // 4)
            if tokens + cost > max_tokens and results:
                break
            results.append(item)
            tokens += cost
        return results
