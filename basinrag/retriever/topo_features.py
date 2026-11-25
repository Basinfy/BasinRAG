"""Deterministic topological feature scores for the optional hybrid_topo_rrf channel."""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .fusion import HOP_LAMBDA
from .local_search import compute_hub_penalized_flux, compute_local_ppr

TOPO_CHANNEL_BETA = 0.15


def rank_topo_ids(scores: Mapping[str, float]) -> List[str]:
    """Descending score order; ties broken by node id for determinism."""
    return [nid for nid, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))]


class TopoFeatureEncoder:
    """Score candidates from ρ-hops, geodesic hops, cohesion, flux/PPR, optional L3."""

    def encode(
        self,
        engine: Any,
        candidate_ids: Sequence[str],
        seeds: Sequence[str],
        dense_map: Optional[Mapping[str, float]] = None,
        *,
        query_embedding: Any = None,
    ) -> Dict[str, float]:
        candidates = [nid for nid in candidate_ids if nid in getattr(engine, "graph", {})]
        if not candidates:
            return {}

        candidate_set = set(candidates)
        seed_set = [s for s in seeds if s in engine.graph]
        hops_geo = self._geodesic_hops(engine, seed_set, candidate_set)
        entry = {s: float((dense_map or {}).get(s, 1.0)) for s in seed_set} or {
            candidates[0]: 1.0
        }
        try:
            ppr = compute_local_ppr(engine, candidate_set, entry, max_iter=15)
        except Exception:
            ppr = {}
        try:
            flux = compute_hub_penalized_flux(engine, seed_set, candidate_set, max_depth=3)
        except Exception:
            flux = {}

        scores: Dict[str, float] = {}
        for nid in candidates:
            signals: List[tuple[float, float]] = []
            rho_h = 0
            hops_of = getattr(engine, "hops_of", None)
            if callable(hops_of):
                rho_h = int(hops_of(nid) or 0)
            else:
                rho_h = int(engine.graph.nodes[nid].get("hops", 0) or 0)
            signals.append((0.25, math.exp(-HOP_LAMBDA * max(0, rho_h))))

            geo = hops_geo.get(nid)
            if geo is not None:
                signals.append((0.20, math.exp(-HOP_LAMBDA * max(0, geo))))

            bid = ""
            basin_id_of = getattr(engine, "basin_id_of", None)
            if callable(basin_id_of):
                bid = basin_id_of(nid) or ""
            else:
                bid = str(engine.graph.nodes[nid].get("basin_id") or "")
            basin = (getattr(engine, "basins", None) or {}).get(bid)
            if basin is not None:
                cohesion = float(getattr(basin, "cohesion", 1.0) or 1.0)
                signals.append((0.20, max(0.0, min(1.0, cohesion))))

            if nid in ppr:
                signals.append((0.15, float(ppr[nid])))

            if nid in flux:
                signals.append((0.10, float(flux[nid])))

            l3_score = self._l3_similarity(engine, bid, query_embedding)
            if l3_score is not None:
                signals.append((0.10, l3_score))

            weight_sum = sum(w for w, _ in signals) or 1.0
            scores[nid] = sum(w * s for w, s in signals) / weight_sum
        return scores

    @staticmethod
    def _geodesic_hops(engine: Any, seeds: Sequence[str], allowed: set[str]) -> Dict[str, int]:
        hops: Dict[str, int] = {s: 0 for s in seeds if s in allowed}
        q = deque((s, 0) for s in hops)
        while q:
            curr, d = q.popleft()
            for nbr in engine.graph.neighbors(curr):
                if nbr in allowed and nbr not in hops:
                    edge = engine.graph.edges[curr, nbr]
                    if edge.get("type") == "virtual-edge":
                        continue
                    hops[nbr] = d + 1
                    q.append((nbr, d + 1))
        return hops

    @staticmethod
    def _l3_similarity(engine: Any, basin_id: str, query_embedding: Any) -> Optional[float]:
        if query_embedding is None or not basin_id:
            return None
        basins = getattr(engine, "basins", None) or {}
        basin = basins.get(basin_id)
        if basin is None:
            return None
        tree = getattr(basin, "rho_tree", None)
        if tree is None or not tree.has_node(basin_id):
            return None
        emb = tree.nodes[basin_id].get("embedding")
        if emb is None and basin_id in engine.graph:
            emb = engine.graph.nodes[basin_id].get("embedding")
        if emb is None:
            return None
        import numpy as np

        q = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        v = np.asarray(emb, dtype=np.float32).reshape(-1)
        if q.shape != v.shape:
            return None
        qn = float(np.linalg.norm(q))
        vn = float(np.linalg.norm(v))
        if qn <= 0 or vn <= 0:
            return None
        return max(0.0, float(np.dot(q / qn, v / vn)))
