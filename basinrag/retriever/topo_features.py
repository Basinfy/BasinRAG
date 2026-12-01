"""Deterministic topological feature scores for the optional hybrid_topo_rrf channel."""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from .fusion import HOP_LAMBDA
from .local_search import compute_hub_penalized_flux, compute_local_ppr

TOPO_CHANNEL_BETA = 0.15


def rank_topo_ids(scores: Mapping[str, float]) -> List[str]:
    """Descending score order; ties broken by node id for determinism."""
    return [nid for nid, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))]


class TopoFeatureEncoder:
    """Score candidates from ρ-hops, geodesic hops, cohesion, flux/PPR, and L3/attractor similarity."""

    def encode(
        self,
        engine: Any,
        candidate_ids: Sequence[str],
        seeds: Sequence[str],
        dense_map: Optional[Mapping[str, float]] = None,
        *,
        query_embedding: Any = None,
        l3_embeddings: Optional[Mapping[str, Any]] = None,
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

        hops_of = getattr(engine, "hops_of", None)
        basin_id_of = getattr(engine, "basin_id_of", None)
        basins = getattr(engine, "basins", None) or {}

        candidate_basins: Dict[str, str] = {}
        for nid in candidates:
            if callable(basin_id_of):
                bid = basin_id_of(nid) or ""
            else:
                bid = str(engine.graph.nodes[nid].get("basin_id") or "")
            candidate_basins[nid] = str(bid)

        l3_sim_by_basin = self._batch_l3_similarities(
            engine,
            list(candidate_basins.values()),
            query_embedding,
            l3_embeddings=l3_embeddings,
        )

        scores: Dict[str, float] = {}
        for nid in candidates:
            signals: List[tuple[float, float]] = []
            if callable(hops_of):
                rho_h = int(hops_of(nid) or 0)
            else:
                rho_h = int(engine.graph.nodes[nid].get("hops", 0) or 0)
            signals.append((0.25, math.exp(-HOP_LAMBDA * max(0, rho_h))))

            geo = hops_geo.get(nid)
            if geo is not None:
                signals.append((0.20, math.exp(-HOP_LAMBDA * max(0, geo))))

            bid = candidate_basins[nid]
            basin = basins.get(bid)
            if basin is not None:
                cohesion = float(getattr(basin, "cohesion", 1.0) or 1.0)
                signals.append((0.20, max(0.0, min(1.0, cohesion))))

            if nid in ppr:
                signals.append((0.15, float(ppr[nid])))

            if nid in flux:
                signals.append((0.10, float(flux[nid])))

            l3_score = l3_sim_by_basin.get(bid)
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
    def _resolve_basin_vector(
        engine: Any,
        basin_id: str,
        l3_embeddings: Optional[Mapping[str, Any]] = None,
    ) -> Optional[np.ndarray]:
        """Resolve a basin's L3 summary embedding, falling back to its L0 attractor vector.

        Priority:
        1. Explicit ``l3_embeddings`` entry keyed by ``basin_id`` or its ``l3_summary`` text.
        2. Stored ``l3_embedding`` on the basin attractor node or ``TopologicalBasin`` instance.
        3. L0 fallback: the attractor chunk's own dense embedding (when no L3 vector exists).
        """
        if not basin_id:
            return None
        basins = getattr(engine, "basins", None) or {}
        basin = basins.get(basin_id)
        if basin is None:
            return None
        tree = getattr(basin, "rho_tree", None)
        has_attr = tree is not None and tree.has_node(basin_id)
        attr_data = tree.nodes[basin_id] if (tree is not None and tree.has_node(basin_id)) else {}

        candidate: Any = None
        if l3_embeddings:
            candidate = l3_embeddings.get(basin_id)
            if candidate is None and attr_data:
                summary_text = attr_data.get("l3_summary")
                if summary_text:
                    candidate = l3_embeddings.get(str(summary_text))
        if candidate is None and attr_data:
            candidate = attr_data.get("l3_embedding")
        if candidate is None:
            candidate = getattr(basin, "l3_embedding", None)

        # Fallback to L0 attractor chunk embedding when no L3 summary vector is available.
        if candidate is None and has_attr:
            candidate = attr_data.get("embedding")
        if candidate is None and basin_id in getattr(engine, "graph", {}):
            candidate = engine.graph.nodes[basin_id].get("embedding")
        if candidate is None:
            return None
        return np.asarray(candidate, dtype=np.float32).reshape(-1)

    @classmethod
    def _batch_l3_similarities(
        cls,
        engine: Any,
        basin_ids: Sequence[str],
        query_embedding: Any,
        *,
        l3_embeddings: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, float]:
        """Vectorized cosine similarity over unique basin L3 (or L0 attractor fallback) vectors."""
        if query_embedding is None:
            return {}
        q = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if q.size == 0:
            return {}
        qn = float(np.linalg.norm(q))
        if qn <= 0.0:
            return {}
        q_unit = q / qn

        unique_bids = list(dict.fromkeys(bid for bid in basin_ids if bid))
        if not unique_bids:
            return {}

        valid_bids: List[str] = []
        valid_vecs: List[np.ndarray] = []
        for bid in unique_bids:
            vec = cls._resolve_basin_vector(engine, bid, l3_embeddings=l3_embeddings)
            if vec is not None and vec.shape == q_unit.shape:
                valid_bids.append(bid)
                valid_vecs.append(vec)
        if not valid_vecs:
            return {}

        mat = np.stack(valid_vecs, axis=0)
        norms = np.linalg.norm(mat, axis=1)
        nz = norms > 0.0
        if not np.any(nz):
            return {}
        dots = np.clip((mat[nz] / norms[nz, None]) @ q_unit, 0.0, None)
        nz_indices = np.flatnonzero(nz)
        return {valid_bids[int(idx)]: float(val) for idx, val in zip(nz_indices, dots.tolist())}

    @classmethod
    def _l3_similarity(
        cls,
        engine: Any,
        basin_id: str,
        query_embedding: Any,
        *,
        l3_embeddings: Optional[Mapping[str, Any]] = None,
    ) -> Optional[float]:
        """Cosine similarity to basin L3 summary embedding (fallback: L0 attractor embedding)."""
        if query_embedding is None or not basin_id:
            return None
        scores = cls._batch_l3_similarities(
            engine,
            [basin_id],
            query_embedding,
            l3_embeddings=l3_embeddings,
        )
        return scores.get(basin_id)
