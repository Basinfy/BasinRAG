import hashlib
import threading
import numpy as np
from typing import Any, Dict, List, Optional, Tuple
from ..core.topology import BasinTopologyEngine

_MAX_L3_CACHE = 2048


class TopologicalGlobalSearch:
    """Vectorized map-reduce over basins ranked by L3 summary (fallback: attractor embedding)."""

    def __init__(
        self,
        engine: BasinTopologyEngine,
        encoder: Optional[Any] = None,
        *,
        encoder_revision: str = "unresolved",
        query_prompt: str = "",
    ):
        self.engine = engine
        self.encoder = encoder
        self.encoder_revision = encoder_revision
        self.query_prompt = query_prompt
        self._l3_cache: Dict[tuple[str, str, str], np.ndarray] = {}
        self._cache_lock = threading.RLock()
        self._attr_cache_key: Optional[Tuple[int, int, str, int, int]] = None
        self._attr_basin_ids: List[str] = []
        self._attr_matrix: Optional[np.ndarray] = None
        self._attr_valid_mask: Optional[np.ndarray] = None

    def _l3_embeddings(self, texts: List[str]) -> Dict[str, np.ndarray]:
        if not texts or self.encoder is None:
            return {}
        build_id = getattr(self.engine, "build_id", "")
        text_hashes = {
            text: hashlib.sha256(text.encode("utf-8")).hexdigest()
            for text in set(texts)
            if text
        }
        with self._cache_lock:
            missing = [
                text
                for text, digest in text_hashes.items()
                if (build_id, self.encoder_revision, digest) not in self._l3_cache
            ]
        if missing:
            vectors = np.asarray(
                self.encoder.encode(missing, normalize_embeddings=True, show_progress_bar=False),
                dtype=np.float32,
            )
            if vectors.ndim == 1:
                vectors = vectors.reshape(1, -1)
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            normalized = vectors / (norms + 1e-10)
            with self._cache_lock:
                for text, vector in zip(missing, normalized):
                    digest = text_hashes[text]
                    if len(self._l3_cache) >= _MAX_L3_CACHE:
                        self._l3_cache.pop(next(iter(self._l3_cache)))
                    self._l3_cache[(build_id, self.encoder_revision, digest)] = vector
        with self._cache_lock:
            return {
                text: self._l3_cache[(build_id, self.encoder_revision, text_hashes[text])]
                for text in text_hashes
                if (build_id, self.encoder_revision, text_hashes[text]) in self._l3_cache
            }

    def _attractor_matrix(
        self, dim: int
    ) -> Tuple[List[str], np.ndarray, np.ndarray]:
        """Build or reuse an L2-normalized float32 matrix of basin attractor embeddings."""
        basins = self.engine.basins
        key = (
            id(basins),
            len(basins),
            str(getattr(self.engine, "build_id", "")),
            int(getattr(self.engine, "_mutation_version", 0)),
            dim,
        )
        with self._cache_lock:
            if (
                self._attr_cache_key == key
                and self._attr_matrix is not None
                and self._attr_valid_mask is not None
            ):
                return self._attr_basin_ids, self._attr_matrix, self._attr_valid_mask

        basin_ids: List[str] = []
        valid_indices: List[int] = []
        valid_vecs: List[np.ndarray] = []
        for basin_id, basin in basins.items():
            if not basin.rho_tree.has_node(basin_id):
                continue
            pos = len(basin_ids)
            basin_ids.append(basin_id)
            emb = basin.rho_tree.nodes[basin_id].get("embedding")
            if emb is None:
                continue
            arr = np.asarray(emb, dtype=np.float32).reshape(-1)
            if arr.shape[0] == dim:
                valid_indices.append(pos)
                valid_vecs.append(arr)

        n = len(basin_ids)
        mat = np.zeros((n, dim), dtype=np.float32)
        valid = np.zeros(n, dtype=bool)
        if valid_vecs:
            stacked = np.stack(valid_vecs, axis=0)
            norms = np.linalg.norm(stacked, axis=1)
            nonzero = norms > 0.0
            if np.any(nonzero):
                nz_positions = np.asarray(valid_indices, dtype=np.intp)[nonzero]
                mat[nz_positions] = stacked[nonzero] / norms[nonzero, None]
                valid[nz_positions] = True

        with self._cache_lock:
            self._attr_cache_key = key
            self._attr_basin_ids = basin_ids
            self._attr_matrix = mat
            self._attr_valid_mask = valid
        return basin_ids, mat, valid

    def search_structured(
        self,
        query: str,
        top_k_basins: int = 5,
        max_nodes_per_basin: int = 8,
        query_embedding: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        if not self.engine.basins or top_k_basins <= 0:
            return []

        query_emb = query_embedding
        if query_emb is None and self.encoder is not None:
            text = f"{self.query_prompt}{query}" if self.query_prompt else query
            query_emb = self.encoder.encode(text, normalize_embeddings=True)
        if query_emb is None:
            return []

        query_vec = np.asarray(query_emb, dtype=np.float32).reshape(-1)
        if query_vec.size == 0:
            return []
        query_vec = query_vec / (float(np.linalg.norm(query_vec)) + 1e-10)
        dim = int(query_vec.shape[0])

        basin_ids, attr_mat, attr_valid = self._attractor_matrix(dim)
        if not basin_ids:
            return []

        scores = (attr_mat @ query_vec).astype(np.float64, copy=False)
        scores = np.where(attr_valid, scores, 0.0)

        basins = self.engine.basins
        llm_positions: List[Tuple[int, str]] = []
        l3_labels: List[str] = [""] * len(basin_ids)
        for pos, basin_id in enumerate(basin_ids):
            data = basins[basin_id].rho_tree.nodes[basin_id]
            if data.get("l3_source") == "llm":
                summary = str(data.get("l3_summary", "") or "")
                if summary:
                    llm_positions.append((pos, summary))
                l3_labels[pos] = summary or str(data.get("l3_label", "") or "")
            else:
                l3_labels[pos] = str(
                    data.get("l3_label", "") or data.get("l3_summary", "") or ""
                )

        if llm_positions:
            l3_vectors = self._l3_embeddings([summary for _, summary in llm_positions])
            matched_pos: List[int] = []
            matched_vecs: List[np.ndarray] = []
            for pos, summary in llm_positions:
                vec = l3_vectors.get(summary)
                if vec is not None and vec.shape[0] == dim:
                    matched_pos.append(pos)
                    matched_vecs.append(vec)
            if matched_vecs:
                l3_mat = np.stack(matched_vecs, axis=0)
                l3_scores = (l3_mat @ query_vec).astype(np.float64, copy=False)
                for pos, l3_val in zip(matched_pos, l3_scores.tolist()):
                    if l3_val != 0.0:
                        scores[pos] = float(l3_val)

        n_basins = len(basin_ids)
        k = int(top_k_basins)
        if k < n_basins:
            part = np.argpartition(-scores, k - 1)
            kth = float(scores[part[k - 1]])
            head = part[:k]
            tail = part[k:]
            tail_ties = tail[scores[tail] >= kth]
            shortlist = np.concatenate((head, tail_ties)) if tail_ties.size else head
        else:
            shortlist = np.arange(n_basins, dtype=np.intp)

        basin_scores = [
            (basin_ids[int(pos)], float(scores[int(pos)]), l3_labels[int(pos)])
            for pos in shortlist
        ]
        basin_scores.sort(key=lambda x: (-x[1], str(x[0])))
        if not basin_scores or basin_scores[0][1] <= 1e-9:
            return []
        top_basins = basin_scores[:k]

        results = []
        for basin_id, score, l3_summary in top_basins:
            basin = basins[basin_id]
            node_entries = list(basin.rho_tree.nodes(data=True))
            node_scores = np.zeros(len(node_entries), dtype=np.float64)
            valid_node_idx: List[int] = []
            valid_node_vecs: List[np.ndarray] = []
            for idx, (_nid, node_data) in enumerate(node_entries):
                emb = node_data.get("embedding")
                if emb is None:
                    continue
                arr = np.asarray(emb, dtype=np.float32).reshape(-1)
                if arr.shape[0] == dim:
                    valid_node_idx.append(idx)
                    valid_node_vecs.append(arr)
            if valid_node_vecs:
                node_mat = np.stack(valid_node_vecs, axis=0)
                node_norms = np.linalg.norm(node_mat, axis=1)
                nz = node_norms > 0.0
                if np.any(nz):
                    nz_mat = node_mat[nz] / node_norms[nz, None]
                    dots = (nz_mat @ query_vec).astype(np.float64, copy=False)
                    nz_indices = np.asarray(valid_node_idx, dtype=np.intp)[nz]
                    node_scores[nz_indices] = dots

            ranked_nodes = [
                (
                    float(node_scores[idx]),
                    int(node_data.get("hops", 999)),
                    node_id,
                    node_data.get("text", ""),
                )
                for idx, (node_id, node_data) in enumerate(node_entries)
            ]
            ranked_nodes.sort(key=lambda x: (-x[0], x[1], str(x[2])))
            hubs: List[str] = []
            neighbors: List[str] = []
            ids: List[str] = []
            for _node_score, _hops, node_id, text in ranked_nodes[:max_nodes_per_basin]:
                ids.append(node_id)
                hubs.append(text)
            results.append(
                {
                    "basin_id": basin_id,
                    "score": score,
                    "l3": l3_summary,
                    "hubs": hubs,
                    "neighbors": neighbors,
                    "node_ids": ids,
                }
            )
        return results
