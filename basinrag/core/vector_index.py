"""FAISS index factory and disk persistence: exact IP for small corpora, HNSW when N grows."""
from __future__ import annotations

import json
import os
from typing import Any, List, Optional, Sequence

import numpy as np

# Keep FlatIP through 2,048 nodes to preserve exact recall on small/medium corpora;
# larger corpora switch to HNSW so vector search stays sub-linear.
HNSW_THRESHOLD = 2048
HNSW_EF_SEARCH = 256
HNSW_EF_CONSTRUCTION = 80
HNSW_M = 32


def build_ip_index(embeddings: np.ndarray):
    import faiss

    if embeddings is None or len(embeddings) == 0:
        return None
    vecs = np.ascontiguousarray(embeddings, dtype=np.float32)
    if vecs.ndim == 1:
        vecs = vecs.reshape(1, -1)
    n, d = vecs.shape
    if n == 0 or d == 0:
        return None
    faiss.normalize_L2(vecs)
    if n > HNSW_THRESHOLD:
        index: Any = faiss.IndexHNSWFlat(d, HNSW_M, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efSearch = HNSW_EF_SEARCH
        index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
        index.add(vecs)
        return index
    index = faiss.IndexFlatIP(d)
    index.add(vecs)
    return index


class VectorIndex:
    """FAISS inner-product index paired with ordered node IDs and disk persistence."""

    def __init__(
        self,
        index: Any,
        node_ids: Sequence[str],
        dimension: Optional[int] = None,
    ) -> None:
        self.index = index
        self.node_ids: List[str] = [str(nid) for nid in node_ids]
        self.dimension: int = int(
            dimension if dimension is not None else getattr(index, "d", 0)
        )

    @property
    def ntotal(self) -> int:
        if self.index is None:
            return 0
        return int(getattr(self.index, "ntotal", 0))

    @classmethod
    def build(
        cls,
        embeddings: np.ndarray,
        node_ids: Sequence[str],
    ) -> Optional["VectorIndex"]:
        ids = [str(nid) for nid in node_ids]
        if embeddings is None or len(embeddings) == 0 or not ids:
            return None
        vecs = np.ascontiguousarray(embeddings, dtype=np.float32)
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)
        if vecs.ndim != 2 or vecs.shape[0] != len(ids) or vecs.shape[1] <= 0:
            raise ValueError(
                "Embedding matrix shape must match node_ids count with positive dimension"
            )
        if len(ids) != len(set(ids)):
            raise ValueError("VectorIndex node_ids must be unique")
        index = build_ip_index(vecs)
        if index is None:
            return None
        return cls(index=index, node_ids=ids, dimension=int(vecs.shape[1]))

    def clone_and_add(
        self,
        new_embeddings: np.ndarray,
        new_node_ids: Sequence[str],
    ) -> Optional["VectorIndex"]:
        """Clone the underlying FAISS index and append vectors without mutating self.

        Returns ``None`` when the corpus crosses ``HNSW_THRESHOLD``, dimensions
        differ, IDs overlap, or cloning is unsupported so callers can rebuild.
        """
        import faiss

        if self.index is None:
            return None
        new_ids = [str(nid) for nid in new_node_ids]
        if not new_ids:
            try:
                cloned = faiss.clone_index(self.index)
            except Exception:
                return None
            if hasattr(cloned, "hnsw"):
                cloned.hnsw.efSearch = HNSW_EF_SEARCH
            return VectorIndex(cloned, list(self.node_ids), dimension=self.dimension)

        vecs = np.ascontiguousarray(new_embeddings, dtype=np.float32)
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)
        if vecs.ndim != 2 or vecs.shape[0] != len(new_ids) or vecs.shape[1] != self.dimension:
            return None
        if not np.isfinite(vecs).all():
            return None

        existing_count = self.ntotal
        if existing_count != len(self.node_ids):
            return None
        # Crossing the FlatIP -> HNSW boundary requires rebuilding as HNSW.
        if existing_count <= HNSW_THRESHOLD < existing_count + len(new_ids):
            return None
        existing_set = set(self.node_ids)
        if len(new_ids) != len(set(new_ids)) or any(nid in existing_set for nid in new_ids):
            return None

        try:
            cloned = faiss.clone_index(self.index)
            faiss.normalize_L2(vecs)
            cloned.add(vecs)
        except Exception:
            return None
        if hasattr(cloned, "hnsw"):
            cloned.hnsw.efSearch = HNSW_EF_SEARCH
        return VectorIndex(
            cloned,
            list(self.node_ids) + new_ids,
            dimension=self.dimension,
        )

    def save(self, index_path: str, ids_path: str) -> None:
        """Persist the FAISS index binary and ordered node_ids JSON with metadata."""
        import faiss

        if self.index is None:
            raise ValueError("Cannot save an empty VectorIndex")
        ntotal = int(getattr(self.index, "ntotal", 0))
        dim = int(getattr(self.index, "d", self.dimension))
        if ntotal <= 0 or ntotal != len(self.node_ids):
            raise ValueError(
                f"VectorIndex ntotal ({ntotal}) does not match node_ids count ({len(self.node_ids)})"
            )
        if len(self.node_ids) != len(set(self.node_ids)):
            raise ValueError("VectorIndex node_ids must be unique")
        if dim <= 0:
            raise ValueError("VectorIndex dimension must be positive")

        os.makedirs(os.path.dirname(os.path.abspath(index_path)), exist_ok=True)
        os.makedirs(os.path.dirname(os.path.abspath(ids_path)), exist_ok=True)
        try:
            faiss.write_index(self.index, index_path)
        except Exception:
            if not hasattr(faiss, "serialize_index"):
                raise
            raw = faiss.serialize_index(self.index)
            with open(index_path, "wb") as stream:
                stream.write(raw.tobytes())

        payload = {
            "dimension": dim,
            "count": ntotal,
            "node_ids": list(self.node_ids),
        }
        with open(ids_path, "w", encoding="utf-8") as stream:
            json.dump(payload, stream)

    @classmethod
    def load(
        cls,
        index_path: str,
        ids_path: str,
        *,
        expected_dim: Optional[int] = None,
        expected_count: Optional[int] = None,
        expected_ids: Optional[Sequence[str]] = None,
    ) -> "VectorIndex":
        """Load and validate a persisted FAISS index and ordered node IDs."""
        import faiss

        if not os.path.isfile(index_path):
            raise FileNotFoundError(index_path)
        if not os.path.isfile(ids_path):
            raise FileNotFoundError(ids_path)

        with open(ids_path, "r", encoding="utf-8") as stream:
            raw_ids = json.load(stream)

        declared_dim: Optional[int] = None
        declared_count: Optional[int] = None
        if isinstance(raw_ids, dict):
            node_ids_raw = raw_ids.get("node_ids")
            if raw_ids.get("dimension") is not None:
                declared_dim = int(raw_ids["dimension"])
            if raw_ids.get("count") is not None:
                declared_count = int(raw_ids["count"])
        elif isinstance(raw_ids, list):
            node_ids_raw = raw_ids
        else:
            raise ValueError("Invalid faiss_ids.json format")

        if not isinstance(node_ids_raw, list) or not node_ids_raw:
            raise ValueError("faiss_ids.json must contain a non-empty list of node_ids")
        node_ids = [str(nid) for nid in node_ids_raw]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("faiss_ids.json contains duplicate node_ids")

        try:
            index = faiss.read_index(index_path)
        except Exception:
            if not hasattr(faiss, "deserialize_index"):
                raise
            with open(index_path, "rb") as stream:
                buf = np.frombuffer(stream.read(), dtype=np.uint8)
            index = faiss.deserialize_index(buf)

        dim = int(getattr(index, "d", 0))
        ntotal = int(getattr(index, "ntotal", 0))
        if dim <= 0 or ntotal <= 0:
            raise ValueError("Persisted FAISS index is empty or has invalid dimension")
        if ntotal != len(node_ids):
            raise ValueError(
                f"Persisted FAISS ntotal ({ntotal}) does not match faiss_ids count ({len(node_ids)})"
            )
        if declared_dim is not None and dim != declared_dim:
            raise ValueError(
                f"Persisted FAISS dimension ({dim}) does not match declared dimension ({declared_dim})"
            )
        if declared_count is not None and ntotal != declared_count:
            raise ValueError(
                f"Persisted FAISS count ({ntotal}) does not match declared count ({declared_count})"
            )
        if expected_dim is not None and dim != int(expected_dim):
            raise ValueError(
                f"Persisted FAISS dimension ({dim}) does not match expected dimension ({expected_dim})"
            )
        if expected_count is not None and ntotal != int(expected_count):
            raise ValueError(
                f"Persisted FAISS count ({ntotal}) does not match expected count ({expected_count})"
            )
        if expected_ids is not None:
            expected_list = [str(nid) for nid in expected_ids]
            if len(expected_list) != len(node_ids) or set(expected_list) != set(node_ids):
                raise ValueError("Persisted FAISS node_ids do not match snapshot node IDs")

        if hasattr(index, "hnsw"):
            index.hnsw.efSearch = HNSW_EF_SEARCH
        return cls(index=index, node_ids=node_ids, dimension=dim)
