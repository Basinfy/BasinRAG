"""Cross-branch integration tests across core perf, storage/FAISS, AST/runtime, and eval."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from basinrag.core.persistence import (
    COMPACT_BASINS_FILENAME,
    FAISS_IDS_FILENAME,
    FAISS_INDEX_FILENAME,
)
from basinrag.core.topology import BasinTopologyEngine
from basinrag.factory import BasinRAG, BasinRAGConfig
from basinrag.indexer.ingestor import BasinIngestor, TokenAwareTextSplitter
from basinrag.retriever.fusion import index_is_flat
from basinrag.retriever.local_search import compute_hub_threshold


class _DeterministicHashEncoder:
    """Fast deterministic 8-d unit-vector encoder that records encoded texts."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.encoded_batches: list[list[str]] = []

    def encode(self, texts: Any, **_kwargs: Any) -> np.ndarray:
        if isinstance(texts, str):
            items = [texts]
            single = True
        else:
            items = list(texts)
            single = False
        self.encoded_batches.append(items)
        vecs = np.zeros((len(items), self.dim), dtype=np.float32)
        for row, text in enumerate(items):
            digest = hashlib.sha256(str(text).encode("utf-8")).digest()
            raw = np.frombuffer(digest[: self.dim * 4], dtype=np.uint32).astype(np.float32)
            raw = (raw % 1000) / 1000.0 + 0.05
            vecs[row] = raw / np.linalg.norm(raw)
        return vecs[0] if single else vecs


def _make_real_ingestor(encoder: _DeterministicHashEncoder) -> BasinIngestor:
    """Build a real BasinIngestor instance without downloading HF weights."""
    ingestor = BasinIngestor.__new__(BasinIngestor)
    ingestor.encoder = encoder
    ingestor.model_revision = "a" * 40
    ingestor.chunk_size = 512
    ingestor.chunk_overlap = 64
    ingestor.embedding_batch_size = 32
    ingestor.encoding = None
    ingestor.last_ingest_status = {}
    ingestor._directory_ingesting = False
    ingestor.splitter = TokenAwareTextSplitter(chunk_size=512, chunk_overlap=64)
    return ingestor


def test_python_directory_incremental_ingest_sync_and_cold_reload(tmp_path: Path, monkeypatch):
    """Verify .py AST ingest + incremental sync + structural edges + compact FAISS/CSR reload."""
    pytest.importorskip("faiss")

    repo = tmp_path / "mini_pkg"
    repo.mkdir()
    helpers_py = repo / "helpers.py"
    service_py = repo / "service.py"
    extra_py = repo / "extra.py"

    helpers_py.write_text(
        "def normalize_token(value: str) -> str:\n"
        "    return value.strip().lower()\n",
        encoding="utf-8",
    )
    service_py.write_text(
        "import helpers\n\n"
        "class SearchService:\n"
        "    def run(self, raw: str) -> str:\n"
        "        return helpers.normalize_token(raw)\n",
        encoding="utf-8",
    )

    storage = tmp_path / "store"
    encoder = _DeterministicHashEncoder()
    monkeypatch.setattr(
        "basinrag.factory.BasinIngestor",
        lambda *args, **kwargs: _make_real_ingestor(encoder),
    )

    cfg = BasinRAGConfig(
        storage_dir=str(storage),
        encoder_model="BAAI/bge-base-en-v1.5",
        encoder_revision="a" * 40,
        use_rerank=False,
    )
    rag = BasinRAG(cfg)

    # 1. Directory ingest must discover .py files natively and build AST + structural edges.
    count_initial = rag.ingest(str(repo))
    assert count_initial >= 4
    symbols = {
        (data.get("metadata") or {}).get("symbol", "")
        for _, data in rag.engine.graph.nodes(data=True)
    }
    assert any(s.endswith("::normalize_token") for s in symbols)
    assert any(s.endswith("::SearchService") for s in symbols)
    assert any(s.endswith("::SearchService.run") for s in symbols)

    edge_types = {
        edata.get("type")
        for _, _, edata in rag.engine.graph.edges(data=True)
    }
    edge_flags = {
        k
        for _, _, edata in rag.engine.graph.edges(data=True)
        for k in ("contains", "calls", "import")
        if edata.get(k) or edata.get("type") == k
    }
    assert "contains" in edge_flags
    assert "calls" in edge_flags or "calls" in edge_types
    assert "import" in edge_flags or "import" in edge_types

    # 2. Additive ingest of a new .py file must NOT re-encode untouched helpers.py/service.py.
    encoder.encoded_batches.clear()
    extra_py.write_text(
        "def summarize_metrics(items):\n"
        "    return normalize_token(str(len(items)))\n",
        encoding="utf-8",
    )
    added = rag.ingest(str(repo))
    assert added >= 1
    encoded_flat = "\n".join(t for batch in encoder.encoded_batches for t in batch)
    assert "summarize_metrics" in encoded_flat
    assert "SearchService" not in encoded_flat

    # 3. Incremental sync after modifying helpers.py updates only helpers.py and preserves service.py.
    encoder.encoded_batches.clear()
    helpers_py.write_text(
        "def normalize_token(value: str) -> str:\n"
        "    return value.strip().lower().replace('-', '_')\n",
        encoding="utf-8",
    )
    synced = rag.sync(str(repo))
    assert synced >= 1
    synced_flat = "\n".join(t for batch in encoder.encoded_batches for t in batch)
    assert "replace('-', '_')" in synced_flat
    assert "SearchService" not in synced_flat
    assert "summarize_metrics" not in synced_flat

    # 4. Persisted snapshot has compact basins/basins.json + faiss.index + CSR-only BM25 on cold load.
    active = Path(rag.persistence.active_dir())
    assert (active / "basins" / COMPACT_BASINS_FILENAME).is_file()
    assert (active / FAISS_INDEX_FILENAME).is_file()
    assert (active / FAISS_IDS_FILENAME).is_file()
    rag.engine.close_stores()

    cold = BasinRAG(cfg)
    assert cold.load() is True
    assert cold.engine.bm25 is not None
    assert cold.engine.bm25._raw_postings is None
    assert getattr(cold.engine, "vector_index", None) is not None

    packet = cold.brief("normalize_token SearchService", search_type="hybrid", top_k=5)
    assert packet.hubs
    context = packet.as_context(max_tokens=300)
    assert context
    cold.engine.close_stores()


def test_is_flat_cache_tracks_incremental_flat_to_chunked_and_back(tmp_path: Path, monkeypatch):
    """Verify O(1) is_flat() stays accurate across flat -> chunked -> flat incremental updates."""
    docs = tmp_path / "docs"
    docs.mkdir()
    short_doc = docs / "short.txt"
    long_doc = docs / "long.txt"
    short_doc.write_text("Single short document for flat corpus detection.", encoding="utf-8")

    encoder = _DeterministicHashEncoder()
    monkeypatch.setattr(
        "basinrag.factory.BasinIngestor",
        lambda *args, **kwargs: _make_real_ingestor(encoder),
    )

    cfg = BasinRAGConfig(
        storage_dir=str(tmp_path / "store"),
        encoder_model="BAAI/bge-base-en-v1.5",
        encoder_revision="a" * 40,
        use_rerank=False,
    )
    rag = BasinRAG(cfg)
    rag.ingest(str(docs))
    assert rag.engine.is_flat() is True
    assert index_is_flat(rag.engine) is True

    # Adding a multi-chunk document transitions the index to non-flat.
    long_doc.write_text(
        " ".join(f"Sentence number {i} discusses incremental topology updates." for i in range(180)),
        encoding="utf-8",
    )
    rag.ingest(str(docs))
    assert rag.engine.is_flat() is False
    assert index_is_flat(rag.engine) is False

    # Removing the long document via sync transitions back to flat.
    os.remove(long_doc)
    rag.sync(str(docs))
    assert rag.engine.is_flat() is True
    assert index_is_flat(rag.engine) is True
    rag.engine.close_stores()


def test_invalidate_caches_invalidates_hub_threshold_on_large_graph():
    """Verify engine.invalidate_caches() updates _basinrag_version for graphs > 512 nodes."""
    engine = BasinTopologyEngine(open_stores=False)
    for i in range(600):
        engine.graph.add_node(f"n_{i}", text=f"node {i}", source="s", chunk_index=i)
    for i in range(599):
        engine.graph.add_edge(f"n_{i}", f"n_{i + 1}")

    first = compute_hub_threshold(engine.graph)
    assert first == 50

    # Add superhub edges without adding new nodes (>512 nodes bypasses _adj scan, relies on version).
    for h in range(8):
        for target in range(100, 190):
            engine.graph.add_edge(f"n_{h}", f"n_{target}")
    engine.invalidate_caches()

    second = compute_hub_threshold(engine.graph)
    assert second >= 90
