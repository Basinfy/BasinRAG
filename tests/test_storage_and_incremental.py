"""Tests for FAISS persistence, compact basins.json, single-pass load, incremental sync, and local search."""
from __future__ import annotations

import asyncio
import builtins
import hashlib
import json
import os
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from basinrag.core.ids import make_node_id
from basinrag.core.persistence import (
    BasinPersistence,
    COMPACT_BASINS_FILENAME,
    COMPACT_BASINS_FORMAT,
    FAISS_IDS_FILENAME,
    FAISS_INDEX_FILENAME,
    basin_filename,
    dump_graph,
    snapshot_without_embeddings,
)
from basinrag.core.topology import BasinTopologyEngine
from basinrag.core.vector_index import VectorIndex
from basinrag.factory import BasinRAG, BasinRAGConfig, _default_max_concurrency
from basinrag.indexer.bm25 import BM25Index
from basinrag.indexer.condensation import node_layers
from basinrag.retriever.briefing import BriefingPacket
from basinrag.retriever.local_search import (
    TopologicalLocalSearch,
    compute_hub_penalized_flux,
    compute_hub_threshold,
)


def _make_chunk(source: str, index: int, text: str, vec: list[float]) -> dict:
    layers = node_layers(text)
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0:
        arr = arr / norm
    return {
        "id": make_node_id(source, index, text),
        "text": text,
        "embedding": arr,
        "source": source,
        "chunk_index": index,
        "l1": layers["l1"],
        "l2": layers["l2"],
        "metadata": {"doc_id": source, "section": f"sec-{index}"},
    }


def _v3_meta(source_file_hashes=None):
    return {
        "format_version": 3,
        "encoder_model": "unconfigured",
        "encoder_revision": "a" * 40,
        "tokenizer": "unconfigured",
        "tokenizer_revision": "a" * 40,
        "reranker_revision": "disabled",
        "chunking_mode": "adaptive",
        "chunk_policy_version": 2,
        "chunk_size": 512,
        "chunk_overlap": 0,
        "chunk_size_tokens": None,
        "chunk_overlap_tokens": None,
        "adaptive_threshold_chars": 4000,
        "ranking_mode": "hybrid_rrf",
        "bm25_stemming": False,
        "bm25_stemmer_version": "disabled",
        "sources": {},
        "source_file_hashes": source_file_hashes or {},
    }


def test_vector_index_save_load_roundtrip_and_clone_add(tmp_path, monkeypatch):
    faiss = pytest.importorskip("faiss")
    vecs = np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    ids = ["n0", "n1", "n2"]

    # FlatIP roundtrip
    flat_vi = VectorIndex.build(vecs, ids)
    assert flat_vi is not None
    assert isinstance(flat_vi.index, faiss.IndexFlatIP)
    idx_path = str(tmp_path / "flat" / FAISS_INDEX_FILENAME)
    ids_path = str(tmp_path / "flat" / FAISS_IDS_FILENAME)
    flat_vi.save(idx_path, ids_path)

    loaded_flat = VectorIndex.load(
        idx_path, ids_path, expected_dim=4, expected_count=3, expected_ids=ids
    )
    assert loaded_flat.node_ids == ids
    assert loaded_flat.dimension == 4
    assert loaded_flat.ntotal == 3
    D, I = loaded_flat.index.search(np.asarray([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32), 1)
    assert loaded_flat.node_ids[int(I[0, 0])] == "n1"
    assert D[0, 0] == pytest.approx(1.0)

    # Validation rejects mismatches
    with pytest.raises(ValueError, match="dimension"):
        VectorIndex.load(idx_path, ids_path, expected_dim=8)
    with pytest.raises(ValueError, match="count"):
        VectorIndex.load(idx_path, ids_path, expected_count=2)
    with pytest.raises(ValueError, match="node_ids"):
        VectorIndex.load(idx_path, ids_path, expected_ids=["n0", "n1", "other"])
    with pytest.raises(FileNotFoundError):
        VectorIndex.load(str(tmp_path / "missing.index"), ids_path)

    # HNSW roundtrip + immutable clone_and_add
    monkeypatch.setattr("basinrag.core.vector_index.HNSW_THRESHOLD", 2)
    hnsw_vi = VectorIndex.build(vecs, ids)
    assert hnsw_vi is not None
    assert isinstance(hnsw_vi.index, faiss.IndexHNSWFlat)
    hnsw_idx_path = str(tmp_path / "hnsw" / FAISS_INDEX_FILENAME)
    hnsw_ids_path = str(tmp_path / "hnsw" / FAISS_IDS_FILENAME)
    hnsw_vi.save(hnsw_idx_path, hnsw_ids_path)

    loaded_hnsw = VectorIndex.load(hnsw_idx_path, hnsw_ids_path, expected_dim=4, expected_count=3)
    assert isinstance(loaded_hnsw.index, faiss.IndexHNSWFlat)
    assert loaded_hnsw.ntotal == 3

    extended = loaded_hnsw.clone_and_add(
        np.asarray([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
        ["n3"],
    )
    assert extended is not None
    assert loaded_hnsw.ntotal == 3  # original stays immutable
    assert extended.ntotal == 4
    assert extended.node_ids == ["n0", "n1", "n2", "n3"]
    D2, I2 = extended.index.search(np.asarray([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), 1)
    assert extended.node_ids[int(I2[0, 0])] == "n3"
    assert D2[0, 0] == pytest.approx(1.0)

    # Duplicate IDs or crossing HNSW_THRESHOLD return None so caller rebuilds safely
    assert extended.clone_and_add(np.asarray([[1, 0, 0, 0]], dtype=np.float32), ["n0"]) is None
    assert flat_vi.clone_and_add(np.asarray([[0, 0, 0, 1]], dtype=np.float32), ["n3"]) is not None
    monkeypatch.setattr("basinrag.core.vector_index.HNSW_THRESHOLD", 3)
    assert flat_vi.clone_and_add(np.asarray([[0, 0, 0, 1]], dtype=np.float32), ["n3"]) is None


def test_cold_load_skips_hnsw_rebuild_and_checks_faiss_checksum(tmp_path, monkeypatch):
    faiss = pytest.importorskip("faiss")
    monkeypatch.setattr("basinrag.core.vector_index.HNSW_THRESHOLD", 2)

    chunks = [
        _make_chunk("a.txt", 0, "alpha quantum physics", [1.0, 0.0, 0.0, 0.0]),
        _make_chunk("b.txt", 0, "beta organic chemistry", [0.0, 1.0, 0.0, 0.0]),
        _make_chunk("c.txt", 0, "gamma molecular biology", [0.0, 0.0, 1.0, 0.0]),
        _make_chunk("d.txt", 0, "delta astrophysics stars", [0.0, 0.0, 0.0, 1.0]),
    ]
    storage = str(tmp_path / "faiss-persist")
    engine = BasinTopologyEngine(storage_dir=str(tmp_path / "build-eng"))
    engine.build_graph(chunks)
    engine.partition_into_basins()
    persistence = BasinPersistence(storage)
    assert persistence.save_topology(engine)

    active = persistence.active_dir()
    assert os.path.isfile(os.path.join(active, FAISS_INDEX_FILENAME))
    assert os.path.isfile(os.path.join(active, FAISS_IDS_FILENAME))
    with open(os.path.join(active, "meta.json"), encoding="utf-8") as stream:
        meta = json.load(stream)
    assert FAISS_INDEX_FILENAME in meta["artifact_sha256"]
    assert FAISS_IDS_FILENAME in meta["artifact_sha256"]

    # Cold load into a fresh engine and prove TopologicalLocalSearch does NOT call build_ip_index
    loaded = BasinTopologyEngine(storage_dir=str(tmp_path / "loaded-eng"), open_stores=False)
    try:
        assert persistence.load_topology(loaded)
        assert loaded.vector_index is not None
        assert isinstance(loaded.vector_index.index, faiss.IndexHNSWFlat)

        monkeypatch.setattr(
            "basinrag.retriever.local_search.build_ip_index",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("Cold load must reuse persisted FAISS index without rebuilding")
            ),
        )
        local = TopologicalLocalSearch(loaded)
        hits = local.dense_hits(np.asarray([0.0, 0.0, 1.0, 0.0], dtype=np.float32), top_k=2)
        assert hits and hits[0]["id"] == chunks[2]["id"]
    finally:
        engine.close_stores()
        loaded.close_stores()

    # Corrupting faiss.index bytes must fail checksum validation
    with open(os.path.join(active, FAISS_INDEX_FILENAME), "ab") as stream:
        stream.write(b"tampered")
    corrupt_engine = BasinTopologyEngine(open_stores=False)
    with pytest.raises(ValueError, match="Checksum ausente ou inválido"):
        persistence.load_topology(corrupt_engine)


def test_faiss_deserialization_error_falls_back_to_rebuild(tmp_path, monkeypatch):
    chunks = [
        _make_chunk("a.txt", 0, "first document", [1.0, 0.0, 0.0]),
        _make_chunk("b.txt", 0, "second document", [0.0, 1.0, 0.0]),
    ]
    storage = str(tmp_path / "faiss-fallback")
    engine = BasinTopologyEngine(storage_dir=str(tmp_path / "build-eng"))
    engine.build_graph(chunks)
    engine.partition_into_basins()
    persistence = BasinPersistence(storage)
    assert persistence.save_topology(engine)

    monkeypatch.setattr(
        VectorIndex,
        "load",
        classmethod(lambda cls, *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("corrupt binary"))),
    )
    loaded = BasinTopologyEngine(open_stores=False)
    try:
        assert persistence.load_topology(loaded)
        assert loaded.vector_index is None
        local = TopologicalLocalSearch(loaded)
        hits = local.dense_hits(np.asarray([0.0, 1.0, 0.0], dtype=np.float32), top_k=1)
        assert hits and hits[0]["id"] == chunks[1]["id"]
    finally:
        engine.close_stores()
        loaded.close_stores()


def test_compact_basins_json_single_file_no_text_duplication_and_lossless_rehydration(tmp_path):
    chunks = []
    unique_markers = []
    for doc_idx in range(25):
        marker = f"UNIQUE_BODY_MARKER_{doc_idx:03d}_DO_NOT_DUPLICATE_IN_BASINS_JSON"
        unique_markers.append(marker)
        vec = [0.0] * 8
        vec[doc_idx % 8] = 1.0
        chunks.append(_make_chunk(f"doc_{doc_idx:02d}.txt", 0, f"Intro {marker}", vec))
        chunks.append(_make_chunk(f"doc_{doc_idx:02d}.txt", 1, f"Details {marker}", vec))

    storage = str(tmp_path / "compact-basins")
    engine = BasinTopologyEngine(storage_dir=str(tmp_path / "eng"))
    engine.build_graph(chunks)
    engine.partition_into_basins()
    assert len(engine.basins) == 25

    # Attach an LLM L3 summary on one basin to verify lossless roundtrip
    sample_bid = next(iter(engine.basins))
    engine.basins[sample_bid].rho_tree.nodes[sample_bid]["l3_summary"] = "Custom LLM L3 synthesis"
    engine.basins[sample_bid].rho_tree.nodes[sample_bid]["l3_source"] = "llm"

    persistence = BasinPersistence(storage)
    assert persistence.save_topology(engine)

    # Verify single compact basins/basins.json file (not 25 files!) and zero duplicated chunk body text
    basin_files = os.listdir(persistence.basins_dir)
    assert basin_files == [COMPACT_BASINS_FILENAME]
    compact_path = os.path.join(persistence.basins_dir, COMPACT_BASINS_FILENAME)
    raw_text = open(compact_path, encoding="utf-8").read()
    for marker in unique_markers:
        assert marker not in raw_text

    parsed = json.loads(raw_text)
    assert parsed["format"] == COMPACT_BASINS_FORMAT
    assert len(parsed["basins"]) == 25

    loaded = BasinTopologyEngine(open_stores=False)
    try:
        assert persistence.load_topology(loaded)
        assert len(loaded.basins) == 25
        for bid, orig_basin in engine.basins.items():
            restored = loaded.basins[bid]
            assert restored.source == orig_basin.source
            assert restored.cohesion == pytest.approx(orig_basin.cohesion)
            assert set(restored.rho_tree.nodes) == set(orig_basin.rho_tree.nodes)
            assert set(restored.rho_tree.edges) == set(orig_basin.rho_tree.edges)
            for nid in orig_basin.rho_tree.nodes:
                assert restored.rho_tree.nodes[nid]["text"] == orig_basin.rho_tree.nodes[nid]["text"]
                assert restored.rho_tree.nodes[nid]["hops"] == orig_basin.rho_tree.nodes[nid]["hops"]
                assert restored.rho_tree.nodes[nid]["metadata"] == orig_basin.rho_tree.nodes[nid]["metadata"]
                assert "embedding" in restored.rho_tree.nodes[nid]
        assert loaded.basins[sample_bid].rho_tree.nodes[sample_bid]["l3_summary"] == "Custom LLM L3 synthesis"
        assert loaded.basins[sample_bid].rho_tree.nodes[sample_bid]["l3_source"] == "llm"
    finally:
        engine.close_stores()
        loaded.close_stores()


def test_legacy_per_basin_directory_snapshot_still_loads(tmp_path):
    """Ensure 100% backward compatibility with legacy v3 snapshots using basins/<hash>.json and no FAISS."""
    chunks = [
        _make_chunk("legacy_a.txt", 0, "legacy alpha paragraph", [1.0, 0.0, 0.0]),
        _make_chunk("legacy_a.txt", 1, "legacy alpha continuation", [0.95, 0.05, 0.0]),
        _make_chunk("legacy_b.txt", 0, "legacy beta document", [0.0, 1.0, 0.0]),
    ]
    engine = BasinTopologyEngine(storage_dir=str(tmp_path / "src-eng"))
    engine.build_graph(chunks)
    engine.partition_into_basins()
    bm25 = BM25Index()
    node_ids = list(engine.graph.nodes)
    bm25.build(node_ids, [engine.graph.nodes[n]["text"] for n in node_ids])
    engine.bm25 = bm25

    storage = str(tmp_path / "legacy-v3")
    build_id = "1" * 32
    build_dir = os.path.join(storage, "builds", build_id)
    basins_dir = os.path.join(build_dir, "basins")
    os.makedirs(basins_dir, exist_ok=True)

    embeddings = np.array([engine.graph.nodes[n]["embedding"] for n in node_ids], dtype=np.float32)
    with open(os.path.join(build_dir, "node_ids.json"), "w", encoding="utf-8") as f:
        json.dump(node_ids, f)
    np.savez_compressed(os.path.join(build_dir, "embeddings.npz"), vectors=embeddings)
    with open(os.path.join(build_dir, "graph.json"), "w", encoding="utf-8") as f:
        json.dump(dump_graph(snapshot_without_embeddings(engine.graph)), f)
    engine.successor.backup_to(os.path.join(build_dir, "successor.db"))
    engine.attractor_of.backup_to(os.path.join(build_dir, "attractor.db"))
    engine.bm25.save(os.path.join(build_dir, "bm25.json"), build_id=build_id)

    legacy_rel_paths = [
        "node_ids.json", "embeddings.npz", "graph.json",
        "successor.db", "attractor.db", "bm25.json",
    ]
    for bid, basin in engine.basins.items():
        bdata = dump_graph(snapshot_without_embeddings(basin.rho_tree))
        bdata["_meta"] = {"basin_id": bid, "source": basin.source, "cohesion": basin.cohesion}
        fname = basin_filename(bid)
        with open(os.path.join(basins_dir, fname), "w", encoding="utf-8") as f:
            json.dump(bdata, f)
        legacy_rel_paths.append(f"basins/{fname}")

    artifact_sha256 = {
        rel: hashlib.sha256(open(os.path.join(build_dir, *rel.split("/")), "rb").read()).hexdigest()
        for rel in legacy_rel_paths
    }
    meta = {
        "buildId": build_id,
        "index_schema_version": 3,
        "section_size": 20,
        "encoder_model": "unconfigured",
        "node_count": len(node_ids),
        "embedding_dimension": int(embeddings.shape[1]),
        "index_metadata": _v3_meta(),
        "artifact_sha256": artifact_sha256,
    }
    with open(os.path.join(build_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    with open(os.path.join(storage, "current.json"), "w", encoding="utf-8") as f:
        json.dump({"build_id": build_id}, f)

    persistence = BasinPersistence(storage)
    loaded = BasinTopologyEngine(open_stores=False)
    try:
        assert persistence.load_topology(loaded)
        assert loaded.graph.number_of_nodes() == 3
        assert len(loaded.basins) == 2
        assert loaded.vector_index is None  # legacy build had no persisted FAISS
        local = TopologicalLocalSearch(loaded)
        hits = local.dense_hits(np.asarray([0.0, 1.0, 0.0], dtype=np.float32), top_k=1)
        assert hits and hits[0]["id"] == chunks[2]["id"]
    finally:
        engine.close_stores()
        loaded.close_stores()


def test_load_topology_single_pass_parses_artifacts_once(tmp_path, monkeypatch):
    chunks = [
        _make_chunk("doc1.txt", 0, "single pass alpha", [1.0, 0.0, 0.0]),
        _make_chunk("doc1.txt", 1, "single pass beta", [0.9, 0.1, 0.0]),
        _make_chunk("doc2.txt", 0, "single pass gamma", [0.0, 1.0, 0.0]),
    ]
    storage = str(tmp_path / "single-pass")
    engine = BasinTopologyEngine(storage_dir=str(tmp_path / "eng"))
    engine.build_graph(chunks)
    engine.partition_into_basins()
    persistence = BasinPersistence(storage)
    assert persistence.save_topology(engine)

    open_counts: dict[str, int] = {}
    parse_counts: dict[str, int] = {}
    real_open = builtins.open
    real_json_load = json.load
    real_json_loads = json.loads

    def tracked_open(file, *args, **kwargs):
        if isinstance(file, (str, os.PathLike)):
            norm = str(file).replace("\\", "/")
            for target in ("graph.json", "basins/basins.json", "bm25.json", "node_ids.json", "meta.json"):
                if norm.endswith("/" + target) or norm == target:
                    open_counts[target] = open_counts.get(target, 0) + 1
        return real_open(file, *args, **kwargs)

    def tracked_json_load(fp, *args, **kwargs):
        name = str(getattr(fp, "name", "")).replace("\\", "/")
        for target in ("graph.json", "basins/basins.json", "bm25.json", "node_ids.json", "meta.json"):
            if name.endswith("/" + target) or name == target:
                parse_counts[target] = parse_counts.get(target, 0) + 1
        return real_json_load(fp, *args, **kwargs)

    def tracked_json_loads(s, *args, **kwargs):
        res = real_json_loads(s, *args, **kwargs)
        if isinstance(res, dict):
            if "nodes" in res and ("links" in res or "edges" in res):
                parse_counts["graph.json"] = parse_counts.get("graph.json", 0) + 1
            elif res.get("format") == COMPACT_BASINS_FORMAT:
                parse_counts["basins/basins.json"] = parse_counts.get("basins/basins.json", 0) + 1
            elif "postings" in res and "doc_ids" in res:
                parse_counts["bm25.json"] = parse_counts.get("bm25.json", 0) + 1
        elif isinstance(res, list) and len(res) == 3 and all(isinstance(x, str) for x in res):
            parse_counts["node_ids.json"] = parse_counts.get("node_ids.json", 0) + 1
        return res

    monkeypatch.setattr(builtins, "open", tracked_open)
    monkeypatch.setattr(json, "load", tracked_json_load)
    monkeypatch.setattr(json, "loads", tracked_json_loads)

    loaded = BasinTopologyEngine(open_stores=False)
    try:
        assert persistence.load_topology(loaded)
        assert loaded.graph.number_of_nodes() == 3
    finally:
        engine.close_stores()
        loaded.close_stores()

    for artifact in ("graph.json", "basins/basins.json", "bm25.json", "node_ids.json", "meta.json"):
        assert open_counts.get(artifact, 0) == 1, f"{artifact} opened {open_counts.get(artifact)} times"
        assert parse_counts.get(artifact, 0) == 1, f"{artifact} parsed {parse_counts.get(artifact)} times"


def test_vectorized_exact_filtered_hits_matches_scalar_reference():
    rng = np.random.default_rng(42)
    dim = 16
    g = nx.Graph()
    allowed: set[str] = set()
    for i in range(120):
        vec = rng.normal(size=dim).astype(np.float32)
        nid = f"node_{i:03d}"
        g.add_node(nid, text=f"text {i}", embedding=vec)
        allowed.add(nid)

    # Add edge cases: exact tie, zero vector, missing embedding, wrong dimension, non-member
    tie_vec = np.ones(dim, dtype=np.float32)
    g.add_node("tie_b", text="tie b", embedding=tie_vec)
    g.add_node("tie_a", text="tie a", embedding=tie_vec)
    g.add_node("zero_vec", text="zero", embedding=np.zeros(dim, dtype=np.float32))
    g.add_node("no_emb", text="none")
    allowed.update({"tie_b", "tie_a", "zero_vec", "no_emb", "bad_dim", "missing_node"})

    engine = SimpleNamespace(graph=g, vector_index=None)
    local = TopologicalLocalSearch(engine)
    # Inject mismatched dimension after FAISS init to verify _exact_filtered_hits guards it cleanly
    g.add_node("bad_dim", text="bad", embedding=np.ones(4, dtype=np.float32))
    query = rng.normal(size=dim).astype(np.float32)

    # Scalar reference matching exact legacy semantics
    q_norm = query / float(np.linalg.norm(query))
    expected = []
    for nid in allowed:
        if nid not in g:
            continue
        emb = g.nodes[nid].get("embedding")
        if emb is None:
            continue
        v = np.asarray(emb, dtype=np.float32).reshape(-1)
        if v.shape != q_norm.shape:
            continue
        vn = float(np.linalg.norm(v))
        if vn <= 0.0:
            continue
        expected.append((nid, float(np.dot(q_norm, v / vn))))
    expected.sort(key=lambda item: (-item[1], item[0]))

    for k in (5, 15, 80):
        actual = local._exact_filtered_hits(query, allowed, top_k=k)
        assert [nid for nid, _ in actual] == [nid for nid, _ in expected[:k]]
        for (_, s_act), (_, s_exp) in zip(actual, expected[:k]):
            assert s_act == pytest.approx(s_exp, abs=1e-5)

    # Zero query or empty filter returns []
    assert local._exact_filtered_hits(np.zeros(dim, dtype=np.float32), allowed, top_k=5) == []
    assert local._exact_filtered_hits(query, set(), top_k=5) == []


def test_compute_hub_threshold_caching_and_invalidation():
    class CountingGraph(nx.Graph):
        def __init__(self):
            super().__init__()
            self.degree_calls = 0

        @property
        def degree(self):
            self.degree_calls += 1
            return super().degree

    g = CountingGraph()
    for i in range(60):
        g.add_edge("hub", f"n_{i}")

    first = compute_hub_threshold(g)
    assert first >= 50
    calls_after_first = g.degree_calls
    assert calls_after_first >= 1

    # Repeated calls with unchanged graph state hit the cache (zero new degree scans)
    for _ in range(5):
        assert compute_hub_threshold(g) == first
    assert g.degree_calls == calls_after_first

    # Mutating graph (adding superhubs to raise p99 above 50) invalidates cache
    for h in range(4):
        for i in range(80):
            g.add_edge(f"superhub_{h}", f"s_{h}_{i}")
    second = compute_hub_threshold(g)
    assert second >= 80
    assert g.degree_calls > calls_after_first
    calls_after_second = g.degree_calls
    assert compute_hub_threshold(g) == second
    assert g.degree_calls == calls_after_second

    # Edge-only mutation (no new nodes) on small graph also invalidates cache
    g.add_edge("n_0", "n_1")
    assert compute_hub_threshold(g) == second
    assert g.degree_calls > calls_after_second

    # Docstring accuracy + behavior check for compute_hub_penalized_flux
    doc = (compute_hub_penalized_flux.__doc__ or "").lower()
    assert "bfs" in doc and "non-spectral" in doc
    flux = compute_hub_penalized_flux(SimpleNamespace(graph=g), ["n_0"])
    assert "n_0" in flux and flux["n_0"] == 1.0


def test_incremental_ingest_and_sync_reuse_untouched_docs_and_edges(tmp_path, monkeypatch):
    root = tmp_path / "corpus"
    root.mkdir()
    doc1 = root / "doc1.txt"
    doc2 = root / "doc2.txt"
    doc3 = root / "doc3.txt"
    doc1.write_text("doc1 alpha part0 || doc1 alpha part1", encoding="utf-8")
    doc2.write_text("doc2 beta part0 || doc2 beta part1", encoding="utf-8")

    ingested_paths: list[str] = []

    class TrackingIngestor:
        def __init__(self, *args, **kwargs):
            self.encoder = None
            self.model_revision = "a" * 40
            self.last_ingest_status = {}

        def _chunks_for(self, path: str) -> list[dict]:
            abs_p = os.path.abspath(path)
            ingested_paths.append(os.path.normcase(abs_p))
            raw = open(abs_p, encoding="utf-8").read()
            parts = [p.strip() for p in raw.split("||") if p.strip()]
            base_slot = abs(hash(os.path.basename(abs_p))) % 4
            out = []
            for idx, part in enumerate(parts):
                vec = [0.0, 0.0, 0.0, 0.0]
                vec[base_slot] = 1.0
                vec[(base_slot + 1) % 4] = 0.05 * idx
                out.append(_make_chunk(abs_p, idx, part, vec))
            self.last_ingest_status[abs_p] = "ok"
            return out

        def iter_ingest_files(self, paths):
            self.last_ingest_status = {}
            for p in paths:
                yield from self._chunks_for(p)

        def ingest(self, path):
            self.last_ingest_status = {}
            return self._chunks_for(path)

    import basinrag.factory as factory_mod

    segmented_sources: list[set[str]] = []
    real_seq_adaptive = factory_mod.sequential_successor_adaptive

    def spy_seq_adaptive(ordered_ids_by_source, *args, **kwargs):
        segmented_sources.append({os.path.normcase(k) for k in ordered_ids_by_source})
        return real_seq_adaptive(ordered_ids_by_source, *args, **kwargs)

    monkeypatch.setattr("basinrag.factory.BasinIngestor", TrackingIngestor)
    monkeypatch.setattr("basinrag.factory.sequential_successor_adaptive", spy_seq_adaptive)

    storage = str(tmp_path / "inc-storage")
    rag = BasinRAG(BasinRAGConfig(
        storage_dir=storage,
        encoder_model="unconfigured",
        encoder_revision="a" * 40,
        chunk_overlap=0,
        use_rerank=False,
    ))

    # 1. Initial ingest of doc1 + doc2
    assert rag.ingest(str(root)) == 4
    assert rag.engine.graph.number_of_nodes() == 4
    doc1_key = os.path.normcase(os.path.abspath(doc1))
    doc2_key = os.path.normcase(os.path.abspath(doc2))
    doc3_key = os.path.normcase(os.path.abspath(doc3))
    doc1_ids = [n for n, d in rag.engine.graph.nodes(data=True) if os.path.normcase(d["source"]) == doc1_key]
    assert len(doc1_ids) == 2
    assert rag.engine.graph.has_edge(doc1_ids[0], doc1_ids[1])

    # 2. Additive ingest of doc3: untouched doc1 & doc2 must NOT be re-encoded or re-segmented
    ingested_paths.clear()
    segmented_sources.clear()
    doc3.write_text("doc3 gamma part0 || doc3 gamma part1", encoding="utf-8")

    assert rag.ingest(str(root)) == 2
    assert ingested_paths == [doc3_key]
    assert segmented_sources == [{doc3_key}]
    assert rag.engine.graph.number_of_nodes() == 6
    assert rag.engine.graph.has_edge(doc1_ids[0], doc1_ids[1])
    assert rag.engine.vector_index is not None
    assert rag.engine.vector_index.ntotal == 6

    # 3. Modify ONLY doc2 and sync: doc1 & doc3 must NOT be re-encoded or re-segmented
    ingested_paths.clear()
    segmented_sources.clear()
    doc2.write_text("doc2 UPDATED omega", encoding="utf-8")

    assert rag.sync(str(root)) == 1
    assert ingested_paths == [doc2_key]
    assert segmented_sources == [{doc2_key}]
    assert rag.engine.graph.number_of_nodes() == 5
    assert rag.engine.graph.has_edge(doc1_ids[0], doc1_ids[1])
    texts = {d["text"] for _, d in rag.engine.graph.nodes(data=True)}
    assert "doc2 UPDATED omega" in texts
    assert "doc2 beta part0" not in texts
    assert "doc3 gamma part0" in texts

    # 4. Delete doc3 and sync: zero re-encoding, zero re-segmentation of doc1/doc2
    ingested_paths.clear()
    segmented_sources.clear()
    doc3.unlink()

    assert rag.sync(str(root)) == 0
    assert ingested_paths == []
    assert segmented_sources == []
    assert rag.engine.graph.number_of_nodes() == 3

    # Verify persisted snapshot reloads cleanly with persisted FAISS & compact basins.json
    reloaded = BasinTopologyEngine(open_stores=False)
    try:
        assert rag.persistence.load_topology(reloaded)
        assert reloaded.graph.number_of_nodes() == 3
        assert reloaded.vector_index is not None
        assert reloaded.vector_index.ntotal == 3
        assert os.listdir(rag.persistence.basins_dir) == [COMPACT_BASINS_FILENAME]
    finally:
        reloaded.close_stores()
        rag.engine.close_stores()


def test_configurable_max_concurrency_semaphore(tmp_path, monkeypatch):
    monkeypatch.delenv("BASINRAG_MAX_CONCURRENCY", raising=False)
    default_cfg = BasinRAGConfig.from_env(
        storage_dir=str(tmp_path / "c1"),
        encoder_model="unconfigured",
        encoder_revision="a" * 40,
    )
    assert default_cfg.max_concurrency == _default_max_concurrency()
    assert 2 <= default_cfg.max_concurrency <= 8

    monkeypatch.setenv("BASINRAG_MAX_CONCURRENCY", "6")
    env_cfg = BasinRAGConfig.from_env(
        storage_dir=str(tmp_path / "c2"),
        encoder_model="unconfigured",
        encoder_revision="a" * 40,
    )
    assert env_cfg.max_concurrency == 6
    rag = BasinRAG(env_cfg)

    async def check_sem(instance):
        sem = instance._get_semaphore()
        return sem._value

    assert asyncio.run(check_sem(rag)) == 6

    rag_override = BasinRAG(env_cfg, max_concurrency=3)
    assert rag_override.config.max_concurrency == 3
    assert asyncio.run(check_sem(rag_override)) == 3

    with pytest.raises(ValueError, match="max_concurrency"):
        BasinRAGConfig(
            storage_dir=str(tmp_path / "c3"),
            encoder_model="unconfigured",
            encoder_revision="a" * 40,
            max_concurrency=0,
        )
    with pytest.raises(ValueError, match="max_concurrency"):
        BasinRAG(env_cfg, max_concurrency=0)


def test_budgeted_rag_prompts_with_refs_prunes_redundant_neighbors_and_syncs_refs(tmp_path):
    rag = BasinRAG(BasinRAGConfig(
        storage_dir=str(tmp_path / "prompt-dedup"),
        encoder_model="unconfigured",
        encoder_revision="a" * 40,
        context_window_tokens=1024,
        generation_reserve_tokens=128,
    ))
    rag.llm = SimpleNamespace(count_tokens=lambda s: max(1, len(str(s).split())))

    hub_text = "Superconductors exhibit zero electrical resistance below critical temperature in experiments."
    near_dup = "Superconductors exhibit zero electrical resistance below critical temperature in labs."
    unique_neighbor = "Josephson junctions enable sensitive magnetometers known as SQUIDs."

    packet = BriefingPacket(
        confidence=0.9,
        hubs=[hub_text],
        neighbors=[
            "  " + hub_text + "  ",  # exact normalized duplicate of hub
            near_dup,                 # high-Jaccard near duplicate of hub
            unique_neighbor,          # distinct neighbor (must survive)
            unique_neighbor,          # duplicate of earlier neighbor (must be pruned)
        ],
        satellites=["Summary of superconductivity section"],
        node_ids=["h1", "n_exact_dup", "n_near_dup", "n_unique", "n_unique_dup"],
    )

    _sys_prompt, user_prompt, allowed_refs = rag._budgeted_rag_prompts_with_refs(
        packet, "How do SQUIDs relate to superconductors?"
    )
    assert allowed_refs == {"h1", "n_unique"}
    assert "[ref:h1]" in user_prompt
    assert "[ref:n_unique]" in user_prompt
    assert "[ref:n_exact_dup]" not in user_prompt
    assert "[ref:n_near_dup]" not in user_prompt
    assert "[ref:n_unique_dup]" not in user_prompt
