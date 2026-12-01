"""Performance, algorithmic complexity, memory, and mathematical accuracy tests."""
from __future__ import annotations

import time
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from basinrag.core.functional_graph import detect_attractors, rho_parent_child
from basinrag.core.ids import make_node_id
from basinrag.core.topology import BasinTopologyEngine
from basinrag.indexer.bm25 import BM25Index
from basinrag.retriever.fusion import index_is_flat, multi_signal_drf, tanh_soft_brake
from basinrag.retriever.global_search import TopologicalGlobalSearch
from basinrag.retriever.topo_features import TopoFeatureEncoder


def _make_chunk(source: str, idx: int, text: str, vec: np.ndarray) -> dict:
    return {
        "id": make_node_id(source, idx, text),
        "text": text,
        "embedding": vec.astype(np.float32),
        "source": source,
        "chunk_index": idx,
        "l1": "",
        "l2": "",
        "metadata": {"doc_id": source},
    }


def test_partition_into_basins_scales_linearly_on_flat_corpus():
    """6,000 flat 1-node basins must partition in O(N) (< 1.5s), catching any O(B*N) regression."""
    rng = np.random.default_rng(42)
    n_docs = 6000
    vecs = rng.standard_normal((n_docs, 8)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-10
    chunks = [
        _make_chunk(f"doc_{i}.txt", 0, f"flat document {i} quantum optics", vecs[i])
        for i in range(n_docs)
    ]

    engine = BasinTopologyEngine(open_stores=False)
    engine.build_graph(chunks)

    t0 = time.perf_counter()
    engine.partition_into_basins()
    elapsed = time.perf_counter() - t0

    assert len(engine.basins) == n_docs
    assert engine.is_flat() is True
    assert index_is_flat(engine) is True
    assert elapsed < 1.5, f"partition_into_basins took {elapsed:.3f}s on {n_docs} flat nodes (expected O(N) < 1.5s)"

    # Also verify rho_parent_child directly is O(|members|), not O(|successor|)
    succ = {f"n{i}": None for i in range(10000)}
    t_rho = time.perf_counter()
    for i in range(2000):
        assert rho_parent_child(succ, [f"n{i}"]) == []
    assert (time.perf_counter() - t_rho) < 0.25


def test_partition_into_basins_chunked_linear_scaling():
    """Chunked corpus (200 docs x 25 chunks = 5,000 nodes) builds rho-trees in O(N)."""
    n_docs = 200
    chunks_per_doc = 25
    base_vec = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    chunks = [
        _make_chunk(f"paper_{d}.txt", c, f"paper {d} section chunk {c}", base_vec)
        for d in range(n_docs)
        for c in range(chunks_per_doc)
    ]
    engine = BasinTopologyEngine(open_stores=False, section_size=20)
    engine.build_graph(chunks)

    t0 = time.perf_counter()
    engine.partition_into_basins()
    elapsed = time.perf_counter() - t0

    assert elapsed < 1.5
    assert engine.graph.number_of_nodes() == n_docs * chunks_per_doc
    assert index_is_flat(engine) is False
    # Each 25-chunk doc with max_section=30 and identical vectors stays in 1 basin with 24 edges
    assert len(engine.basins) == n_docs
    sample_basin = next(iter(engine.basins.values()))
    assert sample_basin.rho_tree.number_of_nodes() == chunks_per_doc
    assert sample_basin.rho_tree.number_of_edges() == chunks_per_doc - 1


@pytest.mark.parametrize("open_stores", [False, True])
def test_remove_sources_incrementally_preserves_unrelated_sources(tmp_path, open_stores):
    vec_a = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    vec_b = np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
    vec_c = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)

    chunks = (
        [_make_chunk("a.txt", i, f"alpha {i}", vec_a) for i in range(4)]
        + [_make_chunk("b.txt", i, f"beta {i}", vec_b) for i in range(3)]
        + [_make_chunk("c.txt", i, f"gamma {i}", vec_c) for i in range(2)]
    )
    engine = BasinTopologyEngine(storage_dir=str(tmp_path / "store"), open_stores=open_stores)
    try:
        engine.build_graph(chunks)
        engine.partition_into_basins()

        a_ids = [c["id"] for c in chunks if c["source"] == "a.txt"]
        b_ids = [c["id"] for c in chunks if c["source"] == "b.txt"]
        c_ids = [c["id"] for c in chunks if c["source"] == "c.txt"]
        a_basin_id = engine.basin_id_of(a_ids[0])
        c_basin_id = engine.basin_id_of(c_ids[0])
        orig_a_basin = engine.basins[a_basin_id]
        orig_c_basin = engine.basins[c_basin_id]

        assert index_is_flat(engine) is False
        assert engine.remove_sources({"nonexistent.txt"}) == 0

        removed = engine.remove_sources({"b.txt"})
        assert removed == 3
        # Cache must be invalidated on mutation
        assert engine._flat_cache_key is None

        # b.txt completely removed from graph, KV stores, and basins
        for bid in b_ids:
            assert bid not in engine.graph
            assert bid not in engine.successor
            assert bid not in engine.attractor_of
        assert len(engine.basins) == 2

        # Unrelated sources a.txt and c.txt untouched (same basin objects, intact edges)
        assert engine.basins[a_basin_id] is orig_a_basin
        assert engine.basins[c_basin_id] is orig_c_basin
        for nid in a_ids + c_ids:
            assert nid in engine.graph
        assert engine.graph.has_edge(a_ids[0], a_ids[1])
        assert engine.graph.has_edge(c_ids[0], c_ids[1])
        assert engine.successor[a_ids[1]] == a_ids[0]
        assert engine.attractor_of[c_ids[1]] == c_basin_id
    finally:
        engine.close_stores()


def test_index_is_flat_cached_o1_and_invalidated_on_mutations():
    vec = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    flat_chunks = [_make_chunk(f"d_{i}.txt", 0, f"doc {i}", vec) for i in range(2000)]
    engine = BasinTopologyEngine(open_stores=False)
    engine.build_graph(flat_chunks)
    engine.partition_into_basins()

    # Pre-populated by partition_into_basins -> strictly O(1) even on first call
    assert engine._flat_cache_value is True
    t0 = time.perf_counter()
    for _ in range(5000):
        assert index_is_flat(engine) is True
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.2, f"5,000 cached index_is_flat() calls took {elapsed:.3f}s (expected O(1))"

    # Mutate to non-flat by adding a multi-chunk document
    multi_chunks = [_make_chunk("long.txt", i, f"long chunk {i}", vec) for i in range(5)]
    engine.merge_graph(multi_chunks)
    engine.partition_into_basins()
    assert index_is_flat(engine) is False

    # Removing the multi-chunk source invalidates cache and restores flat geometry
    assert engine.remove_sources({"long.txt"}) == 5
    assert index_is_flat(engine) is True

    # Duck-typed engine fallback remains accurate
    duck = SimpleNamespace(graph=nx.Graph(), basins={"b0": object(), "b1": object()})
    duck.graph.add_node("n0", chunk_index=0)
    duck.graph.add_node("n1", chunk_index=0)
    assert index_is_flat(duck) is True


def test_bm25_eliminates_postings_duplication_supports_roundtrip_and_add_document():
    docs = [
        ("d0", "quantum entanglement photon correlation"),
        ("d1", "classical mechanics newtonian orbit"),
        ("d2", "quantum field theory renormalization group"),
        ("d3", "neural network backpropagation gradient descent"),
    ]
    idx = BM25Index(stemming=False)
    idx.build([d for d, _ in docs], [t for _, t in docs])

    # No redundant Python postings dict held in steady state
    assert idx._raw_postings is None
    assert not idx._delta_postings

    # On-demand .postings property still works without re-caching _raw_postings
    reconstructed = idx.postings
    assert "quantum" in reconstructed
    assert idx._raw_postings is None

    # to_dict / from_dict roundtrip preserves exact scores and zero postings duplication
    payload = idx.to_dict(build_id="build-123")
    restored = BM25Index.from_dict(payload)
    assert restored._raw_postings is None
    assert restored.build_id == "build-123"
    assert restored.doc_ids == idx.doc_ids
    assert restored.doc_len == idx.doc_len
    assert restored.avgdl == pytest.approx(idx.avgdl)
    assert restored.df == idx.df
    assert restored.score("quantum field", top_k=4) == idx.score("quantum field", top_k=4)

    # Incremental add_document matches full build bit-for-bit
    inc = BM25Index(stemming=False)
    for doc_id, text in docs[:2]:
        inc.add_document(doc_id, text)
    # Trigger intermediate score (compiles CSR), then append remaining docs
    _ = inc.score("quantum", top_k=2)
    for doc_id, text in docs[2:]:
        inc.add_document(doc_id, text)
    assert inc.score("quantum field", top_k=4) == pytest.approx(idx.score("quantum field", top_k=4))
    assert inc._raw_postings is None
    assert not inc._delta_postings


def test_bm25_argpartition_matches_full_sort_with_exact_tie_breaking():
    """Top-k selection via np.argpartition must match full sort bit-for-bit even on tied scores."""
    doc_ids = []
    texts = []
    # High-scoring docs
    for i in range(5):
        doc_ids.append(f"hi_{i:03d}")
        texts.append("alpha alpha alpha beta gamma")
    # 50 tied docs with unsorted IDs spanning the top-k boundary
    for i in reversed(range(50)):
        doc_ids.append(f"tie_{i:03d}")
        texts.append("alpha beta delta epsilon")
    # Low-scoring docs
    for i in range(100):
        doc_ids.append(f"lo_{i:03d}")
        texts.append(f"alpha filler word_{i} extra padding tokens here")

    idx = BM25Index(stemming=False)
    idx.build(doc_ids, texts)

    full = idx.score("alpha beta", top_k=idx.n)
    for k in (1, 3, 5, 10, 20, 40, 60, idx.n):
        partial = idx.score("alpha beta", top_k=k)
        assert [d for d, _ in partial] == [d for d, _ in full[:k]]
        for (_, s1), (_, s2) in zip(partial, full[:k]):
            assert s1 == pytest.approx(s2, rel=1e-12, abs=1e-12)

    allowed = {d for i, d in enumerate(doc_ids) if i % 2 == 0}
    full_filtered = idx.score("alpha beta", top_k=idx.n, allowed_doc_ids=allowed)
    for k in (3, 10, 25):
        part_filtered = idx.score("alpha beta", top_k=k, allowed_doc_ids=allowed)
        assert [d for d, _ in part_filtered] == [d for d, _ in full_filtered[:k]]


def test_vectorized_global_search_matches_naive_and_reuses_caches():
    rng = np.random.default_rng(7)
    dim = 16
    n_basins = 120
    chunks = []
    for i in range(n_basins):
        v = rng.standard_normal(dim).astype(np.float32)
        if i == 0:
            v = np.zeros(dim, dtype=np.float32)  # zero-norm edge case
        chunks.append(_make_chunk(f"doc_{i:03d}.txt", 0, f"basin text {i}", v))
        if i % 10 == 0 and i > 0:
            v2 = v + 0.05 * rng.standard_normal(dim).astype(np.float32)
            chunks.append(_make_chunk(f"doc_{i:03d}.txt", 1, f"basin child {i}", v2))

    engine = BasinTopologyEngine(open_stores=False)
    engine.build_id = "snap-1"
    engine.build_graph(chunks)
    engine.partition_into_basins()

    # Attach LLM L3 summaries to 3 basins
    llm_basins = list(engine.basins.keys())[1:4]
    for idx_pos, bid in enumerate(llm_basins):
        node = engine.basins[bid].rho_tree.nodes[bid]
        node["l3_source"] = "llm"
        node["l3_summary"] = f"summary_{idx_pos}"

    l3_vec_map = {
        f"summary_{idx_pos}": rng.standard_normal(dim).astype(np.float32)
        for idx_pos in range(len(llm_basins))
    }

    class StubEncoder:
        def __init__(self):
            self.calls = []

        def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
            self.calls.append(list(texts))
            return np.stack([l3_vec_map[t] for t in texts], axis=0)

    enc = StubEncoder()
    gs = TopologicalGlobalSearch(engine, encoder=enc, encoder_revision="rev-1")
    q = rng.standard_normal(dim).astype(np.float32)
    q_unit = q / (float(np.linalg.norm(q)) + 1e-10)

    res = gs.search_structured("overview", top_k_basins=7, max_nodes_per_basin=4, query_embedding=q)
    assert len(res) == 7
    assert len(enc.calls) == 1

    # Naive reference calculation
    expected = []
    for bid, basin in engine.basins.items():
        data = basin.rho_tree.nodes[bid]
        sc = 0.0
        if data.get("l3_source") == "llm" and data.get("l3_summary"):
            lv = l3_vec_map[data["l3_summary"]]
            lv = lv / (float(np.linalg.norm(lv)) + 1e-10)
            sc = float(np.dot(q_unit, lv))
        if sc == 0.0:
            emb = data.get("embedding")
            if emb is not None:
                nrm = float(np.linalg.norm(emb))
                if nrm > 0:
                    sc = float(np.dot(q_unit, emb / nrm))
        expected.append((bid, sc))
    expected.sort(key=lambda x: (-x[1], str(x[0])))

    assert [r["basin_id"] for r in res] == [bid for bid, _ in expected[:7]]
    for r, (_, exp_sc) in zip(res, expected[:7]):
        assert r["score"] == pytest.approx(exp_sc, abs=1e-5)

    # Second query reuses both L3 cache and attractor matrix cache
    first_mat = gs._attr_matrix
    res2 = gs.search_structured("overview", top_k_basins=7, max_nodes_per_basin=4, query_embedding=q)
    assert len(enc.calls) == 1
    assert gs._attr_matrix is first_mat
    assert [r["basin_id"] for r in res2] == [r["basin_id"] for r in res]


def test_topo_feature_encoder_l3_similarity_uses_l3_and_falls_back_to_attractor():
    engine = BasinTopologyEngine(open_stores=False)
    # Two basins: b_l3 has an L0 attractor orthogonal to q=[1, 0], but an L3 embedding aligned with q.
    # b_fallback has no L3 embedding, so it must fall back to its L0 attractor aligned with q.
    c0 = _make_chunk("a.txt", 0, "attractor orthogonal", np.asarray([0.0, 1.0], dtype=np.float32))
    c1 = _make_chunk("a.txt", 1, "child a", np.asarray([0.0, 1.0], dtype=np.float32))
    c2 = _make_chunk("b.txt", 0, "attractor aligned", np.asarray([1.0, 0.0], dtype=np.float32))
    c3 = _make_chunk("b.txt", 1, "child b", np.asarray([1.0, 0.0], dtype=np.float32))
    engine.build_graph([c0, c1, c2, c3])
    engine.partition_into_basins()

    b_l3 = engine.basin_id_of(c0["id"])
    b_fb = engine.basin_id_of(c2["id"])
    engine.basins[b_l3].rho_tree.nodes[b_l3]["l3_summary"] = "L3 summary about X"

    q = np.asarray([1.0, 0.0], dtype=np.float32)

    # Without L3 vector: b_l3 falls back to L0 attractor [0, 1] -> sim 0.0; b_fb -> sim 1.0
    assert TopoFeatureEncoder._l3_similarity(engine, b_l3, q) == pytest.approx(0.0, abs=1e-6)
    assert TopoFeatureEncoder._l3_similarity(engine, b_fb, q) == pytest.approx(1.0, abs=1e-6)

    # With explicit l3_embeddings keyed by basin_id: b_l3 uses L3 vector [1, 0] -> sim 1.0
    l3_by_id = {b_l3: np.asarray([1.0, 0.0], dtype=np.float32)}
    assert TopoFeatureEncoder._l3_similarity(engine, b_l3, q, l3_embeddings=l3_by_id) == pytest.approx(
        1.0, abs=1e-6
    )

    # With explicit l3_embeddings keyed by l3_summary text: also resolves L3 vector
    l3_by_text = {"L3 summary about X": np.asarray([0.6, 0.8], dtype=np.float32)}
    assert TopoFeatureEncoder._l3_similarity(engine, b_l3, q, l3_embeddings=l3_by_text) == pytest.approx(
        0.6, abs=1e-6
    )

    # Stored l3_embedding directly on rho_tree attractor node is picked up by encode()
    engine.basins[b_l3].rho_tree.nodes[b_l3]["l3_embedding"] = np.asarray([1.0, 0.0], dtype=np.float32)
    scores_with_l3 = TopoFeatureEncoder().encode(
        engine, [c0["id"], c1["id"], c2["id"], c3["id"]], [c0["id"]], query_embedding=q
    )
    del engine.basins[b_l3].rho_tree.nodes[b_l3]["l3_embedding"]
    scores_without_l3 = TopoFeatureEncoder().encode(
        engine, [c0["id"], c1["id"], c2["id"], c3["id"]], [c0["id"]], query_embedding=q
    )
    assert scores_with_l3[c0["id"]] > scores_without_l3[c0["id"]]
    assert scores_with_l3[c2["id"]] == pytest.approx(scores_without_l3[c2["id"]], abs=1e-6)


def test_algorithmic_docstrings_are_mathematically_accurate():
    assert "floyd" not in (detect_attractors.__doc__ or "").lower()
    assert "o(|v|)" in (detect_attractors.__doc__ or "").lower()
    assert "bakhshali" not in (multi_signal_drf.__doc__ or "").lower()
    assert "tanh" in (multi_signal_drf.__doc__ or "").lower()
    assert "monotone" in (tanh_soft_brake.__doc__ or "").lower()
    assert "tf*idf" in (BM25Index.expansion_terms.__doc__ or "").lower()
    assert "not probabilistic" in (BM25Index.expansion_terms.__doc__ or "").lower()
    assert "fallback" in (TopoFeatureEncoder._resolve_basin_vector.__doc__ or "").lower()
