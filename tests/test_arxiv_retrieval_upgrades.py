"""Tests for WPs 1-5 derived from ArxivResearch RAG & code retrieval papers."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from basinrag.api.server import QueryRequest
from basinrag.core.ids import make_node_id
from basinrag.core.topology import BasinTopologyEngine
from basinrag.indexer.bm25 import BM25Index, bm25_node_text
from basinrag.indexer.code_ast import extract_python_symbols, resolve_structural_links
from basinrag.retriever.briefing import (
    BriefingPacket,
    compact_code_signature,
    estimate_tokens,
    prune_redundant_texts,
)
from basinrag.retriever.diff_prf import DIFF_DEFAULT_THETA_UP, diff_reformulate
from basinrag.retriever.fusion import (
    DOC_AGG_DEFAULT_ALPHA,
    aggregate_document_scores,
    apply_code_mention_prior,
    diversify_by_document,
    rank_documents_first_chunk,
    resolve_allowed_node_ids,
)
from basinrag.retriever.hybrid_search import HybridSearch
from basinrag.retriever.local_search import TopologicalLocalSearch


def test_wp1_ast_preserves_decorators_and_avoids_duplicate_in_class_header():
    src = '''\
@dataclass
class Router:
    """Routes HTTP requests."""
    prefix: str = "/"

    @app.route("/health")
    def health(self):
        return check_backend()

@cached(ttl=60)
async def fetch_state():
    return read_store()

def check_backend():
    return True

def read_store():
    return {}
'''
    units = extract_python_symbols("pkg/router.py", src)
    cls_unit = next(u for u in units if u["kind"] == "class")
    health_unit = next(u for u in units if u["symbol"].endswith(".health"))
    async_unit = next(u for u in units if u["symbol"].endswith("::fetch_state"))

    assert cls_unit["text"].startswith("@dataclass\nclass Router:")
    assert "@app.route" not in cls_unit["text"]
    assert health_unit["text"].startswith('@app.route("/health")\ndef health')
    assert async_unit["text"].startswith("@cached(ttl=60)\nasync def fetch_state")
    assert "check_backend" in health_unit["calls"]
    assert "read_store" in async_unit["calls"]
    assert "len" not in async_unit["calls"]

    nodes = [
        {
            "id": make_node_id("pkg/router.py", u["chunk_index"], u["text"]),
            "text": u["text"],
            "embedding": np.array([1.0, 0.0], dtype=np.float32),
            "source": "pkg/router.py",
            "chunk_index": u["chunk_index"],
            "metadata": {
                "file_path": "pkg/router.py",
                "symbol": u["symbol"],
                "kind": u["kind"],
                "parent_symbol": u["parent_symbol"],
                "imports": [],
                "calls": u.get("calls", []),
            },
        }
        for u in units
    ]
    links = resolve_structural_links(nodes)
    assert any(edge_type == "calls" for _, _, edge_type in links)


def test_wp1_calls_anti_hub_skips_generic_names_without_import():
    nodes = []
    # 5 unrelated functions named `get` in 5 modules -> >3 defs without import => no calls explosion
    for i in range(5):
        nodes.append({
            "id": f"callee_{i}",
            "source": f"mod_{i}.py",
            "metadata": {"file_path": f"mod_{i}.py", "symbol": f"mod_{i}.py::get", "kind": "function"},
        })
    nodes.append({
        "id": "caller",
        "source": "app.py",
        "metadata": {
            "file_path": "app.py",
            "symbol": "app.py::handler",
            "kind": "function",
            "calls": ["get"],
        },
    })
    links = resolve_structural_links(nodes)
    assert not any(src == "caller" and edge_type == "calls" for src, _, edge_type in links)


def test_wp2_bm25_node_text_invariant_on_flat_and_enriches_code_and_titles():
    scifact_node = {"text": "Aspirin reduces fever.", "source": "12345", "metadata": {"doc_id": "12345"}}
    assert bm25_node_text(scifact_node) == "Aspirin reduces fever."

    code_node = {
        "text": "def handle(req):\n    return 200",
        "source": "flask/views.py",
        "metadata": {"file_path": "flask/views.py", "symbol": "flask/views.py::MethodView.dispatch_request"},
    }
    enriched = bm25_node_text(code_node)
    assert "flask/views.py" in enriched
    assert "MethodView.dispatch_request" in enriched

    titled = {"text": "We evaluate retrieval.", "metadata": {"doc_id": "p1", "title": "DIFF Paper", "section": "Methods"}}
    assert bm25_node_text(titled).startswith("DIFF Paper Methods\n")

    idx = BM25Index()
    idx.build(["c1", "c2"], [enriched, "def other():\n    return 0"])
    hits = idx.score("views dispatch_request", top_k=2, term_weights={"dispatch": 1.5}, allowed_doc_ids={"c1"})
    assert hits and hits[0][0] == "c1"
    assert idx.score("views", top_k=2, allowed_doc_ids=set()) == []


def test_wp2_code_mention_prior_boosts_code_and_is_noop_on_scifact():
    engine = SimpleNamespace(
        graph={
            "flat": {"metadata": {"doc_id": "d1"}},
            "c_match": {"metadata": {"file_path": "flask/blueprints.py", "symbol": "flask/blueprints.py::Blueprint.register"}},
            "c_other": {"metadata": {"file_path": "flask/cli.py", "symbol": "flask/cli.py::main"}},
        }
    )
    scores = {"flat": 0.5, "c_match": 0.5, "c_other": 0.5}
    out = apply_code_mention_prior(engine, "Fix `flask.blueprints` Blueprint.register", scores)
    assert out["flat"] == pytest.approx(0.5)
    assert out["c_other"] == pytest.approx(0.5)
    assert out["c_match"] > out["c_other"]


def test_wp3_diff_reformulate_handles_orthogonal_and_degenerate_inputs():
    q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    f1 = np.array([0.8, 0.6, 0.0, 0.0], dtype=np.float32)
    f2 = np.array([0.8, 0.0, 0.6, 0.0], dtype=np.float32)
    q_prime = diff_reformulate(q, [f1, f2])
    assert q_prime.shape == q.shape
    assert np.isclose(np.linalg.norm(q_prime), 1.0, atol=1e-5)
    # Both orthogonal tangent directions (dim 1 and dim 2) should receive positive mass
    assert q_prime[1] > 0.0 and q_prime[2] > 0.0
    angle = float(np.arccos(np.clip(np.dot(q, q_prime), -1.0, 1.0)))
    assert angle <= DIFF_DEFAULT_THETA_UP + 1e-5

    # Collinear / single feedback falls back cleanly without NaN
    assert np.allclose(diff_reformulate(q, [q, q]), q)
    # Equal similarities (MAD == 0) must still work cleanly without division by zero
    q_mad0 = diff_reformulate(q, [f1, f2])
    assert np.all(np.isfinite(q_mad0))


def test_wp3_dense_confidence_uses_original_query_even_with_diff_prf():
    engine = BasinTopologyEngine(open_stores=False)
    e0 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    e1 = np.array([0.7, 0.7141428, 0.0], dtype=np.float32)
    e2 = np.array([0.7, 0.0, 0.7141428], dtype=np.float32)
    e1 /= np.linalg.norm(e1)
    e2 /= np.linalg.norm(e2)
    # Flat 1:1 with distinct doc_id and nodes so DIFF can rotate on synthetic query
    chunks = [
        {"id": "n0", "text": "alpha target", "embedding": e0, "source": "s0", "chunk_index": 0, "metadata": {"doc_id": "s0"}},
        {"id": "n1", "text": "alpha beta", "embedding": e1, "source": "s1", "chunk_index": 0, "metadata": {"doc_id": "s1"}},
        {"id": "n2", "text": "alpha gamma", "embedding": e2, "source": "s2", "chunk_index": 0, "metadata": {"doc_id": "s2"}},
    ]
    engine.build_graph(chunks)
    engine.partition_into_basins()
    bm = BM25Index()
    bm.build(["n0", "n1", "n2"], ["alpha target", "alpha beta", "alpha gamma"])
    engine.bm25 = bm

    from basinrag.retriever.base import BasinRAGRetriever

    fake_enc = SimpleNamespace(encode=lambda _t: np.array([0.0, 0.6, 0.8], dtype=np.float32))
    ret = BasinRAGRetriever(engine=engine, encoder=fake_enc, use_diff_prf=True, ranking_mode="hybrid_rrf")
    packet = ret.brief("alpha beta gamma", search_type="hybrid", top_k=2)
    # Orthogonal original query [0, 0.6, 0.8] dot e0 == 0, dot e1 == 0.428, dot e2 == 0.571
    orig = np.array([0.0, 0.6, 0.8], dtype=np.float32)
    expected_conf = max(float(np.dot(orig, engine.graph.nodes[nid]["embedding"])) for nid in packet.node_ids)
    assert packet.confidence == pytest.approx(expected_conf, rel=1e-5)


def test_wp4_aggregate_document_scores_is_monotone_and_respects_flat():
    by_doc = {"doc_two": ["a", "b"], "doc_one": ["c"]}
    scores = {"a": 0.016, "b": 0.008, "c": 0.015}
    agg = aggregate_document_scores(by_doc, scores, alpha=0.5, top_m=3)
    # Fixed denominator m=3 avoids penalizing doc_one vs doc_two; doc_two strictly wins
    assert agg["doc_two"] > agg["doc_one"]
    # Pure max when alpha=1.0
    agg_max = aggregate_document_scores(by_doc, scores, alpha=1.0, top_m=3)
    assert agg_max["doc_two"] == pytest.approx(0.016)
    assert agg_max["doc_one"] == pytest.approx(0.015)

    # Flat order invariant
    import networkx as nx
    eng = SimpleNamespace(graph=nx.Graph())
    for nid, sc in [("d1", 0.3), ("d2", 0.2), ("d3", 0.1)]:
        eng.graph.add_node(nid, metadata={"doc_id": nid}, source=nid)
    assert rank_documents_first_chunk(eng, ["d1", "d2", "d3"], {"d1": 0.3, "d2": 0.2, "d3": 0.1}, doc_agg_alpha=0.5) == ["d1", "d2", "d3"]

    # Multi-chunk document aggregation inside diversify_by_document (doc_two has 2 strong hits vs doc_one's single hit)
    multi_eng = SimpleNamespace(graph=nx.Graph())
    multi_eng.graph.add_node("c1", metadata={"doc_id": "doc_one"}, source="doc_one")
    multi_eng.graph.add_node("a1", metadata={"doc_id": "doc_two"}, source="doc_two")
    multi_eng.graph.add_node("a2", metadata={"doc_id": "doc_two"}, source="doc_two")
    multi_scores = {"c1": 0.0155, "a1": 0.0150, "a2": 0.0140}
    assert diversify_by_document(multi_eng, ["c1", "a1", "a2"], multi_scores, 3, doc_agg_alpha=1.0)[0] == "c1"
    assert diversify_by_document(multi_eng, ["c1", "a1", "a2"], multi_scores, 3, doc_agg_alpha=0.5)[0] == "a1"


def test_wp5_briefing_hardening_and_metadata_prefilter():
    code = '''\
@app.route("/items")
def list_items(limit: int = 10):
    """Return active catalog items."""
    out = []
    for row in range(limit):
        item = {"id": row, "name": f"item-{row}"}
        out.append(item)
    return out
'''
    sig = compact_code_signature(code)
    assert sig is not None
    assert '@app.route("/items")' in sig
    assert "for row in range" not in sig

    kept = prune_redundant_texts(
        [
            "hub exact duplicate copy",
            "unique helper definition here with enough words for jaccard",
            "small tail",
        ],
        baseline_texts=["hub  exact   duplicate copy"],
    )
    assert kept == [1, 2]

    # Oversized neighbor #1 must NOT prematurely break and drop small neighbor #2
    pkt = BriefingPacket(
        hubs=["Seed hub fact."],
        neighbors=[
            code * 8,  # too large even for signature if tight, or compacts
            "Small helpful note.",
        ],
    )
    ctx = pkt.as_context(max_tokens=45, token_counter=estimate_tokens)
    assert "Small helpful note." in ctx

    # Pre-filtering must retrieve a buried target doc beyond top-K global hits with 0 leakage
    engine = BasinTopologyEngine(open_stores=False)
    chunks = []
    for i in range(12):
        emb = np.array([1.0, 0.05 * i, 0.0], dtype=np.float32)
        emb /= np.linalg.norm(emb)
        chunks.append({
            "id": f"n_{i}",
            "text": f"alpha topic document {i}",
            "embedding": emb,
            "source": f"doc_{i}.txt",
            "chunk_index": 0,
            "metadata": {"doc_id": f"doc_{i}", "kind": "spec" if i == 11 else "other"},
        })
    engine.build_graph(chunks)
    engine.partition_into_basins()
    bm = BM25Index()
    bm.build([c["id"] for c in chunks], [c["text"] for c in chunks])
    engine.bm25 = bm

    local = TopologicalLocalSearch(engine)
    hs = HybridSearch(engine, local)
    allowed = resolve_allowed_node_ids(engine, {"doc_id": "doc_11"})
    assert allowed == {"n_11"}
    q_emb = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    hits = hs.search_nodes("alpha topic", q_emb, top_k=3, filters={"doc_id": "doc_11"})
    assert [h["id"] for h in hits] == ["n_11"]

    # QueryRequest API filter allowlist validation
    ok_req = QueryRequest(query="hello world", filters={"doc_id": "doc_11", "kind": ["spec"]})
    assert ok_req.filters == {"doc_id": "doc_11", "kind": ["spec"]}
    with pytest.raises(ValidationError):
        QueryRequest(query="hello world", filters={"evil_key": "x"})


def test_wp4_doc_agg_alpha_promoted_and_opt_out_override():
    from basinrag import BasinRAGConfig

    assert DOC_AGG_DEFAULT_ALPHA == pytest.approx(0.50)
    assert BasinRAGConfig().doc_agg_alpha == pytest.approx(0.50)

    # Long-doc corpus: doc_one has one marginally higher top hit than doc_two's #1 hit,
    # while doc_two has two corroborating hits (default 0.50 promotes doc_two; 1.0 restores doc_one).
    engine = BasinTopologyEngine(open_stores=False)
    e_single = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    e_two_a = np.array([0.99, 0.141, 0.0], dtype=np.float32)
    e_two_b = np.array([0.97, 0.243, 0.0], dtype=np.float32)
    chunks = [
        {
            "id": "d1_0",
            "text": "quantum kernel baseline",
            "embedding": e_single / np.linalg.norm(e_single),
            "source": "doc_one",
            "chunk_index": 0,
            "metadata": {"doc_id": "doc_one"},
        },
        {
            "id": "d2_0",
            "text": "quantum kernel method",
            "embedding": e_two_a / np.linalg.norm(e_two_a),
            "source": "doc_two",
            "chunk_index": 0,
            "metadata": {"doc_id": "doc_two"},
        },
        {
            "id": "d2_1",
            "text": "quantum kernel evaluation",
            "embedding": e_two_b / np.linalg.norm(e_two_b),
            "source": "doc_two",
            "chunk_index": 1,
            "metadata": {"doc_id": "doc_two"},
        },
    ]
    engine.build_graph(chunks)
    engine.partition_into_basins()
    bm = BM25Index()
    bm.build([c["id"] for c in chunks], [c["text"] for c in chunks])
    engine.bm25 = bm

    hs = HybridSearch(engine, TopologicalLocalSearch(engine))
    q_emb = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    default_hits = hs.search_nodes("quantum kernel", q_emb, top_k=2, use_confidence_gate=False)
    assert default_hits[0]["metadata"]["doc_id"] == "doc_two"

    legacy_hits = hs.search_nodes(
        "quantum kernel", q_emb, top_k=2, use_confidence_gate=False, doc_agg_alpha=1.0
    )
    assert legacy_hits[0]["metadata"]["doc_id"] == "doc_one"
