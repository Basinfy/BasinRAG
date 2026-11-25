"""Regression and feature tests for BasinMind ports and BasinRAG bug fixes."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from basinrag.core.ids import (
    extract_code_identifiers,
    extract_dotted_paths,
    tokenize,
)
from basinrag.core.kv_store import DiskKVStore
from basinrag.core.llm import UniversalLLM
from basinrag.eval.mteb_wrapper import BasinRAGMTEBWrapper
from basinrag.factory import BasinRAG, BasinRAGConfig
from basinrag.indexer.bm25 import BM25Index, detect_language
from basinrag.indexer.code_ast import collect_import_targets, extract_python_symbols
from basinrag.indexer.ingestor import (
    ADAPTIVE_THRESHOLD_CHARS,
    BasinIngestor,
    TokenAwareTextSplitter,
    split_document_chunks,
)
from basinrag.retriever.base import BasinRAGRetriever
from basinrag.retriever.briefing import (
    BriefingPacket,
    SubmodularBudgetPacker,
    SubmodularCandidate,
    interleave_by_mass,
    truncate_to_token_budget,
)
from basinrag.retriever.fusion import diversify_by_document
from basinrag.retriever.hybrid_search import HybridSearch
from basinrag.retriever.local_search import (
    TopologicalLocalSearch,
    compute_hub_penalized_flux,
    compute_hub_threshold,
)


def test_code_tokenizer_handles_camel_snake_and_preserves_biomedical():
    assert tokenize("IL-6 SARS-COV-2 α蛋白 東京") == [
        "il-6", "il", "6", "sars-cov-2", "sars", "cov", "2", "蛋", "白", "東", "京"
    ]
    tokens = tokenize("getUserProfile parse_json_payload http2Server")
    assert "get" in tokens and "user" in tokens and "profile" in tokens
    assert "parse" in tokens and "json" in tokens and "payload" in tokens
    assert extract_code_identifiers("call getUserProfile via parse_json_payload") == [
        "getUserProfile", "parse_json_payload"
    ]
    assert extract_dotted_paths("import basinrag.core.ids and obj.method_name()") == [
        "basinrag/core/ids", "core/ids", "obj/method_name"
    ]


def test_bm25_csr_vectorized_scoring_and_language_detection():
    idx = BM25Index(stemming=False)
    docs = [
        "Python AST parser extracts function definitions cleanly",
        "Naïve résumé parsing in English with café symbols",
        "Outro texto em português brasileiro sobre bacias topológicas",
    ]
    ids = ["d1", "d2", "d3"]
    idx.build(ids, docs)

    assert len(idx._term_pointers) == len(idx._term_to_idx) + 1
    assert idx._postings_doc_ids.shape == idx._postings_tf.shape
    scores = idx.score("AST parser")
    assert scores[0][0] == "d1" and scores[0][1] > 0.0
    assert idx.score("") == []
    assert idx.score("nonexistenttermxyz") == []

    # English sentence with diacritics should not misclassify as PT/FR/DE
    assert detect_language("The café serves résumé forms cleanly") == "en"
    assert detect_language("Müller and Schrödinger worked in the laboratory") == "en"
    assert detect_language("небольшой тест на русском языке") == "ru"
    assert detect_language("xyzzy", default="en") == "en"


def test_hub_threshold_flux_and_expand_graph_hub_skip():
    g = nx.Graph()
    g.add_node("hub", text="generic index hub", source="hub.py", basin_id="B0", hops=0, embedding=np.array([1.0, 0.0], dtype=np.float32))
    g.add_node("leaf1", text="specific leaf target", source="leaf.py", basin_id="B1", hops=1, embedding=np.array([1.0, 0.0], dtype=np.float32))
    g.add_node("leaf2", text="leaf neighbor", source="leaf.py", basin_id="B1", hops=2, embedding=np.array([0.8, 0.2], dtype=np.float32))
    g.add_edge("hub", "leaf1", type="sequential")
    g.add_edge("leaf1", "leaf2", type="sequential")
    # Give hub high degree (>=50) so hub-skip avoids blasting through hub transit edges
    for i in range(55):
        nid = f"spoke_{i}"
        g.add_node(nid, text=f"spoke {i}", source=f"s{i}.py", basin_id="B0", hops=1, embedding=np.array([0.0, 1.0], dtype=np.float32))
        g.add_edge("hub", nid, type="sequential")

    assert compute_hub_threshold(g) >= 50

    bm25 = BM25Index()
    nids = list(g.nodes)
    bm25.build(nids, [g.nodes[n]["text"] for n in nids])
    engine = SimpleNamespace(
        graph=g,
        bm25=bm25,
        basins={},
        index_metadata={"format_version": 3},
        basin_id_of=lambda n: g.nodes[n].get("basin_id", ""),
        hops_of=lambda n: int(g.nodes[n].get("hops", 99)),
    )
    flux = compute_hub_penalized_flux(engine, ["leaf1"])
    assert flux["leaf2"] > flux["hub"]

    hybrid = HybridSearch(engine, TopologicalLocalSearch(engine))
    expanded = hybrid._expand_graph_candidates(["leaf1"], max_extra=10)
    assert "leaf2" in expanded
    assert "spoke_0" not in expanded


def test_diversify_tie_break_and_hybrid_preserves_multi_chunk_per_doc():
    g = nx.Graph()
    for i, txt in enumerate([
        "alpha beta shared claim part one",
        "alpha beta shared claim part two",
        "other source gamma",
    ]):
        g.add_node(
            f"n{i}",
            text=txt,
            source="docA" if i < 2 else "docB",
            basin_id="B0",
            hops=i,
            embedding=np.array([1.0, 0.0], dtype=np.float32) if i < 2 else np.array([0.2, 0.8], dtype=np.float32),
            metadata={"doc_id": "docA" if i < 2 else "docB"},
        )
    bm25 = BM25Index()
    bm25.build(["n0", "n1", "n2"], [g.nodes[k]["text"] for k in ("n0", "n1", "n2")])
    engine = SimpleNamespace(
        graph=g,
        bm25=bm25,
        basins={},
        index_metadata={"format_version": 3},
        basin_id_of=lambda n: "B0",
        hops_of=lambda n: int(g.nodes[n]["hops"]),
    )
    hybrid = HybridSearch(engine, TopologicalLocalSearch(engine))
    results = hybrid.search_nodes(
        "alpha beta shared claim",
        np.array([1.0, 0.0], dtype=np.float32),
        top_k=3,
        document_pool=False,
    )
    result_ids = [r["id"] for r in results]
    assert "n0" in result_ids and "n1" in result_ids

    tied_graph = nx.Graph()
    tied_graph.add_node("b1", source="b.txt", metadata={"doc_id": "b.txt"})
    tied_graph.add_node("a1", source="a.txt", metadata={"doc_id": "a.txt"})
    tied = diversify_by_document(
        SimpleNamespace(graph=tied_graph),
        ["b1", "a1"],
        {"b1": 0.5, "a1": 0.5},
        top_k=2,
    )
    assert tied == ["a1", "b1"]


def test_submodular_packer_truncation_interleave_and_as_context():
    def counter(s: str) -> int:
        return len(s.split())

    truncated = truncate_to_token_budget("one two three four five six seven", 3, counter)
    assert counter(truncated) <= 3

    interleaved = interleave_by_mass(
        ["a1", "a2", "a3", "b1"],
        basin_ids=["B1", "B2"],
        shares={"B1": 0.75, "B2": 0.25},
        get_basin_id=lambda x: "B1" if x.startswith("a") else "B2",
    )
    assert set(interleaved) == {"a1", "a2", "a3", "b1"}
    assert interleaved[0] == "a1"

    candidates = [
        SubmodularCandidate("c1", cost_tokens=4, relevance=1.0, group_id="g1", terms=("alpha", "beta")),
        SubmodularCandidate("c2", cost_tokens=4, relevance=0.9, group_id="g1", terms=("alpha",)),
        SubmodularCandidate("c3", cost_tokens=4, relevance=0.85, group_id="g2", terms=("gamma", "delta")),
        SubmodularCandidate("huge", cost_tokens=25, relevance=5.0, group_id="g3", terms=("huge",)),
    ]
    packed = SubmodularBudgetPacker.pack(candidates, budget=10)
    selected_ids = [c.item_id for c in packed.selected]
    assert "c1" in selected_ids and "c3" in selected_ids and "huge" not in selected_ids
    assert packed.total_tokens <= 10

    packet = BriefingPacket(
        confidence=0.8,
        hubs=["first important hub sentence " * 4],
        neighbors=["second supporting neighbor sentence " * 4],
        satellites=["satellite summary note"],
    )
    ctx = packet.as_context(max_tokens=20, token_counter=counter)
    assert ctx and counter(ctx) <= 20


def test_retriever_lazy_router_cache_isolation_and_no_neighbor_dup():
    g = nx.Graph()
    texts = ["alpha unique needle", "chunk_1", "chunk_2", "chunk_3"]
    for i, txt in enumerate(texts):
        g.add_node(
            f"n{i}",
            text=txt,
            embedding=np.array([1.0, 0.0], dtype=np.float32) if i == 0 else np.array([0.4, 0.6], dtype=np.float32),
            source="doc.txt",
            chunk_index=i,
            basin_id="B0",
            hops=i,
            metadata={"parent_doc": "doc.txt", "parent_span": [0, 2]},
        )
    for i in range(3):
        g.add_edge(f"n{i}", f"n{i + 1}", type="sequential")
    bm25 = BM25Index()
    bm25.build(["n0", "n1", "n2", "n3"], texts)
    engine = SimpleNamespace(
        graph=g,
        bm25=bm25,
        basins={"B0": SimpleNamespace(attractor_id="n0", l3_summary="basin overview", rho_tree=nx.DiGraph(), coherence=0.9)},
        index_metadata={"format_version": 3, "encoder_revision": "rev-1"},
        basin_id_of=lambda n: "B0",
        hops_of=lambda n: int(g.nodes[n]["hops"]),
    )
    calls = []

    class _Enc:
        def encode(self, text, normalize_embeddings=True):
            calls.append(text)
            return np.array([1.0, 0.0], dtype=np.float32)

    retriever = BasinRAGRetriever(engine=engine, encoder=_Enc(), search_type="hybrid", use_rerank=False)
    assert retriever._router is None
    retriever._encode_query("q")
    retriever._encode_query("q")
    assert len(calls) == 1
    retriever.query_prompt = "Instruct: "
    retriever._encode_query("q")
    assert len(calls) == 2

    # n0 (hub) already hydrated parent_span [0, 2] covering n1 -> neighbor n1 uses raw text without dup
    pkt = retriever.brief("alpha unique needle", search_type="hybrid", top_k=1)
    assert pkt.hubs
    joined_hub = pkt.hubs[0]
    assert "alpha unique needle\n\nchunk_1\n\nchunk_2" == joined_hub
    for nbr in pkt.neighbors:
        assert "alpha unique needle\n\nchunk_1" not in nbr


def test_kv_store_keyset_pagination_and_readonly_backup(tmp_path):
    db_path = str(tmp_path / "store.db")
    store = DiskKVStore(db_path, table_name="items")
    try:
        for k in ("k3", "k1", "k5", "k2", "k4"):
            store[k] = {"v": k}
        assert list(store.iter_keys(batch_size=2)) == ["k1", "k2", "k3", "k4", "k5"]
        assert [k for k, _ in store.iter_items(batch_size=2)] == ["k1", "k2", "k3", "k4", "k5"]
        assert [v["v"] for v in store.iter_values(batch_size=2)] == ["k1", "k2", "k3", "k4", "k5"]
    finally:
        store.close()

    ro = DiskKVStore(db_path, table_name="items", read_only=True)
    backup_path = str(tmp_path / "backup.db")
    try:
        ro.backup_to(backup_path)
    finally:
        ro.close()
    restored = DiskKVStore(backup_path, table_name="items", read_only=True)
    try:
        assert restored["k3"] == {"v": "k3"}
    finally:
        restored.close()


def test_code_ast_interstitial_blocks_oversized_split_and_relative_imports():
    src = (
        "import os\n\n"
        "def f1():\n"
        "    return 1\n\n"
        "REGISTRY = {'a': 1}\n\n"
        "def f2():\n"
        "    from .sibling import helper\n"
        "    return helper()\n\n"
        "FOOTER = 'done'\n"
    )
    units = extract_python_symbols("pkg/sub/mod.py", src, max_chars=45)
    symbols = [u["symbol"] for u in units]
    assert any("__module__" in s for s in symbols)
    assert any("__module_block_" in s for s in symbols)
    assert any("FOOTER" in u["text"] for u in units)
    assert collect_import_targets(src, rel_path="pkg/sub/mod.py") == [
        "os", "pkg.sub.sibling", "pkg.sub.sibling.helper"
    ]


def test_ingestor_honors_token_mode_and_preserves_long_pdf_pages(tmp_path, monkeypatch):
    splitter = TokenAwareTextSplitter(
        chunk_size=512,
        chunk_overlap=64,
        max_seq_length=32,
        chunk_size_tokens=20,
        chunk_overlap_tokens=0,
    )
    long_text = "word " * (ADAPTIVE_THRESHOLD_CHARS + 100)
    chunks, policy = split_document_chunks(long_text, splitter=splitter)
    assert policy == "tokens"
    assert len(chunks) > 5

    pdf_path = tmp_path / "long.pdf"
    pdf_path.write_bytes(b"pdf")
    p1 = ("Alpha sentence one. " * 150).strip()
    p2 = ("Beta sentence two. " * 150).strip()

    class Page:
        def __init__(self, text):
            self._text = text

        def extract_text(self):
            return self._text

    monkeypatch.setattr("pypdf.PdfReader", lambda _p: SimpleNamespace(pages=[Page(p1), Page(p2)]))
    ingestor = BasinIngestor.__new__(BasinIngestor)
    ingestor.splitter = None
    ingestor.encoding = None
    texts, metas = ingestor._load_chunks(str(pdf_path))
    assert len(texts) > 2
    assert any(m.get("page") == 0 for m in metas)
    assert any(m.get("page") == 1 for m in metas)


def test_factory_budgeted_refs_compatibility_and_llm_normalization():
    rag = BasinRAG.__new__(BasinRAG)
    rag._snapshot_lock = __import__("threading").RLock()
    rag.config = BasinRAGConfig(
        storage_dir=".basinrag-test",
        encoder_model="enc",
        encoder_revision="a" * 40,
        ranking_mode="hybrid_topo_rrf",
        use_rerank=False,
        context_window_tokens=150,
        generation_reserve_tokens=10,
    )
    rag.engine = SimpleNamespace(
        index_schema_version=3,
        encoder_model="enc",
        index_metadata={
            "format_version": 3,
            "encoder_model": "enc",
            "encoder_revision": "a" * 40,
            "tokenizer": "enc",
            "tokenizer_revision": "a" * 40,
            "ranking_mode": "hybrid_rrf",
            "chunk_policy_version": 2,
            "chunking_mode": "adaptive",
            "chunk_size": 512,
            "chunk_overlap": 128,
            "adaptive_threshold_chars": 4000,
            "bm25_stemming": False,
            "bm25_stemmer_version": "disabled",
        },
    )
    rag._ingestor = None
    rag._validate_index_compatibility()  # Must succeed without touching self.ingestor

    rag.llm = SimpleNamespace(count_tokens=lambda s: len(str(s).split()))
    pkt = BriefingPacket(
        confidence=0.9,
        hubs=["first medium hub " * 16, "giant second hub " * 50],
        neighbors=[],
        satellites=[],
        node_ids=["r1", "r2"],
    )
    _, _, refs = rag._budgeted_rag_prompts_with_refs(pkt, "q?")
    assert refs == {"r1"}

    assert UniversalLLM._normalize_chunk_text([{"text": "hi"}, "!"]) == "hi!"
    assert UniversalLLM._normalize_chunk_text(None) == ""

    llm = UniversalLLM("unsupported")
    with pytest.raises(ValueError, match="não suportado"):
        asyncio.run(llm.generate("sys", "usr"))

    wrapper = BasinRAGMTEBWrapper(SimpleNamespace(config=SimpleNamespace(encoder_model="BAAI/bge-m3", reranker_model="")))
    assert wrapper.mteb_model_meta.embed_dim == 1024
