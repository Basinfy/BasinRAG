"""Tests for Python AST ingest, PDF page mapping, filter scan dedup, submodular packing, and WS single-pass prompting."""
from __future__ import annotations

from threading import RLock
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import networkx as nx
import numpy as np
from fastapi.testclient import TestClient

import basinrag.retriever.base as base_module
import basinrag.retriever.hybrid_search as hybrid_module
from basinrag.api import server
from basinrag.core.topology import BasinTopologyEngine
from basinrag.factory import BasinRAG, BasinRAGConfig
from basinrag.indexer.bm25 import BM25Index
from basinrag.indexer.ingestor import ADAPTIVE_THRESHOLD_CHARS, BasinIngestor
from basinrag.retriever.base import BasinRAGRetriever
from basinrag.retriever.briefing import (
    BriefingPacket,
    SubmodularBudgetPacker,
    estimate_tokens,
)
from basinrag.retriever.fusion import resolve_allowed_node_ids
from basinrag.retriever.hybrid_search import HybridSearch
from basinrag.retriever.local_search import TopologicalLocalSearch


class _DummyEncoder:
    def __init__(self, *args, **kwargs):
        self.model_name_or_path = "dummy-encoder"
        self.tokenizer = None
        self.max_seq_length = None

    def encode(self, texts, **_kwargs):
        if isinstance(texts, str):
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        items = list(texts)
        return np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(items), 1))


def _make_ingestor(monkeypatch, **kwargs) -> BasinIngestor:
    monkeypatch.setattr("sentence_transformers.SentenceTransformer", _DummyEncoder)
    return BasinIngestor("dummy-encoder", chunk_size=512, chunk_overlap=64, **kwargs)


# ---------------------------------------------------------------------------
# 1. Python AST ingestion in BasinIngestor
# ---------------------------------------------------------------------------


def test_ingestor_parses_python_ast_symbols_and_builds_structural_edges(tmp_path, monkeypatch):
    py_file = tmp_path / "service.py"
    py_file.write_text(
        '''\
import json
from pathlib import Path


@dataclass
class OrderService:
    """Processes customer orders."""

    def create_order(self, item_id: str) -> dict:
        return validate_item(item_id)


def validate_item(item_id: str) -> dict:
    return {"id": item_id, "ok": True}
''',
        encoding="utf-8",
    )

    ingestor = _make_ingestor(monkeypatch)
    nodes = ingestor.ingest(str(py_file))

    assert nodes
    assert ingestor.last_ingest_status[str(py_file.resolve())] == "ok"

    metas = [n["metadata"] for n in nodes]
    kinds = {m["kind"] for m in metas}
    assert {"module", "class", "function"} <= kinds

    expected_path = str(py_file.resolve()).replace("\\", "/")
    assert all(m["file_path"] == expected_path for m in metas)
    assert all("symbol" in m and "start_line" in m and "end_line" in m and "calls" in m for m in metas)

    create_meta = next(m for m in metas if m["symbol"].endswith("OrderService.create_order"))
    assert create_meta["kind"] == "function"
    assert "validate_item" in create_meta["calls"]
    assert create_meta["parent_symbol"].endswith("::OrderService")
    assert create_meta["start_line"] < create_meta["end_line"]

    # Directory ingestion must also pick up .py files
    dir_nodes = ingestor.ingest_directory(str(tmp_path))
    assert len(dir_nodes) == len(nodes)

    # Structural edges (contains + calls) should connect cleanly in topology
    engine = BasinTopologyEngine(open_stores=False)
    engine.build_graph(nodes)
    edge_flags = [
        (d.get("type"), bool(d.get("contains")), bool(d.get("calls")))
        for _, _, d in engine.graph.edges(data=True)
    ]
    assert any(t == "contains" or contains for t, contains, _ in edge_flags)
    assert any(t == "calls" or calls for t, _, calls in edge_flags)


def test_ingestor_python_syntax_error_and_no_symbols_fallback(tmp_path, monkeypatch):
    broken_py = tmp_path / "broken.py"
    broken_py.write_text(
        "def invalid_syntax(:\n    return 42\n# fallback content preserved\n",
        encoding="utf-8",
    )
    comments_only_py = tmp_path / "comments.py"
    comments_only_py.write_text(
        "# Module documentation comment line one.\n# Second comment line.\n",
        encoding="utf-8",
    )
    constants_only_py = tmp_path / "constants.py"
    constants_only_py.write_text(
        "API_VERSION = '2.0'\nMAX_RETRIES = 5\n",
        encoding="utf-8",
    )

    ingestor = _make_ingestor(monkeypatch)

    broken_nodes = ingestor.ingest(str(broken_py))
    assert len(broken_nodes) >= 1
    assert ingestor.last_ingest_status[str(broken_py.resolve())] == "ok"
    assert "fallback content preserved" in broken_nodes[0]["text"]
    assert broken_nodes[0]["metadata"]["file_path"] == str(broken_py.resolve()).replace("\\", "/")
    assert broken_nodes[0]["metadata"]["kind"] == "module"

    comment_nodes = ingestor.ingest(str(comments_only_py))
    assert len(comment_nodes) == 1
    assert ingestor.last_ingest_status[str(comments_only_py.resolve())] == "ok"
    assert "Module documentation comment" in comment_nodes[0]["text"]

    const_nodes = ingestor.ingest(str(constants_only_py))
    assert len(const_nodes) == 1
    assert ingestor.last_ingest_status[str(constants_only_py.resolve())] == "ok"
    assert "API_VERSION" in const_nodes[0]["text"]


# ---------------------------------------------------------------------------
# 2. PDF page-number mapping with multiline sentence-window chunks
# ---------------------------------------------------------------------------


def test_long_pdf_page_mapping_handles_multiline_sentence_window_chunks(tmp_path, monkeypatch):
    pdf_path = tmp_path / "multiline_paper.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 mock")

    # Every sentence is separated by newlines/blank lines so split_sentence_leaves
    # joins them with single spaces (breaking raw combined.find()).
    page0_lines = [f"Introductory claim {i}.\nDetail line {i} on first page.\n\n" for i in range(45)]
    page1_lines = [f"Methodology step {i}.\r\n  Tabbed\tnotes {i} on second page.\n" for i in range(45)]
    page2_lines = [f"Conclusion metric {i}.\n\nFinal remark {i} on third page.\n" for i in range(45)]
    p0 = "".join(page0_lines)
    p1 = "".join(page1_lines)
    p2 = "".join(page2_lines)
    assert len(p0) + len(p1) + len(p2) > ADAPTIVE_THRESHOLD_CHARS

    class _FakePage:
        def __init__(self, text: str):
            self._text = text

        def extract_text(self) -> str:
            return self._text

    monkeypatch.setattr(
        "pypdf.PdfReader",
        lambda _p: SimpleNamespace(pages=[_FakePage(p0), _FakePage(p1), _FakePage(p2)]),
    )

    ingestor = _make_ingestor(monkeypatch)
    texts, metas = ingestor._load_chunks(str(pdf_path))

    assert len(texts) == len(metas) and len(texts) > 20
    assert all("page" in m for m in metas)

    page0_chunks = [t for t, m in zip(texts, metas) if m["page"] == 0]
    page1_chunks = [t for t, m in zip(texts, metas) if m["page"] == 1]
    page2_chunks = [t for t, m in zip(texts, metas) if m["page"] == 2]

    assert page0_chunks and page1_chunks and page2_chunks
    assert any("Introductory claim" in t for t in page0_chunks)
    assert any("Methodology step" in t for t in page1_chunks)
    assert any("Conclusion metric" in t for t in page2_chunks)
    # Page 2 chunks (excluding any cross-page boundary chunk starting on page 1)
    # must never collapse back to page 0 when newlines were normalized.
    pure_p2_pages = [
        m["page"]
        for t, m in zip(texts, metas)
        if "Conclusion metric" in t and "second page" not in t and "Methodology step" not in t
    ]
    assert pure_p2_pages and all(pg == 2 for pg in pure_p2_pages)


# ---------------------------------------------------------------------------
# 3. Single resolve_allowed_node_ids scan per filtered query
# ---------------------------------------------------------------------------


def _build_filtered_engine(n_docs: int = 10) -> BasinTopologyEngine:
    engine = BasinTopologyEngine(open_stores=False)
    chunks = []
    for i in range(n_docs):
        emb = np.array([1.0, 0.05 * i, 0.0], dtype=np.float32)
        emb /= np.linalg.norm(emb)
        chunks.append({
            "id": f"node_{i}",
            "text": f"shared topic keyword passage {i}",
            "embedding": emb,
            "source": f"doc_{i}.txt",
            "chunk_index": 0,
            "metadata": {"doc_id": f"doc_{i}", "kind": "target" if i == 7 else "noise"},
        })
    engine.build_graph(chunks)
    engine.partition_into_basins()
    bm25 = BM25Index()
    bm25.build([c["id"] for c in chunks], [c["text"] for c in chunks])
    engine.bm25 = bm25
    return engine


def test_filtered_query_resolves_allowed_node_ids_once(monkeypatch):
    engine = _build_filtered_engine()
    calls: list[dict] = []

    def counting_resolve(eng, filters):
        calls.append(dict(filters or {}))
        return resolve_allowed_node_ids(eng, filters)

    monkeypatch.setattr(base_module, "resolve_allowed_node_ids", counting_resolve)
    monkeypatch.setattr(hybrid_module, "resolve_allowed_node_ids", counting_resolve)

    retriever = BasinRAGRetriever(
        engine=engine,
        encoder=_DummyEncoder(),
        search_type="hybrid",
        use_rerank=False,
    )

    packet = retriever.brief(
        "shared topic keyword",
        search_type="hybrid",
        top_k=3,
        filters={"doc_id": "doc_7"},
    )
    assert packet.node_ids == ["node_7"]
    assert len(calls) == 1

    # Direct HybridSearch.search_nodes with filters still resolves once (backward compat)
    calls.clear()
    hs = HybridSearch(engine, TopologicalLocalSearch(engine))
    q_emb = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    direct_hits = hs.search_nodes("shared topic keyword", q_emb, top_k=3, filters={"doc_id": "doc_7"})
    assert [h["id"] for h in direct_hits] == ["node_7"]
    assert len(calls) == 1

    # Direct HybridSearch.search_nodes with pre-resolved allowed_ids skips scanning completely
    calls.clear()
    pre_hits = hs.search_nodes("shared topic keyword", q_emb, top_k=3, allowed_ids={"node_7"})
    assert [h["id"] for h in pre_hits] == ["node_7"]
    assert len(calls) == 0
    assert hs.search_nodes("shared topic keyword", q_emb, top_k=3, allowed_ids=set()) == []


def test_brief_falls_back_gracefully_for_legacy_hybrid_without_allowed_ids(monkeypatch):
    engine = _build_filtered_engine(4)

    class _LegacyHybrid:
        def __init__(self):
            self.received_filters = None

        def search_nodes(self, query, query_emb, top_k=5, filters=None, **_kwargs):
            if "allowed_ids" in _kwargs:
                raise TypeError("search_nodes() got an unexpected keyword argument 'allowed_ids'")
            self.received_filters = filters
            return [{"id": "node_2", "text": "shared topic keyword passage 2", "score": 0.9}]

    legacy_hybrid = _LegacyHybrid()

    def _install(self):
        self._local = SimpleNamespace(search_nodes=lambda *_a, **_k: [])
        self._global = SimpleNamespace(search_structured=lambda *_a, **_k: [])
        self._hybrid = legacy_hybrid
        self._reranker = None

    monkeypatch.setattr(BasinRAGRetriever, "_rebuild_indexes", _install)
    retriever = BasinRAGRetriever(engine=engine, encoder=_DummyEncoder(), search_type="hybrid")
    pkt = retriever.brief("shared topic", top_k=1, filters={"doc_id": "doc_2"})
    assert pkt.node_ids == ["node_2"]
    assert legacy_hybrid.received_filters == {"doc_id": "doc_2"}


# ---------------------------------------------------------------------------
# 4. SubmodularBudgetPacker wired into BriefingPacket.as_context()
# ---------------------------------------------------------------------------


def test_briefing_as_context_invokes_submodular_packer_and_maximizes_coverage(monkeypatch):
    pack_calls = []
    original_pack = SubmodularBudgetPacker.pack

    def spy_pack(candidates, **kwargs):
        pack_calls.append((list(candidates), dict(kwargs)))
        return original_pack(candidates, **kwargs)

    monkeypatch.setattr(SubmodularBudgetPacker, "pack", staticmethod(spy_pack))

    def word_count(text: str) -> int:
        return len(text.split())

    packet = BriefingPacket(
        hubs=["primary hub quantum processor overview"],
        neighbors=[
            "surface code syndrome extraction decoder latency",
            "surface code syndrome extraction decoder timing",
            "cryogenic dilution refrigerator microwave attenuation budget",
        ],
        satellites=["L3 basin note"],
        node_ids=["h0", "n0", "n1", "n2"],
    )

    # Budget allows hub (5 + 1 header = 6) + [Neighbors] header (1) + 2 neighbors (12) = 19 tokens
    ctx = packet.as_context(max_tokens=20, token_counter=word_count)
    assert len(pack_calls) == 1
    assert word_count(ctx) <= 20
    assert "primary hub quantum processor overview" in ctx
    assert "surface code syndrome extraction decoder latency" in ctx
    # Submodular packing prefers the novel cryogenic neighbor over the near-overlapping duplicate
    assert "cryogenic dilution refrigerator microwave attenuation budget" in ctx
    assert "surface code syndrome extraction decoder timing" not in ctx

    # Opt-out flag bypasses SubmodularBudgetPacker and keeps sequential greedy order
    pack_calls.clear()
    greedy_ctx = packet.as_context(max_tokens=20, token_counter=word_count, use_submodular=False)
    assert len(pack_calls) == 0
    assert word_count(greedy_ctx) <= 20
    assert "surface code syndrome extraction decoder timing" in greedy_ctx


def test_briefing_as_context_compacts_code_neighbor_before_submodular_packing():
    code = '''\
@app.route("/orders")
def list_orders(limit: int = 20):
    """Return recent customer orders."""
    rows = []
    for i in range(limit):
        entry = {"order_id": i, "status": "open", "total": i * 10}
        rows.append(entry)
    return rows
'''
    packet = BriefingPacket(
        hubs=["Seed fact about orders."],
        neighbors=[code, "Short note on pagination."],
        node_ids=["h0", "c0", "n1"],
    )
    ctx = packet.as_context(max_tokens=80, token_counter=estimate_tokens)
    assert estimate_tokens(ctx) <= 80
    assert '@app.route("/orders")' in ctx
    assert "for i in range(limit)" not in ctx
    assert "Short note on pagination." in ctx


# ---------------------------------------------------------------------------
# 5. WebSocket /chat single-pass prompt assembly
# ---------------------------------------------------------------------------


def _make_real_rag_for_ws(stream_tokens: list[str], *, context_window: int = 200, min_confidence: float = 0.15):
    rag = BasinRAG.__new__(BasinRAG)
    rag._loaded = True
    rag._snapshot_lock = RLock()
    rag._inference_semaphore = None
    rag._semaphore_loop = None
    rag.retriever = None
    rag._ingestor = None
    rag.config = BasinRAGConfig(
        storage_dir=".basinrag-ws-test",
        encoder_model="unconfigured",
        use_rerank=False,
        chunk_overlap=0,
        context_window_tokens=context_window,
        generation_reserve_tokens=20,
        min_confidence=min_confidence,
        enable_background_l3=False,
        allow_remote_l3_egress=False,
    )
    graph = nx.Graph()
    graph.add_node("r1", source="/private/docs/alpha.md", metadata={"page": 1})
    graph.add_node("r2", source="/private/docs/beta.md", metadata={"page": 2})
    rag.engine = SimpleNamespace(build_id="ws-build", graph=graph, close_stores=lambda: None)

    class _FakeLLM:
        def __init__(self):
            self.stream_calls: list[tuple[str, str]] = []

        def count_tokens(self, text: str) -> int:
            return len(str(text).split())

        async def chat_stream(self, sys_prompt: str, user_prompt: str):
            self.stream_calls.append((sys_prompt, user_prompt))
            for tok in stream_tokens:
                yield tok

    fake_llm = _FakeLLM()
    rag.llm = fake_llm
    rag.validate_query_dependencies = lambda: None
    rag.start_background_summarizer = AsyncMock()
    return rag, fake_llm


def test_websocket_chat_assembles_budgeted_prompts_once_per_turn(monkeypatch):
    rag, fake_llm = _make_real_rag_for_ws(["Answer citing [ref:r1]."])
    packet = BriefingPacket(
        confidence=0.9,
        hubs=["first hub snippet " * 8, "oversized dropped hub " * 120],
        neighbors=[],
        satellites=[],
        node_ids=["r1", "r2"],
    )
    rag.abrief = AsyncMock(return_value=packet)

    prompt_calls = []
    orig_budget = BasinRAG._budgeted_rag_prompts_with_refs

    def spy_budget(self, pkt, question, system_prompt=None):
        prompt_calls.append(question)
        return orig_budget(self, pkt, question, system_prompt)

    monkeypatch.setattr(BasinRAG, "_budgeted_rag_prompts_with_refs", spy_budget)
    monkeypatch.setenv("BASINRAG_ENV", "local_dev")
    monkeypatch.setenv("BASINRAG_ALLOW_KEYLESS_LOCAL", "true")
    monkeypatch.delenv("BASINRAG_API_KEY", raising=False)
    server._ws_hits.clear()
    server._ws_last_cleanup = 0.0

    with patch.object(server, "API_KEY", None), patch.object(server.BasinRAG, "create", return_value=rag):
        with TestClient(server.app, client=("127.0.0.1", 50000)) as test_client:
            with test_client.websocket_connect("/chat") as ws:
                ws.send_json({"query": "Explain alpha?"})
                events = [ws.receive_json() for _ in range(4)]

    assert [e["type"] for e in events] == ["start", "references", "token", "done"]
    assert len(prompt_calls) == 1
    assert len(fake_llm.stream_calls) == 1
    assert [r["ref_id"] for r in events[1]["references"]] == ["r1"]
    assert events[2]["text"] == "Answer citing [ref:r1]."


def test_websocket_chat_single_pass_still_rejects_hallucinated_ref_and_abstains(monkeypatch):
    # Case 1: LLM cites dropped ref r2 -> rejected as invalid_citation with only 1 prompt build
    rag, _fake_llm = _make_real_rag_for_ws(["Hallucinated [ref:r2]."])
    packet = BriefingPacket(
        confidence=0.9,
        hubs=["first hub snippet " * 8, "oversized dropped hub " * 120],
        neighbors=[],
        satellites=[],
        node_ids=["r1", "r2"],
    )
    rag.abrief = AsyncMock(return_value=packet)

    prompt_calls = []
    orig_budget = BasinRAG._budgeted_rag_prompts_with_refs

    def spy_budget(self, pkt, question, system_prompt=None):
        prompt_calls.append(question)
        return orig_budget(self, pkt, question, system_prompt)

    monkeypatch.setattr(BasinRAG, "_budgeted_rag_prompts_with_refs", spy_budget)
    monkeypatch.setenv("BASINRAG_ENV", "local_dev")
    monkeypatch.setenv("BASINRAG_ALLOW_KEYLESS_LOCAL", "true")
    monkeypatch.delenv("BASINRAG_API_KEY", raising=False)
    server._ws_hits.clear()
    server._ws_last_cleanup = 0.0

    with patch.object(server, "API_KEY", None), patch.object(server.BasinRAG, "create", return_value=rag):
        with TestClient(server.app, client=("127.0.0.1", 50000)) as test_client:
            with test_client.websocket_connect("/chat") as ws:
                ws.send_json({"query": "Check citation guard"})
                events = [ws.receive_json() for _ in range(3)]

    assert [e["type"] for e in events] == ["start", "references", "error"]
    assert events[-1]["code"] == "invalid_citation"
    assert len(prompt_calls) == 1

    # Case 2: Low confidence abstains without calling LLM, still calling prompt builder at most once
    low_rag, low_llm = _make_real_rag_for_ws(["must not be called"], min_confidence=0.5)
    low_rag.abrief = AsyncMock(
        return_value=BriefingPacket(
            confidence=0.05,
            hubs=["weak match"],
            neighbors=[],
            satellites=[],
            node_ids=["r1"],
        )
    )
    prompt_calls.clear()

    with patch.object(server, "API_KEY", None), patch.object(server.BasinRAG, "create", return_value=low_rag):
        with TestClient(server.app, client=("127.0.0.1", 50000)) as test_client:
            with test_client.websocket_connect("/chat") as ws:
                ws.send_json({"query": "Low confidence question"})
                events = [ws.receive_json() for _ in range(4)]

    assert [e["type"] for e in events] == ["start", "references", "token", "done"]
    assert "suficientemente relevante" in events[2]["text"]
    assert len(low_llm.stream_calls) == 0
    assert len(prompt_calls) == 1
