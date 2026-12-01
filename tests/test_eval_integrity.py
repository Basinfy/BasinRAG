"""Integrity, fairness, latency-reporting, and doc-alignment contract tests."""
from __future__ import annotations

import importlib
import re
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from basinrag.eval.gate import (
    GateSearcher,
    evaluate_system,
    latency_quantiles_ms,
    summarize_e2e_latency,
)

ROOT = Path(__file__).resolve().parents[1]


def _import_with_fake_spacy(module_name: str):
    existing = sys.modules.get("spacy")
    fake_spacy = types.ModuleType("spacy")
    fake_spacy.load = lambda _name: None  # type: ignore[attr-defined]
    sys.modules["spacy"] = fake_spacy
    try:
        mod = importlib.import_module(module_name)
        return importlib.reload(mod)
    finally:
        if existing is None:
            sys.modules.pop("spacy", None)
        else:
            sys.modules["spacy"] = existing


class _FakeSpacyDoc:
    def __init__(self, _text: str):
        self.ents = [SimpleNamespace(label_="ORG", lemma_="Basinfy")]
        self.noun_chunks = [
            SimpleNamespace(root=SimpleNamespace(pos_="NOUN"), lemma_="retrieval system")
        ]


def test_lexical_entity_graph_baseline_and_deprecated_alias(monkeypatch):
    mod = _import_with_fake_spacy("basinrag.eval.graphrag_baseline")
    assert mod.GraphRAGBaseline is mod.LexicalEntityGraphBaseline
    assert "not microsoft graphrag" in mod.LexicalEntityGraphBaseline.BASELINE_LABEL.lower()
    assert "not microsoft graphrag" in (mod.LexicalEntityGraphBaseline.__doc__ or "").lower()

    monkeypatch.setattr(mod.spacy, "load", lambda _name: _FakeSpacyDoc)
    baseline = mod.LexicalEntityGraphBaseline()
    alias_instance = mod.GraphRAGBaseline()
    assert isinstance(alias_instance, mod.LexicalEntityGraphBaseline)

    baseline.build_graph(
        {
            "d1": "AlphaToken SharedConcept",
            "d2": "SharedConcept BetaToken",
            "d3": "UnrelatedGamma",
        }
    )
    hits = baseline.search_single("AlphaToken", top_k=2)
    assert hits[0][0] == "d1"
    assert {doc_id for doc_id, _ in hits} == {"d1", "d2"}


def test_compare_graphrag_enforces_exact_chunking_parity(tmp_path):
    mod = _import_with_fake_spacy("basinrag.eval.compare_graphrag")
    repo = tmp_path / "mini_repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "pkg" / "alpha.py").write_text(
        "@decorator\ndef compute_value(x):\n    return x + 1\n\nclass Helper:\n    pass\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_alpha.py").write_text("def test_noop():\n    assert True\n", encoding="utf-8")

    shared_chunks, corpus_dict, chunk_to_file = mod.collect_shared_code_chunks(repo)
    assert shared_chunks
    assert [c["id"] for c in shared_chunks] == list(corpus_dict.keys())
    assert all("test_alpha.py" not in cid for cid in corpus_dict)
    assert all(chunk_to_file[c["id"]] == c["file_path"] for c in shared_chunks)

    captured_nodes = []

    class _FakeEngine:
        def __init__(self):
            self.encoder_model = ""

        def build_graph(self, nodes):
            captured_nodes.extend(nodes)

        def partition_into_basins(self):
            pass

    fake_rag = SimpleNamespace(
        config=SimpleNamespace(encoder_model="fake/encoder"),
        ingestor=SimpleNamespace(
            encoder=SimpleNamespace(
                encode=lambda texts, **_kw: np.ones((len(texts), 4), dtype=np.float32)
            )
        ),
        engine=_FakeEngine(),
        retriever=object(),
        _attach_bm25=lambda: None,
    )
    n_ingested = mod.ingest_shared_chunks_into_basinrag(fake_rag, shared_chunks)
    assert n_ingested == len(corpus_dict)
    assert [n["id"] for n in captured_nodes] == list(corpus_dict.keys())
    assert [n["text"] for n in captured_nodes] == list(corpus_dict.values())
    # No asymmetric AST-only symbol/calls metadata injected solely for BasinRAG
    assert all("symbol" not in n["metadata"] and "calls" not in n["metadata"] for n in captured_nodes)


def test_latency_quantiles_and_e2e_summary_math():
    assert latency_quantiles_ms([]) == {
        "mean_ms": 0.0,
        "p50_ms": 0.0,
        "p95_ms": 0.0,
        "max_ms": 0.0,
    }
    single = latency_quantiles_ms([12.5])
    assert single == {"mean_ms": 12.5, "p50_ms": 12.5, "p95_ms": 12.5, "max_ms": 12.5}

    enc = [30.0, 40.0, 50.0, 40.0, 40.0]
    srch = [10.0, 20.0, 30.0, 15.0, 25.0]
    summary = summarize_e2e_latency(enc, srch)
    assert summary["n_queries"] == 5
    assert summary["encode_ms"] == pytest.approx(40.0)
    assert summary["search_ms"] == pytest.approx(20.0)
    assert summary["total_e2e_ms"] == pytest.approx(summary["encode_ms"] + summary["search_ms"])
    # Totals sorted: [40, 55, 60, 65, 80] -> p50=60.0, p95=65 + 0.8*(80-65)=77.0
    assert summary["p50_ms"] == pytest.approx(60.0)
    assert summary["p95_ms"] == pytest.approx(77.0)
    assert summary["encode_p50_ms"] == pytest.approx(40.0)
    assert summary["search_p50_ms"] == pytest.approx(20.0)

    empty = summarize_e2e_latency([], [])
    assert empty["n_queries"] == 0 and empty["total_e2e_ms"] == 0.0

    with pytest.raises(ValueError, match="equal length"):
        summarize_e2e_latency([1.0, 2.0], [1.0])


def _make_longdoc_rag(n_docs: int = 30):
    graph = nx.Graph()
    basins = {}
    hits = []
    for i in range(n_docs):
        doc_id = f"paper_{i:02d}"
        # Two chunks per doc so index_is_flat(engine) is False
        for c in range(2):
            nid = f"{doc_id}#c{c}"
            graph.add_node(
                nid,
                text=f"passage {doc_id} chunk {c}",
                source=doc_id,
                chunk_index=c,
                metadata={"doc_id": doc_id},
            )
        tree = nx.DiGraph()
        tree.add_nodes_from([f"{doc_id}#c0", f"{doc_id}#c1"])
        basins[doc_id] = SimpleNamespace(rho_tree=tree)
        hits.append({"id": f"{doc_id}#c0", "text": f"passage {doc_id} chunk 0", "score": float(n_docs - i)})

    class _SlowEncoder:
        def __init__(self):
            self.calls = 0

        def encode(self, _text):
            self.calls += 1
            time.sleep(0.005)
            return np.array([1.0, 0.0], dtype=np.float32)

    class _Hybrid:
        def __init__(self):
            self.calls = []

        def search_nodes(self, query, emb, **kwargs):
            self.calls.append(kwargs)
            if kwargs.get("document_pool"):
                cap = int(kwargs.get("max_docs") or len(hits))
                return list(hits[:cap])
            return list(hits[: int(kwargs.get("top_k", 10))])

    class _Local:
        def dense_hits(self, _emb, top_k=10):
            return list(hits[:top_k])

    class _BM25:
        def score(self, _query, top_k=10):
            return [(h["id"], h["score"]) for h in hits[:top_k]]

    engine = SimpleNamespace(graph=graph, basins=basins, bm25=_BM25())
    hybrid = _Hybrid()
    encoder = _SlowEncoder()
    rag = SimpleNamespace(
        engine=engine,
        retriever=SimpleNamespace(_hybrid=hybrid, _local=_Local()),
        ingestor=SimpleNamespace(encoder=encoder),
        _ensure_retriever=lambda **_kw: None,
    )
    return rag, hybrid, encoder


def test_gate_searcher_timing_preserves_encode_cost_across_cache_hits():
    rag, _, encoder = _make_longdoc_rag(n_docs=5)
    searcher = GateSearcher(rag)

    docs1, t1 = searcher.search_with_timing("what is basinrag?", "hybrid_min", top_k=3)
    assert len(docs1) == 3
    assert t1["encode_ms"] > 0.0
    assert t1["search_ms"] >= 0.0
    assert t1["total_e2e_ms"] == pytest.approx(t1["encode_ms"] + t1["search_ms"])

    # Second system reuses cached query vector, but MUST NOT report 0ms encode time!
    docs2, t2 = searcher.search_with_timing("what is basinrag?", "hybrid_min_topo_rrf", top_k=3)
    assert len(docs2) == 3
    assert encoder.calls == 1
    assert t2["encode_ms"] == pytest.approx(t1["encode_ms"])
    assert t2["total_e2e_ms"] == pytest.approx(t2["encode_ms"] + t2["search_ms"])

    # Pure lexical BM25 requires no dense query encoding
    _, t_bm25 = searcher.search_with_timing("what is basinrag?", "bm25_pure", top_k=3)
    assert t_bm25["encode_ms"] == 0.0
    assert t_bm25["total_e2e_ms"] == pytest.approx(t_bm25["search_ms"])

    metrics, _ = evaluate_system(
        searcher,
        {"q1": "what is basinrag?", "q2": "second query"},
        {"q1": {"paper_00"}, "q2": {"paper_01"}},
        "hybrid_min",
        top_k=3,
        include_latency=True,
    )
    lat = metrics["latency"]
    assert lat["n_queries"] == 2
    assert lat["encode_ms"] > 0.0
    assert lat["total_e2e_ms"] == pytest.approx(lat["encode_ms"] + lat["search_ms"])
    assert lat["p95_ms"] >= lat["p50_ms"] >= 0.0


def test_gate_searcher_full_pool_ce_reranks_up_to_ce_pool_size():
    rag, hybrid, _ = _make_longdoc_rag(n_docs=50)
    seen_passage_counts = []

    class _OracleReranker:
        def predict_scores(self, _query, passages):
            seen_passage_counts.append(len(passages))
            # Promote paper_42 (far outside top-10!) to rank 1
            return [100.0 if "paper_42" in p else -float(i) for i, p in enumerate(passages)]

    with pytest.raises(ValueError, match="ce_pool_size"):
        GateSearcher(rag, reranker=_OracleReranker(), ce_pool_size=0)

    searcher = GateSearcher(rag, reranker=_OracleReranker(), ce_pool_size=50)
    docs = searcher.search("find deep paper", "hybrid_min_rerank", top_k=10)
    assert seen_passage_counts == [50]
    assert hybrid.calls[-1]["document_pool"] is True
    assert hybrid.calls[-1]["max_docs"] == 50
    assert docs[0] == "paper_42"
    assert len(docs) == 10


def test_docs_align_with_scientific_rigor_and_v1_1_plus_architecture():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    readme_pt = (ROOT / "README_pt.md").read_text(encoding="utf-8")
    arch = (ROOT / "ARCHITECTURE.md").read_text(encoding="utf-8")
    benchmarks = (ROOT / "BENCHMARKS.md").read_text(encoding="utf-8")
    ranking = (ROOT / "docs" / "RANKING.md").read_text(encoding="utf-8")
    eval_doc = (ROOT / "docs" / "EVAL.md").read_text(encoding="utf-8")
    theory = (ROOT / "docs" / "THEORY.md").read_text(encoding="utf-8")
    deploy = (ROOT / "docs" / "DEPLOYMENT.md").read_text(encoding="utf-8")

    # Release contract preservation in README
    assert "from basinrag import BasinRAG, BasinRAGConfig" in readme
    assert 'storage_dir=".basinrag"' in readme
    assert "version      = {v1.1.0}" in readme

    # Synchronized configuration & honest labels across EN/PT READMEs
    for text in (readme, readme_pt):
        assert "BASINRAG_MAX_CONCURRENCY" in text
        assert "BASINRAG_DOC_AGG_ALPHA" in text
        assert "BASINRAG_USE_DIFF_PRF" in text
        assert "basins.json" in text
        assert "faiss.index" in text
        assert "SubmodularBudgetPacker" in text
        assert "prune_redundant_texts()" in text
        assert "LexicalEntityGraphBaseline" in text
        assert "50.9 ms/q" in text and "55.2 ms/q" in text and "68.1 ms/q" in text

    # E2E latency, n=3 vs n=250 SWE-bench, doc_agg_alpha caveat, unarchived historical refs
    for text in (benchmarks, eval_doc):
        assert "50.90" in text
        assert "55.15" in text
        assert "68.08" in text
        assert "n = 3" in text or "n=3" in text
        assert "250" in text and "71.6%" in text and "0.4443" in text
        assert "0%" in text
        assert "holdout" in text.lower()
        assert "mteb-20260913-173459" in text and "não arquivad" in text.lower()
        assert "ablation-qasper-ce-20260914-103858" in text
        assert "summarize_e2e_latency" in text
        assert "ce_pool_size=50" in text
        assert "LexicalEntityGraphBaseline" in text

    # No misleading algorithmic myths in core technical docs
    assert "regularizador bayesiano" not in theory.lower()
    for name, text in (("ARCHITECTURE.md", arch), ("RANKING.md", ranking), ("THEORY.md", theory), ("EVAL.md", eval_doc)):
        # Any mention of RM3 must be an explicit negation ("não RM3" / "not RM3")
        for match in re.finditer(r"RM3", text):
            window = text[max(0, match.start() - 25) : match.end() + 25].lower()
            assert "não rm3" in window or "not rm3" in window, f"Unguarded RM3 claim in {name}: {window!r}"
        # Any mention of difusão espectral / Laplaciana must be negated
        for match in re.finditer(r"difus[aã]o espectral|laplacian", text, re.I):
            window = text[max(0, match.start() - 40) : match.end() + 25].lower()
            assert any(neg in window for neg in ("não", "nem", "not")), (
                f"Unguarded spectral claim in {name}: {window!r}"
            )

    # Architecture & Deployment reflect v1.1+ upgrades
    for text in (arch, deploy):
        assert "basins.json" in text
        assert "faiss.index" in text
        assert "BASINRAG_MAX_CONCURRENCY" in text
        assert "passagem única" in text.lower()
    assert "O(N)" in arch and "O(N)" in theory
    assert "SubmodularBudgetPacker" in arch and "SubmodularBudgetPacker" in ranking
    assert "prune_redundant_texts()" in arch and "prune_redundant_texts()" in ranking
