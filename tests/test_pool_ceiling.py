from __future__ import annotations

from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from basinrag.eval.metrics import ndcg_at_k
from basinrag.eval.pool_ceiling import (
    CEILING_DELTA,
    HYBRID_MIN_BASELINE,
    interpret_ceiling,
    oracle_ndcg_at_k,
    oracle_ranking,
)
from basinrag.retriever.fusion import rank_documents_first_chunk


def test_oracle_ranking_places_golds_first():
    pool = ["p1", "p2", "gold", "p3"]
    assert oracle_ranking(pool, {"gold"}) == ["gold", "p1", "p2", "p3"]
    assert oracle_ranking(pool, {"missing"}) == pool


def test_oracle_ndcg_is_one_when_gold_is_in_pool():
    pool = ["noise"] * 40 + ["gold"]
    assert oracle_ndcg_at_k(pool, {"gold"}, k=10) == pytest.approx(1.0)
    truncated = pool[:50]
    assert "gold" not in truncated[:40]
    assert oracle_ndcg_at_k(truncated[:40], {"gold"}, k=10) == pytest.approx(0.0)


def test_oracle_ndcg_matches_metrics_helper():
    ranked = oracle_ranking(["a", "b", "c"], {"b", "c"})
    assert ranked == ["b", "c", "a"]
    assert oracle_ndcg_at_k(["a", "b", "c"], {"b", "c"}, k=10) == pytest.approx(
        ndcg_at_k(ranked, {"b", "c"}, 10)
    )


def test_interpret_ceiling_kills_ltr_without_headroom():
    dead = interpret_ceiling(HYBRID_MIN_BASELINE + CEILING_DELTA - 1e-6)
    assert dead["ltr_second_stage_dead"] is True
    assert dead["verdict"] == "LTR_DEAD_UNTIL_POOL_CHANGES"
    alive = interpret_ceiling(HYBRID_MIN_BASELINE + CEILING_DELTA)
    assert alive["ltr_second_stage_dead"] is False
    assert alive["verdict"] == "POOL_HAS_HEADROOM"


def test_rank_documents_first_chunk_keeps_buried_paper_over_full_pool():
    engine = SimpleNamespace(graph=nx.Graph())
    for i in range(12):
        engine.graph.add_node(f"a{i}", metadata={"doc_id": "A"}, source="A")
    engine.graph.add_node("b0", metadata={"doc_id": "B"}, source="B")
    order = [f"a{i}" for i in range(12)] + ["b0"]
    scores = {f"a{i}": 3.0 - i * 0.05 for i in range(12)}
    scores["b0"] = 1.0
    naive = rank_documents_first_chunk(engine, order[:10], scores)
    assert naive == ["a0"]
    full = rank_documents_first_chunk(engine, order, scores, max_docs=2)
    assert full == ["a0", "b0"]
    assert rank_documents_first_chunk(engine, [], scores) == []
