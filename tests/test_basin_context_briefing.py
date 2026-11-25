"""Phase 1: rho briefing order (hop↑, cohesion) and per-source caps."""
from types import SimpleNamespace

import networkx as nx
import numpy as np

from basinrag.retriever.base import BasinRAGRetriever


class _Encoder:
    def encode(self, text):
        return np.array([1.0, 0.0], dtype=np.float32)


def _retriever_with_basin(monkeypatch):
    graph = nx.Graph()
    engine = SimpleNamespace(graph=graph, basins={}, index_metadata={})
    engine.hops_of = lambda nid: int(graph.nodes[nid].get("hops", 0))
    engine.basin_id_of = lambda nid: str(graph.nodes[nid].get("basin_id", ""))
    # seed + four siblings: hops 0,1,2,2; two sources
    engine.graph.add_node(
        "seed",
        text="seed",
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        chunk_index=0,
        basin_id="B",
        hops=0,
        source="a.py",
        metadata={"file_path": "a.py"},
    )
    for nid, hop, source, text in (
        ("near", 1, "a.py", "near sibling"),
        ("far-a", 2, "a.py", "far a"),
        ("far-b", 2, "b.py", "far b"),
        ("far-c", 2, "a.py", "far c overflow"),
    ):
        engine.graph.add_node(
            nid,
            text=text,
            embedding=np.array([0.0, 1.0], dtype=np.float32),
            chunk_index=hop,
            basin_id="B",
            hops=hop,
            source=source,
            metadata={"file_path": source},
        )
        engine.graph.add_edge("seed", nid, type="sequential", weight=1.0)

    tree = nx.DiGraph()
    tree.add_nodes_from(["seed", "near", "far-a", "far-b", "far-c"])
    engine.basins = {"B": SimpleNamespace(rho_tree=tree, cohesion=0.9)}

    def install(self):
        self._local = SimpleNamespace(search_nodes=lambda *a, **k: [])
        self._global = SimpleNamespace(search_structured=lambda *a, **k: [])
        self._hybrid = SimpleNamespace(
            search_nodes=lambda *a, **k: [
                {"id": "seed", "text": "seed", "score": 0.9, "rank_score": 0.9, "basin_id": "B"}
            ]
        )
        self._reranker = None

    monkeypatch.setattr(BasinRAGRetriever, "_rebuild_indexes", install)
    return BasinRAGRetriever(engine=engine, encoder=_Encoder(), search_type="hybrid", top_k=3)


def test_basin_context_orders_by_hop_then_caps_per_source(monkeypatch):
    retriever = _retriever_with_basin(monkeypatch)
    extra = retriever._basin_context_nodes(["seed"], limit=10)
    ids = [item["id"] for item in extra]
    # hop 1 before hop 2; at most 2 from a.py (near + far-a); far-b from b.py allowed
    assert ids[0] == "near"
    assert "far-c" not in ids  # third a.py sibling capped
    assert ids.count("far-a") + ids.count("near") <= 2
    assert "far-b" in ids
    assert all("text" in item for item in extra)


def test_brief_keeps_rrf_seeds_before_rho_neighbors(monkeypatch):
    retriever = _retriever_with_basin(monkeypatch)
    packet = retriever.brief("query", top_k=1)
    assert packet.node_ids[0] == "seed"
    assert any(nid != "seed" for nid in packet.node_ids[1:])
    assert all(nid != "seed" for nid in packet.node_ids[1:] if nid in {"near", "far-a", "far-b", "far-c"})
