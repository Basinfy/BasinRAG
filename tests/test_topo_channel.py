"""TopoFeatureEncoder + 3rd RRF channel (hybrid_topo_rrf)."""
from types import SimpleNamespace

import networkx as nx
import numpy as np

from basinrag.indexer.bm25 import BM25Index
from basinrag.retriever.fusion import weighted_rrf
from basinrag.retriever.hybrid_search import HybridSearch
from basinrag.retriever.local_search import TopologicalLocalSearch
from basinrag.retriever.topo_features import TopoFeatureEncoder, rank_topo_ids


def _longdoc_engine():
    engine = SimpleNamespace(graph=nx.Graph(), basins={}, bm25=None)
    # Two chunks of same doc → not flat
    for i, (nid, text, vec) in enumerate(
        (
            ("a0", "alpha one", [1.0, 0.0]),
            ("a1", "alpha two hops", [0.9, 0.1]),
            ("b0", "beta other", [0.0, 1.0]),
        )
    ):
        engine.graph.add_node(
            nid,
            text=text,
            embedding=np.asarray(vec, dtype=np.float32),
            chunk_index=i if nid.startswith("a") else 0,
            source="a.txt" if nid.startswith("a") else "b.txt",
            hops=0 if nid == "a0" else 1,
            basin_id="B",
            metadata={},
        )
    engine.graph.add_edge("a0", "a1", type="sequential", weight=1.0)
    tree = nx.DiGraph()
    tree.add_nodes_from(["a0", "a1"])
    engine.basins = {"B": SimpleNamespace(rho_tree=tree, cohesion=0.85)}
    engine.hops_of = lambda nid: int(engine.graph.nodes[nid].get("hops", 0))
    engine.basin_id_of = lambda nid: str(engine.graph.nodes[nid].get("basin_id", ""))
    return engine


def test_weighted_rrf_third_channel_changes_order():
    two = weighted_rrf(["a", "b", "c"], ["c", "b", "a"], alpha=0.4)
    three = weighted_rrf(
        ["a", "b", "c"], ["c", "b", "a"], alpha=0.4, topo_ids=["a", "b", "c"], beta=0.2
    )
    assert two != three
    assert max(three.values()) >= max(two.values()) * 0.5


def test_topo_encoder_prefers_low_hop():
    engine = _longdoc_engine()
    scores = TopoFeatureEncoder().encode(
        engine, ["a0", "a1", "b0"], ["a0"], {"a0": 1.0}
    )
    assert scores["a0"] >= scores["a1"]
    assert rank_topo_ids(scores)[0] == "a0"


def test_hybrid_topo_channel_noop_when_flat():
    engine = SimpleNamespace(graph=nx.Graph(), basins={}, bm25=None)
    for nid in ("d1", "d2"):
        engine.graph.add_node(
            nid,
            text=f"doc {nid}",
            embedding=np.array([1.0, 0.0], dtype=np.float32),
            chunk_index=0,
            source=nid,
            hops=0,
            basin_id=nid,
            metadata={},
        )
        engine.basins[nid] = SimpleNamespace(rho_tree=nx.DiGraph(), cohesion=1.0)
    engine.basins["d1"].rho_tree.add_node("d1")
    engine.basins["d2"].rho_tree.add_node("d2")
    engine.hops_of = lambda nid: 0
    engine.basin_id_of = lambda nid: nid
    bm25 = BM25Index()
    bm25.build(["d1", "d2"], ["doc d1", "doc d2"])
    engine.bm25 = bm25
    local = TopologicalLocalSearch(engine)
    hybrid = HybridSearch(engine, local)
    q = np.array([1.0, 0.0], dtype=np.float32)
    base = hybrid.search_nodes("doc", q, top_k=2, use_topo_channel=False)
    topo = hybrid.search_nodes("doc", q, top_k=2, use_topo_channel=True, topo_channel_beta=0.15)
    assert [h["id"] for h in base] == [h["id"] for h in topo]
