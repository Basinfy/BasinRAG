"""AST symbol extraction and structural edges for code ingest."""
from basinrag.core.ids import make_node_id
from basinrag.core.topology import BasinTopologyEngine
from basinrag.indexer.code_ast import (
    collect_import_targets,
    extract_python_symbols,
    resolve_structural_links,
)
import numpy as np


SAMPLE = '''\
import os
from pkg.util import helper

class Foo:
    """doc"""
    x = 1

    def bar(self):
        return helper()

def top():
    return os.getcwd()
'''


def test_extract_python_symbols_orders_module_class_methods():
    units = extract_python_symbols("mod.py", SAMPLE)
    kinds = [u["kind"] for u in units]
    assert "module" in kinds
    assert "class" in kinds
    assert "function" in kinds
    bar = next(u for u in units if u["symbol"].endswith(".bar") or u["symbol"].endswith("::Foo.bar") or "Foo.bar" in u["symbol"] or u["symbol"].endswith(".bar"))
    # parent of method is class qualname
    assert "Foo" in bar["parent_symbol"] or bar["parent_symbol"].endswith("::Foo")
    assert collect_import_targets(SAMPLE) == ["os", "pkg.util"]


def test_topology_adds_contains_edges_from_metadata():
    units = extract_python_symbols("mod.py", SAMPLE)
    nodes = []
    for unit in units:
        text = unit["text"]
        nid = make_node_id("mod.py", unit["chunk_index"], text)
        nodes.append({
            "id": nid,
            "text": text,
            "embedding": np.array([1.0, 0.0], dtype=np.float32),
            "source": "mod.py",
            "chunk_index": unit["chunk_index"],
            "metadata": {
                "file_path": "mod.py",
                "symbol": unit["symbol"],
                "kind": unit["kind"],
                "parent_symbol": unit["parent_symbol"],
                "imports": collect_import_targets(SAMPLE) if unit["kind"] == "module" else [],
            },
        })
    links = resolve_structural_links(nodes)
    assert any(t == "contains" for _, _, t in links)

    engine = BasinTopologyEngine(open_stores=False)
    engine.build_graph(nodes)
    types = {d.get("type") for _, _, d in engine.graph.edges(data=True)}
    assert "sequential" in types
    assert any(d.get("contains") or d.get("type") == "contains" for _, _, d in engine.graph.edges(data=True))
