"""AST-based Python symbol extraction for code-repo topology."""
from __future__ import annotations

import ast
import textwrap
from typing import Any, Dict, List, Sequence, Tuple


_COMMON_BUILTINS = frozenset({
    "len", "str", "int", "float", "bool", "dict", "list", "set", "tuple",
    "isinstance", "issubclass", "super", "print", "range", "enumerate",
    "zip", "min", "max", "sum", "any", "all", "sorted", "reversed",
    "getattr", "setattr", "hasattr", "delattr", "open", "type", "object",
    "repr", "format", "id", "hash", "iter", "next", "map", "filter",
    "abs", "round", "bytes", "bytearray", "ValueError", "TypeError",
    "KeyError", "RuntimeError", "AttributeError", "IndexError",
    "NotImplementedError", "Exception",
})


def _node_start_line(node: ast.AST) -> int:
    lineno = int(getattr(node, "lineno", 1))
    decorators = getattr(node, "decorator_list", None) or []
    dec_lines = [
        int(getattr(d, "lineno", lineno))
        for d in decorators
        if getattr(d, "lineno", None) is not None
    ]
    return min([lineno, *dec_lines])


def _extract_call_names(node: ast.AST, max_calls: int = 32) -> List[str]:
    calls: List[str] = []
    seen: set[str] = set()
    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue
        func = child.func
        name = ""
        if isinstance(func, ast.Name):
            name = func.id
        elif isinstance(func, ast.Attribute):
            name = func.attr
        if not name or len(name) < 2 or name in _COMMON_BUILTINS or name in seen:
            continue
        seen.add(name)
        calls.append(name)
        if len(calls) >= max_calls:
            break
    return calls


def _span_text(source: str, node: ast.AST) -> str:
    lines = source.splitlines()
    start = max(0, _node_start_line(node) - 1)
    end = int(getattr(node, "end_lineno", start + 1) or (start + 1))
    return textwrap.dedent("\n".join(lines[start:end])).strip()


def _emit_large_aware_unit(
    units: List[Dict[str, Any]],
    *,
    text: str,
    symbol: str,
    kind: str,
    start_line: int,
    end_line: int,
    parent_symbol: str,
    calls: Sequence[str] = (),
    max_chars: int = 2400,
) -> None:
    text = text.strip()
    if not text:
        return
    calls_list = list(calls)
    if len(text) <= max_chars:
        units.append({
            "text": text,
            "symbol": symbol,
            "kind": kind,
            "start_line": start_line,
            "end_line": end_line,
            "parent_symbol": parent_symbol,
            "calls": calls_list,
            "chunk_index": len(units),
        })
        return
    lines = text.splitlines()
    buf: List[str] = []
    buf_len = 0
    part = 0
    chunk_start = start_line
    for offset, line in enumerate(lines):
        add = len(line) + (1 if buf else 0)
        if buf and buf_len + add > max_chars:
            part_end = start_line + offset - 1
            units.append({
                "text": "\n".join(buf).strip(),
                "symbol": symbol if part == 0 else f"{symbol}#part{part}",
                "kind": kind,
                "start_line": chunk_start,
                "end_line": max(chunk_start, part_end),
                "parent_symbol": parent_symbol if part == 0 else symbol,
                "calls": calls_list if part == 0 else [],
                "chunk_index": len(units),
            })
            part += 1
            buf = [line]
            buf_len = len(line)
            chunk_start = start_line + offset
        else:
            buf.append(line)
            buf_len += add if buf_len else len(line)
    if buf:
        units.append({
            "text": "\n".join(buf).strip(),
            "symbol": symbol if part == 0 else f"{symbol}#part{part}",
            "kind": kind,
            "start_line": chunk_start,
            "end_line": max(chunk_start, end_line),
            "parent_symbol": parent_symbol if part == 0 else symbol,
            "calls": calls_list if part == 0 else [],
            "chunk_index": len(units),
        })


def extract_python_symbols(rel_path: str, source: str, max_chars: int = 2400) -> List[Dict[str, Any]]:
    """Split a Python file into module/class/function units with parent links.

    Returns dicts with keys: text, symbol, kind, start_line, end_line,
    parent_symbol, chunk_index (document order).
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        text = (source or "").strip()
        if not text:
            return []
        units: List[Dict[str, Any]] = []
        _emit_large_aware_unit(
            units,
            text=text,
            symbol=rel_path,
            kind="module",
            start_line=1,
            end_line=max(1, text.count("\n") + 1),
            parent_symbol="",
            max_chars=max_chars,
        )
        for i, unit in enumerate(units):
            unit["chunk_index"] = i
        return units

    units = []
    body = list(tree.body)
    lines = source.splitlines()
    block_idx = 0

    def _emit_module_block(block_nodes: Sequence[ast.AST]) -> None:
        nonlocal block_idx
        if not block_nodes:
            return
        start = int(getattr(block_nodes[0], "lineno", 1))
        end = int(getattr(block_nodes[-1], "end_lineno", start) or start)
        block_text = "\n".join(lines[start - 1 : end]).strip()
        if not block_text:
            return
        sym = f"{rel_path}::__module__" if block_idx == 0 else f"{rel_path}::__module_block_{block_idx}__"
        block_idx += 1
        _emit_large_aware_unit(
            units,
            text=block_text,
            symbol=sym,
            kind="module",
            start_line=start,
            end_line=end,
            parent_symbol="",
            max_chars=max_chars,
        )

    def walk(nodes: Sequence[ast.AST], parent_symbol: str, *, is_top_level: bool = False) -> None:
        pending_module_nodes: List[ast.AST] = []
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if is_top_level and pending_module_nodes:
                    _emit_module_block(pending_module_nodes)
                    pending_module_nodes = []
                name = node.name
                qual = f"{parent_symbol}.{name}" if parent_symbol else f"{rel_path}::{name}"
                text = _span_text(source, node)
                _emit_large_aware_unit(
                    units,
                    text=text,
                    symbol=qual,
                    kind="function",
                    start_line=_node_start_line(node),
                    end_line=int(getattr(node, "end_lineno", node.lineno) or node.lineno),
                    parent_symbol=parent_symbol,
                    calls=_extract_call_names(node),
                    max_chars=max_chars,
                )
            elif isinstance(node, ast.ClassDef):
                if is_top_level and pending_module_nodes:
                    _emit_module_block(pending_module_nodes)
                    pending_module_nodes = []
                name = node.name
                qual = f"{parent_symbol}.{name}" if parent_symbol else f"{rel_path}::{name}"
                class_start = _node_start_line(node)
                # Class header + decorators + docstring / attributes before nested defs (and their decorators)
                nested = [
                    n for n in node.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                ]
                if nested:
                    header_end = min(_node_start_line(n) for n in nested) - 1
                else:
                    header_end = int(getattr(node, "end_lineno", class_start) or class_start)
                header = "\n".join(lines[class_start - 1 : max(class_start, header_end)]).strip()
                if not header:
                    header = f"class {name}:"
                _emit_large_aware_unit(
                    units,
                    text=header,
                    symbol=qual,
                    kind="class",
                    start_line=class_start,
                    end_line=max(class_start, header_end),
                    parent_symbol=parent_symbol,
                    calls=_extract_call_names(node),
                    max_chars=max_chars,
                )
                walk(list(node.body), qual, is_top_level=False)
            elif is_top_level:
                pending_module_nodes.append(node)
        if is_top_level and pending_module_nodes:
            _emit_module_block(pending_module_nodes)

    walk(body, "", is_top_level=True)
    for i, unit in enumerate(units):
        unit["chunk_index"] = i
    return units


def collect_import_targets(source: str, rel_path: str = "") -> List[str]:
    """Return dotted module names imported by ``source`` (best-effort)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    rel_parts = rel_path.replace("\\", "/").split("/") if rel_path else []
    pkg_parts = rel_parts[:-1] if len(rel_parts) > 1 else []
    targets: List[str] = []
    seen = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name and alias.name not in seen:
                    seen.add(alias.name)
                    targets.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            level = int(getattr(node, "level", 0) or 0)
            mod = node.module or ""
            if level > 0 and pkg_parts:
                up = level - 1
                base = pkg_parts[: len(pkg_parts) - up] if up < len(pkg_parts) else []
                resolved = ".".join([*base, *([mod] if mod else [])])
                if resolved and resolved not in seen:
                    seen.add(resolved)
                    targets.append(resolved)
                for alias in node.names:
                    if alias.name and alias.name != "*":
                        candidate = f"{resolved}.{alias.name}" if resolved else alias.name
                        if candidate not in seen:
                            seen.add(candidate)
                            targets.append(candidate)
            elif mod and mod not in seen:
                seen.add(mod)
                targets.append(mod)
    return targets


def _short_symbol_name(symbol: str) -> str:
    if not symbol or "#part" in symbol:
        return ""
    tail = symbol.split("::")[-1].split(".")[-1].strip()
    if not tail or (tail.startswith("__") and tail.endswith("__")):
        return ""
    return tail


def _path_suffix_keys(norm_source: str) -> List[str]:
    """Return trailing slash-separated suffixes of a normalized path (up to 4 segments)."""
    clean = norm_source.lstrip("/")
    if not clean:
        return []
    parts = [p for p in clean.split("/") if p]
    max_depth = min(4, len(parts))
    return ["/".join(parts[len(parts) - depth :]) for depth in range(1, max_depth + 1)]


def _common_dir_depth(path_a: str, path_b: str) -> int:
    parts_a = [p for p in path_a.replace("\\", "/").split("/")[:-1] if p]
    parts_b = [p for p in path_b.replace("\\", "/").split("/")[:-1] if p]
    depth = 0
    for a, b in zip(parts_a, parts_b):
        if a != b:
            break
        depth += 1
    return depth


def resolve_structural_links(
    nodes: List[Dict[str, Any]],
) -> List[Tuple[str, str, str]]:
    """Build (parent_id, child_id, edge_type) from symbol metadata.

    Edge types: ``contains`` (parent_symbol → child), ``import`` (module →
    imported module preamble/entry when present), ``calls`` (caller → callee def).
    """
    by_symbol: Dict[str, str] = {}
    by_module_prefix: Dict[str, str] = {}
    source_entry_node: Dict[str, Tuple[bool, str]] = {}
    by_short_name: Dict[str, List[Tuple[str, str, str]]] = {}
    module_imports_by_source: Dict[str, set[str]] = {}

    for node in nodes:
        nid = str(node["id"])
        meta = node.get("metadata") or {}
        symbol = str(meta.get("symbol") or "")
        if symbol:
            by_symbol[symbol] = nid
        kind = str(meta.get("kind") or "")
        source = str(node.get("source") or meta.get("file_path") or "").replace("\\", "/")
        mod_key = source.rsplit(".", 1)[0].replace("/", ".") if source else ""
        if source and source.lower().endswith(".py"):
            existing = source_entry_node.get(source)
            if existing is None or (kind == "module" and not existing[0]):
                source_entry_node[source] = (kind == "module", nid)
        if kind == "module" and source:
            by_module_prefix[mod_key] = nid
            by_module_prefix[source] = nid
            imports = {str(t) for t in (meta.get("imports") or []) if t}
            if imports:
                module_imports_by_source.setdefault(source, set()).update(imports)
        elif kind in ("function", "class"):
            short = _short_symbol_name(symbol)
            if short:
                by_short_name.setdefault(short, []).append((nid, source, mod_key))

    by_path_suffix: Dict[str, List[Tuple[str, str]]] = {}
    for src, (_is_mod, entry_nid) in source_entry_node.items():
        mod_key = src.rsplit(".", 1)[0].replace("/", ".")
        by_module_prefix.setdefault(mod_key, entry_nid)
        by_module_prefix.setdefault(src, entry_nid)
        for suffix in _path_suffix_keys(src):
            by_path_suffix.setdefault(suffix, []).append((entry_nid, src))

    def _resolve_import_target(target: str, importer_source: str, child_id: str) -> str:
        key = str(target).strip()
        if not key:
            return ""
        rel_py = key.replace(".", "/") + ".py"
        rel_init = key.replace(".", "/") + "/__init__.py"
        exact = (
            by_module_prefix.get(key)
            or by_module_prefix.get(rel_py)
            or by_module_prefix.get(rel_init)
        )
        if exact and exact != child_id:
            return exact

        candidates: List[Tuple[str, str]] = []
        for suffix_key in (rel_py, rel_init):
            for cand_nid, cand_src in by_path_suffix.get(suffix_key, ()):
                if cand_nid != child_id and cand_src != importer_source:
                    candidates.append((cand_nid, cand_src))
        if not candidates:
            return ""
        if len(candidates) == 1:
            return candidates[0][0]
        scored = [
            (_common_dir_depth(importer_source, cand_src), cand_nid)
            for cand_nid, cand_src in candidates
        ]
        max_depth = max(depth for depth, _ in scored)
        best = [nid for depth, nid in scored if depth == max_depth]
        return best[0] if len(best) == 1 and max_depth > 0 else ""

    edges: List[Tuple[str, str, str]] = []
    seen_imports: set[Tuple[str, str]] = set()
    seen_calls: set[Tuple[str, str]] = set()
    for node in nodes:
        child = str(node["id"])
        meta = node.get("metadata") or {}
        source = str(node.get("source") or meta.get("file_path") or "").replace("\\", "/")
        parent_sym = str(meta.get("parent_symbol") or "")
        if parent_sym and parent_sym in by_symbol:
            edges.append((by_symbol[parent_sym], child, "contains"))
        for target in meta.get("imports") or []:
            parent = _resolve_import_target(str(target), source, child)
            if parent and parent != child:
                imp_pair = (parent, child)
                if imp_pair not in seen_imports:
                    seen_imports.add(imp_pair)
                    edges.append((parent, child, "import"))

        caller_imports = module_imports_by_source.get(source, set())
        for callee in meta.get("calls") or []:
            targets = by_short_name.get(str(callee), [])
            if not targets:
                continue
            preferred = [
                t_nid
                for t_nid, t_src, t_mod in targets
                if t_nid != child
                and (
                    (source and t_src == source)
                    or (
                        t_mod
                        and any(
                            imp == t_mod
                            or t_mod.startswith(imp + ".")
                            or t_mod.endswith("." + imp)
                            or imp.startswith(t_mod + ".")
                            for imp in caller_imports
                        )
                    )
                )
            ]
            chosen = preferred[:3] if preferred else ([t_nid for t_nid, _, _ in targets if t_nid != child] if len(targets) <= 3 else [])
            for t_nid in chosen:
                pair = (child, t_nid)
                if pair not in seen_calls:
                    seen_calls.add(pair)
                    edges.append((child, t_nid, "calls"))
    return edges
