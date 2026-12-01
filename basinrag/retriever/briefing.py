"""Token-budgeted briefing: L0 hubs, L1/L2 neighbors, L3 satellites."""
from __future__ import annotations

import ast
import hashlib
import re
import textwrap
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence, TypeVar

from ..core.ids import tokenize

MIN_CONFIDENCE = 0.15
SATELLITE_CHARS = 400
MAX_SATELLITES = 4

_T = TypeVar("_T")


def estimate_tokens(text: str) -> int:
    """Conservative script-aware fallback when a generator tokenizer is unavailable."""
    if not text:
        return 0

    def is_cjk(char: str) -> bool:
        return (
            "\u3040" <= char <= "\u30ff"
            or "\u3400" <= char <= "\u9fff"
            or "\uac00" <= char <= "\ud7af"
        )

    cjk = sum(1 for char in text if is_cjk(char))
    other = sum(1 for char in text if not char.isspace() and not is_cjk(char))
    return cjk + max(0, (other + 1) // 2)


def cap_satellite(text: str) -> str:
    text = (text or "").strip()
    if len(text) <= SATELLITE_CHARS:
        return text
    return text[:SATELLITE_CHARS].rstrip()


def truncate_to_token_budget(
    text: str,
    max_tokens: int,
    token_counter: Optional[Callable[[str], int]] = None,
    marker: str = "\n…",
) -> str:
    """Binary-search text truncation to fit ``max_tokens``, snapping on lines and closing fences."""
    if max_tokens <= 0 or not text:
        return ""
    count = token_counter or estimate_tokens
    if count(text) <= max_tokens:
        return text

    suffix = marker if marker and count(marker) <= max_tokens else ""
    lo = 0
    hi = len(text)
    best = suffix
    best_end = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[:mid] + suffix
        if count(candidate) <= max_tokens:
            best = candidate
            best_end = mid
            lo = mid + 1
        else:
            hi = mid - 1

    if best_end == 0:
        return ""

    if 0 < best_end < len(text) and max_tokens >= 30 and text[best_end - 1] != "\n" and text[best_end] != "\n":
        prefix = text[:best_end]
        last_nl = prefix.rfind("\n")
        snap_limit = min(100, max(1, int(len(prefix) * 0.15)))
        if last_nl >= 0 and best_end - last_nl <= snap_limit:
            snapped = prefix[:last_nl] + suffix
            if count(snapped) <= max_tokens:
                best = snapped
                best_end = last_nl

    prefix = text[:best_end]
    fences = list(re.finditer(r"^([ \t]*```[^\n]*)", prefix, re.MULTILINE))
    if len(fences) % 2 == 1:
        closed = prefix.rstrip(" \t").rstrip("\n") + "\n```" + suffix
        if count(closed) <= max_tokens:
            return closed
        open_idx = fences[-1].start()
        stripped = prefix[:open_idx].rstrip()
        stripped_cand = (stripped + suffix) if stripped else suffix
        if count(stripped_cand) <= max_tokens:
            return stripped_cand
    return best


def interleave_by_mass(
    items: Sequence[_T],
    basin_ids: Sequence[str],
    shares: Mapping[str, float],
    get_basin_id: Callable[[_T], str],
) -> List[_T]:
    """Mass-weighted interleave across distinct basins (smooth deficit round-robin)."""
    unique_basins = list(dict.fromkeys(bid for bid in basin_ids if bid))
    if len(unique_basins) <= 1 or len(items) <= 1:
        return list(items)
    id_set = set(unique_basins)
    primary = unique_basins[0]
    buckets: Dict[str, List[_T]] = {bid: [] for bid in unique_basins}
    for item in items:
        bid = get_basin_id(item)
        buckets[bid if bid in id_set else primary].append(item)

    idx: Dict[str, int] = {bid: 0 for bid in unique_basins}
    credit: Dict[str, float] = {bid: 0.0 for bid in unique_basins}
    out: List[_T] = []
    for _ in range(len(items)):
        pick: Optional[str] = None
        best_credit = float("-inf")
        for bid in unique_basins:
            if idx[bid] >= len(buckets[bid]):
                continue
            cand_credit = credit[bid] + float(shares.get(bid, 0.0))
            if cand_credit > best_credit:
                best_credit = cand_credit
                pick = bid
        if pick is None:
            break
        credit[pick] = credit[pick] + float(shares.get(pick, 0.0)) - 1.0
        pos = idx[pick]
        out.append(buckets[pick][pos])
        idx[pick] = pos + 1
    return out


@dataclass
class SubmodularCandidate:
    item_id: str
    cost_tokens: int
    relevance: float
    group_id: str = ""
    terms: Sequence[str] = field(default_factory=tuple)


@dataclass
class SubmodularPackResult:
    selected: List[SubmodularCandidate]
    total_tokens: int
    utility: float
    covered_groups: List[str]
    covered_terms_count: int


class SubmodularBudgetPacker:
    """Lazy density-greedy packing with consistent coverage/diversity/relevance objective."""

    @staticmethod
    def pack(
        candidates: Sequence[SubmodularCandidate],
        *,
        budget: int,
        lambda_cov: float = 0.35,
        lambda_div: float = 0.25,
        lambda_rel: float = 0.40,
    ) -> SubmodularPackResult:
        cap = max(0, int(budget))
        if cap <= 0 or not candidates:
            return SubmodularPackResult([], 0, 0.0, [], 0)
        if any(w < 0 for w in (lambda_cov, lambda_div, lambda_rel)):
            raise ValueError("Utility weights must be nonnegative")

        valid = [c for c in candidates if 0 < int(c.cost_tokens) <= cap]
        if not valid:
            return SubmodularPackResult([], 0, 0.0, [], 0)

        def _rel(item: SubmodularCandidate) -> float:
            return max(0.0, min(1.0, float(item.relevance)))

        def _terms(item: SubmodularCandidate) -> set[str]:
            return {str(t).lower() for t in item.terms if t}

        def _utility(items: Sequence[SubmodularCandidate]) -> float:
            distinct_terms: set[str] = set()
            distinct_groups: set[str] = set()
            rel_sum = 0.0
            for item in items:
                distinct_terms.update(_terms(item))
                if item.group_id:
                    distinct_groups.add(item.group_id)
                rel_sum += _rel(item)
            return (
                lambda_cov * (len(distinct_terms) / 5.0)
                + lambda_div * len(distinct_groups)
                + lambda_rel * rel_sum
            )

        best_single = max(valid, key=lambda item: _utility([item]))
        best_single_u = _utility([best_single])

        covered_terms: set[str] = set()
        covered_groups: set[str] = set()
        selected_ids: set[str] = set()
        selected: List[SubmodularCandidate] = []
        used = 0

        def _density(item: SubmodularCandidate) -> float:
            new_terms = sum(1 for t in _terms(item) if t not in covered_terms)
            new_group = 1.0 if (item.group_id and item.group_id not in covered_groups) else 0.0
            gain = lambda_cov * (new_terms / 5.0) + lambda_div * new_group + lambda_rel * _rel(item)
            return gain / max(1, int(item.cost_tokens))

        pool: List[tuple[float, int, SubmodularCandidate]] = [
            (_density(item), idx, item) for idx, item in enumerate(valid)
        ]
        pool.sort(key=lambda row: (-row[0], row[1]))

        while pool and used < cap:
            _old_d, orig_idx, top_item = pool[0]
            fresh_d = _density(top_item)
            if len(pool) > 1 and fresh_d < pool[1][0]:
                pool.pop(0)
                lo, hi = 0, len(pool)
                while lo < hi:
                    mid = (lo + hi) // 2
                    if pool[mid][0] > fresh_d:
                        lo = mid + 1
                    else:
                        hi = mid
                pool.insert(lo, (fresh_d, orig_idx, top_item))
                continue

            pool.pop(0)
            if top_item.item_id in selected_ids or used + top_item.cost_tokens > cap:
                continue
            selected.append(top_item)
            selected_ids.add(top_item.item_id)
            used += int(top_item.cost_tokens)
            if top_item.group_id:
                covered_groups.add(top_item.group_id)
            covered_terms.update(_terms(top_item))
            pool = [
                row
                for row in pool
                if row[2].item_id not in selected_ids and used + row[2].cost_tokens <= cap
            ]

        greedy_u = _utility(selected)
        final_selected = [best_single] if best_single_u > greedy_u else selected
        final_cost = sum(int(i.cost_tokens) for i in final_selected)
        final_u = max(best_single_u, greedy_u)
        final_groups = list(dict.fromkeys(i.group_id for i in final_selected if i.group_id))
        final_terms: set[str] = set()
        for item in final_selected:
            final_terms.update(_terms(item))
        return SubmodularPackResult(
            selected=final_selected,
            total_tokens=final_cost,
            utility=round(final_u, 4),
            covered_groups=final_groups,
            covered_terms_count=len(final_terms),
        )


def compact_code_signature(text: str) -> Optional[str]:
    """Extract decorators + Python def/class signature + docstring for tight budgets.

    Implements the Rivet representation ladder fallback (full snippet ->
    signature) when a full neighbor code unit overflows the remaining budget.
    Returns ``None`` if ``text`` is not a Python definition or if compacting
    saves less than 10% of characters.
    """
    raw = (text or "").strip()
    if not raw or not re.search(r"^(?:[ \t]*@[^\n]+\n)*[ \t]*(?:async[ \t]+def|def|class)\s+\w+", raw, re.MULTILINE):
        return None
    dedented = textwrap.dedent(raw)
    lines = dedented.splitlines()
    if len(lines) <= 2:
        return None

    sig_lines: Optional[List[str]] = None
    try:
        tree = ast.parse(dedented)
    except SyntaxError:
        tree = None

    if tree is not None and tree.body and isinstance(
        tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    ):
        node = tree.body[0]
        body = getattr(node, "body", [])
        if body:
            end_hdr = int(getattr(body[0], "lineno", 1)) - 1
            if isinstance(body[0], ast.Expr):
                doc_val = body[0].value
                if isinstance(doc_val, ast.Constant) and isinstance(doc_val.value, str):
                    end_hdr = int(getattr(body[0], "end_lineno", end_hdr) or end_hdr)
            sig_lines = lines[: max(1, end_hdr)]

    if sig_lines is None:
        collected: List[str] = []
        depth = 0
        seen_def = False
        for line in lines:
            stripped = line.strip()
            collected.append(line)
            if not seen_def and re.match(r"^(?:async\s+def|def|class)\s+", stripped):
                seen_def = True
            if seen_def:
                depth += line.count("(") + line.count("[") - line.count(")") - line.count("]")
                if depth <= 0 and stripped.endswith(":"):
                    break
        sig_lines = collected if seen_def else []

    if not sig_lines:
        return None
    compact = "\n".join(sig_lines).rstrip()
    if not compact or len(compact) >= int(len(raw) * 0.90):
        return None
    return compact + "\n    ..."


def prune_redundant_texts(
    texts: Sequence[str],
    *,
    baseline_texts: Sequence[str] = (),
    jaccard_threshold: float = 0.80,
) -> List[int]:
    """Return ordered indices dropping normalized duplicates and near-duplicate texts."""
    seen_hashes: set[str] = set()
    accepted_tokens: List[set[str]] = []

    def _norm(val: str) -> str:
        return " ".join((val or "").split()).lower()

    for base in baseline_texts:
        norm = _norm(base)
        if not norm:
            continue
        seen_hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
        toks = set(tokenize(norm))
        if len(toks) >= 6:
            accepted_tokens.append(toks)

    kept: List[int] = []
    for idx, raw in enumerate(texts):
        norm = _norm(raw)
        if not norm:
            continue
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            continue
        toks = set(tokenize(norm))
        if len(toks) >= 6:
            redundant = False
            for prev in accepted_tokens:
                union = len(toks | prev)
                if union > 0 and (len(toks & prev) / union) >= jaccard_threshold:
                    redundant = True
                    break
            if redundant:
                continue
            accepted_tokens.append(toks)
        seen_hashes.add(digest)
        kept.append(idx)
    return kept


@dataclass
class BriefingPacket:
    hubs: List[str] = field(default_factory=list)
    neighbors: List[str] = field(default_factory=list)
    satellites: List[str] = field(default_factory=list)
    node_ids: List[str] = field(default_factory=list)
    confidence: float = 0.0

    def texts_for_rerank(self) -> List[str]:
        """Raw passages only — never mix L3 headers into the cross-encoder."""
        return list(self.hubs) + list(self.neighbors)

    def as_context(
        self,
        max_tokens: int = 2000,
        token_counter=None,
        *,
        use_submodular: bool = True,
    ) -> str:
        """Two-pass measured allocation: reserve seed hubs, then pack neighbors & satellites."""
        if max_tokens <= 0:
            return ""
        count = token_counter or estimate_tokens
        sections: Dict[str, List[str]] = {"Hubs": [], "Neighbors": [], "Satellites": []}

        def _render() -> str:
            blocks: List[str] = []
            for label in ("Hubs", "Neighbors", "Satellites"):
                if sections[label]:
                    blocks.append(f"[{label}]\n" + "\n\n".join(sections[label]))
            return "\n\n".join(blocks)

        hubs = [str(h or "").strip() for h in self.hubs if str(h or "").strip()]
        if hubs:
            per_hub_compact = max(8, int((max_tokens * 0.70) // len(hubs)))
            # Pass 1: reserve compact entries so no seed hub is starved by Hub #1
            for hub in hubs:
                sections["Hubs"].append(hub)
                if count(_render()) <= max_tokens:
                    continue
                sections["Hubs"].pop()
                compact = truncate_to_token_budget(hub, per_hub_compact, count)
                if not compact:
                    break
                sections["Hubs"].append(compact)
                if count(_render()) > max_tokens:
                    sections["Hubs"].pop()
                    break

            # Pass 2: upgrade truncated hubs toward full text when headroom remains
            for idx, hub in enumerate(hubs):
                if idx >= len(sections["Hubs"]):
                    break
                if sections["Hubs"][idx] == hub:
                    continue
                prev = sections["Hubs"][idx]
                sections["Hubs"][idx] = hub
                if count(_render()) > max_tokens:
                    sections["Hubs"][idx] = prev

        neighbor_indices = prune_redundant_texts(
            self.neighbors, baseline_texts=sections["Hubs"]
        )
        pruned_neighbors = [
            (orig_idx, str(self.neighbors[orig_idx] or "").strip())
            for orig_idx in neighbor_indices
            if str(self.neighbors[orig_idx] or "").strip()
        ]

        if pruned_neighbors and use_submodular:
            base_rendered = _render()
            base_tokens = count(base_rendered) if base_rendered else 0
            header_probe = (
                f"{base_rendered}\n\n[Neighbors]\n" if base_rendered else "[Neighbors]\n"
            )
            header_overhead = max(1, count(header_probe) - base_tokens)
            effective_budget = max(0, max_tokens - base_tokens - header_overhead)
            if effective_budget > 0:
                hub_terms = {
                    t for h in sections["Hubs"] for t in tokenize(h) if len(t) > 2
                }
                cand_texts: Dict[str, str] = {}
                candidates: List[SubmodularCandidate] = []
                for rank, (orig_idx, item) in enumerate(pruned_neighbors):
                    chosen_text = item
                    chosen_cost = max(1, count(chosen_text))
                    if chosen_cost > effective_budget:
                        sig = compact_code_signature(item)
                        if sig:
                            sig_cost = max(1, count(sig))
                            if sig_cost <= effective_budget:
                                chosen_text = sig
                                chosen_cost = sig_cost
                    item_id = f"nbr:{orig_idx}"
                    cand_texts[item_id] = chosen_text
                    novel_terms = tuple(
                        dict.fromkeys(
                            t
                            for t in tokenize(chosen_text)
                            if len(t) > 2 and t not in hub_terms
                        )
                    )
                    node_idx = len(self.hubs) + orig_idx
                    group_id = (
                        str(self.node_ids[node_idx])
                        if node_idx < len(self.node_ids) and self.node_ids[node_idx]
                        else item_id
                    )
                    candidates.append(
                        SubmodularCandidate(
                            item_id=item_id,
                            cost_tokens=chosen_cost,
                            relevance=1.0 / (1.0 + 0.15 * rank),
                            group_id=group_id,
                            terms=novel_terms,
                        )
                    )
                packed = SubmodularBudgetPacker.pack(candidates, budget=effective_budget)
                for sel in packed.selected:
                    text_val = cand_texts[sel.item_id]
                    sections["Neighbors"].append(text_val)
                    if count(_render()) > max_tokens:
                        sections["Neighbors"].pop()
        elif pruned_neighbors:
            for _orig_idx, item in pruned_neighbors:
                sections["Neighbors"].append(item)
                if count(_render()) <= max_tokens:
                    continue
                sections["Neighbors"].pop()
                sig = compact_code_signature(item)
                if sig:
                    sections["Neighbors"].append(sig)
                    if count(_render()) <= max_tokens:
                        continue
                    sections["Neighbors"].pop()
                if max_tokens - count(_render()) < 12:
                    break

        for raw in (cap_satellite(s) for s in self.satellites[:MAX_SATELLITES]):
            item = str(raw or "").strip()
            if not item:
                continue
            sections["Satellites"].append(item)
            if count(_render()) <= max_tokens:
                continue
            sections["Satellites"].pop()
            if max_tokens - count(_render()) < 12:
                break

        return _render()
