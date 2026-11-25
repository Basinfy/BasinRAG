"""Stable content-addressed node IDs so re-ingest does not duplicate the graph."""
from __future__ import annotations

import hashlib
import re


def make_node_id(source: str, chunk_index: int, text: str) -> str:
    payload = f"{source}\0{chunk_index}\0{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:24]


# Match Latin/Cyrillic words (including hyphenated scientific terms and alphanumeric codes) and individual CJK ideographs/syllables
_WORD = re.compile(
    r"[A-Za-zÀ-ÿ0-9_\u0400-\u04FF]+(?:[-_][A-Za-zÀ-ÿ0-9_\u0400-\u04FF]+)*|"
    r"[\u4E00-\u9FFF\u3040-\u309F\u30A0-\u30FF\uAC00-\uD7AF]"
)


def _split_identifier_subtokens(raw_token: str) -> list[str]:
    """Split camelCase, ACRONYMPascal, and snake_case tokens into lowercase parts."""
    if "_" not in raw_token and not re.search(r"[a-z0-9][A-Z]|[A-Z]{2,}[a-z]", raw_token):
        return []
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", raw_token)
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", spaced)
    parts: list[str] = []
    for sub in re.findall(r"[A-Za-zÀ-ÿ0-9\u0400-\u04FF]+", spaced.lower()):
        if len(sub) >= 2:
            parts.append(sub)
    return parts


def tokenize(text: str) -> list[str]:
    tokens = []
    for m in _WORD.finditer(text or ""):
        raw_tok = m.group(0)
        tok = raw_tok.lower()
        tokens.append(tok)
        seen_sub = {tok}
        # If token is hyphenated (e.g., 'sars-cov-2' or 'il-6'), also index constituent parts
        if "-" in tok:
            for part in tok.split("-"):
                if part and part not in seen_sub:
                    seen_sub.add(part)
                    tokens.append(part)
        # Symmetrically index camelCase / snake_case subtokens for code and technical symbols
        for sub in _split_identifier_subtokens(raw_tok):
            if sub not in seen_sub:
                seen_sub.add(sub)
                tokens.append(sub)
    return tokens


def extract_code_identifiers(text: str) -> list[str]:
    """Extract high-confidence structural code identifiers from natural/code queries."""
    if not text:
        return []
    seen: set[str] = set()
    ordered: list[str] = []

    def _add(val: str) -> None:
        if val and val not in seen:
            seen.add(val)
            ordered.append(val)

    for match in re.findall(r"`([a-zA-Z0-9_./-]+)`", text):
        cleaned = match.strip("./")
        if len(cleaned) >= 2:
            _add(cleaned)
    for pattern in (
        r"\b[A-Z][a-z0-9]+[A-Z][a-zA-Z0-9]*\b",
        r"\b[a-z][a-z0-9]*[A-Z][a-zA-Z0-9]*\b",
        r"\b[A-Z]{2,}[a-z][a-zA-Z0-9]*\b",
        r"\b[a-zA-Z0-9]+_[a-zA-Z0-9_]+\b",
    ):
        for match in re.findall(pattern, text):
            _add(match)
    for match in re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)+\b", text):
        for part in match.split("."):
            if len(part) > 3:
                _add(part)
    return ordered


def extract_dotted_paths(text: str) -> list[str]:
    """Extract dotted module subpaths (e.g. 'ascii.qdp' -> ['ascii/qdp'])."""
    if not text:
        return []
    paths: list[str] = []
    seen: set[str] = set()
    for match in re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)+\b", text):
        parts = match.split(".")
        if len(parts) >= 2:
            for candidate in ("/".join(parts), "/".join(parts[-2:])):
                if candidate not in seen:
                    seen.add(candidate)
                    paths.append(candidate)
    return paths

