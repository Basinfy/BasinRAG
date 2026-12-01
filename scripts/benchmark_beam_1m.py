"""Reproducible BEAM-1M (~1M tokens) ingestion & retrieval benchmark for BasinRAG.

Benchmarks real end-to-end BasinRAG execution on Mohammadta/BEAM (1M split)
using 256-token chunks with 32-token overlap:

  - Mode A (Batch ingest): unmodified ``BasinRAG.ingest()`` end-to-end on the full
    conversation file with per-stage instrumentation (chunking, CPU embedding,
    topology graph/basins, BM25 CSR, atomic persistence with compact
    ``basins/basins.json`` + persisted ``faiss.index``) plus E2E retrieval latency
    (``encode_ms``, ``search_ms``, ``total_e2e_ms``, ``p50_ms``, ``p95_ms``) and
    retrieval quality metrics (answer/term recall & MRR).
  - Mode B (Real incremental ingest & sync): sequential streaming batches fed into
    a dedicated ``BasinRAG`` instance via real ``BasinRAG.ingest()`` (with full
    incremental graph, basins, BM25, FAISS ``clone_and_add``, and atomic
    persistence) followed by a real incremental ``BasinRAG.sync()`` update check
    and E2E retrieval evaluation.

Methodological note: Local offline CPU bi-encoder indexing (0 LLM calls,
retrieval-only) is NOT comparable via wall-clock speedup multipliers against
remote LLM-API memory systems (e.g., Mem0, MemOS, EMem, Memora in
arXiv:2610.30755). This script intentionally omits cross-paradigm speedup ratios.
"""

from __future__ import annotations

import argparse
import ast
import csv
import ctypes
import ctypes.wintypes
import functools
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import faiss
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from basinrag.core.persistence import (
    COMPACT_BASINS_FILENAME,
    FAISS_IDS_FILENAME,
    FAISS_INDEX_FILENAME,
    BasinPersistence,
)
from basinrag.core.topology import BasinTopologyEngine
from basinrag.eval.gate import summarize_e2e_latency
from basinrag.factory import BasinRAG, BasinRAGConfig
from basinrag.indexer.bm25 import BM25Index

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "were",
        "was", "are", "not", "but", "what", "when", "where", "which", "who",
        "how", "why", "did", "does", "can", "could", "would", "should", "will",
        "about", "into", "over", "under", "after", "before", "during", "between",
        "they", "them", "their", "there", "here", "then", "than", "also", "just",
        "only", "very", "more", "most", "some", "any", "each", "both", "been",
        "being", "has", "had", "you", "your", "our", "his", "her", "its", "she",
        "him", "one", "two", "all", "out", "use", "used", "using", "say", "said",
        "tell", "told", "mention", "mentioned", "user", "assistant",
    }
)
_TOKEN_RE = re.compile(r"[a-z0-9_]{3,}")


def get_peak_rss_bytes() -> int:
    """Return accurate peak working set / RSS in bytes on Windows (Win64) or POSIX."""
    try:
        import importlib

        psutil_mod = importlib.import_module("psutil")
        mem = psutil_mod.Process(os.getpid()).memory_info()
        val = int(getattr(mem, "peak_wset", getattr(mem, "rss", 0)) or 0)
        if val > 0:
            return val
    except Exception:
        pass

    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        handle = kernel32.GetCurrentProcess()

        for dll_name, fn_name in (
            ("psapi", "GetProcessMemoryInfo"),
            ("kernel32", "K32GetProcessMemoryInfo"),
        ):
            try:
                dll = ctypes.WinDLL(dll_name, use_last_error=True)
                fn = getattr(dll, fn_name)
                fn.argtypes = [
                    ctypes.wintypes.HANDLE,
                    ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                    ctypes.wintypes.DWORD,
                ]
                fn.restype = ctypes.wintypes.BOOL
                if fn(handle, ctypes.byref(counters), counters.cb):
                    peak = int(counters.PeakWorkingSetSize)
                    if peak > 0:
                        return peak
            except Exception:
                continue
        return 0

    try:
        import importlib

        resource_mod = importlib.import_module("resource")
        getrusage = getattr(resource_mod, "getrusage", None)
        rusage_self = getattr(resource_mod, "RUSAGE_SELF", None)
        if callable(getrusage) and rusage_self is not None:
            usage = getrusage(rusage_self).ru_maxrss
            # macOS reports bytes; Linux reports KiB.
            if sys.platform == "darwin":
                return int(usage)
            return int(usage) * 1024
        return 0
    except Exception:
        return 0


def dir_stats(path: Path) -> Tuple[int, int]:
    """Return (total_bytes, file_count) recursively under ``path``."""
    total_bytes = 0
    file_count = 0
    if not path.exists():
        return 0, 0
    for item in path.rglob("*"):
        if item.is_file():
            total_bytes += item.stat().st_size
            file_count += 1
    return total_bytes, file_count


def git_info() -> Dict[str, Any]:
    def _run(args: List[str]) -> str:
        try:
            res = subprocess.run(
                args, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=5
            )
            return res.stdout.strip() if res.returncode == 0 else "unknown"
        except Exception:
            return "unknown"

    sha = _run(["git", "rev-parse", "HEAD"])
    short_sha = _run(["git", "rev-parse", "--short", "HEAD"])
    status = _run(["git", "status", "--porcelain"])
    return {
        "commit": sha,
        "short_commit": short_sha,
        "dirty": bool(status) if status != "unknown" else None,
    }


def package_versions() -> Dict[str, str]:
    import datasets
    import sentence_transformers
    import torch
    import transformers

    return {
        "python": platform.python_version(),
        "torch": getattr(torch, "__version__", "unknown"),
        "cuda_available": str(torch.cuda.is_available()),
        "transformers": getattr(transformers, "__version__", "unknown"),
        "sentence_transformers": getattr(sentence_transformers, "__version__", "unknown"),
        "faiss": getattr(faiss, "__version__", "unknown"),
        "datasets": getattr(datasets, "__version__", "unknown"),
        "numpy": getattr(np, "__version__", "unknown"),
    }


def flatten_beam_chat(chat_raw: Any) -> List[Dict[str, Any]]:
    """Deterministically flatten BEAM chat batches/turns into ordered messages."""
    obj = json.loads(chat_raw) if isinstance(chat_raw, str) else chat_raw
    messages: List[Dict[str, Any]] = []

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            if "content" in node and ("role" in node or "speaker" in node):
                messages.append(node)
            elif "turns" in node:
                _walk(node["turns"])
            else:
                for val in node.values():
                    if isinstance(val, (list, dict)):
                        _walk(val)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(obj)
    return messages


def format_message(msg: Dict[str, Any]) -> str:
    anchor = (
        msg.get("time_anchor")
        or msg.get("timestamp")
        or msg.get("date")
        or "unknown"
    )
    role = msg.get("role") or msg.get("speaker") or "unknown"
    content = str(msg.get("content") or "").strip()
    return f"[{anchor}] {role}: {content}"


def _extract_field_text(item: Dict[str, Any], keys: Sequence[str]) -> str:
    for key in keys:
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, list):
            parts = [str(x).strip() for x in val if str(x).strip()]
            if parts:
                return " ".join(parts)
    return ""


def extract_probing_questions(pq_raw: Any, limit: int = 20) -> List[Dict[str, str]]:
    """Extract probing questions along with ground-truth answers/evidence when present."""
    if pq_raw is None:
        return []
    if isinstance(pq_raw, str):
        try:
            obj = json.loads(pq_raw)
        except Exception:
            obj = ast.literal_eval(pq_raw)
    else:
        obj = pq_raw

    answer_keys = (
        "answer",
        "ideal_response",
        "ground_truth",
        "reference_answer",
        "expected_answer",
        "rubric",
    )
    evidence_keys = ("evidence", "supporting_facts", "keywords", "target_turns")

    def _build_entry(ability: str, item: Dict[str, Any]) -> Dict[str, str]:
        return {
            "ability": str(ability),
            "question": str(item["question"]).strip(),
            "answer": _extract_field_text(item, answer_keys),
            "evidence": _extract_field_text(item, evidence_keys),
        }

    questions: List[Dict[str, str]] = []
    if isinstance(obj, dict):
        for ability in sorted(obj.keys()):
            items = obj.get(ability) or []
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict) and item.get("question"):
                        questions.append(_build_entry(str(ability), item))
                        if len(questions) >= limit:
                            return questions
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict) and item.get("question"):
                questions.append(
                    _build_entry(str(item.get("ability") or "unknown"), item)
                )
            elif isinstance(item, str) and item.strip():
                questions.append(
                    {
                        "ability": "unknown",
                        "question": item.strip(),
                        "answer": "",
                        "evidence": "",
                    }
                )
            if len(questions) >= limit:
                break
    return questions


def select_beam_conversation(
    parquet_path: str,
    target_messages: int = 1710,
    row_index: Optional[int] = None,
    question_limit: int = 20,
) -> Tuple[int, str, List[Dict[str, Any]], List[Dict[str, str]]]:
    table = pq.ParquetFile(parquet_path).read(
        columns=["conversation_id", "chat", "probing_questions"]
    )
    num_rows = len(table)

    if row_index is not None:
        chosen_idx = int(row_index)
        cid = str(table["conversation_id"][chosen_idx].as_py())
        msgs = flatten_beam_chat(table["chat"][chosen_idx].as_py())
        questions = extract_probing_questions(
            table["probing_questions"][chosen_idx].as_py(), limit=question_limit
        )
        return chosen_idx, cid, msgs, questions

    best: Optional[Tuple[int, int, str, List[Dict[str, Any]], Any]] = None
    for idx in range(num_rows):
        cid = str(table["conversation_id"][idx].as_py())
        msgs = flatten_beam_chat(table["chat"][idx].as_py())
        diff = abs(len(msgs) - target_messages)
        if best is None or diff < best[0]:
            best = (diff, idx, cid, msgs, table["probing_questions"][idx].as_py())
        if diff == 0:
            break

    assert best is not None
    _, chosen_idx, cid, msgs, pq_raw = best
    questions = extract_probing_questions(pq_raw, limit=question_limit)
    return chosen_idx, cid, msgs, questions


def _informative_terms(text: str) -> List[str]:
    seen: set[str] = set()
    terms: List[str] = []
    for tok in _TOKEN_RE.findall((text or "").lower()):
        if tok in _STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        terms.append(tok)
    return terms


def _normalize_phrase(text: str) -> str:
    return " ".join((text or "").lower().split())


def score_retrieval_quality(
    qitem: Dict[str, str],
    passages: Sequence[str],
) -> Dict[str, Any]:
    """Compute real answer/evidence term recall, hit@k, and MRR for one query."""
    answer = str(qitem.get("answer") or "").strip()
    evidence = str(qitem.get("evidence") or "").strip()
    has_ground_truth = bool(answer or evidence)
    ref_text = f"{answer} {evidence}".strip() if has_ground_truth else str(qitem.get("question") or "")
    ref_terms = _informative_terms(ref_text)
    norm_answer = _normalize_phrase(answer)

    if not passages or not ref_terms:
        return {
            "has_ground_truth": has_ground_truth,
            "hit": False,
            "term_recall": 0.0,
            "reciprocal_rank": 0.0,
        }

    norm_passages = [_normalize_phrase(p) for p in passages]
    combined_tokens: set[str] = set()
    for p in norm_passages:
        combined_tokens.update(_TOKEN_RE.findall(p))

    matched_terms = sum(1 for t in ref_terms if t in combined_tokens)
    term_recall = matched_terms / len(ref_terms)

    exact_phrase_hit = bool(norm_answer and len(norm_answer) >= 4 and any(norm_answer in p for p in norm_passages))
    hit = exact_phrase_hit or (term_recall >= 0.5)

    rr = 0.0
    for rank, norm_p in enumerate(norm_passages, start=1):
        p_tokens = set(_TOKEN_RE.findall(norm_p))
        p_recall = sum(1 for t in ref_terms if t in p_tokens) / len(ref_terms)
        if (norm_answer and len(norm_answer) >= 4 and norm_answer in norm_p) or p_recall >= 0.5:
            rr = 1.0 / rank
            break

    return {
        "has_ground_truth": has_ground_truth,
        "hit": hit,
        "term_recall": term_recall,
        "reciprocal_rank": rr,
    }


def evaluate_retrieval(
    rag: BasinRAG,
    questions: Sequence[Dict[str, str]],
    *,
    top_k: int = 15,
) -> Dict[str, Any]:
    """Measure true E2E latency (encode_ms + search_ms) and retrieval quality metrics."""
    if not questions:
        empty_lat = summarize_e2e_latency([], [])
        return {
            "top_k": top_k,
            "questions_tested": 0,
            "questions_with_ground_truth": 0,
            "non_empty_results": 0,
            "quality_basis": "none",
            "answer_hit_at_k": 0.0,
            "mean_term_recall_at_k": 0.0,
            "mrr": 0.0,
            "first_query_e2e_ms": 0.0,
            "latency_all_queries": empty_lat,
            "latency_steady_state": empty_lat,
        }

    # Ensure retriever is initialized before measuring query encode vs search breakdown.
    rag._ensure_retriever()
    encoder = rag.ingestor.encoder
    orig_encode = encoder.encode
    current_encode_s = 0.0

    @functools.wraps(orig_encode)
    def timed_query_encode(*args: Any, **kwargs: Any):
        nonlocal current_encode_s
        t0 = time.perf_counter()
        try:
            return orig_encode(*args, **kwargs)
        finally:
            current_encode_s += time.perf_counter() - t0

    encode_ms_all: List[float] = []
    search_ms_all: List[float] = []
    non_empty_results = 0
    gt_count = 0
    hits = 0
    recalls: List[float] = []
    rrs: List[float] = []

    encoder.encode = timed_query_encode  # type: ignore[method-assign]
    try:
        for qitem in questions:
            qtext = qitem["question"]
            current_encode_s = 0.0
            t0 = time.perf_counter()
            packet = rag.brief(qtext, top_k=top_k)
            total_ms = (time.perf_counter() - t0) * 1000.0
            enc_ms = current_encode_s * 1000.0
            srch_ms = max(0.0, total_ms - enc_ms)
            encode_ms_all.append(enc_ms)
            search_ms_all.append(srch_ms)

            passages = packet.texts_for_rerank()[:top_k]
            if passages:
                non_empty_results += 1
            qscore = score_retrieval_quality(qitem, passages)
            if qscore["has_ground_truth"]:
                gt_count += 1
            if qscore["hit"]:
                hits += 1
            recalls.append(float(qscore["term_recall"]))
            rrs.append(float(qscore["reciprocal_rank"]))
    finally:
        encoder.encode = orig_encode  # type: ignore[method-assign]

    all_lat = summarize_e2e_latency(encode_ms_all, search_ms_all)
    if len(encode_ms_all) > 1:
        steady_lat = summarize_e2e_latency(encode_ms_all[1:], search_ms_all[1:])
    else:
        steady_lat = dict(all_lat)

    n = len(questions)
    quality_basis = (
        "ground_truth_answer_or_evidence"
        if gt_count == n
        else (
            "mixed_ground_truth_and_question_keywords"
            if gt_count > 0
            else "question_keyword_fallback"
        )
    )

    return {
        "top_k": top_k,
        "questions_tested": n,
        "questions_with_ground_truth": gt_count,
        "non_empty_results": non_empty_results,
        "quality_basis": quality_basis,
        "answer_hit_at_k": round(hits / n, 4),
        "mean_term_recall_at_k": round(sum(recalls) / n, 4),
        "mrr": round(sum(rrs) / n, 4),
        "first_query_e2e_ms": round(encode_ms_all[0] + search_ms_all[0], 3),
        "latency_all_queries": {k: round(v, 3) if isinstance(v, float) else v for k, v in all_lat.items()},
        "latency_steady_state": {k: round(v, 3) if isinstance(v, float) else v for k, v in steady_lat.items()},
    }


def run_mode_a(
    rag: BasinRAG,
    conv_file: Path,
    questions: Sequence[Dict[str, str]],
) -> Dict[str, Any]:
    """Run unmodified BasinRAG.ingest() with non-invasive timing wrappers."""
    stage_times: Dict[str, float] = {
        "chunking_seconds": 0.0,
        "embedding_seconds": 0.0,
        "topology_build_graph_seconds": 0.0,
        "topology_partition_seconds": 0.0,
        "bm25_build_seconds": 0.0,
        "persistence_save_seconds": 0.0,
    }
    encode_calls = 0
    encoded_texts = 0

    orig_load_chunks = rag.ingestor._load_chunks
    orig_encode = rag.ingestor.encoder.encode
    orig_build_graph = BasinTopologyEngine.build_graph
    orig_partition = BasinTopologyEngine.partition_into_basins
    orig_bm25_build = BM25Index.build
    orig_save_topology = BasinPersistence.save_topology

    @functools.wraps(orig_load_chunks)
    def timed_load_chunks(*args: Any, **kwargs: Any):
        t0 = time.perf_counter()
        try:
            return orig_load_chunks(*args, **kwargs)
        finally:
            stage_times["chunking_seconds"] += time.perf_counter() - t0

    @functools.wraps(orig_encode)
    def timed_encode(sentences: Any, *args: Any, **kwargs: Any):
        nonlocal encode_calls, encoded_texts
        t0 = time.perf_counter()
        try:
            return orig_encode(sentences, *args, **kwargs)
        finally:
            stage_times["embedding_seconds"] += time.perf_counter() - t0
            encode_calls += 1
            if hasattr(sentences, "__len__"):
                encoded_texts += len(sentences)

    @functools.wraps(orig_build_graph)
    def timed_build_graph(self: Any, *args: Any, **kwargs: Any):
        t0 = time.perf_counter()
        try:
            return orig_build_graph(self, *args, **kwargs)
        finally:
            stage_times["topology_build_graph_seconds"] += time.perf_counter() - t0

    @functools.wraps(orig_partition)
    def timed_partition(self: Any, *args: Any, **kwargs: Any):
        t0 = time.perf_counter()
        try:
            return orig_partition(self, *args, **kwargs)
        finally:
            stage_times["topology_partition_seconds"] += time.perf_counter() - t0

    @functools.wraps(orig_bm25_build)
    def timed_bm25_build(self: Any, *args: Any, **kwargs: Any):
        t0 = time.perf_counter()
        try:
            return orig_bm25_build(self, *args, **kwargs)
        finally:
            stage_times["bm25_build_seconds"] += time.perf_counter() - t0

    @functools.wraps(orig_save_topology)
    def timed_save_topology(self: Any, *args: Any, **kwargs: Any):
        t0 = time.perf_counter()
        try:
            return orig_save_topology(self, *args, **kwargs)
        finally:
            stage_times["persistence_save_seconds"] += time.perf_counter() - t0

    setattr(rag.ingestor, "_load_chunks", timed_load_chunks)
    setattr(rag.ingestor.encoder, "encode", timed_encode)
    setattr(BasinTopologyEngine, "build_graph", timed_build_graph)
    setattr(BasinTopologyEngine, "partition_into_basins", timed_partition)
    setattr(BM25Index, "build", timed_bm25_build)
    setattr(BasinPersistence, "save_topology", timed_save_topology)

    try:
        t_ingest0 = time.perf_counter()
        ingested_chunks = rag.ingest(str(conv_file))
        total_ingest_seconds = time.perf_counter() - t_ingest0
    finally:
        setattr(rag.ingestor, "_load_chunks", orig_load_chunks)
        setattr(rag.ingestor.encoder, "encode", orig_encode)
        setattr(BasinTopologyEngine, "build_graph", orig_build_graph)
        setattr(BasinTopologyEngine, "partition_into_basins", orig_partition)
        setattr(BM25Index, "build", orig_bm25_build)
        setattr(BasinPersistence, "save_topology", orig_save_topology)

    retrieval = evaluate_retrieval(rag, questions, top_k=15)
    accounted = sum(stage_times.values())
    other_seconds = max(0.0, total_ingest_seconds - accounted)
    active_dir = Path(rag.persistence.active_dir())

    return {
        "chunks_indexed": int(ingested_chunks),
        "graph_nodes": int(rag.engine.graph.number_of_nodes()),
        "graph_edges": int(rag.engine.graph.number_of_edges()),
        "basins_count": int(len(rag.engine.basins)),
        "persisted_artifacts": {
            "compact_basins_json": (active_dir / "basins" / COMPACT_BASINS_FILENAME).is_file(),
            "faiss_index": (active_dir / FAISS_INDEX_FILENAME).is_file(),
            "faiss_ids": (active_dir / FAISS_IDS_FILENAME).is_file(),
            "bm25_json": (active_dir / "bm25.json").is_file(),
        },
        "encode_calls": encode_calls,
        "encoded_texts": encoded_texts,
        "total_ingest_seconds": round(total_ingest_seconds, 4),
        "total_ingest_minutes": round(total_ingest_seconds / 60.0, 4),
        "total_ingest_hours": round(total_ingest_seconds / 3600.0, 6),
        "embedding_share_pct": round(
            100.0 * stage_times["embedding_seconds"] / max(total_ingest_seconds, 1e-9), 2
        ),
        "chunks_per_second": round(ingested_chunks / max(total_ingest_seconds, 1e-9), 2),
        "stages": {k: round(v, 4) for k, v in stage_times.items()},
        "other_overhead_seconds": round(other_seconds, 4),
        "retrieval": retrieval,
    }


def run_mode_b_incremental(
    base_config: BasinRAGConfig,
    shared_ingestor: Any,
    formatted_messages: Sequence[str],
    questions: Sequence[Dict[str, str]],
    work_dir: Path,
    trace_csv_path: Path,
    *,
    batch_messages: int = 50,
) -> Dict[str, Any]:
    """Benchmark REAL BasinRAG incremental ingestion (BasinRAG.ingest + BasinRAG.sync).

    Every streaming batch executes full BasinRAG ingestion: chunking, embedding
    only the new batch, incremental graph/basin partitioning, CSR BM25 build,
    FAISS ``clone_and_add``, and atomic persistence to ``basins/basins.json`` +
    ``faiss.index``. Ends with a real ``BasinRAG.sync()`` update verification.
    """
    batch_size_msgs = max(1, int(batch_messages))
    inc_storage = work_dir / "index_store_incremental"
    inc_docs = work_dir / "incremental_docs"
    inc_docs.mkdir(parents=True, exist_ok=True)

    inc_cfg = BasinRAGConfig(
        storage_dir=str(inc_storage),
        encoder_model=base_config.encoder_model,
        encoder_revision=base_config.encoder_revision,
        chunk_size=base_config.chunk_size,
        chunk_overlap=base_config.chunk_overlap,
        chunk_size_tokens=base_config.chunk_size_tokens,
        chunk_overlap_tokens=base_config.chunk_overlap_tokens,
        embedding_batch_size=base_config.embedding_batch_size,
        use_rerank=base_config.use_rerank,
        ranking_mode=base_config.ranking_mode,
    )
    inc_rag = BasinRAG(inc_cfg)
    inc_rag.ingestor = shared_ingestor
    shared_ingestor.last_ingest_status = {}

    tokenizer = getattr(shared_ingestor.splitter, "tokenizer", None)

    step_embed_s = 0.0
    step_bm25_s = 0.0
    step_persist_s = 0.0
    step_encoded_texts = 0
    total_embed_s = 0.0
    total_bm25_s = 0.0
    total_persist_s = 0.0
    total_encoded_texts = 0

    orig_encode = shared_ingestor.encoder.encode
    orig_bm25_build = BM25Index.build
    orig_save_topology = BasinPersistence.save_topology

    @functools.wraps(orig_encode)
    def timed_encode(sentences: Any, *args: Any, **kwargs: Any):
        nonlocal step_embed_s, step_encoded_texts
        t0 = time.perf_counter()
        try:
            return orig_encode(sentences, *args, **kwargs)
        finally:
            step_embed_s += time.perf_counter() - t0
            if hasattr(sentences, "__len__"):
                step_encoded_texts += len(sentences)

    @functools.wraps(orig_bm25_build)
    def timed_bm25_build(self: Any, *args: Any, **kwargs: Any):
        nonlocal step_bm25_s
        t0 = time.perf_counter()
        try:
            return orig_bm25_build(self, *args, **kwargs)
        finally:
            step_bm25_s += time.perf_counter() - t0

    @functools.wraps(orig_save_topology)
    def timed_save_topology(self: Any, *args: Any, **kwargs: Any):
        nonlocal step_persist_s
        t0 = time.perf_counter()
        try:
            return orig_save_topology(self, *args, **kwargs)
        finally:
            step_persist_s += time.perf_counter() - t0

    checkpoints_targets = [250_000, 500_000, 750_000, 1_000_000]
    checkpoints: Dict[str, Dict[str, Any]] = {}
    cumulative_ingest_seconds = 0.0
    cumulative_tokens = 0
    cumulative_messages = 0
    total_chunks_ingested = 0
    last_batch_file: Optional[Path] = None

    setattr(shared_ingestor.encoder, "encode", timed_encode)
    setattr(BM25Index, "build", timed_bm25_build)
    setattr(BasinPersistence, "save_topology", timed_save_topology)

    try:
        batches = [
            formatted_messages[i : i + batch_size_msgs]
            for i in range(0, len(formatted_messages), batch_size_msgs)
        ]
        with trace_csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "step_index",
                    "batch_messages",
                    "cumulative_messages",
                    "cumulative_tokens",
                    "chunks_indexed_step",
                    "graph_nodes",
                    "basins_count",
                    "step_ingest_seconds",
                    "step_embedding_seconds",
                    "step_bm25_seconds",
                    "step_persistence_seconds",
                    "cumulative_ingest_seconds",
                    "peak_rss_mb",
                ],
            )
            writer.writeheader()

            for step_idx, batch in enumerate(batches):
                batch_text = "\n\n".join(batch)
                batch_file = inc_docs / f"stream_batch_{step_idx:04d}.txt"
                batch_file.write_text(batch_text, encoding="utf-8")
                last_batch_file = batch_file

                if tokenizer is not None:
                    batch_tokens = len(tokenizer.encode(batch_text, add_special_tokens=False))
                else:
                    batch_tokens = len(batch_text.split())

                step_embed_s = 0.0
                step_bm25_s = 0.0
                step_persist_s = 0.0
                step_encoded_texts = 0

                t_step0 = time.perf_counter()
                step_chunks = inc_rag.ingest(str(batch_file))
                step_sec = time.perf_counter() - t_step0

                cumulative_ingest_seconds += step_sec
                cumulative_messages += len(batch)
                cumulative_tokens += batch_tokens
                total_chunks_ingested += int(step_chunks)
                total_embed_s += step_embed_s
                total_bm25_s += step_bm25_s
                total_persist_s += step_persist_s
                total_encoded_texts += step_encoded_texts

                peak_mb = get_peak_rss_bytes() / (1024 * 1024)
                writer.writerow(
                    {
                        "step_index": step_idx,
                        "batch_messages": len(batch),
                        "cumulative_messages": cumulative_messages,
                        "cumulative_tokens": cumulative_tokens,
                        "chunks_indexed_step": int(step_chunks),
                        "graph_nodes": int(inc_rag.engine.graph.number_of_nodes()),
                        "basins_count": int(len(inc_rag.engine.basins)),
                        "step_ingest_seconds": round(step_sec, 6),
                        "step_embedding_seconds": round(step_embed_s, 6),
                        "step_bm25_seconds": round(step_bm25_s, 6),
                        "step_persistence_seconds": round(step_persist_s, 6),
                        "cumulative_ingest_seconds": round(cumulative_ingest_seconds, 6),
                        "peak_rss_mb": round(peak_mb, 2),
                    }
                )

                for target in checkpoints_targets:
                    label = f"{target / 1_000_000:.2f}M"
                    if label not in checkpoints and cumulative_tokens >= target:
                        checkpoints[label] = {
                            "step_index": step_idx + 1,
                            "cumulative_messages": cumulative_messages,
                            "cumulative_tokens": cumulative_tokens,
                            "cumulative_ingest_seconds": round(cumulative_ingest_seconds, 4),
                            "cumulative_ingest_minutes": round(cumulative_ingest_seconds / 60.0, 4),
                        }

                if (step_idx + 1) % 5 == 0 or step_idx + 1 == len(batches):
                    print(
                        f"[Mode B incremental] step {step_idx + 1}/{len(batches)} | "
                        f"msgs={cumulative_messages:,} | nodes={inc_rag.engine.graph.number_of_nodes():,} | "
                        f"cum={cumulative_ingest_seconds:.1f}s | rss={peak_mb:.1f}MB",
                        flush=True,
                    )

        # Real incremental BasinRAG.sync() verification: mutate only the final batch file.
        sync_update_seconds = 0.0
        sync_encoded_texts = 0
        sync_updated_chunks = 0
        if last_batch_file is not None:
            last_batch_file.write_text(
                last_batch_file.read_text(encoding="utf-8")
                + "\n\n[sync-check] system: incremental sync verification turn.",
                encoding="utf-8",
            )
            step_embed_s = 0.0
            step_bm25_s = 0.0
            step_persist_s = 0.0
            step_encoded_texts = 0
            t_sync0 = time.perf_counter()
            sync_updated_chunks = int(inc_rag.sync(str(inc_docs)))
            sync_update_seconds = time.perf_counter() - t_sync0
            sync_encoded_texts = step_encoded_texts
    finally:
        setattr(shared_ingestor.encoder, "encode", orig_encode)
        setattr(BM25Index, "build", orig_bm25_build)
        setattr(BasinPersistence, "save_topology", orig_save_topology)

    checkpoints["final"] = {
        "step_index": len(batches),
        "cumulative_messages": cumulative_messages,
        "cumulative_tokens": cumulative_tokens,
        "cumulative_ingest_seconds": round(cumulative_ingest_seconds, 4),
        "cumulative_ingest_minutes": round(cumulative_ingest_seconds / 60.0, 4),
    }

    retrieval = evaluate_retrieval(inc_rag, questions, top_k=15)
    store_bytes, store_files = dir_stats(inc_storage)
    active_dir = Path(inc_rag.persistence.active_dir())
    persisted_artifacts = {
        "compact_basins_json": (active_dir / "basins" / COMPACT_BASINS_FILENAME).is_file(),
        "faiss_index": (active_dir / FAISS_INDEX_FILENAME).is_file(),
        "faiss_ids": (active_dir / FAISS_IDS_FILENAME).is_file(),
        "bm25_json": (active_dir / "bm25.json").is_file(),
    }
    graph_nodes = int(inc_rag.engine.graph.number_of_nodes())
    graph_edges = int(inc_rag.engine.graph.number_of_edges())
    basins_count = int(len(inc_rag.engine.basins))
    inc_rag.engine.close_stores()

    return {
        "protocol": "real_basinrag_incremental_ingest_and_sync",
        "batch_messages": batch_size_msgs,
        "steps_executed": len(batches),
        "messages_processed": cumulative_messages,
        "final_tokens": cumulative_tokens,
        "chunks_indexed_total": total_chunks_ingested,
        "graph_nodes": graph_nodes,
        "graph_edges": graph_edges,
        "basins_count": basins_count,
        "total_encoded_texts": total_encoded_texts,
        "reembed_amplification": round(
            total_encoded_texts / max(graph_nodes, 1), 3
        ),
        "cumulative_ingest_seconds": round(cumulative_ingest_seconds, 4),
        "cumulative_ingest_minutes": round(cumulative_ingest_seconds / 60.0, 4),
        "stages": {
            "embedding_seconds": round(total_embed_s, 4),
            "bm25_build_seconds": round(total_bm25_s, 4),
            "persistence_save_seconds": round(total_persist_s, 4),
            "other_overhead_seconds": round(
                max(0.0, cumulative_ingest_seconds - (total_embed_s + total_bm25_s + total_persist_s)),
                4,
            ),
        },
        "sync_update_check": {
            "updated_chunks": sync_updated_chunks,
            "reencoded_texts": sync_encoded_texts,
            "sync_seconds": round(sync_update_seconds, 4),
            "untouched_corpus_reencoded": bool(sync_encoded_texts >= graph_nodes and graph_nodes > 0),
        },
        "persisted_artifacts": persisted_artifacts,
        "index_store_bytes": store_bytes,
        "index_store_mb": round(store_bytes / (1024 * 1024), 2),
        "index_store_files": store_files,
        "checkpoints": checkpoints,
        "retrieval": retrieval,
    }


def write_report(manifest: Dict[str, Any], report_path: Path) -> None:
    ds = manifest["dataset"]
    mode_a = manifest["mode_a_batch_ingest"]
    mode_b = manifest.get("mode_b_incremental_ingest")
    hw = manifest["hardware"]
    res = manifest["resources"]
    ret_a = mode_a["retrieval"]
    lat_a = ret_a["latency_steady_state"]

    lines = [
        "# BasinRAG — Benchmark BEAM-1M (~1M tokens)",
        "",
        f"- **Data (UTC):** {manifest['timestamp_utc']}",
        f"- **Commit:** `{manifest['git']['short_commit']}` (dirty={manifest['git']['dirty']})",
        f"- **Dataset:** `Mohammadta/BEAM` (`1M`, `conversation_id={ds['conversation_id']}`, {ds['messages']:,} mensagens, {ds['bge_tokens']:,} tokens BGE, {ds['chars']:,} chars)",
        f"- **Chunking:** `{manifest['config']['chunk_size_tokens']}` tokens / overlap `{manifest['config']['chunk_overlap_tokens']}` (stride `{manifest['config']['chunk_size_tokens'] - manifest['config']['chunk_overlap_tokens']}`)",
        f"- **Encoder:** `{manifest['config']['encoder_model']}` (`batch_size={manifest['config']['embedding_batch_size']}`, `use_rerank={manifest['config']['use_rerank']}`, `ranking_mode={manifest['config']['ranking_mode']}`)",
        f"- **Hardware:** `{hw['cpu']}` | PyTorch `{manifest['versions']['torch']}` | CUDA `{manifest['versions']['cuda_available']}`",
        "",
        "## Modo A — Ingestão em Lote (`BasinRAG.ingest()` end-to-end)",
        "",
        f"- **Tempo total `BasinRAG.ingest()`:** **{mode_a['total_ingest_seconds']:.2f} s** ({mode_a['total_ingest_minutes']:.2f} min; embedding = {mode_a['embedding_share_pct']:.1f}% do total)",
        f"- **Chunks indexados:** {mode_a['chunks_indexed']:,} ({mode_a['chunks_per_second']:.1f} chunks/s)",
        f"- **Grafo & bacias:** {mode_a['graph_nodes']:,} nós, {mode_a['graph_edges']:,} arestas, {mode_a['basins_count']:,} bacias",
        f"- **Memória RSS de pico:** **{res['peak_rss_mb']:.1f} MB** | **Disco (`index_store`):** {res['index_store_mb']:.2f} MB ({res['index_store_files']} arquivos, {res['disk_expansion_ratio']:.2f}x texto bruto)",
        "",
        "| Etapa | Tempo (s) | % do total |",
        "|---|---:|---:|",
    ]
    total_a = max(mode_a["total_ingest_seconds"], 1e-9)
    for k, v in mode_a["stages"].items():
        lines.append(f"| `{k}` | {v:.3f} | {100.0 * v / total_a:.1f}% |")
    lines.append(
        f"| `other_overhead_seconds` | {mode_a['other_overhead_seconds']:.3f} | {100.0 * mode_a['other_overhead_seconds'] / total_a:.1f}% |"
    )
    lines.extend(
        [
            "",
            "### Latência E2E e Qualidade de Retrieval (Modo A)",
            "",
            f"- **Latência E2E steady-state (`n={ret_a['questions_tested']}`, `top_k={ret_a['top_k']}`):** "
            f"`encode_ms={lat_a['encode_ms']:.2f} ms` + `search_ms={lat_a['search_ms']:.2f} ms` = "
            f"**`total_e2e_ms={lat_a['total_e2e_ms']:.2f} ms`** "
            f"(`p50={lat_a['p50_ms']:.2f} ms`, `p95={lat_a['p95_ms']:.2f} ms`; 1ª consulta={ret_a['first_query_e2e_ms']:.2f} ms)",
            f"- **Qualidade (`{ret_a['quality_basis']}`, ground truth em {ret_a['questions_with_ground_truth']}/{ret_a['questions_tested']} questões):** "
            f"Hit@{ret_a['top_k']} = **{ret_a['answer_hit_at_k']:.4f}** | "
            f"Term Recall@{ret_a['top_k']} = **{ret_a['mean_term_recall_at_k']:.4f}** | "
            f"MRR = **{ret_a['mrr']:.4f}** | "
            f"não vazios = {ret_a['non_empty_results']}/{ret_a['questions_tested']}",
            "",
        ]
    )

    if mode_b:
        ret_b = mode_b["retrieval"]
        lat_b = ret_b["latency_steady_state"]
        sync_chk = mode_b["sync_update_check"]
        lines.extend(
            [
                "## Modo B — Ingestão Incremental Real (`BasinRAG.ingest()` + `BasinRAG.sync()`)",
                "",
                f"- **Protocolo:** `{mode_b['protocol']}` (`batch_messages={mode_b['batch_messages']}`, {mode_b['steps_executed']} commits atômicos reais com BM25 CSR + grafo + bacias + FAISS persistido)",
                f"- **Tempo acumulado `BasinRAG.ingest()`:** **{mode_b['cumulative_ingest_seconds']:.2f} s** ({mode_b['cumulative_ingest_minutes']:.2f} min)",
                f"- **Grafo & disco final:** {mode_b['graph_nodes']:,} nós, {mode_b['basins_count']:,} bacias, {mode_b['index_store_mb']:.2f} MB ({mode_b['index_store_files']} arquivos)",
                f"- **Amplificação de re-embedding:** {mode_b['reembed_amplification']}x ({mode_b['total_encoded_texts']:,} textos encodados para {mode_b['graph_nodes']:,} nós finais)",
                f"- **Verificação incremental `BasinRAG.sync()` (1 arquivo alterado):** {sync_chk['sync_seconds']:.2f} s ({sync_chk['reencoded_texts']} textos re-encodados de {mode_b['graph_nodes']} nós totais)",
                f"- **Retrieval Modo B:** `encode_ms={lat_b['encode_ms']:.2f} ms` + `search_ms={lat_b['search_ms']:.2f} ms` = "
                f"**`total_e2e_ms={lat_b['total_e2e_ms']:.2f} ms`** (`p50={lat_b['p50_ms']:.2f} ms`, `p95={lat_b['p95_ms']:.2f} ms`) | "
                f"Hit@{ret_b['top_k']}={ret_b['answer_hit_at_k']:.4f}, Term Recall={ret_b['mean_term_recall_at_k']:.4f}, MRR={ret_b['mrr']:.4f}",
                "",
                "| Checkpoint | Passos | Mensagens | Tokens | Tempo acumulado (s) | Tempo acumulado (min) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for label, cp in mode_b["checkpoints"].items():
            lines.append(
                f"| `{label}` | {cp['step_index']:,} | {cp['cumulative_messages']:,} | {cp['cumulative_tokens']:,} | "
                f"{cp['cumulative_ingest_seconds']:.2f} | {cp['cumulative_ingest_minutes']:.2f} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Notas Metodológicas e Limites de Comparação",
            "",
            "1. Este benchmark mede **exclusivamente** ingestão e retrieval local offline em CPU (`BAAI/bge-base-en-v1.5`, 0 chamadas de LLM) — sem geração de respostas por LLM nem juiz LLM de QA.",
            "2. Razões de speedup diretas contra sistemas baseados em APIs remotas de LLM/memória de `arXiv:2610.30755` (ex.: Mem0, MemOS, MemMachine, EMem, Memora, RAW-RAG com API remota) foram **intencionalmente removidas**: comparar latência de inferência local de bi-encoder (110M params, 0 LLM) contra pipelines remotos com extração de entidades/LLM é metodologicamente inválido (apples-to-oranges).",
            "3. A latência de consulta reportada inclui explicitamente tanto o encoding da query em CPU (`encode_ms`) quanto a busca/hidratação (`search_ms`), somando `total_e2e_ms`, além de quantis `p50_ms` e `p95_ms`.",
        ]
    )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark BasinRAG on BEAM-1M")
    parser.add_argument("--row-index", type=int, default=None, help="Optional Parquet row index")
    parser.add_argument("--skip-incremental", action="store_true", help="Skip Mode B real incremental loop")
    parser.add_argument(
        "--mode-b-batch-messages",
        type=int,
        default=50,
        help="Messages per streaming BasinRAG.ingest() commit in Mode B (use 1 for strict 1-msg streaming)",
    )
    parser.add_argument(
        "--questions",
        type=int,
        default=20,
        help="Number of probing questions to evaluate for E2E latency and retrieval quality",
    )
    parser.add_argument("--keep-artifacts", action="store_true", help="Keep raw txt and index_store")
    args = parser.parse_args()

    warnings.filterwarnings("ignore", message=".*Token indices sequence length is longer.*")

    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = REPO_ROOT / "results" / "runs" / f"beam1m-ingest-{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    storage_dir = run_dir / "index_store"
    conv_file = run_dir / "beam_1m_conversation.txt"

    print(f"Run directory: {run_dir}", flush=True)
    parquet_path = hf_hub_download(
        "Mohammadta/BEAM",
        filename="data/1M-00000-of-00001.parquet",
        repo_type="dataset",
    )
    row_idx, cid, raw_messages, questions = select_beam_conversation(
        parquet_path,
        target_messages=1710,
        row_index=args.row_index,
        question_limit=max(1, int(args.questions)),
    )
    formatted_messages = [format_message(m) for m in raw_messages]
    full_text = "\n\n".join(formatted_messages)
    conv_file.write_text(full_text, encoding="utf-8")

    # Initialize BasinRAG and warm-load the encoder before timing ingestion.
    config = BasinRAGConfig(
        storage_dir=str(storage_dir),
        encoder_model="BAAI/bge-base-en-v1.5",
        chunk_size_tokens=256,
        chunk_overlap_tokens=32,
        embedding_batch_size=64,
        use_rerank=False,
        ranking_mode="hybrid_rrf",
    )
    t_model0 = time.perf_counter()
    rag = BasinRAG(config)
    ingestor = rag.ingestor
    model_load_seconds = time.perf_counter() - t_model0

    tokenizer = ingestor.splitter.tokenizer
    assert tokenizer is not None
    bge_tokens = len(tokenizer.encode(full_text, add_special_tokens=False))
    word_count = len(full_text.split())
    print(
        f"Selected BEAM-1M row={row_idx} cid={cid} | msgs={len(raw_messages)} | "
        f"chars={len(full_text):,} | words={word_count:,} | bge_tokens={bge_tokens:,}",
        flush=True,
    )
    print(f"Encoder loaded in {model_load_seconds:.2f}s (rev={ingestor.model_revision})", flush=True)

    # Mode A: end-to-end production BasinRAG.ingest()
    mode_a = run_mode_a(rag, conv_file, questions)
    print(
        f"[Mode A] Done in {mode_a['total_ingest_seconds']:.2f}s "
        f"({mode_a['chunks_indexed']} chunks, {mode_a['chunks_per_second']} chunks/s, "
        f"embedding={mode_a['embedding_share_pct']}%)",
        flush=True,
    )

    index_store_bytes, index_store_files = dir_stats(storage_dir)
    conv_file_bytes = conv_file.stat().st_size
    disk_expansion_ratio = round(index_store_bytes / max(conv_file_bytes, 1), 3)

    # Mode B: real incremental BasinRAG.ingest() + BasinRAG.sync()
    mode_b: Optional[Dict[str, Any]] = None
    trace_csv = run_dir / "incremental_trace.csv"
    if not args.skip_incremental and mode_a["stages"]["embedding_seconds"] <= 900.0:
        mode_b = run_mode_b_incremental(
            config,
            ingestor,
            formatted_messages,
            questions,
            run_dir,
            trace_csv,
            batch_messages=args.mode_b_batch_messages,
        )
        print(
            f"[Mode B] Done in {mode_b['cumulative_ingest_seconds']:.2f}s "
            f"({mode_b['cumulative_ingest_minutes']:.2f} min, "
            f"steps={mode_b['steps_executed']})",
            flush=True,
        )

    peak_rss_bytes = get_peak_rss_bytes()
    peak_rss_mb = peak_rss_bytes / (1024 * 1024)
    cpu_name = platform.processor() or "unknown"
    if os.name == "nt":
        try:
            res = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if res.returncode == 0 and res.stdout.strip():
                cpu_name = res.stdout.strip()
        except Exception:
            pass

    manifest: Dict[str, Any] = {
        "benchmark": "BEAM-1M",
        "reference_dataset": "Mohammadta/BEAM",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_info(),
        "versions": package_versions(),
        "hardware": {
            "os": f"{platform.system()} {platform.release()}",
            "cpu": cpu_name,
            "logical_cores": os.cpu_count(),
        },
        "dataset": {
            "name": "Mohammadta/BEAM",
            "split": "1M",
            "parquet_path": parquet_path,
            "row_index": row_idx,
            "conversation_id": cid,
            "messages": len(raw_messages),
            "chars": len(full_text),
            "words": word_count,
            "bge_tokens": bge_tokens,
            "raw_txt_bytes": conv_file_bytes,
        },
        "config": {
            "encoder_model": config.encoder_model,
            "encoder_revision": ingestor.model_revision,
            "chunk_size_tokens": config.chunk_size_tokens,
            "chunk_overlap_tokens": config.chunk_overlap_tokens,
            "embedding_batch_size": config.embedding_batch_size,
            "use_rerank": config.use_rerank,
            "ranking_mode": config.ranking_mode,
        },
        "model_load_seconds": round(model_load_seconds, 4),
        "mode_a_batch_ingest": mode_a,
        "mode_b_incremental_ingest": mode_b,
        "resources": {
            "peak_rss_bytes": peak_rss_bytes,
            "peak_rss_mb": round(peak_rss_mb, 2),
            "index_store_bytes": index_store_bytes,
            "index_store_mb": round(index_store_bytes / (1024 * 1024), 2),
            "index_store_files": index_store_files,
            "disk_expansion_ratio": disk_expansion_ratio,
        },
        "methodological_notes": [
            "Local offline CPU bi-encoder benchmark (0 LLM calls, retrieval-only).",
            "Cross-paradigm speedup ratios vs remote LLM-API memory systems (arXiv:2610.30755) are intentionally omitted.",
            "Retrieval latencies report encode_ms, search_ms, total_e2e_ms, p50_ms, and p95_ms.",
        ],
    }

    manifest_path = run_dir / "manifest.json"
    report_path = run_dir / "report.md"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_report(manifest, report_path)

    # Close stores cleanly before optionally pruning temporary index/text dumps.
    rag.engine.close_stores()
    if not args.keep_artifacts:
        if conv_file.exists():
            conv_file.unlink()
        if storage_dir.exists():
            shutil.rmtree(storage_dir, ignore_errors=True)
        inc_store = run_dir / "index_store_incremental"
        inc_docs = run_dir / "incremental_docs"
        if inc_store.exists():
            shutil.rmtree(inc_store, ignore_errors=True)
        if inc_docs.exists():
            shutil.rmtree(inc_docs, ignore_errors=True)

    print(f"Manifest saved: {manifest_path}", flush=True)
    print(f"Report saved:   {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
