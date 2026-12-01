import hashlib
import os
import json
import re
import shutil
import sqlite3
from pathlib import Path
import time
import uuid
import zipfile
import numpy as np
import networkx as nx
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Tuple
from filelock import FileLock
from ..logging_config import setup_logging
from .vector_index import VectorIndex

logger = setup_logging()

COMPACT_BASINS_FORMAT = "compact-basins-v1"
COMPACT_BASINS_FILENAME = "basins.json"
FAISS_INDEX_FILENAME = "faiss.index"
FAISS_IDS_FILENAME = "faiss_ids.json"


def dump_graph(graph) -> Dict[str, Any]:
    try:
        return nx.node_link_data(graph, edges="links")
    except TypeError:
        return nx.node_link_data(graph)


def snapshot_without_embeddings(graph):
    """New node-attr dicts so stripping embeddings cannot mutate the live graph.

    NetworkX Graph.copy() is shallow: deleting attrs on the copy also wipes RAM.
    """
    clone = graph.__class__()
    for node_id, attrs in graph.nodes(data=True):
        clone.add_node(node_id, **{k: v for k, v in attrs.items() if k != "embedding"})
    for source, target, attrs in graph.edges(data=True):
        clone.add_edge(source, target, **dict(attrs))
    return clone


def load_graph(data: Dict[str, Any]):
    payload = dict(data)
    payload.pop("_meta", None)
    edges_key = "edges" if "edges" in payload else "links"
    try:
        return nx.node_link_graph(payload, edges=edges_key)
    except TypeError:
        return nx.node_link_graph(payload)


def basin_filename(basin_id: str) -> str:
    digest = hashlib.sha256(str(basin_id).encode("utf-8")).hexdigest()[:16]
    return f"{digest}.json"


def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    tmp = f"{path}.tmp-{uuid.uuid4().hex[:8]}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _serialize_compact_basins(engine) -> Dict[str, Any]:
    """Serialize all basins into a single lightweight payload referencing graph.json nodes."""
    graph = engine.graph
    entries: List[Dict[str, Any]] = []
    for basin_id, basin in engine.basins.items():
        bid = str(basin_id)
        rho = basin.rho_tree
        members: List[str] = []
        node_overrides: Dict[str, Dict[str, Any]] = {}
        l3_label = ""
        l3_summary = ""
        l3_source = ""

        for raw_nid, rdata in rho.nodes(data=True):
            nid = str(raw_nid)
            members.append(nid)
            gdata = graph.nodes[nid] if nid in graph else {}
            overrides: Dict[str, Any] = {}
            for key, value in rdata.items():
                if key == "embedding":
                    continue
                if nid == bid and key == "l3_label":
                    l3_label = str(value or "")
                    continue
                if nid == bid and key == "l3_summary":
                    l3_summary = str(value or "")
                    continue
                if nid == bid and key == "l3_source":
                    l3_source = str(value or "")
                    continue
                if nid not in graph or key not in gdata or gdata.get(key) != value:
                    overrides[key] = value
            if overrides:
                node_overrides[nid] = overrides

        edges: List[List[Any]] = []
        for u, v, edata in rho.edges(data=True):
            if edata:
                edges.append([str(u), str(v), dict(edata)])
            else:
                edges.append([str(u), str(v)])

        entry: Dict[str, Any] = {
            "basin_id": bid,
            "attractor": str(getattr(basin, "attractor_id", bid) or bid),
            "source": str(getattr(basin, "source", "") or ""),
            "cohesion": float(getattr(basin, "cohesion", 1.0)),
            "members": members,
            "edges": edges,
        }
        if l3_label:
            entry["l3_label"] = l3_label
        if l3_summary:
            entry["l3_summary"] = l3_summary
        if l3_source:
            entry["l3_source"] = l3_source
        if node_overrides:
            entry["node_overrides"] = node_overrides
        entries.append(entry)

    return {
        "format": COMPACT_BASINS_FORMAT,
        "basins": entries,
    }


def _rehydrate_compact_basins(
    compact_entries: List[Dict[str, Any]],
    graph: nx.Graph,
) -> Dict[str, Any]:
    """Reconstruct TopologicalBasin objects by rehydrating node attrs from graph."""
    from .topology import TopologicalBasin

    basins: Dict[str, Any] = {}
    for entry in compact_entries:
        basin_id = str(entry["basin_id"])
        basin = TopologicalBasin(basin_id)
        basin.source = str(entry.get("source", "") or "")
        basin.cohesion = float(entry.get("cohesion", 1.0))
        node_overrides = entry.get("node_overrides") or {}
        l3_label = entry.get("l3_label")
        l3_summary = entry.get("l3_summary")
        l3_source = entry.get("l3_source")

        for raw_nid in entry.get("members") or []:
            nid = str(raw_nid)
            gdata = graph.nodes[nid] if nid in graph else {}
            payload = {k: v for k, v in gdata.items() if k != "embedding"}
            if nid in node_overrides and isinstance(node_overrides[nid], dict):
                payload.update(node_overrides[nid])
            if nid == basin_id:
                if l3_label is not None:
                    payload["l3_label"] = l3_label
                if l3_summary is not None:
                    payload["l3_summary"] = l3_summary
                if l3_source is not None:
                    payload["l3_source"] = l3_source
            basin.rho_tree.add_node(nid, **payload)
            if "embedding" in gdata:
                basin.rho_tree.nodes[nid]["embedding"] = gdata["embedding"]

        for edge in entry.get("edges") or []:
            if len(edge) >= 3 and isinstance(edge[2], dict):
                basin.rho_tree.add_edge(str(edge[0]), str(edge[1]), **edge[2])
            else:
                basin.rho_tree.add_edge(str(edge[0]), str(edge[1]))

        basins[basin_id] = basin
    return basins


_EXPECTED_UNSET = object()
_BUILD_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")


class IndexRebuildRequired(RuntimeError):
    """Raised when a snapshot predates the current major-release format."""


class BasinPersistence:
    """Split persistence: metadata JSON, embeddings NPZ, FAISS index, compact basins.json, BM25 JSON, atomic current.json pointer."""

    def __init__(self, storage_dir: str = ".basinrag"):
        self.storage_dir = storage_dir
        self._write_lock = FileLock(
            os.path.join(self.storage_dir, "index.write.lock"),
            timeout=90,
        )

    def _ensure_storage(self) -> None:
        os.makedirs(os.path.join(self.storage_dir, "builds"), exist_ok=True)

    def _read_pointer_build_id(self) -> Optional[str]:
        pointer = os.path.join(self.storage_dir, "current.json")
        if not os.path.exists(pointer):
            return None
        try:
            with open(pointer, "r", encoding="utf-8") as f:
                data = json.load(f)
            build_id = data.get("build_id") or data.get("buildId") or ""
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Ponteiro current.json inválido: {exc}") from exc
        if not isinstance(build_id, str) or not _BUILD_ID_PATTERN.fullmatch(build_id):
            raise RuntimeError("Ponteiro current.json contém um build_id inválido")
        return build_id

    def _resolve_build_dir(self, build_id: str) -> str:
        candidate = os.path.realpath(os.path.join(self.storage_dir, "builds", build_id))
        builds_root = os.path.realpath(os.path.join(self.storage_dir, "builds"))
        if os.path.commonpath([builds_root, candidate]) != builds_root or not os.path.isdir(candidate):
            raise RuntimeError(f"Snapshot ativo ausente ou fora da pasta de builds: {build_id}")
        return candidate

    def active_dir(self) -> str:
        build_id = self._read_pointer_build_id()
        if build_id is not None:
            return self._resolve_build_dir(build_id)
        return self.storage_dir

    def current_build_id(self) -> str:
        """Return the active generation id, including legacy root-format indexes."""
        build_id = self._read_pointer_build_id()
        if build_id is not None:
            root = self._resolve_build_dir(build_id)
            meta_path = os.path.join(root, "meta.json")
            if os.path.exists(meta_path):
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if (meta.get("buildId") or "") != build_id:
                    raise RuntimeError("O build_id do ponteiro não corresponde ao manifesto do snapshot")
            return build_id

        meta_path = os.path.join(self.storage_dir, "meta.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                return str(meta.get("buildId") or "")
            except (OSError, json.JSONDecodeError):
                raise RuntimeError("Manifesto do índice legado inválido")
        return ""

    @contextmanager
    def write_transaction(self, expected_build_id=_EXPECTED_UNSET) -> Iterator[None]:
        """Serialize writers and reject a build created from an obsolete snapshot."""
        self._ensure_storage()
        with self._write_lock:
            current = self.current_build_id()
            if expected_build_id is not _EXPECTED_UNSET and current != expected_build_id:
                raise RuntimeError(
                    "O índice ativo mudou durante a construção "
                    f"(esperado={expected_build_id!r}, atual={current!r}); recarregue e tente novamente."
                )
            yield

    @property
    def basins_dir(self) -> str:
        return os.path.join(self.active_dir(), "basins")

    def save_topology(self, engine) -> bool:
        if not engine.graph:
            logger.error("Snapshot vazio recusado; nenhum índice será publicado")
            return False
        self._ensure_storage()
        with self._write_lock:
            expected_build_id = getattr(engine, "build_id", "") or ""
            try:
                current_build_id = self.current_build_id()
            except (OSError, RuntimeError, ValueError):
                logger.exception("Não foi possível validar o snapshot ativo antes de salvar")
                return False
            if current_build_id != expected_build_id:
                logger.warning(
                    "Save recusado: engine obsoleto (esperado=%r, ativo=%r)",
                    expected_build_id,
                    current_build_id,
                )
                return False
            return self._save_topology_inner(engine)

    def _save_topology_inner(self, engine) -> bool:
        logger.info(f"Salvando indice em {self.storage_dir}...")
        build_id = uuid.uuid4().hex
        build_dir = os.path.join(self.storage_dir, "builds", build_id)
        previous_engine_build_id = getattr(engine, "build_id", "")
        published = False
        try:
            previous_build_id = self.current_build_id()
            basins_tmp = os.path.join(build_dir, "basins")
            os.makedirs(basins_tmp, exist_ok=True)

            nodes = list(engine.graph.nodes(data=True))
            node_ids = [n[0] for n in nodes]
            embeddings = np.array(
                [n[1].get("embedding", np.zeros(1, dtype=np.float32)) for n in nodes],
                dtype=np.float32,
            )
            if not nodes:
                embeddings = np.empty((0, 0), dtype=np.float32)
            if embeddings.ndim != 2 or not np.isfinite(embeddings).all():
                raise ValueError("Snapshot contém embeddings inválidos ou não finitos")
            with open(os.path.join(build_dir, "node_ids.json"), "w", encoding="utf-8") as f:
                json.dump(node_ids, f)
            np.savez_compressed(
                os.path.join(build_dir, "embeddings.npz"),
                vectors=embeddings,
            )

            # Persist FAISS vector index inside the atomic build snapshot when available.
            persisted_faiss = False
            vector_index: Optional[VectorIndex] = None
            if embeddings.size > 0 and embeddings.shape[1] > 0:
                existing_vi = getattr(engine, "vector_index", None)
                if (
                    getattr(engine, "_vector_index_ready", False)
                    and isinstance(existing_vi, VectorIndex)
                    and existing_vi.index is not None
                    and existing_vi.ntotal == len(node_ids)
                    and existing_vi.dimension == int(embeddings.shape[1])
                    and set(existing_vi.node_ids) == set(map(str, node_ids))
                ):
                    vector_index = existing_vi
                else:
                    try:
                        vector_index = VectorIndex.build(embeddings, node_ids)
                    except ImportError:
                        vector_index = None
                if vector_index is not None:
                    try:
                        vector_index.save(
                            os.path.join(build_dir, FAISS_INDEX_FILENAME),
                            os.path.join(build_dir, FAISS_IDS_FILENAME),
                        )
                        persisted_faiss = True
                    except ImportError:
                        vector_index = None

            graph_data = dump_graph(snapshot_without_embeddings(engine.graph))
            with open(os.path.join(build_dir, "graph.json"), "w", encoding="utf-8") as f:
                json.dump(graph_data, f, ensure_ascii=False)

            index_metadata = dict(getattr(engine, "index_metadata", {}) or {})
            if not index_metadata:
                # Direct engine persistence is useful for core consumers and
                # tests. Production builds set exact provenance in BasinRAG.
                index_metadata = {
                    "format_version": 3,
                    "encoder_model": getattr(engine, "encoder_model", "") or "unconfigured",
                    "encoder_revision": "unresolved",
                    "tokenizer": "unconfigured",
                    "tokenizer_revision": "unresolved",
                    "reranker_revision": "unresolved",
                    "chunking_mode": "characters",
                    "chunk_policy_version": 1,
                    "chunk_size": 512,
                    "chunk_overlap": 0,
                    "chunk_size_tokens": None,
                    "chunk_overlap_tokens": None,
                    "sources": {},
                    "source_file_hashes": {},
                }
                engine.index_metadata = index_metadata
            engine.index_schema_version = 3
            meta = {
                "buildId": build_id,
                "index_schema_version": 3,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "section_size": getattr(engine, "section_size", 20),
                "encoder_model": getattr(engine, "encoder_model", ""),
                "node_count": len(node_ids),
                "embedding_dimension": int(embeddings.shape[1]) if embeddings.ndim == 2 and embeddings.size else 0,
                "basins_format": COMPACT_BASINS_FORMAT,
                "has_faiss_index": persisted_faiss,
                "index_metadata": index_metadata,
            }

            if hasattr(engine.successor, "backup_to"):
                engine.successor.backup_to(os.path.join(build_dir, "successor.db"))
            else:
                from .kv_store import DiskKVStore
                store = DiskKVStore(os.path.join(build_dir, "successor.db"), "successor")
                try:
                    store.set_many(dict(engine.successor.items()))
                finally:
                    store.close()

            if hasattr(engine.attractor_of, "backup_to"):
                engine.attractor_of.backup_to(os.path.join(build_dir, "attractor.db"))
            else:
                from .kv_store import DiskKVStore
                store = DiskKVStore(os.path.join(build_dir, "attractor.db"), "attractor_of")
                try:
                    store.set_many(dict(engine.attractor_of.items()))
                finally:
                    store.close()

            if hasattr(engine, "close_stores"):
                engine.close_stores()

            # Write a single compact basins/basins.json instead of thousands of per-basin JSON files.
            compact_basins_payload = _serialize_compact_basins(engine)
            compact_basins_path = os.path.join(basins_tmp, COMPACT_BASINS_FILENAME)
            with open(compact_basins_path, "w", encoding="utf-8") as f:
                json.dump(compact_basins_payload, f, ensure_ascii=False)

            if getattr(engine, "bm25", None) is None:
                from ..indexer.bm25 import BM25Index, bm25_node_text
                engine.bm25 = BM25Index()
                engine.bm25.build(
                    node_ids,
                    [bm25_node_text(data) for _, data in nodes],
                )
            engine.bm25.save(os.path.join(build_dir, "bm25.json"), build_id=build_id)

            artifact_paths = [
                "node_ids.json", "embeddings.npz", "graph.json",
                "successor.db", "attractor.db", "bm25.json",
                os.path.join("basins", COMPACT_BASINS_FILENAME),
            ]
            if persisted_faiss:
                artifact_paths.extend([FAISS_INDEX_FILENAME, FAISS_IDS_FILENAME])
            meta["artifact_sha256"] = {
                name.replace(os.sep, "/"): self._sha256_file(os.path.join(build_dir, name))
                for name in artifact_paths
            }
            with open(os.path.join(build_dir, "meta.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, sort_keys=True)

            self._validate_build(build_dir, node_ids, embeddings.shape, engine, meta=meta)
            if hasattr(engine, "reopen_stores"):
                engine.reopen_stores(build_dir, read_only=True)

            _atomic_write_json(
                os.path.join(self.storage_dir, "current.json"),
                {"build_id": build_id},
            )
            published = True
            engine.build_id = build_id
            if vector_index is not None:
                engine.vector_index = vector_index
                engine._vector_index_build_id = build_id
                engine._vector_index_ready = False
            self._prune_builds(keep={build_id, previous_build_id})
            return True
        except (IOError, OSError, ValueError, RuntimeError):
            logger.exception("Erro de I/O ao salvar")
            if published:
                engine.build_id = build_id
                if hasattr(engine, "reopen_stores"):
                    try:
                        engine.reopen_stores(build_dir, read_only=True)
                    except Exception:
                        logger.warning("Snapshot foi publicado, mas a reabertura das stores falhou", exc_info=True)
                return True
            shutil.rmtree(build_dir, ignore_errors=True)
            engine.build_id = previous_engine_build_id
            if hasattr(engine, "reopen_stores"):
                try:
                    active = self.active_dir()
                    if os.path.isfile(os.path.join(active, "successor.db")):
                        engine.reopen_stores(active, read_only=True)
                except Exception:
                    pass
            return False
        except Exception:
            logger.exception("Erro inesperado ao salvar topologia")
            if published:
                engine.build_id = build_id
                if hasattr(engine, "reopen_stores"):
                    try:
                        engine.reopen_stores(build_dir, read_only=True)
                    except Exception:
                        logger.warning("Snapshot foi publicado, mas a reabertura das stores falhou", exc_info=True)
                return True
            shutil.rmtree(build_dir, ignore_errors=True)
            engine.build_id = previous_engine_build_id
            if hasattr(engine, "reopen_stores"):
                try:
                    active = self.active_dir()
                    if os.path.isfile(os.path.join(active, "successor.db")):
                        engine.reopen_stores(active, read_only=True)
                except Exception:
                    pass
            return False

    @staticmethod
    def _sha256_file(path: str) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    @staticmethod
    def _read_json_artifact(
        build_dir: str,
        relative_path: str,
        raw_cache: Optional[Dict[str, bytes]] = None,
    ) -> Any:
        key = relative_path.replace(os.sep, "/")
        if raw_cache is not None and key in raw_cache:
            raw = raw_cache.pop(key)
            return json.loads(raw.decode("utf-8"))
        full_path = os.path.join(build_dir, *key.split("/"))
        with open(full_path, "r", encoding="utf-8") as stream:
            return json.load(stream)

    @staticmethod
    def _validate_artifact_checksums(
        build_dir: str,
        meta=None,
        *,
        _raw_cache: Optional[Dict[str, bytes]] = None,
    ) -> None:
        if meta is None:
            with open(os.path.join(build_dir, "meta.json"), "r", encoding="utf-8") as stream:
                meta = json.load(stream)
        artifact_hashes = meta.get("artifact_sha256")
        if not isinstance(artifact_hashes, dict) or not artifact_hashes:
            raise ValueError("Manifesto v3 sem checksums de artefatos")

        basins_dir = os.path.join(build_dir, "basins")
        top_level_basins = os.path.join(build_dir, COMPACT_BASINS_FILENAME)
        has_top_basins = os.path.isfile(top_level_basins)
        if not os.path.isdir(basins_dir) and not has_top_basins:
            raise ValueError("Snapshot v3 sem diretório de bacias")

        expected_artifacts = {
            "node_ids.json", "embeddings.npz", "graph.json", "successor.db",
            "attractor.db", "bm25.json",
        }
        if has_top_basins:
            expected_artifacts.add(COMPACT_BASINS_FILENAME)
        if os.path.isdir(basins_dir):
            expected_artifacts.update(
                os.path.join("basins", name).replace(os.sep, "/")
                for name in os.listdir(basins_dir)
                if name.endswith(".json")
            )
        faiss_idx_exists = os.path.isfile(os.path.join(build_dir, FAISS_INDEX_FILENAME))
        faiss_ids_exists = os.path.isfile(os.path.join(build_dir, FAISS_IDS_FILENAME))
        faiss_declared = (
            FAISS_INDEX_FILENAME in artifact_hashes
            or FAISS_IDS_FILENAME in artifact_hashes
            or bool(meta.get("has_faiss_index"))
        )
        if faiss_idx_exists or faiss_ids_exists or faiss_declared:
            expected_artifacts.add(FAISS_INDEX_FILENAME)
            expected_artifacts.add(FAISS_IDS_FILENAME)

        if set(artifact_hashes) != expected_artifacts:
            raise ValueError("Manifesto v3 não cobre exatamente todos os artefatos do snapshot")

        for relative, expected_hash in artifact_hashes.items():
            rel_key = str(relative)
            path = os.path.join(build_dir, *rel_key.split("/"))
            if not os.path.isfile(path):
                raise ValueError(f"Checksum ausente ou inválido: {rel_key}")
            if _raw_cache is not None and rel_key.endswith(".json"):
                with open(path, "rb") as stream:
                    raw = stream.read()
                actual_hash = hashlib.sha256(raw).hexdigest()
                if actual_hash != expected_hash:
                    raise ValueError(f"Checksum ausente ou inválido: {rel_key}")
                _raw_cache[rel_key] = raw
            else:
                if BasinPersistence._sha256_file(path) != expected_hash:
                    raise ValueError(f"Checksum ausente ou inválido: {rel_key}")

    @staticmethod
    def _sqlite_rows(path: str, table: str) -> Dict[str, Any]:
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            raise ValueError(f"SQLite store ausente ou vazio: {os.path.basename(path)}")
        uri = f"{Path(path).resolve().as_uri()}?mode=ro&immutable=1"
        connection = sqlite3.connect(uri, uri=True)
        try:
            integrity = connection.execute("PRAGMA integrity_check").fetchone()
            if not integrity or integrity[0] != "ok":
                raise ValueError(f"SQLite integrity_check falhou: {path}")
            found = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
            ).fetchone()
            if not found:
                raise ValueError(f"Tabela {table!r} ausente em {path}")
            rows = connection.execute(f'SELECT key, value FROM "{table}"').fetchall()
            return {str(key): json.loads(value) for key, value in rows}
        finally:
            connection.close()

    @staticmethod
    def _validate_and_parse_basins(
        build_dir: str,
        graph_ids: set[str],
        attractors: Dict[str, Any],
        raw_cache: Optional[Dict[str, bytes]] = None,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """Validate basin partition once and return parsed basin structures for single-pass load."""
        top_level_basins = os.path.join(build_dir, COMPACT_BASINS_FILENAME)
        basins_dir = os.path.join(build_dir, "basins")

        compact_rel: Optional[str] = None
        legacy_files: List[str] = []
        if os.path.isfile(top_level_basins):
            compact_rel = COMPACT_BASINS_FILENAME
        elif os.path.isdir(basins_dir):
            json_names = sorted(
                name for name in os.listdir(basins_dir) if name.endswith(".json")
            )
            if json_names == [COMPACT_BASINS_FILENAME]:
                compact_rel = f"basins/{COMPACT_BASINS_FILENAME}"
            else:
                legacy_files = [f"basins/{name}" for name in json_names]
        else:
            raise ValueError("Snapshot v3 sem diretório de bacias")

        basin_ids: set[str] = set()
        basin_members: set[str] = set()

        if compact_rel is not None:
            payload = BasinPersistence._read_json_artifact(build_dir, compact_rel, raw_cache)
            if isinstance(payload, dict) and payload.get("format") == COMPACT_BASINS_FORMAT:
                raw_entries = payload.get("basins")
                if not isinstance(raw_entries, list):
                    raise ValueError(f"Artefato de bacia inválido: {compact_rel}")
                parsed_entries: List[Dict[str, Any]] = []
                for entry in raw_entries:
                    if not isinstance(entry, dict):
                        raise ValueError(f"Artefato de bacia inválido: {compact_rel}")
                    basin_id = str(entry.get("basin_id") or "")
                    members_raw = entry.get("members")
                    if not isinstance(members_raw, list):
                        raise ValueError(f"Artefato de bacia inválido: {compact_rel}")
                    members_list = [str(m) for m in members_raw]
                    members = set(members_list)
                    if (
                        not basin_id
                        or not members
                        or len(members) != len(members_list)
                        or basin_id in basin_ids
                    ):
                        raise ValueError(f"Artefato de bacia inválido: {compact_rel}")
                    if basin_members.intersection(members):
                        raise ValueError(f"Nós duplicados entre bacias: {compact_rel}")
                    for edge in entry.get("edges") or []:
                        if not isinstance(edge, list) or len(edge) < 2:
                            raise ValueError(f"Artefato de bacia inválido: {compact_rel}")
                        if str(edge[0]) not in members or str(edge[1]) not in members:
                            raise ValueError(f"Artefato de bacia inválido: {compact_rel}")
                    basin_ids.add(basin_id)
                    basin_members.update(members)
                    parsed_entries.append(entry)
                if basin_members != graph_ids:
                    raise ValueError("As bacias não particionam exatamente os nós do grafo")
                if set(map(str, attractors.values())) != basin_ids:
                    raise ValueError("IDs de atrator não correspondem aos artefatos de bacia")
                return "compact", parsed_entries
            # A single file named basins/basins.json that isn't compact format falls through to legacy validation.
            legacy_payloads = [(compact_rel, payload)]
        else:
            legacy_payloads = [
                (rel, BasinPersistence._read_json_artifact(build_dir, rel, raw_cache))
                for rel in legacy_files
            ]

        parsed_legacy: List[Dict[str, Any]] = []
        for rel, basin in legacy_payloads:
            name = os.path.basename(rel)
            if not isinstance(basin, dict):
                raise ValueError(f"Artefato de bacia inválido: {name}")
            extra = basin.get("_meta") or {}
            basin_id = str(extra.get("basin_id") or "")
            members = {str(node.get("id")) for node in basin.get("nodes", [])}
            if not basin_id or not members or basin_id in basin_ids:
                raise ValueError(f"Artefato de bacia inválido: {name}")
            if basin_members.intersection(members):
                raise ValueError(f"Nós duplicados entre bacias: {name}")
            basin_ids.add(basin_id)
            basin_members.update(members)
            parsed_legacy.append(basin)
        if basin_members != graph_ids:
            raise ValueError("As bacias não particionam exatamente os nós do grafo")
        if set(map(str, attractors.values())) != basin_ids:
            raise ValueError("IDs de atrator não correspondem aos artefatos de bacia")
        return "legacy", parsed_legacy

    @staticmethod
    def _validate_build(
        build_dir: str,
        node_ids,
        embedding_shape,
        engine=None,
        *,
        meta: Optional[Dict[str, Any]] = None,
        verify_checksums: bool = True,
        verify_embeddings_archive: bool = True,
        _raw_cache: Optional[Dict[str, bytes]] = None,
        _saved_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        required = (
            "node_ids.json", "embeddings.npz", "graph.json", "meta.json",
            "successor.db", "attractor.db", "bm25.json",
        )
        missing = [name for name in required if not os.path.isfile(os.path.join(build_dir, name))]
        if missing:
            raise ValueError(f"Build incompleto; faltam artefatos: {', '.join(missing)}")
        if not node_ids or len(embedding_shape) != 2 or embedding_shape[1] <= 0:
            raise ValueError("Snapshot v3 deve conter nós e embeddings não vazios")

        if meta is None:
            with open(os.path.join(build_dir, "meta.json"), "r", encoding="utf-8") as stream:
                meta = json.load(stream)
        if verify_checksums:
            BasinPersistence._validate_artifact_checksums(build_dir, meta, _raw_cache=_raw_cache)

        if verify_embeddings_archive:
            embedding_path = os.path.join(build_dir, "embeddings.npz")
            with zipfile.ZipFile(embedding_path) as archive:
                corrupt_entry = archive.testzip()
                if corrupt_entry:
                    raise ValueError(f"Embedding compactado corrompido: {corrupt_entry}")
                with archive.open("vectors.npy") as vectors_file:
                    version = np.lib.format.read_magic(vectors_file)
                    if version == (1, 0):
                        saved_shape, _fortran, _dtype = np.lib.format.read_array_header_1_0(vectors_file)
                    else:
                        saved_shape, _fortran, _dtype = np.lib.format.read_array_header_2_0(vectors_file)
            if tuple(saved_shape) != tuple(embedding_shape):
                raise ValueError("Dimensão serializada dos embeddings difere da matriz em memória")

        saved_ids = (
            _saved_ids
            if _saved_ids is not None
            else BasinPersistence._read_json_artifact(build_dir, "node_ids.json", _raw_cache)
        )
        graph_data = BasinPersistence._read_json_artifact(build_dir, "graph.json", _raw_cache)
        graph_nodes = {str(node.get("id")) for node in graph_data.get("nodes", [])}
        if len(saved_ids) != len(set(saved_ids)) or set(saved_ids) != graph_nodes:
            raise ValueError("IDs do grafo e do arquivo node_ids.json não correspondem")
        if set(map(str, saved_ids)) != set(map(str, node_ids)):
            raise ValueError("IDs do snapshot diferem dos IDs serializados")
        if len(embedding_shape) != 2 or embedding_shape[0] != len(saved_ids):
            raise ValueError("Dimensão dos embeddings não corresponde à quantidade de nós")
        edges = graph_data.get("links", graph_data.get("edges", []))
        for edge in edges:
            source = str(edge.get("source"))
            target = str(edge.get("target"))
            if source not in graph_nodes or target not in graph_nodes:
                raise ValueError("Grafo contém aresta que aponta para nó ausente")
        if meta.get("buildId") != os.path.basename(build_dir):
            raise ValueError("buildId do manifesto não corresponde à pasta do snapshot")
        if int(meta.get("index_schema_version", 0)) != 3:
            raise IndexRebuildRequired("Snapshot incompatível; execute reindex para gerar o formato atual")
        BasinPersistence._validate_index_metadata(meta.get("index_metadata"))
        if int(meta.get("node_count", -1)) != len(saved_ids):
            raise ValueError("Contagem de nós do manifesto inválida")
        if int(meta.get("embedding_dimension", -1)) != int(embedding_shape[1]):
            raise ValueError("Dimensão de embedding do manifesto inválida")

        graph_ids = set(map(str, saved_ids))
        successors = BasinPersistence._sqlite_rows(os.path.join(build_dir, "successor.db"), "successor")
        attractors = BasinPersistence._sqlite_rows(os.path.join(build_dir, "attractor.db"), "attractor_of")
        if set(successors) != graph_ids or set(attractors) != graph_ids:
            raise ValueError("Stores funcionais não cobrem todos os nós do snapshot")
        if any(value is not None and str(value) not in graph_ids for value in successors.values()):
            raise ValueError("Store successor contém referência a nó ausente")
        if any(str(value) not in graph_ids for value in attractors.values()):
            raise ValueError("Store attractor contém referência a nó ausente")

        basins_mode, parsed_basins = BasinPersistence._validate_and_parse_basins(
            build_dir, graph_ids, attractors, raw_cache=_raw_cache
        )

        bm25 = BasinPersistence._read_json_artifact(build_dir, "bm25.json", _raw_cache)
        bm25_ids = list(map(str, bm25.get("doc_ids", [])))
        if (
            bm25.get("buildId") != meta["buildId"]
            or len(bm25_ids) != len(set(bm25_ids))
            or set(bm25_ids) != graph_ids
            or int(bm25.get("n", -1)) != len(graph_ids)
            or len(bm25.get("doc_len", [])) != len(graph_ids)
        ):
            raise ValueError("Índice BM25 não corresponde ao build ativo")
        postings = bm25.get("postings") or {}
        if any(
            int(doc_index) < 0 or int(doc_index) >= len(graph_ids) or int(tf) <= 0
            for pairs in postings.values() for doc_index, tf in pairs
        ):
            raise ValueError("Postings BM25 contêm posição ou frequência inválida")

        return {
            "graph_data": graph_data,
            "basins_mode": basins_mode,
            "basins_data": parsed_basins,
            "bm25_data": bm25,
        }

    @staticmethod
    def _validate_index_metadata(metadata) -> None:
        if not isinstance(metadata, dict) or not metadata:
            raise ValueError("Manifesto v3 sem index_metadata")
        if int(metadata.get("format_version", 0)) != 3:
            raise ValueError("Versão de index_metadata não suportada")
        if not isinstance(metadata.get("encoder_model"), str) or not metadata["encoder_model"]:
            raise ValueError("Manifesto v3 sem encoder_model")
        if not isinstance(metadata.get("tokenizer"), str) or not metadata["tokenizer"]:
            raise ValueError("Manifesto v3 sem tokenizer")
        for revision_field in ("encoder_revision", "tokenizer_revision", "reranker_revision"):
            if not isinstance(metadata.get(revision_field), str) or not metadata[revision_field]:
                raise ValueError(f"Manifesto v3 sem revisão imutável: {revision_field}")
        if int(metadata.get("chunk_policy_version", 0)) not in (1, 2):
            raise ValueError("Política de chunking ausente ou não suportada")
        for key in ("sources", "source_file_hashes"):
            if not isinstance(metadata.get(key), dict):
                raise ValueError(f"Manifesto v3 sem proveniência de fontes: {key}")

        mode = metadata.get("chunking_mode")
        if mode is None:
            mode = "tokens" if metadata.get("chunk_size_tokens") is not None else "characters"
        if mode == "tokens":
            size = metadata.get("chunk_size_tokens")
            overlap = metadata.get("chunk_overlap_tokens")
        elif mode in ("characters", "adaptive"):
            size = metadata.get("chunk_size")
            overlap = metadata.get("chunk_overlap")
        else:
            raise ValueError(f"Modo de chunking inválido: {mode!r}")
        if not isinstance(size, int) or size <= 0:
            raise ValueError("Manifesto v2 sem limite de chunk válido")
        if overlap is not None and (not isinstance(overlap, int) or overlap < 0):
            raise ValueError("Manifesto v2 com overlap inválido")
        if mode == "adaptive":
            threshold = metadata.get("adaptive_threshold_chars")
            if threshold is not None and (not isinstance(threshold, int) or threshold <= 0):
                raise ValueError("Manifesto v3 com limiar adaptativo inválido")

    def _prune_builds(self, keep) -> None:
        """Retain the active and immediately previous snapshots after successful publish."""
        try:
            builds_root = os.path.join(self.storage_dir, "builds")
            if not os.path.isdir(builds_root):
                return
            retained = set(keep)
            for name in os.listdir(builds_root):
                path = os.path.join(builds_root, name)
                if os.path.isdir(path) and _BUILD_ID_PATTERN.fullmatch(name) and name not in retained:
                    try:
                        shutil.rmtree(path)
                    except OSError:
                        logger.warning("Não foi possível remover snapshot antigo %s", path, exc_info=True)
        except Exception:
            # Pruning happens after pointer commit and can never invalidate a published build.
            logger.warning("Falha ao limpar snapshots antigos após a publicação", exc_info=True)

    @staticmethod
    def _hydrate_bm25_from_payload(bm25_payload: Dict[str, Any], active_id: str):
        from ..indexer.bm25 import BM25Index

        from_dict = getattr(BM25Index, "from_dict", None)
        if callable(from_dict):
            bm25 = from_dict(bm25_payload)
            if not getattr(bm25, "build_id", "") and bm25_payload.get("buildId"):
                bm25.build_id = str(bm25_payload["buildId"])
        else:
            bm25 = BM25Index()
            bm25.doc_ids = list(bm25_payload["doc_ids"])
            bm25.doc_len = [int(v) for v in bm25_payload["doc_len"]]
            bm25.avgdl = float(bm25_payload["avgdl"])
            bm25.n = int(bm25_payload["n"])
            bm25.df = {str(k): int(v) for k, v in bm25_payload["df"].items()}
            bm25.postings = {
                str(t): [(int(i), int(tf)) for i, tf in pairs]
                for t, pairs in (bm25_payload.get("postings") or {}).items()
            }
            bm25.build_id = str(bm25_payload.get("buildId", "") or "")
            bm25.corpus_lang = str(bm25_payload.get("corpus_lang", "pt"))
            bm25.stemming = bool(bm25_payload.get("stemming", False))
            bm25.stemmer_version = str(bm25_payload.get("stemmer_version", "disabled"))
            bm25._compile_csr()
        if bm25.build_id != active_id:
            raise RuntimeError("Snapshot inválido: índice BM25 ausente ou de outro build")
        return bm25

    @staticmethod
    def _try_load_persisted_faiss(
        root: str,
        node_ids: List[str],
        embedding_dim: int,
    ) -> Optional[VectorIndex]:
        index_path = os.path.join(root, FAISS_INDEX_FILENAME)
        ids_path = os.path.join(root, FAISS_IDS_FILENAME)
        if not (os.path.isfile(index_path) and os.path.isfile(ids_path)):
            return None
        try:
            return VectorIndex.load(
                index_path,
                ids_path,
                expected_dim=embedding_dim,
                expected_count=len(node_ids),
                expected_ids=node_ids,
            )
        except Exception:
            logger.warning(
                "Não foi possível carregar o índice FAISS persistido em %s; reconstrução automática será usada.",
                root,
                exc_info=True,
            )
            return None

    def load_topology(self, engine) -> bool:
        pointer_path = os.path.join(self.storage_dir, "current.json")
        if not os.path.exists(pointer_path):
            legacy_meta = os.path.join(self.storage_dir, "meta.json")
            if os.path.isfile(legacy_meta):
                with open(legacy_meta, "r", encoding="utf-8") as stream:
                    legacy = json.load(stream)
                raise IndexRebuildRequired(
                    f"O snapshot v{legacy.get('index_schema_version', 1)} é legado; "
                    "execute reindex em um destino novo e vazio."
                )
            if any(
                os.path.isfile(os.path.join(self.storage_dir, name))
                for name in ("graph.json", "embeddings.npy", "basin_data.json", "node_ids.json")
            ):
                raise IndexRebuildRequired(
                    "Índice legado detectado; execute reindex em um destino novo e vazio."
                )
            return False

        active_id = self._read_pointer_build_id()
        assert active_id is not None
        root = self._resolve_build_dir(active_id)
        meta_path = os.path.join(root, "meta.json")
        if not os.path.isfile(meta_path):
            raise RuntimeError("Snapshot inválido: meta.json ausente")
        with open(meta_path, "r", encoding="utf-8") as stream:
            meta = json.load(stream)
        schema_version = int(meta.get("index_schema_version", 0))
        if schema_version != 3:
            raise IndexRebuildRequired(
                f"Snapshot v{schema_version} não é aceito por esta release; "
                "execute reindex em um destino novo e vazio."
            )
        if meta.get("buildId") != active_id or os.path.basename(root) != active_id:
            raise RuntimeError("Snapshot inválido: ponteiro e manifesto não correspondem")

        # Single-pass load: verify SHA-256 checksums and cache raw JSON bytes for one-shot parse.
        raw_cache: Dict[str, bytes] = {}
        self._validate_artifact_checksums(root, meta, _raw_cache=raw_cache)

        saved_node_ids = self._read_json_artifact(root, "node_ids.json", raw_cache)
        with np.load(os.path.join(root, "embeddings.npz"), allow_pickle=False) as archive:
            vectors = np.array(archive["vectors"], copy=True)
        saved_shape = vectors.shape
        if vectors.ndim != 2 or not np.isfinite(vectors).all():
            raise ValueError("Snapshot contém matriz de embeddings inválida")

        validated = self._validate_build(
            root,
            saved_node_ids,
            saved_shape,
            meta=meta,
            verify_checksums=False,
            verify_embeddings_archive=False,
            _raw_cache=raw_cache,
            _saved_ids=saved_node_ids,
        )

        graph = load_graph(validated["graph_data"])
        node_ids = saved_node_ids
        if len(node_ids) != len(graph):
            raise RuntimeError("Snapshot inválido: quantidade de nós não confere")
        for node_id, vector in zip(node_ids, vectors):
            graph.nodes[node_id]["embedding"] = vector

        if validated["basins_mode"] == "compact":
            basins = _rehydrate_compact_basins(validated["basins_data"], graph)
        else:
            from .topology import TopologicalBasin

            basins = {}
            for payload in validated["basins_data"]:
                basin_payload = dict(payload)
                extra = basin_payload.pop("_meta")
                basin_id = str(extra["basin_id"])
                basin = TopologicalBasin(basin_id)
                basin.rho_tree = load_graph(basin_payload)
                basin.source = extra.get("source", "")
                basin.cohesion = extra.get("cohesion", 1.0)
                for node_id in basin.rho_tree.nodes:
                    basin.rho_tree.nodes[node_id]["embedding"] = graph.nodes[node_id]["embedding"]
                basins[basin_id] = basin

        bm25 = self._hydrate_bm25_from_payload(validated["bm25_data"], active_id)

        vector_index = self._try_load_persisted_faiss(
            root, [str(nid) for nid in node_ids], int(saved_shape[1])
        )

        from .kv_store import DiskKVStore
        successor = DiskKVStore(os.path.join(root, "successor.db"), "successor", read_only=True)
        try:
            attractor_of = DiskKVStore(os.path.join(root, "attractor.db"), "attractor_of", read_only=True)
        except Exception:
            successor.close()
            raise

        engine.close_stores()
        engine.graph = graph
        engine.basins = basins
        engine.successor = successor
        engine.attractor_of = attractor_of
        engine._kv_dir = root
        engine.section_size = int(meta.get("section_size", 20))
        engine.encoder_model = str(meta.get("encoder_model", ""))
        engine.build_id = active_id
        engine.index_schema_version = 3
        engine.index_metadata = meta.get("index_metadata", {})
        engine.gate_cache_tag = engine.index_metadata.get("gate_cache_tag", "")
        engine.bm25 = bm25
        engine.vector_index = vector_index
        engine._vector_index_build_id = active_id if vector_index is not None else ""
        engine._vector_index_ready = False
        invalidate = getattr(engine, "invalidate_caches", None)
        if callable(invalidate):
            invalidate()
        return True
