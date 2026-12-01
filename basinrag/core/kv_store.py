import os
import sqlite3
import json
import threading
from pathlib import Path
from typing import Any, Iterator, Dict, List, Optional, Tuple

class DiskKVStore:
    """
    A thread-safe persistent Key-Value store backed by SQLite with WAL mode.
    Used to replace in-memory dicts for out-of-core graph scaling (OOM prevention).
    """
    def __init__(self, db_path: str, table_name: str = "kvstore", *, read_only: bool = False):
        self.db_path = db_path
        self.table_name = "".join(c for c in table_name if c.isalnum() or c == "_")
        self._lock = threading.RLock()
        self.read_only = read_only
        if read_only:
            if not os.path.isfile(self.db_path):
                raise FileNotFoundError(self.db_path)
            self.conn = sqlite3.connect(
                f"{Path(self.db_path).resolve().as_uri()}?mode=ro&immutable=1",
                uri=True,
                check_same_thread=False,
                timeout=30.0,
            )
            row = self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                (self.table_name,),
            ).fetchone()
            if row is None:
                self.conn.close()
                raise ValueError(f"SQLite store missing table {self.table_name!r}")
        else:
            self.conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=30.0)
            self._create_table()

    def _require_writable(self) -> None:
        if self.read_only:
            raise RuntimeError("Snapshot stores are read-only; build a new generation to write")

    def _create_table(self):
        with self._lock:
            with self.conn:
                self.conn.execute("PRAGMA journal_mode = WAL")
                self.conn.execute("PRAGMA synchronous = NORMAL")
                self.conn.execute("PRAGMA busy_timeout = 10000")
                self.conn.execute(
                    f'''CREATE TABLE IF NOT EXISTS "{self.table_name}" (
                        key TEXT PRIMARY KEY,
                        value TEXT
                    )'''
                )

    def set(self, key: str, value: Any) -> None:
        self._require_writable()
        val_str = json.dumps(value, ensure_ascii=False)
        with self._lock:
            with self.conn:
                self.conn.execute(
                    f'INSERT OR REPLACE INTO "{self.table_name}" (key, value) VALUES (?, ?)',
                    (key, val_str)
                )

    def set_many(self, mapping: Dict[str, Any]) -> None:
        """High-throughput atomic batch insert using a single transaction."""
        self._require_writable()
        if not mapping:
            return
        items = [(k, json.dumps(v, ensure_ascii=False)) for k, v in mapping.items()]
        with self._lock:
            with self.conn:
                self.conn.executemany(
                    f'INSERT OR REPLACE INTO "{self.table_name}" (key, value) VALUES (?, ?)',
                    items
                )

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            cursor = self.conn.execute(
                f'SELECT value FROM "{self.table_name}" WHERE key = ?',
                (key,)
            )
            row = cursor.fetchone()
            if row is not None:
                return json.loads(row[0])
            return default

    def pop(self, key: str, default: Any = None) -> Any:
        self._require_writable()
        with self._lock:
            cursor = self.conn.execute(
                f'SELECT value FROM "{self.table_name}" WHERE key = ?',
                (key,)
            )
            row = cursor.fetchone()
            if row is None:
                return default
            val = json.loads(row[0])
            with self.conn:
                self.conn.execute(
                    f'DELETE FROM "{self.table_name}" WHERE key = ?',
                    (key,)
                )
            return val

    def iter_keys(self, batch_size: int = 2000) -> Iterator[str]:
        """Iterador com streaming paginado determinístico via keyset pagination."""
        last_key: Optional[str] = None
        while True:
            with self._lock:
                if last_key is None:
                    cursor = self.conn.execute(
                        f'SELECT key FROM "{self.table_name}" ORDER BY key LIMIT ?',
                        (batch_size,),
                    )
                else:
                    cursor = self.conn.execute(
                        f'SELECT key FROM "{self.table_name}" WHERE key > ? ORDER BY key LIMIT ?',
                        (last_key, batch_size),
                    )
                rows = cursor.fetchall()
            if not rows:
                break
            for row in rows:
                yield row[0]
            if len(rows) < batch_size:
                break
            last_key = rows[-1][0]

    def iter_items(self, batch_size: int = 2000) -> Iterator[Tuple[str, Any]]:
        """Iterador com streaming paginado determinístico de pares (chave, valor) decodificados."""
        last_key: Optional[str] = None
        while True:
            with self._lock:
                if last_key is None:
                    cursor = self.conn.execute(
                        f'SELECT key, value FROM "{self.table_name}" ORDER BY key LIMIT ?',
                        (batch_size,),
                    )
                else:
                    cursor = self.conn.execute(
                        f'SELECT key, value FROM "{self.table_name}" WHERE key > ? ORDER BY key LIMIT ?',
                        (last_key, batch_size),
                    )
                rows = cursor.fetchall()
            if not rows:
                break
            for row in rows:
                yield (row[0], json.loads(row[1]))
            if len(rows) < batch_size:
                break
            last_key = rows[-1][0]

    def iter_values(self, batch_size: int = 2000) -> Iterator[Any]:
        """Iterador com streaming paginado determinístico de valores decodificados."""
        last_key: Optional[str] = None
        while True:
            with self._lock:
                if last_key is None:
                    cursor = self.conn.execute(
                        f'SELECT key, value FROM "{self.table_name}" ORDER BY key LIMIT ?',
                        (batch_size,),
                    )
                else:
                    cursor = self.conn.execute(
                        f'SELECT key, value FROM "{self.table_name}" WHERE key > ? ORDER BY key LIMIT ?',
                        (last_key, batch_size),
                    )
                rows = cursor.fetchall()
            if not rows:
                break
            for row in rows:
                yield json.loads(row[1])
            if len(rows) < batch_size:
                break
            last_key = rows[-1][0]

    def keys(self) -> List[str]:
        return list(self.iter_keys())

    def items(self) -> List[Tuple[str, Any]]:
        return list(self.iter_items())

    def values(self) -> List[Any]:
        return list(self.iter_values())

    def __len__(self) -> int:
        with self._lock:
            cursor = self.conn.execute(f'SELECT COUNT(*) FROM "{self.table_name}"')
            return cursor.fetchone()[0]

    def __iter__(self) -> Iterator[str]:
        return self.iter_keys()

    def vacuum(self) -> None:
        """Compacta o banco SQLite."""
        self._require_writable()
        with self._lock:
            self.conn.execute("VACUUM")

    def clear(self) -> None:
        self._require_writable()
        with self._lock:
            with self.conn:
                self.conn.execute(f'DELETE FROM "{self.table_name}"')
            self.vacuum()

    def close(self) -> None:
        with self._lock:
            try:
                self.conn.commit()
            except Exception:
                pass
            try:
                self.conn.close()
            except Exception:
                pass

    def __del__(self) -> None:
        conn = getattr(self, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def __contains__(self, key: str) -> bool:
        with self._lock:
            cursor = self.conn.execute(
                f'SELECT 1 FROM "{self.table_name}" WHERE key = ?',
                (key,)
            )
            return cursor.fetchone() is not None

    def __getitem__(self, key: str) -> Any:
        with self._lock:
            cursor = self.conn.execute(
                f'SELECT value FROM "{self.table_name}" WHERE key = ?',
                (key,)
            )
            row = cursor.fetchone()
            if row is None:
                raise KeyError(key)
            return json.loads(row[0])

    def __setitem__(self, key: str, value: Any) -> None:
        self._require_writable()
        self.set(key, value)

    def backup_to(self, dest_path: str) -> None:
        """Create an atomic, streaming SQLite backup to dest_path without in-memory deserialization."""
        dest_abs = os.path.abspath(dest_path)
        src_abs = os.path.abspath(self.db_path)
        if dest_abs == src_abs:
            return
        os.makedirs(os.path.dirname(dest_abs), exist_ok=True)
        with self._lock:
            if not self.read_only:
                try:
                    self.conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
                except Exception:
                    pass
            dest_conn = sqlite3.connect(dest_path)
            try:
                self.conn.backup(dest_conn)
            finally:
                dest_conn.close()

    def restore_from(self, src_path: str) -> None:
        """Restore database contents from another SQLite database file using streaming backup."""
        self._require_writable()
        if not os.path.exists(src_path):
            return
        src_abs = os.path.abspath(src_path)
        dest_abs = os.path.abspath(self.db_path)
        if src_abs == dest_abs:
            return
        with self._lock:
            src_conn = sqlite3.connect(src_path)
            try:
                src_conn.backup(self.conn)
            finally:
                src_conn.close()

