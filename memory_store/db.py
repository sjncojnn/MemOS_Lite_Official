from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from rag_baseline.config import SQLITE_PATH
from memory_store.memcube import MemCube

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memcubes (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    source_file TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    category TEXT DEFAULT '',
    version INTEGER DEFAULT 1,
    status TEXT DEFAULT 'active',
    tier TEXT DEFAULT 'normal',
    created_at TEXT NOT NULL,
    last_used_at TEXT,
    usage_count INTEGER DEFAULT 0,
    ttl_days INTEGER,
    expires_at TEXT,
    origin TEXT DEFAULT 'ingest'
);
CREATE INDEX IF NOT EXISTS idx_memcubes_status ON memcubes(status);
CREATE INDEX IF NOT EXISTS idx_memcubes_content_hash ON memcubes(content_hash);
CREATE INDEX IF NOT EXISTS idx_memcubes_source_file ON memcubes(source_file);

CREATE TABLE IF NOT EXISTS conflicts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    new_memcube_id TEXT,
    existing_memcube_id TEXT,
    distance REAL,
    detected_at TEXT NOT NULL,
    note TEXT
);
"""

_COLUMNS = [
    "id", "content", "source_file", "doc_id", "chunk_index", "content_hash",
    "category", "version", "status", "tier", "created_at", "last_used_at",
    "usage_count", "ttl_days", "expires_at", "origin",
]


def _ensure_parent_dir(path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


@contextmanager
def get_conn():
    _ensure_parent_dir(SQLITE_PATH)
    conn = sqlite3.connect(SQLITE_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(_SCHEMA)


def insert_memcube(mc: MemCube) -> None:
    row = mc.to_row()
    placeholders = ", ".join(f":{c}" for c in _COLUMNS)
    cols = ", ".join(_COLUMNS)
    with get_conn() as conn:
        conn.execute(
            f"INSERT INTO memcubes ({cols}) VALUES ({placeholders})",
            {c: row[c] for c in _COLUMNS},
        )


def get_by_id(memcube_id: str) -> Optional[MemCube]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM memcubes WHERE id = ?", (memcube_id,)).fetchone()
        return MemCube.from_row(dict(row)) if row else None


def get_by_content_hash(content_hash: str, status_not_in: Iterable[str] = ("expired",)) -> Optional[MemCube]:
    with get_conn() as conn:
        placeholders = ",".join("?" for _ in status_not_in)
        query = f"SELECT * FROM memcubes WHERE content_hash = ? AND status NOT IN ({placeholders}) LIMIT 1"
        row = conn.execute(query, (content_hash, *status_not_in)).fetchone()
        return MemCube.from_row(dict(row)) if row else None


def update_fields(memcube_id: str, **fields) -> None:
    if not fields:
        return
    set_clause = ", ".join(f"{k} = :{k}" for k in fields)
    params = dict(fields)
    params["id"] = memcube_id
    with get_conn() as conn:
        conn.execute(f"UPDATE memcubes SET {set_clause} WHERE id = :id", params)


def bump_usage(memcube_id: str, used_at: str) -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE memcubes SET usage_count = usage_count + 1, last_used_at = ? WHERE id = ?",
            (used_at, memcube_id),
        )


def list_memcubes(
    status: Optional[str] = None,
    category: Optional[str] = None,
    tier: Optional[str] = None,
    source_file: Optional[str] = None,
    limit: int = 500,
) -> List[MemCube]:
    clauses, params = [], []
    if status:
        clauses.append("status = ?")
        params.append(status)
    if tier:
        clauses.append("tier = ?")
        params.append(tier)
    if source_file:
        clauses.append("source_file = ?")
        params.append(source_file)
    if category:
        clauses.append("(',' || category || ',') LIKE ?")
        params.append(f"%,{category},%")

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"SELECT * FROM memcubes {where} ORDER BY created_at DESC LIMIT ?"
    params.append(limit)

    with get_conn() as conn:
        rows = conn.execute(query, params).fetchall()
        return [MemCube.from_row(dict(r)) for r in rows]


def list_all_for_scheduling(status: str = "active") -> List[MemCube]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM memcubes WHERE status = ?", (status,)).fetchall()
        return [MemCube.from_row(dict(r)) for r in rows]


def list_expired_candidates(now_iso: str) -> List[MemCube]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM memcubes WHERE expires_at IS NOT NULL AND expires_at <= ? "
            "AND status != 'expired'",
            (now_iso,),
        ).fetchall()
        return [MemCube.from_row(dict(r)) for r in rows]


def stats() -> Dict:
    with get_conn() as conn:
        total = conn.execute("SELECT COUNT(*) AS c FROM memcubes").fetchone()["c"]
        by_status = {
            r["status"]: r["c"]
            for r in conn.execute("SELECT status, COUNT(*) AS c FROM memcubes GROUP BY status")
        }
        by_tier = {
            r["tier"]: r["c"]
            for r in conn.execute("SELECT tier, COUNT(*) AS c FROM memcubes GROUP BY tier")
        }
        by_category = {}
        for r in conn.execute("SELECT category FROM memcubes WHERE status = 'active'"):
            for cat in (r["category"] or "").split(","):
                if cat:
                    by_category[cat] = by_category.get(cat, 0) + 1
    return {"total": total, "by_status": by_status, "by_tier": by_tier, "by_category": by_category}


def record_conflict(new_id: str, existing_id: str, distance: float, detected_at: str, note: str = "") -> None:
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO conflicts (new_memcube_id, existing_memcube_id, distance, detected_at, note) "
            "VALUES (?, ?, ?, ?, ?)",
            (new_id, existing_id, distance, detected_at, note),
        )


def list_conflicts(limit: int = 100) -> List[Dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM conflicts ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]
