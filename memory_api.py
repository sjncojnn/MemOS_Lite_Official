"""Unified Memory API — the single entry point for all memory operations.

This is the deliberately-small stand-in for MemOS's "Memory API" in the
Interface Layer (Provenance API / Update API / LogQuery API). Everything
that touches memory — ingestion, the orchestrator, the Streamlit UI, the
scheduler — goes through these functions instead of poking Chroma or
SQLite directly, so there is exactly one place that keeps the vector
store and the metadata store consistent with each other.

Functions:
    add_memory        -- insert one memory unit, with exact + near-duplicate detection
    search_memory      -- hybrid retrieval + usage tracking (drives hot/cold tiering)
    update_memory       -- mutate content / category / status / TTL (version-aware)
    get_memory / list_memories / stats -- read-only access
    expire_check         -- TTL sweep (Generated/Activated -> Expired)
    run_hot_cold_tiering  -- usage-based tier + lifecycle demotion (Activated -> Archived)
"""
from __future__ import annotations

import datetime as dt
from typing import Dict, List, Optional

from rag_baseline import store as vector_store
from rag_baseline.config import (
    COLD_AFTER_DAYS,
    DEFAULT_TTL_DAYS,
    HOT_RECENCY_DAYS,
    HOT_USAGE_THRESHOLD,
    NEAR_DUP_DISTANCE,
)
from rag_baseline.embeddings import embed_one
from rag_baseline.loaders import content_hash as compute_content_hash
from rag_baseline.loaders import stable_id

from memory_store import db
from memory_store.memcube import (
    STATUS_ACTIVE,
    STATUS_COLD_ARCHIVED,
    STATUS_EXPIRED,
    TIER_COLD,
    TIER_HOT,
    TIER_NORMAL,
    VALID_STATUSES,
    MemCube,
)

db.init_db()


def _now_iso() -> str:
    return dt.datetime.utcnow().isoformat()


def _parse_iso(s: Optional[str]) -> Optional[dt.datetime]:
    if not s:
        return None
    try:
        return dt.datetime.fromisoformat(s)
    except ValueError:
        return None


def _sync_chroma(mc: MemCube) -> None:
    """Push status/tier/category/version changes into Chroma metadata.

    Retrieval (rag_baseline.store) filters on `status` living inside
    Chroma metadata, so any lifecycle change must be mirrored here or
    the vector index and the metadata store silently drift apart.
    """
    col = vector_store.get_collection()
    col.update(ids=[mc.id], metadatas=[mc.chroma_metadata()])
    vector_store.invalidate_bm25_cache()


# ---------------------------------------------------------------------------
# Create
# ---------------------------------------------------------------------------

def add_memory(
    content: str,
    *,
    source_file: str,
    doc_id: str,
    chunk_index: int = 0,
    category: Optional[List[str]] = None,
    ttl_days: Optional[int] = DEFAULT_TTL_DAYS,
    origin: str = "ingest",
) -> Dict:
    """Insert one memory unit (a MemCube-lite).

    Returns a dict with `status` describing what happened:
      - "added"           : inserted normally
      - "duplicate_exact"  : identical content already exists (skipped, id of the
                              existing memcube returned instead)
      - "added_with_conflict": inserted, but flagged as near-duplicate of an
                                existing memcube (logged to the conflicts table
                                for human review — not auto-merged/auto-dropped)
    """
    content = content.strip()
    if not content:
        return {"status": "skipped_empty", "id": None}

    chash = compute_content_hash(content)

    existing = db.get_by_content_hash(chash)
    if existing:
        return {"status": "duplicate_exact", "id": existing.id}

    embedding = embed_one(content)

    col = vector_store.get_collection()
    result_status = "added"
    conflict_of = None
    if col.count() > 0:
        neighbor = col.query(
            query_embeddings=[embedding],
            n_results=1,
            include=["distances", "metadatas"],
        )
        if neighbor["ids"] and neighbor["ids"][0]:
            dist = neighbor["distances"][0][0]
            if dist <= NEAR_DUP_DISTANCE:
                result_status = "added_with_conflict"
                conflict_of = neighbor["ids"][0][0]

    memcube_id = stable_id(f"{doc_id}:{chunk_index}:{content[:200]}")
    now = _now_iso()
    expires_at = None
    if ttl_days:
        expires_at = (dt.datetime.utcnow() + dt.timedelta(days=ttl_days)).isoformat()

    mc = MemCube(
        id=memcube_id,
        content=content,
        source_file=source_file,
        doc_id=doc_id,
        chunk_index=chunk_index,
        content_hash=chash,
        category=category or [],
        version=1,
        status=STATUS_ACTIVE,
        tier=TIER_NORMAL,
        created_at=now,
        last_used_at=None,
        usage_count=0,
        ttl_days=ttl_days,
        expires_at=expires_at,
        origin=origin,
    )

    col.upsert(
        ids=[mc.id],
        documents=[mc.content],
        embeddings=[embedding],
        metadatas=[mc.chroma_metadata()],
    )
    db.insert_memcube(mc)
    vector_store.invalidate_bm25_cache()

    if conflict_of:
        db.record_conflict(mc.id, conflict_of, dist, now, note="near-duplicate on ingest")

    return {"status": result_status, "id": mc.id, "conflict_with": conflict_of}


# ---------------------------------------------------------------------------
# Read / search
# ---------------------------------------------------------------------------

def search_memory(
    query: str,
    top_k: int = 5,
    category: Optional[str] = None,
    hybrid: Optional[bool] = None,
    track_usage: bool = True,
) -> List[Dict]:
    """Hybrid retrieval over active memory, enriched with MemCube metadata.

    When track_usage=True (default), every returned hit's usage_count and
    last_used_at are bumped — this is what feeds the hot/cold scheduler.
    Set track_usage=False for read-only inspection (e.g. the "baseline"
    comparison mode in the demo, or admin browsing) that shouldn't affect
    tiering decisions.
    """
    # Chroma `where` only supports exact-match filters, and category is
    # stored as a comma-joined string, so category filtering is done as a
    # second pass after retrieval instead of inside the Chroma query.
    where: Dict = {"status": STATUS_ACTIVE}
    hits = vector_store.search(query, top_k=top_k * 3 if category else top_k, where=where, hybrid=hybrid)

    if category:
        hits = [h for h in hits if category in (h["metadata"].get("category") or "").split(",")]
        hits = hits[:top_k]

    now = _now_iso()
    for h in hits:
        mc = db.get_by_id(h["id"])
        if mc is None:
            continue
        h["memcube"] = mc.to_row()
        if track_usage:
            db.bump_usage(mc.id, now)
            h["memcube"]["usage_count"] += 1
            h["memcube"]["last_used_at"] = now

    return hits


def get_memory(memcube_id: str) -> Optional[Dict]:
    mc = db.get_by_id(memcube_id)
    return mc.to_row() if mc else None


def list_memories(
    status: Optional[str] = None,
    category: Optional[str] = None,
    tier: Optional[str] = None,
    source_file: Optional[str] = None,
    limit: int = 500,
) -> List[Dict]:
    return [mc.to_row() for mc in db.list_memcubes(status, category, tier, source_file, limit)]


def stats() -> Dict:
    return db.stats()


def list_conflicts(limit: int = 100) -> List[Dict]:
    return db.list_conflicts(limit)


# ---------------------------------------------------------------------------
# Update
# ---------------------------------------------------------------------------

def update_memory(
    memcube_id: str,
    *,
    content: Optional[str] = None,
    category: Optional[List[str]] = None,
    status: Optional[str] = None,
    ttl_days: Optional[int] = None,
) -> Dict:
    mc = db.get_by_id(memcube_id)
    if mc is None:
        raise KeyError(f"Không tìm thấy MemCube: {memcube_id}")

    fields: Dict = {}

    if content is not None and content.strip() and content.strip() != mc.content:
        new_content = content.strip()
        mc.content = new_content
        mc.content_hash = compute_content_hash(new_content)
        mc.version += 1
        fields.update(content=mc.content, content_hash=mc.content_hash, version=mc.version)

        embedding = embed_one(new_content)
        col = vector_store.get_collection()
        col.update(ids=[mc.id], documents=[new_content], embeddings=[embedding])

    if category is not None:
        mc.category = category
        fields["category"] = ",".join(category)

    if status is not None:
        if status not in VALID_STATUSES:
            raise ValueError(f"status không hợp lệ: {status}")
        mc.status = status
        fields["status"] = status

    if ttl_days is not None:
        mc.ttl_days = ttl_days if ttl_days > 0 else None
        mc.expires_at = (
            (dt.datetime.utcnow() + dt.timedelta(days=ttl_days)).isoformat() if ttl_days > 0 else None
        )
        fields["ttl_days"] = mc.ttl_days
        fields["expires_at"] = mc.expires_at

    if fields:
        db.update_fields(memcube_id, **fields)
        _sync_chroma(mc)

    return mc.to_row()


# ---------------------------------------------------------------------------
# Lifecycle: TTL expiry + hot/cold tiering
# (also exposed via scheduler.py, which just calls these on a timer/button)
# ---------------------------------------------------------------------------

def expire_check() -> List[str]:
    """Move any memcube past its TTL into the `expired` state."""
    candidates = db.list_expired_candidates(_now_iso())
    expired_ids = []
    for mc in candidates:
        mc.status = STATUS_EXPIRED
        db.update_fields(mc.id, status=STATUS_EXPIRED)
        _sync_chroma(mc)
        expired_ids.append(mc.id)
    return expired_ids


def run_hot_cold_tiering(
    hot_usage_threshold: int = HOT_USAGE_THRESHOLD,
    hot_recency_days: int = HOT_RECENCY_DAYS,
    cold_after_days: int = COLD_AFTER_DAYS,
) -> Dict:
    """Rule-based (no ML) hot/cold pass over active memory.

    - usage_count >= threshold AND used within `hot_recency_days` -> tier=hot
    - unused for more than `cold_after_days` AND usage_count below threshold
      -> status demoted to cold_archived (drops out of default active search),
      tier set to cold
    - everything else -> tier=normal
    """
    now = dt.datetime.utcnow()
    active = db.list_all_for_scheduling(status=STATUS_ACTIVE)

    promoted_hot, archived_cold, unchanged = 0, 0, 0

    for mc in active:
        reference = _parse_iso(mc.last_used_at) or _parse_iso(mc.created_at) or now
        age_days = (now - reference).days
        is_hot = mc.usage_count >= hot_usage_threshold and age_days <= hot_recency_days

        new_status = mc.status
        if age_days > cold_after_days and mc.usage_count < hot_usage_threshold:
            new_status = STATUS_COLD_ARCHIVED
            new_tier = TIER_COLD
        elif is_hot:
            new_tier = TIER_HOT
        else:
            new_tier = TIER_NORMAL

        if new_status != mc.status or new_tier != mc.tier:
            mc.status = new_status
            mc.tier = new_tier
            db.update_fields(mc.id, status=new_status, tier=new_tier)
            _sync_chroma(mc)
            if new_status == STATUS_COLD_ARCHIVED:
                archived_cold += 1
            elif new_tier == TIER_HOT:
                promoted_hot += 1
        else:
            unchanged += 1

    return {
        "checked": len(active),
        "promoted_hot": promoted_hot,
        "archived_cold": archived_cold,
        "unchanged": unchanged,
    }
