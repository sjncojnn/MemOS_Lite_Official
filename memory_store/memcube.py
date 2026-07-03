from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

# Lifecycle states — intentionally just 3, per Problem Statement §4
# ("trang thai don gian: kich hoat/luu tru nguoi + het han TTL").
STATUS_ACTIVE = "active"
STATUS_COLD_ARCHIVED = "cold_archived"
STATUS_EXPIRED = "expired"
VALID_STATUSES = {STATUS_ACTIVE, STATUS_COLD_ARCHIVED, STATUS_EXPIRED}

# Usage tier — separate axis from `status`. `status` governs retrieval
# eligibility (does this memcube exist and get searched at all); `tier`
# is a performance hint (is this memcube worth caching/pinning).
TIER_HOT = "hot"
TIER_NORMAL = "normal"
TIER_COLD = "cold"
VALID_TIERS = {TIER_HOT, TIER_NORMAL, TIER_COLD}


@dataclass
class MemCube:
    """A unit of plaintext memory with minimal governance metadata.

    `id` matches the corresponding Chroma document id, so the vector
    store and the SQLite metadata store always stay 1:1 joinable.
    """

    id: str
    content: str
    source_file: str
    doc_id: str
    chunk_index: int
    content_hash: str
    category: List[str] = field(default_factory=list)
    version: int = 1
    status: str = STATUS_ACTIVE
    tier: str = TIER_NORMAL
    created_at: str = ""
    last_used_at: Optional[str] = None
    usage_count: int = 0
    ttl_days: Optional[int] = None
    expires_at: Optional[str] = None
    origin: str = "ingest"

    def to_row(self) -> Dict[str, Any]:
        d = asdict(self)
        d["category"] = ",".join(self.category) if self.category else ""
        return d

    @staticmethod
    def from_row(row: Dict[str, Any]) -> "MemCube":
        row = dict(row)
        cat = row.get("category") or ""
        row["category"] = [c for c in cat.split(",") if c]
        return MemCube(**row)

    def chroma_metadata(self) -> Dict[str, Any]:
        """Flat scalar-only metadata mirrored into Chroma for `where` filtering.

        Chroma metadata values must be str/int/float/bool — no lists —
        so category is joined into a comma string here too.
        """
        return {
            "source_file": self.source_file,
            "doc_id": self.doc_id,
            "chunk_index": self.chunk_index,
            "status": self.status,
            "tier": self.tier,
            "category": ",".join(self.category) if self.category else "",
            "version": self.version,
            "memory_type": "plaintext",
        }
