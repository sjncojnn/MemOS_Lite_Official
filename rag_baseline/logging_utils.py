from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional

from rag_baseline.config import HYBRID_SEARCH, LOG_PATH


def log_interaction(
    question: str,
    answer: str,
    hits: List[Dict],
    elapsed: float,
    top_k: int,
    hybrid: Optional[bool] = None,
    mode: Optional[str] = None,
    cache_hit: Optional[bool] = None,
) -> None:
    """Append one JSON line describing a single question/answer round.

    This is the trace used to compare baseline RAG vs Memory-OS-lite:
    what was asked, what was retrieved, what was answered, how long it
    took, which retrieval config produced it, and (new) which mode ran
    it and whether it was served from the answer cache.
    """
    record = {
        "timestamp": time.time(),
        "question": question,
        "answer": answer,
        "latency_sec": round(elapsed, 3),
        "mode": mode,
        "cache_hit": cache_hit,
        "retrieval_config": {
            "top_k": top_k,
            "hybrid": HYBRID_SEARCH if hybrid is None else hybrid,
        },
        "retrieved": [
            {
                "chunk_id": h.get("id"),
                "source_file": h.get("metadata", {}).get("source_file"),
                "distance": h.get("distance"),
                "score_bm25": h.get("score_bm25"),
                "score_rrf": h.get("score_rrf"),
            }
            for h in hits
        ],
    }

    path = Path(LOG_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
