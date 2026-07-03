"""Two QA pipelines sharing the exact same underlying Chroma collection,
so the Streamlit demo can compare them fairly:

  answer_baseline()   -- plain rag_baseline.store.search, no memory layer,
                          no usage tracking, no cache. This is "RAG thong
                          thuong" from the Problem Statement's own baseline.

  answer_memos_lite()  -- goes through memory_api (usage tracking feeds
                          hot/cold tiering) + an answer cache + hot-first
                          prompt ordering.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional

import cache
import memory_api
from rag_baseline import llm
from rag_baseline import store as vector_store
from rag_baseline.logging_utils import log_interaction

_TIER_PRIORITY = {"hot": 0, "normal": 1, "cold": 2}


def _generate_safe(question: str, hits: List[Dict]) -> Dict:
    try:
        answer = llm.generate_answer(question, hits)
        return {"answer": answer, "error": None}
    except RuntimeError as exc:
        return {"answer": None, "error": str(exc)}


def answer_baseline(question: str, top_k: int = 5, hybrid: Optional[bool] = None) -> Dict:
    t0 = time.perf_counter()
    hits = vector_store.search(question, top_k=top_k, where={"status": "active"}, hybrid=hybrid)
    gen = _generate_safe(question, hits)
    elapsed = time.perf_counter() - t0

    log_interaction(
        question, gen["answer"] or "", hits, elapsed, top_k, hybrid=hybrid,
        mode="baseline", cache_hit=False,
    )
    return {
        "mode": "baseline",
        "answer": gen["answer"],
        "error": gen["error"],
        "hits": hits,
        "elapsed": elapsed,
        "cache_hit": False,
    }


def answer_memos_lite(
    question: str,
    top_k: int = 5,
    hybrid: Optional[bool] = None,
    use_cache: bool = True,
) -> Dict:
    t0 = time.perf_counter()

    if use_cache:
        cached = cache.get(question)
        if cached is not None:
            elapsed = time.perf_counter() - t0
            log_interaction(
                question, cached["answer"] or "", cached["hits"], elapsed, top_k,
                hybrid=hybrid, mode="memos_lite", cache_hit=True,
            )
            return {
                "mode": "memos_lite",
                "answer": cached["answer"],
                "error": None,
                "hits": cached["hits"],
                "elapsed": elapsed,
                "cache_hit": True,
            }

    hits = memory_api.search_memory(question, top_k=top_k, hybrid=hybrid, track_usage=True)

    # Hot-first ordering: keeps stable, frequently-reused knowledge as a
    # consistent prompt prefix. This is the practical stand-in for
    # "activation memory reuse" described in cache.py — it gives the
    # underlying inference engine's own prefix caching a chance to help,
    # without needing to touch model internals.
    hits = sorted(hits, key=lambda h: _TIER_PRIORITY.get(h.get("memcube", {}).get("tier", "normal"), 1))

    gen = _generate_safe(question, hits)
    elapsed = time.perf_counter() - t0

    if use_cache and gen["answer"]:
        cache.put(question, gen["answer"], hits)

    log_interaction(
        question, gen["answer"] or "", hits, elapsed, top_k, hybrid=hybrid,
        mode="memos_lite", cache_hit=False,
    )
    return {
        "mode": "memos_lite",
        "answer": gen["answer"],
        "error": gen["error"],
        "hits": hits,
        "elapsed": elapsed,
        "cache_hit": False,
    }
