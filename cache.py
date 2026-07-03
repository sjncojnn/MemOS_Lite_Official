"""A tiny answer cache — the practical, honest substitute for MemOS's
"Activation Memory" in this project.

Why not real KV-cache/activation memory: that requires hooking into the
model's self-attention internals during decoding, which isn't available
when the LLM is served behind a plain HTTP API (Ollama's /api/generate
here). Two things are actually achievable locally and still address the
same goal ("giam do tre khi tai su dung tri thuc on dinh"):

  1. This answer-cache: exact-question -> answer, skips the LLM call
     entirely for repeated/high-frequency questions.
  2. Keeping "hot" memcubes first and in a stable order in the prompt
     (see orchestrator.py) so the underlying inference engine's own
     prefix/prompt caching (llama.cpp/Ollama do this automatically for
     a repeated prompt prefix) has a chance to kick in even on cache
     misses. This is how production LLM serving actually reuses KV
     state across calls — it's the real mechanism, just triggered
     indirectly instead of hand-rolled.
"""
from __future__ import annotations

import re
import time
from collections import OrderedDict
from typing import Dict, Optional

from rag_baseline.config import CACHE_MAX_ITEMS, CACHE_TTL_SECONDS

_cache: "OrderedDict[str, Dict]" = OrderedDict()


def _normalize(question: str) -> str:
    q = question.strip().lower()
    q = re.sub(r"\s+", " ", q)
    q = re.sub(r"[?.!,;:]+$", "", q)
    return q


def get(question: str) -> Optional[Dict]:
    key = _normalize(question)
    entry = _cache.get(key)
    if entry is None:
        return None
    if time.time() - entry["ts"] > CACHE_TTL_SECONDS:
        _cache.pop(key, None)
        return None
    _cache.move_to_end(key)
    return entry


def put(question: str, answer: str, hits: list) -> None:
    key = _normalize(question)
    _cache[key] = {"answer": answer, "hits": hits, "ts": time.time()}
    _cache.move_to_end(key)
    while len(_cache) > CACHE_MAX_ITEMS:
        _cache.popitem(last=False)


def clear() -> None:
    _cache.clear()


def size() -> int:
    return len(_cache)
