from __future__ import annotations

from typing import Dict, List, Optional

import chromadb
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

from rag_baseline.config import CHROMA_PATH, COLLECTION_NAME, HYBRID_SEARCH, RRF_K
from rag_baseline.embeddings import embed_texts


def get_collection(reset: bool = False):
    client = chromadb.PersistentClient(
        path=CHROMA_PATH,
        settings=Settings(anonymized_telemetry=False),
    )
    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def add_chunks(chunks: List[Dict], batch_size: int = 64):
    """Baseline bulk insert: embeds + upserts, no dedup, no metadata store.

    Kept for parity with the original baseline. The memory layer
    (memory_api.add_memory) does its own insert with dedup + SQLite
    bookkeeping instead of calling this.
    """
    col = get_collection(reset=False)
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        docs = [c["content"] for c in batch]
        ids = [c["id"] for c in batch]
        metadatas = [c["metadata"] for c in batch]
        embeddings = embed_texts(docs)
        col.upsert(ids=ids, documents=docs, embeddings=embeddings, metadatas=metadatas)
    invalidate_bm25_cache()


# ---------------------------------------------------------------------------
# BM25 keyword index
#
# Kept deliberately simple: no separate keyword store, no persistence file.
# We just pull all "active" documents from Chroma and build an in-memory
# BM25 index, cached and rebuilt only when the collection size changes.
# This is fine for a local baseline (thousands of chunks); if the corpus
# grows much larger, swap this for a real inverted-index library.
# ---------------------------------------------------------------------------

_bm25_cache: Dict = {"count": None, "bm25": None, "ids": None, "docs": None, "metas": None}


def invalidate_bm25_cache() -> None:
    """Force the BM25 index to rebuild on next search.

    Call this after any write that changes chunk content or the
    active/non-active status of chunks (add, update, expire, archive) —
    the count-based cache check alone won't catch status flips that
    don't change the total row count.
    """
    _bm25_cache["count"] = None


def _tokenize(text: str) -> List[str]:
    return text.lower().split()


def _get_bm25_index(col):
    count = col.count()
    if _bm25_cache["bm25"] is not None and _bm25_cache["count"] == count:
        return _bm25_cache["bm25"], _bm25_cache["ids"], _bm25_cache["docs"], _bm25_cache["metas"]

    data = col.get(where={"status": "active"}, include=["documents", "metadatas"])
    ids = data["ids"]
    docs = data["documents"]
    metas = data["metadatas"]
    tokenized = [_tokenize(d) for d in docs]
    bm25 = BM25Okapi(tokenized) if tokenized else None

    _bm25_cache.update({"count": count, "bm25": bm25, "ids": ids, "docs": docs, "metas": metas})
    return bm25, ids, docs, metas


def vector_search(query: str, top_k: int = 5, where: Optional[Dict] = None) -> List[Dict]:
    col = get_collection(reset=False)
    if col.count() == 0:
        return []
    query_embedding = embed_texts([query])[0]
    result = col.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, col.count()),
        where=where or {"status": "active"},
        include=["documents", "metadatas", "distances"],
    )

    hits = []
    for doc, meta, dist, id_ in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
        result["ids"][0],
    ):
        hits.append({"id": id_, "content": doc, "metadata": meta, "distance": dist})
    return hits


def bm25_search(query: str, top_k: int = 5) -> List[Dict]:
    col = get_collection(reset=False)
    if col.count() == 0:
        return []
    bm25, ids, docs, metas = _get_bm25_index(col)
    if bm25 is None:
        return []

    scores = bm25.get_scores(_tokenize(query))
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    hits = []
    for idx in ranked:
        hits.append(
            {
                "id": ids[idx],
                "content": docs[idx],
                "metadata": metas[idx],
                "score_bm25": float(scores[idx]),
            }
        )
    return hits


def _reciprocal_rank_fusion(rank_lists: List[List[str]], k: int = RRF_K) -> Dict[str, float]:
    """Standard RRF: score(d) = sum over lists of 1 / (k + rank_in_list + 1)."""
    scores: Dict[str, float] = {}
    for ranks in rank_lists:
        for rank, doc_id in enumerate(ranks):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return scores


def search(
    query: str,
    top_k: int = 5,
    where: Optional[Dict] = None,
    hybrid: Optional[bool] = None,
) -> List[Dict]:
    """Baseline retrieval entrypoint.

    - hybrid=False (or HYBRID_SEARCH=false): pure vector search, unchanged behavior.
    - hybrid=True (default): vector + BM25 candidates fused with RRF, a simple,
      rule-based re-ranking that doesn't require training or an extra model.
    """
    use_hybrid = HYBRID_SEARCH if hybrid is None else hybrid

    candidate_k = max(top_k * 4, 20) if use_hybrid else top_k
    vector_hits = vector_search(query, top_k=candidate_k, where=where)

    if not use_hybrid:
        return vector_hits[:top_k]

    bm25_hits = bm25_search(query, top_k=candidate_k)

    by_id: Dict[str, Dict] = {h["id"]: h for h in vector_hits}
    for h in bm25_hits:
        if h["id"] in by_id:
            by_id[h["id"]]["score_bm25"] = h.get("score_bm25")
        else:
            by_id[h["id"]] = h

    vector_ranks = [h["id"] for h in vector_hits]
    bm25_ranks = [h["id"] for h in bm25_hits]
    fused_scores = _reciprocal_rank_fusion([vector_ranks, bm25_ranks])

    for doc_id, hit in by_id.items():
        hit["score_rrf"] = fused_scores.get(doc_id, 0.0)

    ranked_hits = sorted(by_id.values(), key=lambda h: h["score_rrf"], reverse=True)
    return ranked_hits[:top_k]
