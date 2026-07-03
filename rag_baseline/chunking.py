from __future__ import annotations

from typing import Dict, List

from rag_baseline.loaders import stable_id


def chunk_text(
    text: str,
    *,
    source_file: str,
    doc_id: str,
    chunk_size: int = 900,
    overlap: int = 150,
) -> List[Dict]:
    """Character-based chunking. Simple and robust for a baseline.

    For production, replace with token-based or heading-aware chunking.
    """
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    n = len(text)
    chunk_index = 0

    while start < n:
        end = min(start + chunk_size, n)
        raw = text[start:end]

        # Prefer ending at a newline or sentence boundary when possible.
        if end < n:
            cut_candidates = [raw.rfind("\n"), raw.rfind(". "), raw.rfind("? "), raw.rfind("! ")]
            cut = max(cut_candidates)
            if cut > chunk_size * 0.55:
                end = start + cut + 1
                raw = text[start:end]

        content = raw.strip()
        if content:
            chunk_id = stable_id(f"{doc_id}:{chunk_index}:{content[:200]}")
            chunks.append(
                {
                    "id": chunk_id,
                    "content": content,
                    "metadata": {
                        "source_file": source_file,
                        "doc_id": doc_id,
                        "chunk_index": chunk_index,
                        "status": "active",
                        "memory_type": "plaintext",
                    },
                }
            )
            chunk_index += 1

        if end >= n:
            break
        start = max(0, end - overlap)

    return chunks
