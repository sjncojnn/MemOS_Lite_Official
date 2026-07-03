"""Ingestion pipeline: files on disk -> chunks -> tagged MemCube-lite units.

Deliberately thin: parsing/chunking is 100% reused from rag_baseline
(loaders.py, chunking.py); the only new logic here is rule-based
category tagging and wiring chunks through memory_api.add_memory, which
is where dedup/conflict detection actually happens.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Dict, List

import memory_api
from rag_baseline.chunking import chunk_text
from rag_baseline.loaders import iter_files, load_file

# Rule-based category tagging by filename keywords (Problem Statement §3:
# bao hiem, BHXH, vay tien, nap/chuyen tien lien ngan hang, cuoc vien thong,
# hoa don dien/nuoc, tai chinh, gioi thieu tong quan). Keyword matching is
# done on the diacritics-stripped, lowercased filename so it is robust to
# both "Bảo hiểm.docx" and "bao-hiem.docx" style naming.
_CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "bao_hiem": ["bao hiem", "baohiem"],
    "bhxh": ["bhxh", "bao hiem xa hoi"],
    "vay": ["vay tien", "vay von", "khoan vay", "tin dung"],
    "nap_chuyen_tien": ["nap tien", "chuyen tien", "lien ngan hang", "napchuyen"],
    "cuoc_vien_thong": ["cuoc vien thong", "vien thong", "data", "sim", "thue bao"],
    "hoa_don_dien_nuoc": ["hoa don", "dien nuoc", "tien dien", "tien nuoc"],
    "tai_chinh": ["tai chinh", "dau tu", "tiet kiem"],
    "tong_quan": ["tong quan", "gioi thieu", "huong dan chung"],
    "faq": ["faq", "hoi dap", "cau hoi"],
}


def _strip_diacritics(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(c for c in normalized if not unicodedata.combining(c))


def _normalize_for_matching(text: str) -> str:
    """Diacritics-stripped, lowercased, with separators collapsed to spaces.

    Filenames use '_'/'-' as word separators ("bao_hiem_suc_khoe.docx"),
    but the keyword table uses spaces ("bao hiem"); without this step
    every filename-based keyword match silently fails.
    """
    text = _strip_diacritics(text).lower()
    text = re.sub(r"[._\-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def infer_category(filename: str) -> List[str]:
    key = _normalize_for_matching(filename)
    tags = [cat for cat, keywords in _CATEGORY_KEYWORDS.items() if any(kw in key for kw in keywords)]
    return tags or ["khac"]


def ingest_directory(input_dir: str | Path, ttl_days: int | None = None) -> Dict:
    """Ingest every supported file under `input_dir`.

    Returns a report dict: per-outcome counts + a per-file breakdown,
    useful for showing a summary in the Streamlit sidebar after ingest.
    """
    files = list(iter_files(input_dir))
    report = {
        "files_scanned": len(files),
        "chunks_total": 0,
        "added": 0,
        "added_with_conflict": 0,
        "duplicate_exact": 0,
        "skipped_empty": 0,
        "errors": [],
        "per_file": [],
    }

    for path in files:
        try:
            loaded = load_file(path)
        except Exception as exc:
            report["errors"].append({"file": path.name, "error": str(exc)})
            continue

        category = infer_category(path.name)
        chunks = chunk_text(loaded["text"], source_file=loaded["source_file"], doc_id=loaded["doc_id"])
        file_summary = {"file": path.name, "chunks": len(chunks), "category": category}

        for chunk in chunks:
            result = memory_api.add_memory(
                chunk["content"],
                source_file=loaded["source_file"],
                doc_id=loaded["doc_id"],
                chunk_index=chunk["metadata"]["chunk_index"],
                category=category,
                ttl_days=ttl_days,
                origin="ingest",
            )
            report["chunks_total"] += 1
            report[result["status"]] = report.get(result["status"], 0) + 1

        report["per_file"].append(file_summary)

    return report


if __name__ == "__main__":
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else "data/corpus"
    result = ingest_directory(target)
    print(result)
