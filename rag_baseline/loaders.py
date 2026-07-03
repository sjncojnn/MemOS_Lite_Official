from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd
from docx import Document
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".docx", ".xlsx", ".xls", ".csv", ".txt", ".md", ".pdf"}


def stable_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:24]


def content_hash(text: str) -> str:
    """Hash of the full, normalized content — used for exact-duplicate detection.

    Distinct from `stable_id`, which is a chunk *identity* (source + index +
    a content prefix) and is used as the Chroma document id.
    """
    normalized = " ".join(text.split()).strip().lower()
    return hashlib.sha256(normalized.encode("utf-8", errors="ignore")).hexdigest()


def normalize_text(text: str) -> str:
    lines = [line.strip() for line in text.replace("\r", "\n").split("\n")]
    lines = [line for line in lines if line]
    return "\n".join(lines)


def load_docx(path: Path) -> str:
    doc = Document(str(path))
    parts: List[str] = []

    for para in doc.paragraphs:
        txt = para.text.strip()
        if txt:
            parts.append(txt)

    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            row_text = " | ".join([c for c in cells if c])
            if row_text:
                parts.append(row_text)

    return normalize_text("\n".join(parts))


def load_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    parts = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            parts.append(f"[Page {i+1}]\n{text}")
    return normalize_text("\n".join(parts))


def load_excel(path: Path) -> str:
    xls = pd.ExcelFile(path)
    parts: List[str] = []
    for sheet in xls.sheet_names:
        df = pd.read_excel(path, sheet_name=sheet).fillna("")
        parts.append(f"# Sheet: {sheet}")
        for idx, row in df.iterrows():
            kvs = []
            for col in df.columns:
                val = str(row[col]).strip()
                if val:
                    kvs.append(f"{col}: {val}")
            if kvs:
                parts.append("; ".join(kvs))
    return normalize_text("\n".join(parts))


def load_csv(path: Path) -> str:
    df = pd.read_csv(path).fillna("")
    parts = []
    for _, row in df.iterrows():
        kvs = []
        for col in df.columns:
            val = str(row[col]).strip()
            if val:
                kvs.append(f"{col}: {val}")
        if kvs:
            parts.append("; ".join(kvs))
    return normalize_text("\n".join(parts))


def load_text(path: Path) -> str:
    return normalize_text(path.read_text(encoding="utf-8", errors="ignore"))


def load_file(path: Path) -> Dict[str, str]:
    suffix = path.suffix.lower()
    if suffix == ".docx":
        text = load_docx(path)
    elif suffix == ".pdf":
        text = load_pdf(path)
    elif suffix in {".xlsx", ".xls"}:
        text = load_excel(path)
    elif suffix == ".csv":
        text = load_csv(path)
    elif suffix in {".txt", ".md"}:
        text = load_text(path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    return {
        "text": text,
        "source_file": path.name,
        "source_path": str(path),
        "doc_id": stable_id(str(path.resolve()) + text[:1000]),
    }


def iter_files(input_dir: str | Path) -> Iterable[Path]:
    root = Path(input_dir)
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield path
