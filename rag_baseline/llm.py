from __future__ import annotations

from typing import Dict, List

import requests

from rag_baseline.config import OLLAMA_BASE_URL, OLLAMA_MODEL


SYSTEM_PROMPT = """Bạn là trợ lý hỏi đáp nghiệp vụ.
Chỉ trả lời dựa trên NGỮ CẢNH được cung cấp.
Nếu ngữ cảnh không đủ, hãy nói rõ: "Tôi chưa tìm thấy thông tin đủ chắc trong tài liệu.".
Không bịa quy trình, phí, điều kiện, thời hạn, hoặc chính sách.
Luôn nêu nguồn ở cuối câu trả lời theo dạng: Nguồn: <tên file>.
"""


def build_prompt(question: str, contexts: List[Dict]) -> str:
    context_blocks = []
    for i, hit in enumerate(contexts, start=1):
        source = hit["metadata"].get("source_file", "unknown")
        content = hit["content"]
        context_blocks.append(f"[Context {i}]\nNguồn: {source}\n{content}")

    joined_context = "\n\n".join(context_blocks) if context_blocks else "(không có ngữ cảnh liên quan)"
    return f"""{SYSTEM_PROMPT}

NGỮ CẢNH:
{joined_context}

CÂU HỎI:
{question}

TRẢ LỜI BẰNG TIẾNG VIỆT:
"""


def generate_answer(question: str, contexts: List[Dict]) -> str:
    prompt = build_prompt(question, contexts)
    url = f"{OLLAMA_BASE_URL}/api/generate"
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1, "top_p": 0.9},
    }
    try:
        response = requests.post(url, json=payload, timeout=180)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            "Khong goi duoc Ollama. Hay mo Ollama app hoac chay `ollama serve`, "
            f"va kiem tra model `{OLLAMA_MODEL}` da duoc pull chua. Loi: {exc}"
        ) from exc

    data = response.json()
    return data.get("response", "").strip()
