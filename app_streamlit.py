from __future__ import annotations

import pandas as pd
import streamlit as st

import cache
import ingestion
import memory_api
import scheduler
from rag_baseline.config import CHROMA_PATH, OLLAMA_MODEL, SQLITE_PATH

st.set_page_config(page_title="Memory-OS-lite — Demo kênh bán", layout="wide")

if "history" not in st.session_state:
    st.session_state.history = []

# ---------------------------------------------------------------------------
# Sidebar: ingestion, memory browser, lifecycle scheduler
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Quản trị bộ nhớ")

    st.caption(f"Chroma: `{CHROMA_PATH}`  \nSQLite: `{SQLITE_PATH}`  \nLLM: `{OLLAMA_MODEL}` (Ollama)")

    st.subheader("1. Ingest tài liệu")
    input_dir = st.text_input("Thư mục nguồn", value="data/corpus")
    ttl_days = st.number_input("TTL mặc định (ngày, 0 = không hết hạn)", min_value=0, value=180, step=30)
    if st.button("📥 Ingest / cập nhật", width='stretch'):
        with st.spinner("Đang đọc, chunk, khử trùng lặp và ghi vào bộ nhớ..."):
            try:
                report = ingestion.ingest_directory(input_dir, ttl_days=ttl_days or None)
                st.session_state["last_ingest_report"] = report
            except Exception as exc:
                st.error(f"Lỗi ingest: {exc}")

    if "last_ingest_report" in st.session_state:
        r = st.session_state["last_ingest_report"]
        st.success(
            f"Quét {r['files_scanned']} file, {r['chunks_total']} chunk — "
            f"thêm mới {r.get('added', 0)}, nghi xung đột {r.get('added_with_conflict', 0)}, "
            f"trùng lặp bỏ qua {r.get('duplicate_exact', 0)}."
        )
        if r.get("errors"):
            with st.expander(f"⚠️ {len(r['errors'])} lỗi khi đọc file"):
                st.json(r["errors"])

    st.divider()
    st.subheader("2. Vòng đời bộ nhớ")
    st.caption("Quét TTL hết hạn + phân tầng nóng/lạnh theo tần suất truy cập.")
    if st.button("🔄 Chạy scheduler ngay", width='stretch'):
        with st.spinner("Đang quét vòng đời..."):
            report = scheduler.run_once()
            st.session_state["last_scheduler_report"] = report
    if "last_scheduler_report" in st.session_state:
        r = st.session_state["last_scheduler_report"]
        st.info(
            f"Hết hạn: {r['expired_count']} | Chuyển hot: {r['promoted_hot']} | "
            f"Chuyển cold_archived: {r['archived_cold']} | Không đổi: {r['unchanged']}"
        )

    st.divider()
    if st.button("🗑️ Xoá cache câu trả lời", width='stretch'):
        cache.clear()
        st.success("Đã xoá answer-cache.")
    st.caption(f"Answer-cache hiện có: {cache.size()} mục")

# ---------------------------------------------------------------------------
# Main: tabs
# ---------------------------------------------------------------------------
tab_qa, tab_memory, tab_stats = st.tabs(["💬 Hỏi đáp", "🗂️ Duyệt bộ nhớ", "📊 Thống kê & xung đột"])

with tab_qa:
    st.subheader("So sánh RAG baseline vs Memory-OS-lite")

    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
    with col_cfg1:
        mode = st.radio("Chế độ", ["Cả hai (so sánh)", "Chỉ Memory-OS-lite", "Chỉ Baseline"], index=0)
    with col_cfg2:
        top_k = st.slider("top_k", 1, 10, 5)
        hybrid = st.checkbox("Hybrid (vector + BM25)", value=True)
    with col_cfg3:
        use_cache = st.checkbox("Dùng answer-cache (chỉ Memory-OS-lite)", value=True)

    question = st.text_input("Câu hỏi", placeholder="Ví dụ: Phí chuyển tiền liên ngân hàng là bao nhiêu?")
    ask = st.button("Gửi câu hỏi", type="primary")

    def render_result(label: str, result: dict):
        badge = "🟢 cache hit" if result.get("cache_hit") else ""
        st.markdown(f"**{label}** — {result['elapsed']*1000:.0f} ms {badge}")
        if result.get("error"):
            st.warning(result["error"])
        elif result.get("answer"):
            st.write(result["answer"])
        else:
            st.info("Không có câu trả lời (không tìm thấy ngữ cảnh phù hợp).")

        hits = result.get("hits") or []
        if hits:
            rows = []
            for h in hits:
                mc = h.get("memcube", {})
                rows.append(
                    {
                        "source_file": h["metadata"].get("source_file"),
                        "tier": mc.get("tier", "-"),
                        "usage_count": mc.get("usage_count", "-"),
                        "distance": round(h.get("distance", 0), 4) if h.get("distance") is not None else None,
                        "preview": h["content"][:120] + "…",
                    }
                )
            st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')

    if ask and question.strip():
        import orchestrator

        results = {}
        with st.spinner("Đang truy hồi và sinh câu trả lời..."):
            if mode in ("Cả hai (so sánh)", "Chỉ Baseline"):
                results["baseline"] = orchestrator.answer_baseline(question, top_k=top_k, hybrid=hybrid)
            if mode in ("Cả hai (so sánh)", "Chỉ Memory-OS-lite"):
                results["memos_lite"] = orchestrator.answer_memos_lite(
                    question, top_k=top_k, hybrid=hybrid, use_cache=use_cache
                )

        st.session_state.history.append({"question": question, "results": results})

        if len(results) == 2:
            c1, c2 = st.columns(2)
            with c1:
                render_result("Baseline RAG", results["baseline"])
            with c2:
                render_result("Memory-OS-lite", results["memos_lite"])
            delta = (results["baseline"]["elapsed"] - results["memos_lite"]["elapsed"]) * 1000
            if delta > 0:
                st.caption(f"Memory-OS-lite nhanh hơn baseline {delta:.0f} ms trong lượt này.")
        else:
            for label, res in results.items():
                render_result(label, res)
    elif ask:
        st.warning("Hãy nhập câu hỏi trước.")

    if st.session_state.history:
        with st.expander(f"Lịch sử phiên ({len(st.session_state.history)} câu hỏi)"):
            for item in reversed(st.session_state.history[-20:]):
                st.markdown(f"- **{item['question']}**")

with tab_memory:
    st.subheader("Duyệt MemCube")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        f_status = st.selectbox("status", ["(tất cả)", "active", "cold_archived", "expired"])
    with c2:
        f_tier = st.selectbox("tier", ["(tất cả)", "hot", "normal", "cold"])
    with c3:
        f_category = st.text_input("category (chính xác)", value="")
    with c4:
        f_limit = st.number_input("Giới hạn dòng", min_value=10, max_value=2000, value=200, step=10)

    memories = memory_api.list_memories(
        status=None if f_status == "(tất cả)" else f_status,
        tier=None if f_tier == "(tất cả)" else f_tier,
        category=f_category or None,
        limit=f_limit,
    )
    if memories:
        df = pd.DataFrame(memories)
        df["category"] = df["category"].apply(lambda c: ",".join(c) if isinstance(c, list) else c)
        display_cols = [
            "id", "source_file", "category", "status", "tier", "version",
            "usage_count", "last_used_at", "expires_at",
        ]
        st.dataframe(df[display_cols], hide_index=True, width='stretch', height=400)

        st.markdown("**Cập nhật thủ công một MemCube**")
        sel_id = st.selectbox("Chọn id", df["id"].tolist())
        new_status = st.selectbox("Đổi status thành", ["(giữ nguyên)", "active", "cold_archived", "expired"])
        if st.button("Áp dụng"):
            if new_status != "(giữ nguyên)":
                memory_api.update_memory(sel_id, status=new_status)
                st.success(f"Đã cập nhật {sel_id} -> {new_status}")
                st.rerun()
    else:
        st.info("Chưa có memory nào khớp bộ lọc. Hãy ingest tài liệu trước ở sidebar.")

with tab_stats:
    st.subheader("Thống kê bộ nhớ")
    s = memory_api.stats()
    c1, c2, c3 = st.columns(3)
    c1.metric("Tổng MemCube", s["total"])
    c2.metric("Active", s["by_status"].get("active", 0))
    c3.metric("Cold archived", s["by_status"].get("cold_archived", 0))

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Theo tier**")
        st.bar_chart(pd.Series(s["by_tier"], name="count"))
    with col_b:
        st.markdown("**Theo category**")
        st.bar_chart(pd.Series(s["by_category"], name="count"))

    st.markdown("**Xung đột / trùng lặp gần đúng phát hiện khi ingest**")
    conflicts = memory_api.list_conflicts()
    if conflicts:
        st.dataframe(pd.DataFrame(conflicts), hide_index=True, width='stretch')
    else:
        st.caption("Chưa phát hiện xung đột nào.")
