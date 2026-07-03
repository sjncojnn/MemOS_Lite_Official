# Memory-OS-lite — Demo trợ lý hỏi đáp kênh bán (Giai đoạn 1)

Bản hiện thực giai đoạn 1 theo `Problem_Statement_Memory_Management_LLM.docx`, dựa trên baseline
RAG hiện có (`rag_baseline/`) và chỉ lấy từ MemOS đúng phần cần thiết: **MemCube-lite** (đơn vị tri
thức có metadata), **Memory API thống nhất**, **vòng đời rút gọn** (active / cold_archived / expired
+ TTL), và **phân tầng nóng/lạnh** rule-based để tối ưu hiệu năng.

Toàn bộ chạy local, không cần dịch vụ ngoài: Chroma (persistent client, file-based),
SQLite (file-based), Ollama (LLM local), sentence-transformers (embedding local).

## 1. Cài đặt

```bash
python -m venv .venv && source .venv/bin/activate   # hoặc venv tương đương trên Windows
pip install -r requirements.txt

cp .env.example .env   # tuỳ chỉnh nếu cần, mặc định đã chạy được ngay

# Cài & chạy Ollama (https://ollama.com), rồi pull model:
ollama pull llama3.2:3b
ollama serve   # hoặc mở app Ollama
```

## 2. Chạy demo

```bash
streamlit run app_streamlit.py
```

Trong sidebar:
1. **Ingest tài liệu** — trỏ vào thư mục chứa `.docx`/`.xlsx`/`.pdf`/`.csv` (mặc định `data/corpus`),
   bấm **Ingest / cập nhật**. Có thể bấm lại nhiều lần — file/nội dung trùng lặp y hệt sẽ tự bị bỏ
   qua, nội dung gần giống sẽ được thêm nhưng gắn cờ "nghi xung đột" (xem tab *Thống kê*).
2. **Vòng đời bộ nhớ** — bấm **Chạy scheduler ngay** để quét TTL hết hạn + phân loại lại
   hot/normal/cold theo tần suất truy cập.

Tab chính:
- **💬 Hỏi đáp** — đặt câu hỏi, so sánh song song **Baseline RAG** (không có lớp quản lý bộ nhớ) với
  **Memory-OS-lite** (có usage-tracking + answer-cache + sắp xếp ngữ cảnh "nóng" lên trước). Cả hai
  truy vấn trên cùng một Chroma collection nên so sánh là công bằng — khác biệt chỉ đến từ lớp quản
  lý bộ nhớ, không phải từ dữ liệu khác nhau.
- **🗂️ Duyệt bộ nhớ** — xem/lọc từng MemCube theo status/tier/category, đổi status thủ công.
- **📊 Thống kê & xung đột** — số liệu theo status/tier/category, và danh sách các cặp nội dung nghi
  trùng lặp/xung đột phát hiện lúc ingest.

Không có Ollama cũng vẫn dùng được: phần truy hồi, quản lý vòng đời, browse bộ nhớ hoạt động bình
thường; riêng bước sinh câu trả lời sẽ hiện thông báo lỗi rõ ràng thay vì crash app.

## 3. Cấu trúc mã nguồn

```
rag_baseline/         # RAG "dumb" gốc — giữ gần như nguyên bản, chỉ đổi sang absolute import
  loaders.py            # đọc docx/xlsx/csv/pdf/txt -> text thô
  chunking.py            # chunk theo ký tự, ưu tiên cắt tại ranh giới câu/dòng
  embeddings.py           # sentence-transformers, cache model bằng lru_cache
  store.py                # Chroma (vector) + BM25 + RRF hybrid search
  llm.py                   # gọi Ollama /api/generate, build prompt tiếng Việt
  logging_utils.py          # ghi log JSONL mỗi lượt hỏi-đáp

memory_store/          # MemCube-lite: schema + SQLite (nguồn chân lý cho lifecycle/usage)
  memcube.py              # dataclass MemCube, mapping sang Chroma metadata
  db.py                    # CRUD SQLite, bảng memcubes + bảng conflicts

memory_api.py          # *** Điểm vào duy nhất cho mọi thao tác bộ nhớ ***
                        # add_memory / search_memory / update_memory / get_memory /
                        # list_memories / stats / expire_check / run_hot_cold_tiering
ingestion.py            # file -> chunk -> gắn nhãn rule-based -> memory_api.add_memory
scheduler.py             # runner gọi expire_check + run_hot_cold_tiering (nút bấm hoặc nền)
cache.py                  # answer-cache đơn giản (xem giải thích thiết kế bên dưới)
orchestrator.py            # answer_baseline() vs answer_memos_lite() — hai pipeline để so sánh
app_streamlit.py             # demo UI
```

## 4. Ánh xạ thiết kế: Problem Statement → MemOS → code

| Yêu cầu (Problem Statement §4) | Ý tưởng MemOS dùng | Nơi hiện thực |
|---|---|---|
| Đơn vị tri thức có cấu trúc, gắn nhãn | MemCube (metadata + payload) | `memory_store/memcube.py` |
| Giao diện thống nhất add/find/update | Memory API (rút gọn từ Provenance/Update/LogQuery API) | `memory_api.py` |
| Lưu trữ dài hạn, vòng đời rút gọn (active/cold + TTL) | MemLifecycle (rút từ 4 xuống 3 trạng thái) | `memory_store/memcube.py` (status), `memory_api.expire_check` |
| Tự động hoá phân tầng nóng/lạnh | MemScheduler (rule-based, không cần ML) | `memory_api.run_hot_cold_tiering`, `scheduler.py` |
| Tối ưu hiệu năng khi tái sử dụng tri thức ổn định | Activation Memory (tinh thần, không phải cơ chế) | `cache.py` (answer-cache) + hot-first prompt ordering trong `orchestrator.py` |
| Ghi vết nguồn gốc tối thiểu | Provenance tối thiểu trong MemCube | trường `origin`, `source_file`, `doc_id`, `version` |
| Làm sạch & khử trùng lặp | — (không có trong MemOS, tự thiết kế) | exact-hash dedup + near-dup cosine trong `memory_api.add_memory` |

### Những gì CHỦ ĐỘNG không làm (ngoài phạm vi giai đoạn 1)

- **Activation Memory thật (thao túng KV-cache nội bộ model)**: cần quyền truy cập runtime của LLM,
  không khả thi khi gọi qua HTTP API (Ollama). Thay bằng answer-cache + hot-first prompt ordering
  (tận dụng prefix-caching tự nhiên của inference engine) — xem docstring trong `cache.py`.
- **Parameter Memory / nội tại hoá qua LoRA**: chi phí huấn luyện vượt phạm vi giai đoạn 1.
- **Governance đầy đủ** (ACL chi tiết, watermark, Time Machine rollback), **multi-tenant**,
  **MemStore marketplace**: theo đúng Problem Statement §4, để lại giai đoạn sau.

## 5. Lưu ý khi vận hành thật

- **Chất lượng near-duplicate detection phụ thuộc vào embedding model thật.** Bộ test tự động đi
  kèm dùng embedding giả lập (hash-based) cho một số trường hợp để chạy offline; hành vi dedup đã
  được kiểm chứng riêng bằng vector cố định (xem phần Testing bên dưới). Với
  `sentence-transformers` thật, ngưỡng `NEAR_DUP_DISTANCE` trong `.env` có thể cần điều chỉnh sau
  khi quan sát vài lượt ingest thật.
- Gắn nhãn category hiện là rule-based theo tên file (`ingestion.infer_category`) — đơn giản, dễ
  kiểm tra, nhưng không đọc nội dung. Nếu cần chính xác hơn, thay bằng LLM-classify nhẹ mà không
  cần đổi phần còn lại của pipeline (chỉ đổi hàm `infer_category`).
- `answer-cache` trong `cache.py` là in-memory, mất khi restart app — chủ đích để giữ đơn giản cho
  demo local; nếu cần bền vững qua phiên, có thể đổi sang lưu vào SQLite bằng cùng pattern với
  `memory_store/db.py`.

## 6. Testing

Đã tự kiểm tra toàn bộ pipeline trước khi bàn giao (ingest → dedup/conflict → search → usage
tracking → update → TTL expiry → hot/cold tiering → so sánh baseline vs memos-lite → UI Streamlit
chạy thật qua `streamlit.testing.v1.AppTest`, không lỗi runtime). Để tự chạy lại kiểm thử với dữ
liệu mẫu của riêng bạn:

```bash
python ingestion.py data/corpus
python -c "import memory_api; print(memory_api.stats())"
python scheduler.py
```
