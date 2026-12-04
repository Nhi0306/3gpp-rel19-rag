# 3GPP Rel-19 — Hệ thống RAG đa tác tử

Hệ thống hỏi đáp trên toàn bộ tài liệu **3GPP Release 19** (series 21–38):
crawl – parse – chunk – embed vào Qdrant, truy xuất **hybrid (vector + BM25)**,
rồi trả lời tiếng Việt bằng một pipeline **5 tác tử (LangGraph)**. Mọi câu trả lời
bắt buộc kèm trích dẫn spec / version / section, và được kiểm chứng lại trước khi trả về.

**Nguyên tắc thiết kế**

- Chỉ dùng nội dung tài liệu đã nạp — không dùng kiến thức ngoài ngữ cảnh.
- Mỗi nhận định kỹ thuật phải có nguồn `[n]`; thiếu căn cứ thì nói rõ là thiếu.
- Trả lời tiếng Việt, giữ nguyên thuật ngữ tiếng Anh (PDU Session, SMF, UPF, NG-RAN…).
- Hội thoại được lưu vào SQL; 5 lượt gần nhất được đưa vào ngữ cảnh cho câu hỏi nối tiếp.

---

## 1. Kiến trúc

```
Người dùng
  ├─ CLI  (stream token ra terminal)
  └─ Web UI  ── FastAPI/SSE ──┐
                              ▼
                     LangGraph (5 agent)
   Supervisor ─► Retriever (fan-out song song) ─► Grader
        │             └─ Web 3GPP (song song) ─┘
        │                                          │
        └──────── refine (tối đa 2 vòng) ◄─────────┘
                                                   ▼
                              Synthesizer ─► Verifier ─► Persist (SQLite)
                                                   │
                                    retry 1 lần ───┘
```

| Thành phần | Vai trò |
|---|---|
| **Qdrant `3gpp_rel19`** | dense vector 1536 chiều (Cosine, float16), payload đầy đủ |
| **Qdrant `3gpp_rel19_sparse`** | sparse BM25, cùng point ID, payload tối giản |
| **3GPP Web** | tìm trang HTML trên `www.3gpp.org`, tải tối đa 2 trang, cache 24h/7 ngày |
| **SQLite** | phiên, lượt hỏi–đáp, trích dẫn, log LLM |
| **OpenRouter** | LLM sinh câu trả lời và các bước phân tích/kiểm chứng |
| **LangGraph** | điều phối agent, fan-out theo sub-query |

---

## 2. Dữ liệu và chỉ mục

Toàn bộ Rel-19 được tải từ 3gpp.org: **1.687 spec** (zip → docx → parsed),
sinh ra **214.013 chunk**. Collection dense có đúng 214.013 point.

**Chiến lược chunk**

1. Dựng cây section theo heading `Heading 1..5`, giữ số điều khoản (`4.2.3.1`).
2. Section nhỏ hơn **150 token** được gộp với section kế cận cùng heading cha.
3. Section vượt **1.200 token** cắt tiếp theo paragraph, overlap **150 token**.
4. Mỗi chunk được prepend `TS/TR <spec> v<version> | <section path>` để giữ ngữ cảnh.
5. Bảng chuyển Markdown; bỏ mục lục và bảng `change history` (chiếm ~1/3 dung lượng).

**Hai collection, một point ID**

Mỗi chunk có UUID `uuid5(namespace, chunk_id)` giống nhau ở cả hai collection:
dense giữ toàn bộ payload (`spec`, `version`, `section`, `section_path`, `chunk_index`,
`title`, `text`), sparse chỉ giữ `spec` / `version` / `section_path` / `chunk_index`
để tiết kiệm dung lượng. Khi hợp nhất, payload đầy đủ được lấy từ collection dense.

> Qdrant không cho thêm sparse vector vào collection đã tạo, nên sparse buộc phải
> là collection riêng. Đây là lý do kiến trúc tách đôi thay vì một collection đa vector.

**Thống kê BM25** (`Rel-19/rag/bm25-stats.json`): N = 214.013, 522.615 term,
`avgdl = 229.3` token/chunk. Vocab và `df` được tính một lần trên toàn corpus.

---

## 3. Truy xuất hybrid

Mỗi truy vấn chạy **song song** hai nhánh rồi hợp nhất client-side:

| Nhánh | Cách chạy | Trọng số |
|---|---|---|
| Dense | `openai/text-embedding-3-small`, top 80, lọc `spec` nếu có | **0.7** |
| Sparse | BM25 top 80 trên collection sparse | **0.3** |

**BM25** (tự tính, không dùng fastembed):

```
idf(t)   = ln(1 + (N - df + 0.5) / (df + 0.5))
doc(t,d) = tf · (k1 + 1) / (tf + k1 · (1 - b + b · dl / avgdl))
query(t) = idf(t)          # k1 = 1.2, b = 0.75
```

Điểm hợp nhất: `0.7 · cosine + 0.3 · (bm25 / bm25_max)`, cộng **+0.03** nếu
`section` khớp với câu hỏi, dedupe theo point ID, lấy **top 12**. Với 6 chunk đầu,
hệ thống mở rộng thêm **±1 chunk lân cận** cùng section để giữ mạch văn bản.

Tokenizer giữ cụm kỹ thuật (`ng-ran`, `23.501`, `4.2.3`) và tách thêm các phần
(`ng`, `ran`) để tăng recall; stopword tiếng Anh bị loại.

### 3.1. Web 3GPP (song song, best-effort)

Ngoài Qdrant, mỗi câu hỏi còn chạy một nhánh web **song song** với retrieval local:

1. Gọi Joomla Finder của 3GPP (`/component/finder/search?q=...&Itemid=101`).
2. Lấy tối đa 3 kết quả, tải tối đa 2 trang HTML (không tải ZIP/DOCX/PDF).
3. Tách nội dung chính, cắt tối đa 2 đoạn/trang, gắn `source_type=web`, `url`, `retrieved_at`.
4. Merge theo quota: local top 24 + web tối đa 6, sau đó Grader chọn đoạn liên quan.
5. Cache search 24h, cache trang 7 ngày; lỗi/timeout thì bỏ qua, câu trả lời vẫn có Qdrant.

Web chủ yếu tìm được trang technology/news/work plan — **không thay thế** nội dung clause
trong spec. Nội dung spec vẫn phải có trong Qdrant.

---

## 4. Luồng tác tử

| # | Agent | Nhiệm vụ | Model |
|---|---|---|---|
| 1 | **Supervisor** | hiểu câu hỏi, trích `spec`/`section`, viết lại 1–3 sub-query tiếng Anh, dùng lịch sử nếu là câu nối tiếp | `gpt-4o-mini` |
| 2 | **Retriever** | fan-out `Send` theo từng sub-query, chạy dense ∥ sparse, fuse, mở rộng lân cận | — |
| 2b | **Web 3GPP** | chạy song song với Retriever, tìm/tải trang 3GPP, thêm candidate `source_type=web` | — |
| 3 | **Grader** | chấm đoạn nào thực sự liên quan, quyết định đã đủ thông tin chưa | `gpt-4o-mini` |
| 4 | **Synthesizer** | trả lời tiếng Việt, mỗi ý kèm `[n]`, có mục “Nguồn” | `gpt-5-mini` (reasoning low) |
| 5 | **Verifier** | kiểm tra trích dẫn có tồn tại và có hỗ trợ nội dung; retry 1 lần | `gpt-4o-mini` |

**Refine**: nếu Grader báo thiếu thông tin, quay lại Supervisor để viết truy vấn mới,
tối đa **2 vòng**. Khi evidence đã có ≥ 8 đoạn và ≥ 6 đoạn điểm cao (≥ 0.35),
hệ thống bỏ qua refine để tiết kiệm chi phí và độ trễ.

**Persist** ghi lượt hỏi–đáp, trích dẫn và thống kê token vào SQLite sau mỗi câu trả lời.

State dùng reducer `operator.add` cho `candidates` / `trace` / `usage`; mỗi vòng
refine đánh dấu `round`, bước merge chỉ giữ các candidate của vòng mới nhất.

---

## 5. Hội thoại và lưu trữ

SQLite tại `Rel-19/rag/rag.sqlite`:

| Bảng | Nội dung |
|---|---|
| `sessions` | id, tiêu đề, thời gian tạo/cập nhật |
| `turns` | câu hỏi, câu trả lời, tóm tắt, intent, filter, latency, token |
| `citations` | spec, version, section, title, score, snippet, `source_type`, `url`, `retrieved_at` |
| `llm_calls` | agent, model, token in/out, thời gian — phục vụ theo dõi chi phí |

Mỗi lượt mới đọc **5 turn gần nhất** từ DB (mỗi câu trả lời tối đa 700 ký tự) để dựng ngữ cảnh.
Tóm tắt 2 câu đầu của câu trả lời được lưu riêng (`answer_summary`) để giảm token
khi đưa vào lịch sử. Không dùng checkpointer của LangGraph — SQL là nguồn duy nhất.

Người dùng có thể xoá phiên bằng nút **×** cạnh tên phiên trong sidebar
(`DELETE /api/sessions/{id}`); thao tác này xoá luôn toàn bộ turn, citation và log LLM của phiên.

---

## 6. Giao diện

**CLI**

```powershell
python scripts\rag_chat.py
python scripts\rag_chat.py --session <session_id>
```

Lệnh trong phiên: `:new`, `:sessions`, `:history`, `:use <id>`, `:trace`, `:quit`.
Token của Synthesizer được stream trực tiếp ra terminal.

**Web**

```powershell
python scripts\rag_serve.py                 # http://127.0.0.1:8000
python scripts\rag_serve.py --port 8080
```

| Endpoint | Chức năng |
|---|---|
| `GET /api/health` | trạng thái collection, profile, model |
| `POST /api/sessions` | tạo phiên |
| `GET /api/sessions` | danh sách phiên |
| `GET /api/sessions/{id}` | các lượt + trích dẫn + log LLM (`calls`) của phiên |
| `POST /api/chat` | hỏi–đáp JSON (không stream) |
| `POST /api/chat/stream` | SSE: `session` → `step`… → `token`… → `done` (kèm citations) |

Giao diện web tĩnh nằm ở `scripts/rag/web/index.html`: chọn phiên, stream câu trả lời,
hiển thị nguồn kèm trích đoạn và badge **Local** / **3GPP Web** / **NWDAF MCP**
(web có link + ngày truy cập; NWDAF có tool/scenario và nhãn synthetic),
cảnh báo khi Verifier không xác nhận. Cột phải **Hoạt động**
hiện tiến trình từng agent theo thời gian thực (SSE `step`), kèm chi tiết: spec/section,
sub-query, top đoạn tìm được (score + snippet), các NWDAF tool đã gọi, đoạn được giữ,
model/token và vấn đề trích dẫn; có nút **Xem JSON** để xem meta thô. Cột kéo rộng
240–480px, thu gọn bằng nút trên header; mở lại phiên cũ sẽ hiện lịch sử từ bảng `llm_calls`.

---

## 7. Cấu hình

Chọn profile qua `RAG_PROFILE` trong `.env`:

| Profile | Synthesizer | Chi phí ước tính / câu |
|---|---|---|
| `cheap` | `openai/gpt-4o-mini` | ~$0.005 |
| `balanced` | `openai/gpt-4.1-mini` | ~$0.01–0.015 |
| `quality` | `anthropic/claude-sonnet-4.5` | ~$0.05+ |

Cấu hình đang chạy trên Render: Synthesizer dùng `SYNTH_MODEL=openai/gpt-5-mini`
(`SYNTH_REASONING_EFFORT=low`), 3 agent còn lại dùng `gpt-4o-mini`; chi phí thực đo
~$0.0017/câu.

Các biến chính:

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `RAG_DENSE_WEIGHT` / `RAG_SPARSE_WEIGHT` | 0.7 / 0.3 | trọng số hybrid |
| `RAG_DENSE_TOP` / `RAG_SPARSE_TOP` | 80 / 80 | số ứng viên mỗi nhánh |
| `RAG_TOP_K` | 12 | số chunk đưa vào ngữ cảnh |
| `RAG_NEIGHBOR_WINDOW` | 1 | mở rộng ±1 chunk |
| `RAG_MAX_REFINE` | 2 | số vòng tìm lại tối đa |
| `RAG_HISTORY_TURNS` | 5 | số lượt gần nhất |
| `RAG_WEB_ENABLED` | true | bật/tắt nhánh web 3GPP |
| `RAG_WEB_TOP` / `RAG_WEB_FETCH_TOP` | 3 / 2 | số kết quả / số trang tải |
| `RAG_WEB_EVIDENCE` | 6 | số đoạn web tối đa sau merge |
| `RAG_WEB_SEARCH_TTL` / `RAG_WEB_PAGE_TTL` | 86400 / 604800 | cache search / trang (giây) |
| `SYNTH_MAX_TOKENS` | 8192 | ngân sách token cho câu trả lời |
| `NWDAF_SIM_DIR` | `Rel-19/nwdaf-sim` | thư mục output/cache/models của NWDAF |
| `NWDAF_MCP_ENABLED` | true | bật client MCP trong graph RAG |
| `NWDAF_MCP_URL` | `http://127.0.0.1:${PORT}/mcp/` | endpoint MCP nội bộ |
| `NWDAF_MCP_TOKEN` | rỗng | bearer token cho `/mcp/` (nên đặt khi public) |
| `NWDAF_MCP_MAX_CALLS` / `NWDAF_MCP_MAX_ROWS` | 3 / 20 | giới hạn tool call và số dòng mỗi call |

`LLM_MAX_TOKENS` (mặc định 4096) dùng cho các agent JSON; Synthesizer dùng
`SYNTH_MAX_TOKENS` để câu trả lời dài không bị cắt.

---

## 8. Vận hành

Phụ thuộc runtime/pipeline: `requests beautifulsoup4 lxml python-docx tiktoken
python-dotenv openpyxl qdrant-client langgraph langchain-openai fastapi uvicorn`.
NWDAF inference/MCP dùng chung `requirements.txt` (`numpy pandas pyarrow
scikit-learn joblib mcp`); simulator chỉ cần thêm `pip install -r requirements-sim.txt`.

```powershell
# pipeline dữ liệu
python scripts\3gpp_rel19_pipeline.py all       # manifest → download → extract → parse → chunk → embed
python scripts\3gpp_rel19_pipeline.py update    # kiểm tra spec mới và nạp phần thay đổi
python scripts\3gpp_rel19_pipeline.py stats

# chỉ mục sparse BM25
python scripts\rag_sparse_index.py all          # init + stats + run
python scripts\rag_sparse_index.py status
python scripts\rag_sparse_index.py verify

# chat / web
python scripts\rag_chat.py
python scripts\rag_serve.py
```

Cập nhật hàng tuần: Task Scheduler `3GPP-Rel19-WeeklyUpdate` chạy **Chủ nhật 03:00**
(`install_weekly_task.ps1`), log tại `logs\update-weekly.log`, kết quả tại
`Rel-19\index\last-update.json`.

---

## 9. NWDAF synthetic-data simulator

Mô phỏng dữ liệu tổng hợp để prototype NWDAF. Phần này **không** huấn luyện
model và **không** đánh giá model; mục tiêu là sinh đủ raw KPI, event, analytics
5 phút và ground-truth label để thử pipeline NWDAF. Toàn bộ dữ liệu là synthetic,
không chứa dữ liệu thuê bao thật.

```powershell
python scripts\nwdaf_sim.py --list
python scripts\nwdaf_sim.py --scenario normal_week --profile dev --seed 42
python scripts\nwdaf_sim.py --scenario mixed_anomaly --profile full --seed 7

# smoke test 1 ngày, ghi đè output
python scripts\nwdaf_sim.py --scenario flash_crowd --profile dev --days 1 `
  --seed 42 --out .\Rel-19\nwdaf-sim\smoke_flash --force
```

`--start` nhận timestamp UTC (mặc định `2026-01-05T00:00:00Z`); `--days` override
số ngày của profile; `--force` xoá Parquet/manifest cũ trong thư mục output.
Output mặc định nằm tại `NWDAF_SIM_DIR/runs/<run_id>`, ví dụ
`Rel-19/nwdaf-sim/runs/mixed_anomaly_full_seed7_30d_20260105T0000Z`.

### 9.1. Profile và scenario

| Profile | Thời lượng | Ghi chú |
|---|---|---|
| `dev` | 7 ngày | tất cả scenario, phù hợp smoke test |
| `full` | 30 ngày cho `normal_week` / `mixed_anomaly`; 7 ngày cho scenario sự cố | dùng cho bộ dữ liệu lớn |

| Scenario | Nội dung |
|---|---|
| `normal_week` | Không có sự cố; chỉ có pattern ngày/đêm, nhiễu và biến động bình thường |
| `busy_hour` | Giờ cao điểm 19:00–21:00 mỗi ngày; label là `context`, không phải anomaly |
| `flash_crowd` | eMBB/mMTC tăng đột biến tại 2–3 cell; load, latency và loss tăng |
| `urllc_sla` | URLLC vượt latency/loss budget nhưng không cần load spike tương ứng |
| `nf_overload` | AMF/SMF/UPF quá tải CPU/memory, tăng session failure |
| `handover_storm` | Handover attempt/failure và RLF tăng mạnh tại một nhóm cell |
| `mixed_anomaly` | Nhiều sự cố liên tiếp; bản `full` có overlap flash-crowd + handover-storm ở ngày 24 |

Topology cố định: **7 site × 3 sector = 21 cell**, 3 slice `embb` / `urllc` /
`mmtc`, **1.000 UE** và **13 NF instance**. KPI thô ở độ phân giải 1 phút;
analytics và label ở độ phân giải 5 phút.

### 9.2. Output

| File | Nội dung |
|---|---|
| `cells.parquet`, `slices.parquet`, `ues.parquet`, `nfs.parquet` | Topology, slice budget, UE profile và NF instance tĩnh |
| `cell_slice_kpi_1min.parquet` | KPI 1 phút theo cell-slice: active UE, PRB UL/DL, throughput, latency, loss, jitter, BLER, handover, PDU session, CPU/memory/backhaul/energy, availability |
| `nf_kpi_1min.parquet` | KPI 1 phút theo NF: CPU, memory, queue depth, request rate, session setup, latency, availability |
| `events.parquet` | Event stream: arrival/departure, handover failure burst, SLA violation, NF saturation, RLF, PDU failure, heartbeat |
| `nwdaf_analytics_5min.parquet` | 10 loại analytics 5 phút, có `category`, `anomaly_score`, `severity`, `trend`, `sla_met`, `details` |
| `labels_5min.parquet` | Ground truth theo cell-slice và NF: `is_anomaly`, `label_type` (`normal`/`context`/`anomaly`), `anomaly_type`, `incident_ids`, `severity`, `root_cause` |
| `incidents.parquet` | Cửa sổ sự cố, cell/slice/NF bị ảnh hưởng, severity và danh sách analytics kỳ vọng |
| `manifest.json` | Seed, profile, scenario, time range, row counts, SHA256/columns từng file và cấu hình synthetic |

Các analytic ID trong `nwdaf_analytics_5min.parquet`:

| Analytic ID | Scope | Ý nghĩa |
|---|---|---|
| `SLICE_LOAD` | cell-slice | PRB trung bình; `low`/`medium`/`high`/`critical` |
| `QOS_SUSTAINABILITY` | cell-slice | Margin latency so với budget của slice |
| `PDU_SESSION` | cell-slice | Số PDU session trung bình |
| `ABNORMAL_BEHAVIOUR` | cell-slice | Điểm bất thường tổng hợp từ load, latency, loss, session |
| `NETWORK_PERFORMANCE` | cell | Điểm hiệu năng tổng hợp, có phạt handover success và RLF |
| `HANDOVER` | cell | Tỷ lệ handover thành công |
| `UE_MOBILITY` | cell | Cường độ mobility |
| `ENERGY_EFFICIENCY` | cell | Throughput trên mỗi watt |
| `CONGESTION` | cell | Mức sử dụng backhaul |
| `NF_LOAD` | NF | Max CPU/memory của NF |

Ghi chú: `manifest.json` ghi `contains_real_subscriber_data: false` và
`config.synthetic: true`. `busy_hour` được label là `context` để phân biệt với
sự cố thật.

### 9.3. Tái lập

Với cùng `--scenario`, `--profile` (hoặc `--days`), `--seed` và `--start`, các
file Parquet sinh ra giống nhau byte-for-byte; chỉ `created_at` trong
`manifest.json` thay đổi. SHA256 của từng file nằm trong manifest để kiểm tra.

### 9.4. Kiểm tra output

```powershell
python scripts\nwdaf_validate.py --dir Rel-19\nwdaf-sim\runs\<run_id>
python scripts\nwdaf_validate.py --root Rel-19\nwdaf-sim\runs --skip-hash
```

Validator kiểm tra manifest/SHA256/row count/columns, topology, biên KPI,
quan hệ success ≤ attempts, khóa duy nhất, timestamp, 10 analytic ID, label
ground-truth và incident. Exit code khác `0` nếu có lỗi; `--skip-hash` bỏ qua
SHA256 để kiểm tra nhanh.

---

### 9.5. Huấn luyện baseline model

Các model baseline dùng `scikit-learn` (`HistGradientBoosting`) trên feature 5 phút
được tạo từ KPI cell-slice, KPI NF và label ground-truth. Cache feature và model
nằm trong `Rel-19/nwdaf-sim/`, đã được gitignore.

```powershell
# 1. Build feature cache cho 7 run (chỉ cần chạy 1 lần)
python scripts\nwdaf_train.py --build-cache

# 2. Train từng task; có thể chạy 4 process song song
python scripts\nwdaf_train.py --task anomaly
python scripts\nwdaf_train.py --task sla
python scripts\nwdaf_train.py --task forecast
python scripts\nwdaf_train.py --task rootcause

# Smoke test nhanh
python scripts\nwdaf_train.py --task all --quick
```

Bốn task:

| Task | Train | Test | Output |
|---|---|---|---|
| `anomaly` | `normal_week` + `mixed_anomaly` + `busy_hour` | 4 run sự cố; `busy_hour` dùng đo false positive | xác suất bất thường cell-slice |
| `sla` | tất cả run trừ `urllc_sla` | `urllc_sla` | xác suất vi phạm SLA ở bucket kế tiếp |
| `forecast` | `normal_week` 80% đầu | 10% cuối | PRB trung bình bucket kế tiếp |
| `rootcause` | anomaly rows của `mixed_anomaly` | anomaly rows của 4 run sự cố | loại sự cố |

Mỗi task ghi vào `Rel-19/nwdaf-sim/models/<task>/`:

- `model.joblib`, `model_meta.json` (feature list, threshold, split)
- `metrics.json`, `report.md`
- `predictions_test.parquet`

Chạy inference trên một run:

```powershell
python scripts\nwdaf_predict.py --model Rel-19\nwdaf-sim\models\anomaly `
  --scenario flash_crowd --out anomaly_flash.parquet

python scripts\nwdaf_predict.py --model Rel-19\nwdaf-sim\models\sla `
  --scenario urllc_sla --out sla_urllc.parquet

python scripts\nwdaf_predict.py --model Rel-19\nwdaf-sim\models\forecast `
  --scenario normal_week --out forecast_normal.parquet

python scripts\nwdaf_predict.py --model Rel-19\nwdaf-sim\models\rootcause `
  --scenario urllc_sla --only-anomaly --out rootcause_urllc.parquet
```

`--scenario` lấy từ `cache/meta.json` (các giá trị `normal_week`, `mixed_anomaly`,
`busy_hour`, `flash_crowd`, `urllc_sla`, `nf_overload`, `handover_storm`).
Với rootcause, dùng `--only-anomaly` để chỉ chấm các dòng ground-truth anomaly.

### 9.6. NWDAF MCP server và client

MCP server được mount tại `/mcp/` trong cùng FastAPI app, dùng chung port và
volume với web/RAG. Client MCP nằm trong graph: Supervisor sinh `nwdaf_calls`,
node `mcp` gọi tool, rồi merge evidence với `source_type="nwdaf"` để
Synthesizer trích dẫn như nguồn thứ ba bên cạnh spec và 3GPP Web.

```powershell
# Chạy MCP standalone để kiểm tra (stdio mặc định)
python scripts\nwdaf\mcp_server.py

# Hoặc Streamable HTTP trên port riêng
$env:NWDAF_MCP_TRANSPORT='streamable-http'
$env:NWDAF_MCP_PORT='8001'
python scripts\nwdaf\mcp_server.py
```

7 tool:

| Tool | Mục đích |
|---|---|
| `nwdaf_health` | kiểm tra cache/model sẵn sàng |
| `nwdaf_list_scenarios` | liệt kê 7 scenario và số dòng |
| `nwdaf_model_info` | metadata + test metrics của 4 task |
| `nwdaf_anomaly_alerts` | anomaly score, alert rate, top cell/slice |
| `nwdaf_sla_risks` | xác suất vi phạm SLA bucket kế tiếp |
| `nwdaf_forecast_prb` | dự báo PRB bucket kế tiếp + MAE/RMSE/R² |
| `nwdaf_root_cause` | phân bố root cause trên các dòng anomaly |

Tool trả summary + tối đa 20 dòng, không trả toàn bộ Parquet. Inference chạy
trong thread để không chặn event loop MCP. Client có timeout, cache tool catalog
và giới hạn 3 call/câu.

Cấu hình client ngoài (Streamable HTTP) cho demo local:

```json
{
  "mcpServers": {
    "nwdaf-rel19": {
      "type": "http",
      "url": "http://127.0.0.1:8000/mcp/"
    }
  }
}
```

Nếu chạy bản Render trả phí có volume NWDAF, đổi URL thành
`https://<service>.onrender.com/mcp/` và thêm header
`Authorization: Bearer <NWDAF_MCP_TOKEN>`. Nếu dùng client chỉ hỗ trợ stdio,
chạy cầu nối `mcp-remote` với cùng URL và header. Đặt `NWDAF_MCP_TOKEN` khi
endpoint public; `NWDAF_MCP_ALLOWED_HOSTS` và `NWDAF_MCP_ALLOWED_ORIGINS` kiểm
soát DNS-rebinding. Đặt `NWDAF_MCP_DNS_REBINDING=false` chỉ khi đã có token và
chấp nhận mở host check.

---

## 10. Kết quả hiện tại

- **1.687** spec Rel-19 → **214.013** chunk (đã bỏ bảng `change history`).
- Qdrant dense: **214.013** point; sparse BM25: **214.013** point.
- Truy vấn mẫu (TS 23.501 §5.6.1 — PDU Session): 7 bước agent, không refine,
  ~29 giây, ~4.3k token vào / ~2.4k token ra.

---

## 11. Giới hạn đã biết

- Qdrant không hỗ trợ thêm sparse vector vào collection đã tồn tại → phải tách
  `3gpp_rel19_sparse` và hợp nhất phía client.
- Nếu `max_tokens` quá thấp, câu trả lời có thể rỗng. Vì vậy Synthesizer có ngân
  sách riêng (`SYNTH_MAX_TOKENS`) và fallback sang `gpt-4o-mini` khi nội dung rỗng.
- Nếu sparse index chưa sẵn sàng, retrieval tự fallback về dense-only.
- Corpus chỉ gồm Rel-19; câu hỏi về release khác sẽ được trả lời là thiếu dữ liệu.

---

## 12. Triển khai

Repo có hai chế độ chạy độc lập:

| Chế độ | Nơi chạy | Có NWDAF? | Chi phí |
|---|---|---|---|
| RAG chat | Render free | Không | $0 |
| Demo đầy đủ | Máy local | Có (7 scenario, 4 model, MCP) | $0 |

`render.yaml` cố ý để **free plan, không volume, `NWDAF_MCP_ENABLED=false`**:
Render free chỉ có 512 MB RAM, không gắn được persistent disk, và instance
ngủ sau ~15 phút không có request. Như vậy đủ cho chatbot RAG (Qdrant nằm ngoài)
nhưng không đủ cho pandas/scikit-learn load cache NWDAF.

### 12.1. Render free - chỉ RAG chat

1. Tạo Blueprint từ repo (hoặc sync `render.yaml` cho service đang có).
2. Điền các biến `sync: false` trong dashboard: `QDRANT_URL`, `QDRANT_API_KEY`,
   `OPENROUTER_API_KEY`.
3. Deploy, rồi kiểm tra:

```powershell
curl https://<service>.onrender.com/api/health
```

Kỳ vọng: `nwdaf.enabled=false`, `nwdaf.ready=false`, `mcp.enabled=false`.
Khi tắt MCP, server không mount `/mcp` (trả 404) và bỏ qua bước tải seed, nên
không tốn RAM/disk cho NWDAF. Chat vẫn trả lời câu hỏi spec/3GPP Web bình thường;
câu hỏi cần NWDAF sẽ không có kết quả MCP.

Lần đầu sau khi ngủ, request có thể chậm 30-60 giây do cold start.

### 12.2. Local - demo đầy đủ NWDAF + MCP

Điều kiện: Python 3.12, đã `pip install -r requirements.txt`, và
`Rel-19\nwdaf-sim` có `cache\meta.json` cùng 4 thư mục model (sinh theo mục 9.5,
hoặc giải nén seed ở mục 12.3).

```powershell
# 1. Chạy web + RAG + MCP trên cùng một port
python scripts\rag_serve.py --port 8000

# 2. Mở giao diện
start http://127.0.0.1:8000
```

Mặc định `NWDAF_MCP_ENABLED=true`. Nếu `.env` đang đặt `false` (ví dụ copy từ
cấu hình Render free), đổi lại `true` trước khi chạy local.

Kiểm tra readiness (2 terminal khác):

```powershell
curl http://127.0.0.1:8000/api/health       # nwdaf.ready=true, mcp.enabled=true
curl http://127.0.0.1:8000/api/mcp/health   # ok=true, tools=7
```

Câu hỏi mẫu để thấy MCP được gọi:

| Câu hỏi | Tool dự kiến |
|---|---|
| `Cell C018 có bất thường gì trong tuần qua?` | `nwdaf_anomaly_alerts` (`mixed_anomaly`) |
| `Slice URLLC có nguy cơ vi phạm SLA không?` | `nwdaf_sla_risks` (`urllc_sla`) |
| `Dự báo PRB cho cell C001 5 phút tới` | `nwdaf_forecast_prb` (`normal_week`) |
| `Nguyên nhân gốc của các anomaly là gì?` | `nwdaf_root_cause` (`mixed_anomaly`) |

UI hiển thị từng bước agent, badge **NWDAF MCP** và citation dạng
`NWDAF · <tool> · <scenario>`.

Client ngoài (OpenCode/Claude/Cursor) trỏ thẳng vào máy local:

```json
{
  "mcpServers": {
    "nwdaf-rel19": {
      "type": "http",
      "url": "http://127.0.0.1:8000/mcp/"
    }
  }
}
```

Loopback không cần token. Nếu bind `--host 0.0.0.0` để máy khác truy cập, đặt
`NWDAF_MCP_TOKEN` và gửi header `Authorization: Bearer <token>`.

### 12.3. Tùy chọn: Render trả phí + volume NWDAF

Chỉ dùng khi cần endpoint MCP public. Chi phí hiện tại: Standard 1 CPU/2 GB
**$25/tháng** + disk 5 GB **$1.25/tháng** (~$26.25/tháng, tính theo giây).

Sửa `render.yaml`:

```yaml
plan: standard
disk:
  name: nwdaf-data
  mountPath: /app/Rel-19/nwdaf-sim
  sizeGB: 5
```

và đặt `NWDAF_MCP_ENABLED=true` cùng các biến seed bên dưới. `NWDAF_SIM_DIR`
giữ `/app/Rel-19/nwdaf-sim`.

#### Đóng gói seed (cache + models)

`Rel-19/` bị gitignore, nên không commit Parquet/model. Tạo archive nhỏ chỉ gồm
`cache/` và `models/`:

```powershell
python scripts\nwdaf\export_seed.py --out dist\nwdaf-seed.tar.gz
```

Bản seed hiện tại đã đăng ở GitHub Release `nwdaf-seed-v1`:
`https://github.com/Nhi0306/3gpp-rel19-rag/releases/download/nwdaf-seed-v1/nwdaf-seed.tar.gz`
(SHA256 `04df58e974f659f89e389e617e0212e5772b9511052fa96fc6e46e7f7b926b10`).
Có thể upload lại lên S3/R2/GitHub Release (private hoặc signed URL), rồi đặt trên Render:

| Biến | Giá trị |
|---|---|
| `NWDAF_SEED_URL` | URL tải `nwdaf-seed.tar.gz` |
| `NWDAF_SEED_SHA256` | SHA256 in ra khi export (khuyến nghị) |
| `NWDAF_BOOTSTRAP_REQUIRED` | `true` nếu muốn fail-fast khi thiếu dữ liệu |
| `NWDAF_SIM_DIR` | `/app/Rel-19/nwdaf-sim` |

Khi container khởi động, `scripts/rag_serve.py` gọi `nwdaf.bootstrap`:
nếu volume đã có `cache/meta.json` và đủ 4 model thì bỏ qua; nếu chưa, tải/
giải nén seed vào volume. Có thể dùng `NWDAF_SEED_PATH` thay URL khi mount file
local. `NWDAF_BOOTSTRAP_FORCE=true` buộc ghi đè.

#### Endpoint cho client ngoài

- Nội bộ RAG gọi `http://127.0.0.1:${PORT}/mcp/` (mặc định).
- OpenCode/Claude/Cursor dùng `https://<service>.onrender.com/mcp/` kèm header
  `Authorization: Bearer <NWDAF_MCP_TOKEN>`.
- Cập nhật `NWDAF_MCP_ALLOWED_HOSTS` / `NWDAF_MCP_ALLOWED_ORIGINS` nếu đổi tên
  service hoặc dùng custom domain.
- Kiểm tra: `GET /api/health` (có `nwdaf.ready` và `mcp`) và
  `GET /api/mcp/health` (probe thực tế, trả danh sách 7 tool).
