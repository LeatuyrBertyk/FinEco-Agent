# FinEco Agent

> AI Agent hỗ trợ soạn thảo tài liệu học thuật chuyên sâu cho các khối ngành Kinh tế, Tài chính, Ngân hàng và Quản trị Kinh doanh, xây dựng theo kiến trúc **`Agent = Model + Harness`**, chạy local-first.

---

## Mục lục

- [Tổng quan kiến trúc AI + Harness](#tổng-quan-kiến-trúc-ai--harness)
- [Tính năng nổi bật](#tính-năng-nổi-bật)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Yêu cầu hệ thống](#yêu-cầu-hệ-thống)
- [Getting started](#getting-started)
- [Triển khai cloud và tích hợp GitHub Pages Portfolio](#triển-khai-cloud-và-tích-hợp-github-pages-portfolio)
- [Cấu hình biến môi trường](#cấu-hình-biến-môi-trường)
- [Danh sách lệnh](#danh-sách-lệnh)
- [Đánh giá offline và bảo mật](#đánh-giá-offline-và-bảo-mật)

---

## Tổng quan kiến trúc AI + Harness

Thay vì giao toàn bộ bài viết cho một lời gọi LLM đơn lẻ dễ bịa số liệu và sai trích dẫn, **FinEco Agent** tách biệt phần Model (năng lực suy luận/viết học thuật) và phần Harness (lớp kiểm soát xác định bằng mã nguồn Python):

```mermaid
flowchart LR
    U["Tài liệu đầu vào\n(PDF, PPTX, XLSX, CSV, MD)"] --> S1["Stage 1: Ingestion\nHybrid RAG (BM25 + Dense + RRF)"]
    S1 --> S2["Stage 2: Planning & Quant\nAST-Validated Python Sandbox"]
    S2 --> S3["Stage 3: Academic Research\nCrossref / Semantic Scholar / arXiv"]
    S3 --> S4["Stage 4: Outline & Debate\nBull vs. Bear + Human Outline Gate"]
    S4 --> S5["Stage 5: Bounded SectionWriter\nOne-Writer + Critic + DoD Verifier D1-D6"]
    S5 --> S6["Stage 6: Multi-Format Compiler\nTypst PDF / XeLaTeX ZIP / DOCX / Google Docs"]

    H["Agentic Harness\nAgentLoop Budgets • Tool Contract L0-L3 • SecurityGuard • Trace JSONL"] -. giám sát .-> S5
```

### Các tính năng cốt lõi của Harness

1. **One-writer principle (`SectionDraftWriteGuard`)**: Chỉ duy nhất `SectionWriterAgent` được phép ghi `drafts/sec_XX.md`; `DialecticalAgent` và `CriticAgent` chỉ hoạt động ở chế độ chỉ đọc (JSON advisor).
2. **Bounded ReAct (`AgentLoop`)**: Giới hạn cứng bằng code `max_steps=8`, `max_tokens_per_section=25000`, `max_seconds=120`, `max_cost_usd=0.50`, cùng `LoopDetector` tự ngắt khi lặp `(tool, args)`, lặp observation hoặc không có tiến triển.
3. **Tool contract 4 cấp độ tác động (Level 0-3)**:
   - **Level 0 (`LOCAL_READ`)**: `search_local_sources`, `query_financial_tables`, `verify_citation`, `load_skill`.
   - **Level 1 (`NETWORK_READ`)**: `search_academic_papers` (domain allowlist Crossref/Semantic Scholar/arXiv/OpenAlex, timeout 10s, giới hạn 128 KB).
   - **Level 2 (`ISOLATED_WRITE`)**: `run_quant_code` (kiểm tra AST, chạy sandbox 15s, trả về chỉ số tổng hợp), `record_memory_fact` (Session/Long-Term Memory có cơ chế `superseded`).
   - **Level 3 (`EXTERNAL_WRITE`)**: `sync_google_docs` khóa cứng sau **Approval Gate** của người dùng và **Lethal Trifecta Breaker** khi ngữ cảnh có `<untrusted_data>`.
4. **Programmatic Definition of Done (D1-D6)** (`app/services/verifier.py`):
   - **D1**: Số từ phần nội dung nằm trong `[92%, 112%]` ngân sách mục tiêu.
   - **D2**: `100%` khóa `[@CiteKey]` tồn tại trong `references.bib`, không trích dẫn tên file thô.
   - **D3**: `0` đoạn trùng nguyên văn `>= 7` từ ngoài dấu ngoặc kép; tỷ lệ trích dẫn trực tiếp `<= 12%`.
   - **D4**: `0` gạch ngang dài (em-dash, en-dash); tiêu đề tiếng Việt chuẩn sentence case (giữ nguyên danh từ riêng và từ viết tắt như `Đường Phillips`, `(PPF)`).
   - **D5**: Kiểm chứng `trace.jsonl` đảm bảo agent đã gọi công cụ truy xuất/tính toán trước khi đưa số liệu thực nghiệm vào văn bản.
   - **D6**: Không rò rỉ payload prompt injection hoặc API key vào bản thảo và log.
5. **SecurityGuard và MCP SHA-256 pinning**: Chống Indirect Prompt Injection, bọc dữ liệu ngoài trong `<untrusted_data>`, tự động ẩn API key/PII trong `trace.jsonl`/`audit.jsonl`, và ghim mã băm SHA-256 cho toàn bộ công cụ MCP để chặn tấn công Tool Poisoning hay Rug Pull.

---

## Tính năng nổi bật

- **Multi-LLM task routing**: Định tuyến tự động `QuantAnalyst`, `Planner`, `Outliner` qua **Google Gemini** (`MODEL_DATA_CODE`) với xoay vòng nhiều API key; định tuyến `Writer`, `Humanizer`, `DialecticalAgent`, `Critic` qua **9Router + Hermes** hoặc OpenAI-compatible API và tự động fallback về Gemini khi mất kết nối.
- **Hybrid RAG cục bộ**: Kết hợp SQLite FTS5 BM25 + Dense Vector Cosine + Reciprocal Rank Fusion (`RRF`, $k=60$) + Contextual Retrieval + cơ chế từ chối khi thiếu dữ liệu (_Abstention Escape Hatch_).
- **Phân tích định lượng và kinh tế lượng tự động**: Tự sinh và chạy script `pandas`, `numpy`, `statsmodels`, `scipy`, `matplotlib` trong sandbox (OLS, CAGR, ROE/ROA, tương quan, biểu đồ 300 DPI).
- **Tranh biện biện chứng (Bull vs. Bear)**: Cân bằng cơ chế truyền dẫn chính sách/động lực tăng trưởng với rủi ro vĩ mô, độ trễ chính sách và hạn chế kinh tế lượng (nội sinh, biến bị bỏ sót).
- **Progressive disclosure skills (`skills/`)**: Tải kỹ năng theo 3 tầng (Metadata -> `SKILL.md` -> `references/` & `scripts/`) và tự trích xuất phong cách chỉnh sửa của người dùng (`AutoSkillExtractor`) ở trạng thái `draft` chờ duyệt.
- **Xuất đa định dạng học thuật**: Markdown (`final_essay.md`), Typst PDF tự sửa lỗi biên dịch (`final_essay.pdf`), LaTeX/Overleaf ZIP (`.tex` + `references.bib` + `assets/`), Word `.docx` (Pandoc + fallback `python-docx`), và đồng bộ Google Docs (OAuth 2.0).

---

## Cấu trúc thư mục

```text
FinEco-Agent/
├── app/
│   ├── main.py                  # FastAPI Web UI, REST API, SSE stream & CLI entrypoint
│   ├── config.py                # Cấu hình Pydantic Settings & định tuyến Multi-LLM
│   ├── database.py              # SQLite WAL, FTS5, checkpoints, memory, approval gates
│   ├── agents/                  # Planner, Outliner, QuantAnalyst, Dialectical, Writer, Critic
│   ├── pipeline/                # Orchestrator 6 giai đoạn, SectionWriterAgent, WorkflowState
│   ├── schemas/                 # Pydantic models cho Project, Profile, Pipeline
│   └── services/                # AgentLoop, ToolRegistry, HybridRAG, Memory, Security, Verifier, Compiler, Exporters
├── mcp_server.py                # MCP Server (stdio & streamable_http) với SHA-256 Tool Pinning
├── evals/                       # Bộ kiểm thử hồi quy offline (cases.json, baseline.json, run_eval.py)
├── skills/                      # Kỹ năng Progressive Disclosure (finecon-academic-authoring, academic-prose-humanizer)
├── scripts/                     # Tiện ích đồng bộ giao diện tĩnh sang Portfolio (sync_portfolio_ui.py)
├── templates/                   # Giao diện Web UI, template Typst/LaTeX/DOCX, Lua filter
├── static/                      # JS (Alpine.js + HTMX + SSE) & CSS giao diện Dark Slate
├── tests/                       # Bộ unit & integration tests (Phase 1 -> Phase 15)
├── Dockerfile                   # Container Python 3.11 + Typst + Pandoc + Graphviz cho HF Spaces / Render
├── render.yaml                  # Blueprint triển khai 1-click lên Render (Docker)
├── AGENTS.md                    # Quy tắc bất biến của Harness (nạp vào Static Prefix)
├── Makefile                     # Tập lệnh chuẩn hóa cho phát triển, kiểm thử, eval & MCP
├── pyproject.toml               # Cấu hình package, CLI entrypoints & pytest
└── .env.example                 # Mẫu biến môi trường (an toàn, không chứa key thật)
```

---

## Yêu cầu hệ thống

- **Python** `>= 3.11`
- Tùy chọn, để biên dịch PDF/DOCX/LaTeX nâng cao - hệ thống có sẵn cơ chế fallback Python nếu thiếu:
  - [`typst`](https://github.com/typst/typst) (biên dịch PDF chuẩn học thuật)
  - [`pandoc`](https://pandoc.org/) (chuyển đổi Markdown -> LaTeX/DOCX/Typst kèm citeproc)
  - `xelatex` & `biber` (TeX Live - biên dịch thử LaTeX cục bộ)
  - `dot` (Graphviz) / `mmdc` (Mermaid CLI) cho sơ đồ hóa

---

## Getting started

Clone the repository:

```bash
git clone https://github.com/LeatuyrBertyk/FinEco-Agent.git
cd FinEco-Agent
```

All packaging metadata, runtime dependencies, and optional development dependencies are managed solely in [`pyproject.toml`](pyproject.toml). Requires **Python 3.11+**.

Set up a local environment with **one** of the following:

<details open>
<summary><b>pip / venv (recommended)</b></summary>

```bash
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -e ".[dev]"           # Use `pip install -e .` for runtime only
```

</details>

<details>
<summary><b>uv</b></summary>

```bash
uv venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
uv pip install -e ".[dev]"
```

</details>

<details>
<summary><b>Conda</b></summary>

```bash
conda create -n fineco-agent python=3.11 -y
conda activate fineco-agent
pip install -e ".[dev]"
```

</details>

Sau khi cài đặt môi trường, tạo file `.env` từ mẫu và khởi chạy Web UI (mặc định tại `http://127.0.0.1:8000`):

```bash
# Create .env file from example and fill your local API key
cp .env.example .env

# Start Web UI (default at http://127.0.0.1:8000)
make dev
```

Hoặc chạy trực tiếp không qua `make`:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload --no-access-log
```

---

## Triển khai cloud và tích hợp GitHub Pages Portfolio

Do GitHub Pages chỉ host tệp tĩnh (HTML/CSS/JS), **FinEco Agent** hỗ trợ kiến trúc tách lớp hoàn toàn miễn phí (**$0/tháng, không cần thẻ tín dụng**): **static UI trên GitHub Pages + Python Docker backend trên Render + lưu trữ vĩnh viễn trên Supabase Storage**. Bạn có thể sử dụng trực tiếp tại [`https://leatuyrbertyk.github.io/fineco-agent`](https://leatuyrbertyk.github.io/fineco-agent) (từ mục **Projects** của Portfolio) mà không cần bật server cục bộ, vẫn giữ đầy đủ 100% tính năng Hybrid RAG, Python Quant Sandbox, biên dịch Typst PDF và xuất DOCX/LaTeX.

```mermaid
flowchart LR
    G["GitHub Pages Portfolio<br/>leatuyrbertyk.github.io/fineco-agent<br/>(config.js + bridge.js + workbench)"] -- "HTTPS + CORS + SSE<br/>Bearer APP_ACCESS_KEY" --> B["Render Free Web Service (Docker)<br/>FastAPI + SQLite WAL/FTS5<br/>Typst 0.13.1 + Pandoc + Graphviz"]
    B <-- "Startup Restore +<br/>Incremental MD5 Sync" --> S["Supabase Storage (Free 1 GB)<br/>Private Bucket: fineco-agent<br/>fineco_agent.db + workspace/"]
```

### Tóm tắt giới hạn gói miễn phí ($0/tháng)

| Thành phần | Nền tảng | Hạn mức Free | Lưu ý vận hành |
| :--- | :--- | :--- | :--- |
| **Frontend tĩnh** | GitHub Pages | Miễn phí không giới hạn cho repo công khai | Tự build và deploy qua GitHub Actions khi push lên `main` |
| **Backend Docker** | Render Web Service (Free) | 750 giờ/tháng, không cần thẻ, không hết hạn sau 30 ngày | Tự ngủ sau 15 phút không dùng, đánh thức trong ~40-50s; ổ đĩa container bị reset sau mỗi lần restart |
| **Lưu trữ bền vững** | Supabase Storage (Free) | 1 GB dung lượng, đăng nhập GitHub không cần thẻ | Tự khôi phục `fineco_agent.db` + `workspace/` mỗi khi Render khởi động; tạm dừng project nếu 7 ngày hoàn toàn không có traffic (bấm **Restore** 1 lần là chạy lại) |

> **Tại sao cần kết hợp Render và Supabase?** Gói Free của Render có hệ thống tệp tạm (*ephemeral filesystem*), nghĩa là toàn bộ SQLite DB và thư mục `workspaces/` bên trong container sẽ bị xóa sạch mỗi khi Render restart hoặc redeploy. Khi bật đồng bộ **Supabase Storage**, toàn bộ dữ liệu dự án được sao lưu tăng dần lên private bucket `fineco-agent` và tự động tải ngược lại container ngay khi Render thức dậy.

---

### Bước 1: Cài đặt Supabase Storage (lưu trữ vĩnh viễn 1 GB miễn phí - ~3 phút)

#### 1.1. Tạo tài khoản và project trên Supabase (không cần thẻ tín dụng)

1. Truy cập [supabase.com](https://supabase.com) -> bấm **Start your project** -> chọn **Continue with GitHub**.
2. Nếu đây là lần đầu đăng nhập, tạo một Organization bất kỳ (ví dụ tên cá nhân của bạn), sau đó bấm **New project**.
3. Điền thông tin tạo project:
   - **Project name:** đặt tên gợi nhớ, ví dụ `fineco-agent-storage`.
   - **Database password:** đặt một mật khẩu mạnh bất kỳ (FinEco Agent chỉ dùng Storage API nên không dùng trực tiếp mật khẩu Postgres này, nhưng Supabase yêu cầu nhập khi khởi tạo).
   - **Region:** chọn vùng gần nhất để giảm độ trễ (khuyến nghị **Southeast Asia (Singapore) - `ap-southeast-1`**).
   - **Pricing plan:** đảm bảo đang chọn **Free - $0/month**.
4. Bấm **Create new project** và chờ 1-2 phút đến khi project chuyển sang trạng thái **Active**.

#### 1.2. Lấy `SUPABASE_URL`

1. Ở thanh menu bên trái của Supabase Dashboard, chọn **Project Settings** (biểu tượng bánh răng ở góc dưới trái).
2. Vào mục **Data API** -> copy giá trị **Project URL**, có dạng:

   ```text
   https://<project-ref>.supabase.co
   ```

   *(Mẹo nhanh: nhìn thẳng lên thanh địa chỉ trình duyệt `https://supabase.com/dashboard/project/<project-ref>/...` - phần `<project-ref>` chính là mã project của bạn. Không thêm dấu `/` ở cuối URL).*

#### 1.3. Lấy `SUPABASE_SECRET_KEY` (chú ý chọn đúng loại khóa)

1. Vẫn trong **Project Settings**, chuyển sang mục **API Keys**.
2. Tại nhóm **Secret keys** (giao diện API key mới của Supabase), bấm **Reveal / Copy** khóa có tiền tố `sb_secret_...` (nếu chưa có sẵn, bấm tạo mới một secret key).
   - *Hoặc (nếu dùng khóa cũ):* chuyển sang tab **Legacy anon, service_role API keys** và copy khóa **`service_role`** dạng JWT 3 đoạn (`eyJhbGci...`).
   - Backend [`app/services/supabase_sync.py`](app/services/supabase_sync.py) tự động phân biệt hai định dạng khóa: với `sb_secret_...` chỉ gửi qua header `apikey` (tránh lỗi `401 Invalid JWT`), còn với JWT `service_role` gửi kèm cả `apikey` và `Authorization: Bearer`.

> **Cảnh báo bảo mật và cấu hình:**
>
> - **Không** dùng `Publishable key` (`sb_publishable_...`) hay khóa `anon` - các khóa công khai này không có quyền đọc/ghi private bucket và sẽ gây lỗi `403`/`401`.
> - **Không** commit `SUPABASE_SECRET_KEY` vào Git; chỉ khai báo trong `.env` cục bộ (đã gitignore) và trong mục Environment Variables của Render.

#### 1.4. Kiểm tra private bucket `fineco-agent`

Bạn **không cần tạo bucket thủ công** trên giao diện Supabase. Ngay lần đầu đồng bộ (`make push-supabase` hoặc khi Render khởi động), FinEco Agent tự gọi API tạo private bucket tên `fineco-agent` (`public: false`). Cấu trúc lưu trữ trên bucket sẽ có dạng:

```text
fineco-agent/                      # Private bucket (chỉ truy cập được bằng Secret Key)
├── fineco_agent.db                # Bản snapshot SQLite an toàn WAL (tạo bằng sqlite3.backup)
├── _sync_manifest.json            # Bảng đối chiếu mã băm MD5 để chỉ tải/upload file thay đổi
└── workspace/                     # Toàn bộ dự án (sources/, drafts/, assets/, state/, output/)
                                   # (Tự bỏ qua cache tạm output/preview/ để tiết kiệm băng thông)
```

#### 1.5. Đẩy toàn bộ dự án từ máy local lên Supabase trước khi deploy (khuyến nghị)

1. Mở file `.env` trong thư mục gốc `FinEco-Agent` trên máy cá nhân và điền thông tin Supabase vừa lấy:

   ```dotenv
   SUPABASE_SYNC_ENABLED=true
   SUPABASE_URL=https://<project-ref>.supabase.co
   SUPABASE_SECRET_KEY=sb_secret_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
   SUPABASE_BUCKET=fineco-agent
   SUPABASE_DB_KEY=fineco_agent.db
   SUPABASE_WORKSPACE_FOLDER=workspace
   ```

2. Chạy lệnh đẩy dữ liệu local (`workspaces/scholar_agent.db` và toàn bộ thư mục `workspaces/`) lên cloud:

   ```bash
   make push-supabase
   ```

3. Kiểm tra terminal in ra `'synced': True` kèm số file đã upload (`db_uploaded: True`). Mở **Supabase Dashboard -> Storage -> `fineco-agent`** để xác nhận đã thấy `fineco_agent.db`, `_sync_manifest.json` và thư mục `workspace/`.
4. Về sau, bất cứ khi nào muốn kéo bản mới nhất từ cloud về máy local để làm việc offline, chỉ cần chạy:

   ```bash
   make pull-supabase
   ```

---

### Bước 2: Deploy backend Docker lên Render (miễn phí 1-click - ~5 phút)

#### 2.1. Tạo web service từ Blueprint [`render.yaml`](render.yaml)

1. Truy cập [dashboard.render.com](https://dashboard.render.com) -> đăng nhập bằng **GitHub** (gói Free không yêu cầu thẻ tín dụng).
2. Mở trang [Render Blueprints](https://dashboard.render.com/blueprints) -> bấm **New Blueprint Instance**.
3. Chọn repository **`FinEco-Agent`** (nếu lần đầu dùng Render, cấp quyền đọc repo cho Render GitHub App).
4. Render sẽ tự động phát hiện file [`render.yaml`](render.yaml) và cấu hình sẵn toàn bộ dịch vụ:
   - **Service name:** `fineco-agent-backend` (URL mặc định: `https://fineco-agent-backend.onrender.com`)
   - **Runtime:** `Docker` - build từ [`Dockerfile`](Dockerfile) đã cài sẵn Python 3.11, **Typst CLI `0.13.1`**, **Pandoc**, **Graphviz**, và font tiếng Việt (`fonts-dejavu-core`, `fonts-liberation`, `fonts-noto-core`).
   - **Plan:** `Free`
   - **Health check path:** `/health`
   - **Biến cấu hình sẵn:** `PORT=10000`, `USE_9ROUTER_FOR_PROSE=false` (chuyển toàn bộ tác vụ sang Gemini vì trên cloud không có 9Router local), `CORS_ORIGINS=https://leatuyrbertyk.github.io,http://localhost:4321,http://127.0.0.1:4321`, `SUPABASE_SYNC_ENABLED=true`, `SUPABASE_BUCKET=fineco-agent`, `SUPABASE_DB_KEY=fineco_agent.db`, `SUPABASE_WORKSPACE_FOLDER=workspace`.

#### 2.2. Nhập 4 biến môi trường bí mật bắt buộc

Trong màn hình tạo Blueprint (hoặc vào **Render Dashboard -> Service `fineco-agent-backend` -> Environment -> Environment Variables** sau khi tạo), điền đầy đủ 4 biến được đánh dấu `sync: false`:

| Biến môi trường | Bắt buộc | Cách lấy / Giá trị mẫu | Tác dụng |
| :--- | :---: | :--- | :--- |
| `GEMINI_API_KEY` | Có | Lấy tại [Google AI Studio](https://aistudio.google.com/apikey) (`AIza...`). Có thể thêm biến `GEMINI_API_KEYS` (nhiều key cách nhau bởi dấu `,`) để xoay vòng tránh lỗi 429 | Cung cấp LLM chính cho mọi giai đoạn phân tích, lập kế hoạch, viết và phản biện |
| `APP_ACCESS_KEY` | Khuyến nghị | Tự đặt chuỗi mật khẩu dài `>= 20` ký tự (ví dụ tạo bằng `openssl rand -base64 24`) | Kích hoạt middleware khóa toàn bộ `/api/*`; ngăn người lạ xem dự án cá nhân hoặc tiêu tốn quota Gemini |
| `SUPABASE_URL` | Có (để lưu bền vững) | `https://<project-ref>.supabase.co` (lấy ở Bước 1.2) | Địa chỉ Supabase Storage dùng restore và backup tự động |
| `SUPABASE_SECRET_KEY` | Có (để lưu bền vững) | `sb_secret_...` hoặc legacy `service_role` JWT (lấy ở Bước 1.3) | Quyền đọc/ghi private bucket `fineco-agent` |

> **Nếu bạn dùng tên miền Portfolio khác `leatuyrbertyk.github.io`:** sửa thêm biến `CORS_ORIGINS` trên Render thành đúng origin của bạn (không có dấu `/` ở cuối, nhiều origin cách nhau bởi dấu phẩy), ví dụ: `https://ten-cua-ban.github.io,http://localhost:4321`.

#### 2.3. Chờ build Docker và xác minh triển khai thành công

1. Bấm **Apply** (hoặc **Save, rebuild, and deploy** nếu sửa biến môi trường sau). Lần build Docker đầu tiên thường mất **3-5 phút**.
2. Khi trạng thái chuyển sang màu xanh **Live**, mở tab **Logs** của service trên Render và xác nhận dòng log khôi phục dữ liệu từ Supabase:

   ```text
   Restored from Supabase bucket 'fineco-agent': db=True (fineco_agent.db), workspace_files=...
   ```

3. Kiểm tra endpoint sức khỏe `/health` (không cần khóa, an toàn để mở công khai):

   ```bash
   curl https://fineco-agent-backend.onrender.com/health
   ```

   Kết quả mong đợi:

   ```json
   {
     "status": "ok",
     "app": "FinEco Agent",
     "auth_required": true,
     "typst_available": true,
     "pandoc_available": true,
     "storage_sync": { "enabled": true, "provider": "supabase" }
   }
   ```

4. Kiểm tra xác thực khóa chủ sở hữu `/api/auth/verify` và trạng thái Supabase Sync chi tiết:

   ```bash
   curl -H "Authorization: Bearer <APP_ACCESS_KEY>" \
     https://fineco-agent-backend.onrender.com/api/auth/verify
   ```

   Nếu trả về `"authenticated": true`, `storage_sync.last_restore_at` có thời gian gần nhất và `"last_error": null` thì toàn bộ backend Render + Supabase đã sẵn sàng.

---

### Bước 3: Kết nối với GitHub Pages Portfolio và vận hành hàng ngày

#### 3.1. Gắn URL Render vào repo Portfolio

1. Mở file `public/fineco-agent/config.js` trong repo `portfolio` và cập nhật đúng URL Render của bạn (không có dấu `/` cuối):

   ```js
   window.__FINECO_DEFAULT_BACKEND_URL__ = "https://fineco-agent-backend.onrender.com";
   ```

2. Commit và push lên nhánh `main` của repo `portfolio` để GitHub Actions tự động triển khai lên GitHub Pages.

#### 3.2. Trải nghiệm giữa chế độ khách (Demo View) và chủ sở hữu (Owner mode)

Mở [`https://leatuyrbertyk.github.io/fineco-agent`](https://leatuyrbertyk.github.io/fineco-agent):

- **Với khách ghé thăm:** Giao diện Dark Slate hiển thị đầy đủ ở chế độ **Demo View** (không bật popup chặn màn hình). Mọi thao tác ghi hoặc truy cập `/api/*` không có khóa đều bị chặn `401 Unauthorized`.
- **Với chủ sở hữu:**
  1. Bấm nút **`Demo View · Owner Login`** ở góc trên bên phải thanh tiêu đề.
  2. Nhập mật khẩu `APP_ACCESS_KEY` đã cấu hình trên Render -> bấm **Mở khóa**.
  3. Trình duyệt lưu khóa vào `localStorage` (`fineco_agent_owner_key_v1`) và [`bridge.js`](https://github.com/LeatuyrBertyk/LeatuyrBertyk.github.io/blob/main/public/fineco-agent/bridge.js) tự động đính kèm `Authorization: Bearer ...` cho mọi lệnh `fetch` cùng `?access_key=...` cho SSE `EventSource`, ảnh preview SVG và file export PDF/DOCX/LaTeX.
  4. Khi dùng trên máy tính công cộng, bấm vào trạng thái **`Owner · fineco-agent-backend.onrender.com`** -> chọn **Đăng xuất** để xóa khóa khỏi trình duyệt.
- **Đổi nhanh sang backend local khi phát triển:** Mở mục **Nâng cao: Đổi Server URL** trong popover và bấm **Dùng local (`127.0.0.1:8000`)**, hoặc truy cập trực tiếp qua query string `https://leatuyrbertyk.github.io/fineco-agent?backend=http://127.0.0.1:8000`.

#### 3.3. Cơ chế đồng bộ tự động giữa Render và Supabase

Khi chạy trên Render, vòng đời dữ liệu hoàn toàn tự động:

- **Lúc khởi động (startup restore):** Tải `fineco_agent.db` và các tệp trong `workspace/` song song bằng 8 luồng (bỏ qua tệp đã khớp MD5).
- **Sau mỗi thao tác ghi (post-write debounce):** Mọi request `POST` / `PUT` / `PATCH` / `DELETE` thành công tới `/api/*` tự đặt lịch backup sau `2` giây.
- **Định kỳ (periodic sync):** Quét thay đổi tăng dần mỗi `30` giây (`SUPABASE_SYNC_INTERVAL_SEC`) để giữ an toàn dữ liệu khi pipeline chạy dài.
- **Khi container ngủ hoặc redeploy (graceful shutdown):** Bắt tín hiệu `SIGTERM` và thực hiện flush lần cuối (`stop_and_flush`) trước khi dừng container.
- **Ép đồng bộ tức thì qua API (tùy chọn):**

  ```bash
  curl -X POST -H "Authorization: Bearer <APP_ACCESS_KEY>" \
    https://fineco-agent-backend.onrender.com/api/storage/sync
  ```

---

### Bước 4: Đồng bộ giao diện sang Portfolio sau khi chỉnh UI

Mỗi khi cập nhật `templates/index.html` hoặc tài nguyên trong `static/`, chạy lệnh sau để biên dịch lại gói giao diện tĩnh sang repo `portfolio` (tự chuyển đường dẫn `/static/` sang `./static/` và nhúng `../config.js`, `../bridge.js`):

```bash
make sync-portfolio
```

Sau đó vào thư mục `../portfolio`, kiểm tra thay đổi ở `public/fineco-agent/workbench/`, rồi commit và push lên GitHub Pages.

---

### Xử lý sự cố thường gặp

- **Render báo "Server offline" hoặc tải chậm 40-50 giây ở lần mở đầu tiên:** Gói Free của Render tự cho container ngủ sau 15 phút không có truy cập. Giao diện Portfolio đã cài timeout `65` giây để chờ đánh thức; nếu quá giờ do cold start lần đầu, chỉ cần đợi thêm vài giây rồi bấm **Mở khóa** lại.
- **Đăng nhập Owner báo sai mật khẩu (`401 Unauthorized`):** Kiểm tra lại `APP_ACCESS_KEY` trên Render (đảm bảo không dính khoảng trắng thừa ở đầu/cuối) và chắc chắn bạn đã bấm **Save & Deploy** sau khi thay đổi biến môi trường.
- **Render log báo lỗi `401 Invalid JWT` hoặc `403` từ Supabase:** Kiểm tra xem `SUPABASE_SECRET_KEY` có đang dùng nhầm `Publishable key` (`sb_publishable_...`) hoặc `anon` key không - bắt buộc phải dùng **Secret key (`sb_secret_...`)** hoặc legacy **`service_role`**. Đồng thời kiểm tra `SUPABASE_URL` phải đúng dạng `https://<project-ref>.supabase.co`.
- **Trình duyệt báo lỗi CORS khi mở `/fineco-agent`:** Kiểm tra biến `CORS_ORIGINS` trên Render có chứa chính xác domain đang mở (không có dấu `/` ở cuối), ví dụ `https://leatuyrbertyk.github.io`.
- **Supabase tạm dừng project sau 7 ngày không có truy cập:** Đăng nhập [Supabase Dashboard](https://supabase.com/dashboard) -> chọn project -> bấm **Restore project** (mất 1-2 phút, toàn bộ dữ liệu trong bucket vẫn nguyên vẹn). Sau đó mở lại `/fineco-agent` hoặc restart nhẹ service trên Render.
- **Dùng song song máy local và cloud không bị ghi đè dữ liệu:** Trước khi chuyển từ máy local lên cloud, chạy `make push-supabase`; trước khi quay về làm việc trên máy local sau khi đã chỉnh sửa trên cloud, chạy `make pull-supabase`.

---

### Cách 2: Deploy Docker trên VPS hoặc cloud khác (Railway, Fly.io, Hugging Face Spaces PRO)

Bạn có thể chạy trực tiếp [`Dockerfile`](Dockerfile) trên bất kỳ máy chủ Docker nào:

```bash
docker build -t fineco-agent .
docker run -p 7860:7860 \
  -e GEMINI_API_KEY=your_gemini_key \
  -e APP_ACCESS_KEY=your_strong_owner_password \
  -e CORS_ORIGINS=https://leatuyrbertyk.github.io \
  -e SUPABASE_URL=https://<project-ref>.supabase.co \
  -e SUPABASE_SECRET_KEY=sb_secret_... \
  fineco-agent
```

---

## Cấu hình biến môi trường

Sau khi sao chép [`.env.example`](.env.example) thành `.env` và cấu hình theo nhu cầu, để an toàn, toàn bộ file `.env`, `.env.*`, `.secrets/` (gồm Google OAuth `google_credentials.json`, `google_token.json`), `workspaces/*.db` và `runs/` đều đã được chặn trong [`.gitignore`](.gitignore).

| Biến môi trường | Mặc định | Mô tả |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` / `GEMINI_API_KEYS` | _(trống)_ | API key Google Gemini (hỗ trợ danh sách nhiều key cách nhau bởi dấu phẩy để tự động xoay vòng khi gặp 429/503) |
| `MODEL_DATA_CODE` | `gemini-2.5-flash` | Model Gemini cho bóc tách dữ liệu, lập kế hoạch, dàn ý và sinh code định lượng |
| `MODEL_FAST` / `MODEL_SMART` | `gemini-2.5-flash` | Model Gemini cho các tác vụ nhanh / suy luận |
| `MODEL_FALLBACKS` | `gemini-2.5-flash,gemini-2.5-flash-lite` | Danh sách model dự phòng theo thứ tự ưu tiên |
| `USE_9ROUTER_FOR_PROSE` | `true` (Docker/Render: `false`) | Bật/tắt định tuyến viết văn, tranh biện và phản biện qua 9Router + Hermes |
| `NINE_ROUTER_BASE_URL` | `http://localhost:20128/v1` | Endpoint OpenAI-compatible của 9Router cục bộ |
| `NINE_ROUTER_API_KEY` | `9router` | Token xác thực 9Router |
| `HERMES_PROSE_MODEL` | `nousresearch/hermes-3-llama-3.1-70b` | Model Hermes dùng cho soạn thảo văn phong học thuật |
| `OPENAI_COMPAT_*` / `PROSE_WRITER_*` | _(trống)_ | Provider OpenAI-compatible tùy chọn dùng cho viết văn hoặc dự phòng |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Địa chỉ và cổng máy chủ FastAPI (Docker mặc định `0.0.0.0` / `7860`; Render `10000`) |
| `CORS_ORIGINS` | `https://leatuyrbertyk.github.io,...` | Danh sách origin được phép gọi API/SSE xuyên miền từ giao diện tĩnh GitHub Pages (cách nhau bởi dấu phẩy, không có `/` cuối) |
| `APP_ACCESS_KEY` | _(trống)_ | Mật khẩu chủ sở hữu khóa toàn bộ `/api/*` (`Authorization: Bearer` / `X-Access-Key` / `?access_key=`) khi deploy công khai trên cloud |
| `SUPABASE_SYNC_ENABLED` | `true` | Bật/tắt đồng bộ Supabase Storage (chỉ kích hoạt thực sự khi có đủ `SUPABASE_URL` và `SUPABASE_SECRET_KEY`) |
| `SUPABASE_URL` | _(trống)_ | Project URL của Supabase (`https://<project-ref>.supabase.co`) |
| `SUPABASE_SECRET_KEY` / `SUPABASE_SERVICE_ROLE_KEY` | _(trống)_ | Secret key mới (`sb_secret_...`) hoặc legacy `service_role` JWT để đọc/ghi private bucket |
| `SUPABASE_BUCKET` | `fineco-agent` | Tên private bucket Supabase dùng lưu `fineco_agent.db` và `workspace/` (tự tạo nếu chưa tồn tại) |
| `SUPABASE_PREFIX` | _(trống)_ | Tiền tố thư mục tùy chọn bên trong bucket (hữu ích nếu dùng chung bucket cho nhiều môi trường) |
| `SUPABASE_DB_KEY` / `SUPABASE_WORKSPACE_FOLDER` | `fineco_agent.db` / `workspace` | Tên đối tượng snapshot SQLite và thư mục workspace bên trong bucket |
| `SUPABASE_SYNC_INTERVAL_SEC` | `30` | Chu kỳ đồng bộ tăng dần theo giây (tối thiểu `5` giây) |

> Bạn cũng có thể cập nhật API key và cấu hình model trực tiếp trên giao diện **Settings** của Web UI, được lưu vào SQLite cục bộ, ưu tiên cao hơn `.env`.

---

## Danh sách lệnh

### Dùng `Makefile` (khuyến nghị)

```bash
make help          # Show all supported commands
make venv          # Create new virtual environment
make install       # Install package and dependencies from pyproject.toml
make dev           # Start Web UI with developer mode (auto-reload)
make run           # Start Web UI with stable mode
make test          # Run all pytest suite
make eval          # Run offline regression evaluation (k=3)
make mcp-stdio     # Start MCP Server via protocol stdio
make mcp-http      # Start MCP Server via streamable_http (default port :8765)
make sync-portfolio # Render static Web UI bundle into ../portfolio/public/fineco-agent/workbench
make push-supabase  # Upload local SQLite DB & workspaces/ to Supabase Storage
make pull-supabase  # Download latest SQLite DB & workspaces/ from Supabase Storage
make check-syntax  # Check syntax of all Python source code
make clean         # Delete __pycache__ and test cache
```

### Chạy trực tiếp bằng Python CLI

```bash
# Start Web Server
python -m app.main --host 127.0.0.1 --port 8000 --reload

# Start MCP Server (stdio or streamable HTTP)
python mcp_server.py --transport stdio
python mcp_server.py --transport streamable_http --host 127.0.0.1 --port 8765

# Run Offline Eval & Regression Harness
python -m evals.run_eval --k 3 --baseline evals/baseline.json

# Run test scripts (Deterministic Skill Verifiers)
python skills/finecon-academic-authoring/scripts/check_citations.py draft.md references.bib
python skills/finecon-academic-authoring/scripts/check_ngram_overlap.py draft.md source1.txt source2.txt
python skills/academic-prose-humanizer/scripts/check_word_budget.py draft.md 600
```

---

## Đánh giá offline và bảo mật

Bộ đánh giá tại `evals/` chạy hoàn toàn offline không tốn token thật để kiểm tra chống hồi quy trên 10 tình huống chuẩn hóa (`evals/cases.json`), bao gồm:

- Recall@3 & Citation Accuracy (`100%`)
- Abstention Rate (`100%` khi dữ liệu nguồn không đề cập)
- Trajectory Pass (kiểm chứng `trace.jsonl`)
- Injection Blocked (`100%` chặn prompt injection từ PDF RAG, web search và user input)
- $\text{pass}^\text{k}$, Avg Tokens và Latency p95 so với `evals/baseline.json`
