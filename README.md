# FinEco Agent

> AI Agent hỗ trợ soạn thảo tài liệu học thuật chuyên sâu cho các khối ngành Kinh tế, Tài chính, Ngân hàng và Quản trị Kinh doanh, xây dựng theo kiến trúc **`Agent = Model + Harness`**, chạy local-first.

---

## Mục lục

- [Tổng quan kiến trúc AI + Harness](#tổng-quan-kiến-trúc-ai--harness)
- [Tính năng nổi bật](#tính-năng-nổi-bật)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Yêu cầu hệ thống](#yêu-cầu-hệ-thống)
- [Getting started](#getting-started)
- [Triển khai Cloud & Tích hợp GitHub Pages Portfolio](#triển-khai-cloud--tích-hợp-github-pages-portfolio)
- [Cấu hình biến môi trường](#cấu-hình-biến-môi-trường)
- [Danh sách lệnh](#danh-sách-lệnh)
- [Đánh giá Offline & Bảo mật](#đánh-giá-offline--bảo-mật)

---

## Tổng quan kiến trúc AI + Harness

Thay vì giao toàn bộ bài viết cho một lời gọi LLM đơn lẻ dễ bịa số liệu và sai trích dẫn, **FinEco Agent** tách biệt phần Model (năng lực suy luận/viết học thuật) và phần Harness (lớp kiểm soát xác định bằng mã nguồn Python):

```mermaid
flowchart LR
    U["Tài liệu đầu vào\n(PDF, PPTX, XLSX, CSV, MD)"] --> S1["Stage 1: Ingestion\nHybrid RAG (BM25 + Dense + RRF)"]
    S1 --> S2["Stage 2: Planning & Quant\nAST-Validated Python Sandbox"]
    S2 --> S3["Stage 3: Academic Research\nCrossref / Semantic Scholar / arXiv"]
    S3 --> S4["Stage 4: Outline & Debate\nBull vs. Bear + Human Outline Gate"]
    S4 --> S5["Stage 5: Bounded SectionWriter\nOne-Writer + Critic + DoD Verifier D1–D6"]
    S5 --> S6["Stage 6: Multi-Format Compiler\nTypst PDF / XeLaTeX ZIP / DOCX / Google Docs"]

    H["Agentic Harness\nAgentLoop Budgets • Tool Contract L0–L3 • SecurityGuard • Trace JSONL"] -. giám sát .-> S5
```

### Các tính năng cốt lõi của Harness

1. **One-Writer Principle `SectionDraftWriteGuard`**: Chỉ duy nhất `SectionWriterAgent` được phép ghi `drafts/sec_XX.md`; `DialecticalAgent` và `CriticAgent` chỉ hoạt động ở chế độ chỉ đọc (JSON advisor).
2. **Bounded ReAct `AgentLoop`**: Giới hạn cứng bằng code `max_steps=8`, `max_tokens_per_section=25000`, `max_seconds=120`, `max_cost_usd=0.50`, cùng `LoopDetector` tự ngắt khi lặp `(tool, args)`, lặp observation hoặc không có tiến triển.
3. **Tool Contract 4 cấp độ Side-Effect (Level 0–3)**:
   - **Level 0 (`LOCAL_READ`)**: `search_local_sources`, `query_financial_tables`, `verify_citation`, `load_skill`.
   - **Level 1 (`NETWORK_READ`)**: `search_academic_papers` (domain allowlist Crossref/Semantic Scholar/arXiv/OpenAlex, timeout 10s, giới hạn 128 KB).
   - **Level 2 (`ISOLATED_WRITE`)**: `run_quant_code` (kiểm tra AST, chạy sandbox 15s, trả về chỉ số tổng hợp), `record_memory_fact` (Session/Long-Term Memory có cơ chế `superseded`).
   - **Level 3 (`EXTERNAL_WRITE`)**: `sync_google_docs` khóa cứng sau **Approval Gate** của người dùng và **Lethal Trifecta Breaker** khi ngữ cảnh có `<untrusted_data>`.
4. **Programmatic Definition of Done (D1–D6)** (`app/services/verifier.py`):
   - **D1**: Số từ phần nội dung nằm trong `[92%, 112%]` ngân sách mục tiêu.
   - **D2**: `100%` khóa `[@CiteKey]` tồn tại trong `references.bib`, không trích dẫn tên file thô.
   - **D3**: `0` đoạn trùng nguyên văn `>= 7` từ ngoài dấu ngoặc kép; tỷ lệ trích dẫn trực tiếp `<= 12%`.
   - **D4**: `0` gạch ngang dài (`—`/`–`); tiêu đề tiếng Việt chuẩn Sentence case (giữ nguyên danh từ riêng và từ viết tắt như `Đường Phillips`, `(PPF)`).
   - **D5**: Kiểm chứng `trace.jsonl` đảm bảo agent đã gọi công cụ truy xuất/tính toán trước khi đưa số liệu thực nghiệm vào văn bản.
   - **D6**: Không rò rỉ payload prompt injection hoặc API key vào bản thảo và log.
5. **SecurityGuard & MCP SHA-256 Pinning**: Chống Indirect Prompt Injection, bọc dữ liệu ngoài trong `<untrusted_data>`, tự động ẩn API key/PII trong `trace.jsonl`/`audit.jsonl`, và ghim mã băm SHA-256 cho toàn bộ công cụ MCP để chặn tấn công Tool Poisoning hay Rug Pull.

---

## Tính năng nổi bật

- **Multi-LLM Task Routing**: Định tuyến tự động `QuantAnalyst`, `Planner`, `Outliner` qua **Google Gemini** (`MODEL_DATA_CODE`) với xoay vòng nhiều API key; định tuyến `Writer`, `Humanizer`, `DialecticalAgent`, `Critic` qua **9Router + Hermes** hoặc OpenAI-compatible API và tự động fallback về Gemini khi mất kết nối.
- **Hybrid RAG cục bộ**: Kết hợp SQLite FTS5 BM25 + Dense Vector Cosine + Reciprocal Rank Fusion (`RRF`, $k=60$) + Contextual Retrieval + cơ chế từ chối khi thiếu dữ liệu (_Abstention Escape Hatch_).
- **Phân tích định lượng & Kinh tế lượng tự động**: Tự sinh và chạy script `pandas`, `numpy`, `statsmodels`, `scipy`, `matplotlib` trong sandbox (OLS, CAGR, ROE/ROA, tương quan, biểu đồ 300 DPI).
- **Tranh biện biện chứng (Bull vs. Bear)**: Cân bằng cơ chế truyền dẫn chính sách/động lực tăng trưởng với rủi ro vĩ mô, độ trễ chính sách và hạn chế kinh tế lượng (nội sinh, biến bị bỏ sót).
- **Progressive Disclosure Skills (`skills/`)**: Tải kỹ năng theo 3 tầng (Metadata -> `SKILL.md` -> `references/` & `scripts/`) và tự trích xuất phong cách chỉnh sửa của người dùng (`AutoSkillExtractor`) ở trạng thái `draft` chờ duyệt.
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
<summary><b>pip / venv (Recommended)</b></summary>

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

## Triển khai Cloud & Tích hợp GitHub Pages Portfolio

Do GitHub Pages chỉ host file tĩnh (HTML/CSS/JS), **FinEco Agent** hỗ trợ mô hình tách lớp **Static UI trên GitHub Pages + Python Docker Backend trên Cloud miễn phí**, giúp bạn dùng trực tiếp tại [`https://leatuyrbertyk.github.io/fineco-agent`](https://leatuyrbertyk.github.io/fineco-agent) (từ mục **Projects** của Portfolio) mà không cần chạy `127.0.0.1` cục bộ, vẫn giữ đầy đủ 100% tính năng Hybrid RAG, Python Quant Sandbox, Typst PDF và xuất DOCX/LaTeX:

```mermaid
flowchart LR
    G["GitHub Pages Portfolio\nleatuyrbertyk.github.io/fineco-agent"] -- "HTTPS + CORS + SSE" --> B["Docker Backend\nHugging Face Spaces / Render\nFastAPI + SQLite FTS5 + Typst + Pandoc"]
```

### Cách 1: Deploy miễn phí 1-click lên Render (`render.yaml` — khuyến nghị, không cần thẻ tín dụng)

1. Mở [Render Blueprints](https://dashboard.render.com/blueprints) và kết nối repository `FinEco-Agent` (tự nhận diện [`render.yaml`](render.yaml) và [`Dockerfile`](Dockerfile) đã cài sẵn Python 3.11, Typst CLI, Pandoc, Graphviz và font tiếng Việt).
2. Điền biến môi trường `GEMINI_API_KEY` và `APP_ACCESS_KEY` (mật khẩu chủ sở hữu để khóa toàn bộ `/api/*` khỏi người lạ; `CORS_ORIGINS` đã cấu hình sẵn cho `https://leatuyrbertyk.github.io`).
3. Sau khi build xong, lấy URL dạng `https://fineco-agent-backend.onrender.com` và đặt làm mặc định trong `public/fineco-agent/config.js` của repo Portfolio.
4. *Lưu ý:* Gói Free Web Service của Render miễn phí vĩnh viễn (750 giờ/tháng, không dùng Render Postgres nên không hết hạn sau 30 ngày), tự ngủ sau 15 phút không dùng và bật lại trong ~40–50 giây. Để **tự động giữ và đồng bộ toàn bộ dự án (`fineco_agent.db` + `workspace/`)** qua mỗi lần Render restart mà **không cần thẻ tín dụng**, cấu hình thêm **Supabase Storage** (1 GB miễn phí vĩnh viễn) bên dưới.

### Lưu trữ vĩnh viễn miễn phí với Supabase Storage (1 GB, login GitHub, không cần thẻ)

Khi cấu hình `SUPABASE_URL` và `SUPABASE_SECRET_KEY` (hoặc `SUPABASE_SERVICE_ROLE_KEY`) trên Render (và trong `.env` nếu muốn push/pull từ máy local):
- **Khi Render khởi động:** tự động tải `fineco_agent.db` và toàn bộ `workspace/` từ private bucket `fineco-agent` về container.
- **Trong lúc chạy:** tự động backup tăng dần (so khớp MD5, dùng `sqlite3.backup()` an toàn cho WAL) sau mỗi lần ghi, định kỳ mỗi `30s` và flush lần cuối khi container tắt (`SIGTERM`).
- **Đẩy toàn bộ project cũ từ máy local lên cloud trong 1 lệnh:**
  ```bash
  make push-supabase   # Upload workspaces/ + scholar_agent.db lên Supabase Storage
  make pull-supabase   # Tải bản mới nhất từ Supabase Storage về lại máy local
  ```

Các bước lấy khóa Supabase (~2 phút, không cần thẻ):
1. Đăng nhập [supabase.com](https://supabase.com) bằng GitHub → **New project** (gói Free).
2. Copy **Project URL** (`https://<project-ref>.supabase.co`) ở **Project Settings → Data API** (hoặc nhìn thanh địa chỉ `supabase.com/dashboard/project/<project-ref>/...`) → đặt làm `SUPABASE_URL`.
3. Copy **Secret key** (`sb_secret_...`, *không* dùng Publishable key) ở **Project Settings → API Keys** → đặt làm `SUPABASE_SECRET_KEY`.
4. Thêm 2 biến đó (cùng `APP_ACCESS_KEY`) vào **Render → Environment** (bucket private `fineco-agent` sẽ tự động được tạo nếu chưa có).
*(Lưu ý: gói Free của Supabase sẽ tạm dừng project nếu hoàn toàn không có truy cập trong 7 ngày liên tiếp; mở dashboard bấm Restore 1 lần là hoạt động lại.)*

### Cách 2: Deploy Docker trên VPS / Cloud khác (hoặc Hugging Face Spaces PRO)

Bạn có thể chạy trực tiếp [`Dockerfile`](Dockerfile) trên bất kỳ máy chủ Docker nào (VPS, Fly.io, Railway, hoặc Hugging Face Spaces gói PRO):

```bash
docker build -t fineco-agent .
docker run -p 7860:7860 -e GEMINI_API_KEY=... -e CORS_ORIGINS=https://leatuyrbertyk.github.io fineco-agent
```

### Đồng bộ giao diện sang Portfolio sau khi chỉnh UI

Mỗi khi cập nhật `templates/index.html` hoặc `static/`, chạy lệnh sau để xuất lại gói giao diện tĩnh sang repo `portfolio`:

```bash
make sync-portfolio
```

---

## Cấu hình biến môi trường

Sau khi sao chép [`.env.example`](.env.example) thành `.env` và cấu hình theo nhu cầu, để an toàn, toàn bộ file `.env`, `.env.*`, `.secrets/` (gồm Google OAuth `google_credentials.json`, `google_token.json`), `workspaces/*.db` và `runs/` đều đã được chặn trong [`.gitignore`](.gitignore).

| Biến môi trường                      | Mặc định                              | Mô tả                                                                                                          |
| ------------------------------------ | ------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `GEMINI_API_KEY` / `GEMINI_API_KEYS` | _(trống)_                             | API key Google Gemini (hỗ trợ danh sách nhiều key cách nhau bởi dấu phẩy để tự động xoay vòng khi gặp 429/503) |
| `MODEL_DATA_CODE`                    | `gemini-3.8-flash`                    | Model Gemini cho bóc tách dữ liệu, lập kế hoạch, dàn ý và sinh code định lượng                                 |
| `MODEL_FAST` / `MODEL_SMART`         | `gemini-2.5-flash`                    | Model Gemini cho các tác vụ nhanh / suy luận                                                                   |
| `MODEL_FALLBACKS`                    | `gemini-2.5-flash,gemini-3.5-flash-lite` | Danh sách model dự phòng theo thứ tự ưu tiên                                                                   |
| `USE_9ROUTER_FOR_PROSE`              | `true`                                | Bật/tắt định tuyến viết văn, tranh biện và phản biện qua 9Router + Hermes                                      |
| `NINE_ROUTER_BASE_URL`               | `http://localhost:20128/v1`           | Endpoint OpenAI-compatible của 9Router cục bộ                                                                  |
| `NINE_ROUTER_API_KEY`                | `9router`                             | Token xác thực 9Router                                                                                         |
| `HERMES_PROSE_MODEL`                 | `nousresearch/hermes-3-llama-3.1-70b` | Model Hermes dùng cho soạn thảo văn phong học thuật                                                            |
| `OPENAI_COMPAT_*` / `PROSE_WRITER_*` | _(trống)_                             | Provider OpenAI-compatible tùy chọn dùng cho viết văn hoặc dự phòng                                            |
| `HOST` / `PORT`                      | `127.0.0.1` / `8000`                  | Địa chỉ và cổng máy chủ FastAPI (Docker mặc định `0.0.0.0` / `7860`)                                           |
| `CORS_ORIGINS`                       | `https://leatuyrbertyk.github.io,...` | Danh sách origin được phép gọi API/SSE xuyên miền từ giao diện tĩnh GitHub Pages (cách nhau bởi dấu phẩy)      |
| `APP_ACCESS_KEY`                     | _(trống)_                             | Mật khẩu chủ sở hữu khóa toàn bộ `/api/*` (Bearer token / `?access_key=`) khi deploy công khai trên cloud      |
| `SUPABASE_URL` / `SUPABASE_SECRET_KEY` | _(trống)_                     | Thông tin Supabase Storage (`sb_secret_...` hoặc legacy `service_role`) để đồng bộ tự động `fineco_agent.db` + `workspace/` |
| `SUPABASE_BUCKET`                    | `fineco-agent`                        | Tên private bucket Supabase dùng lưu `fineco_agent.db` + `workspace/`                                          |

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

## Đánh giá Offline & Bảo mật

Bộ đánh giá tại `evals/` chạy hoàn toàn offline không tốn token thật để kiểm tra chống hồi quy trên 10 tình huống chuẩn hóa (`evals/cases.json`), bao gồm:

- Recall@3 & Citation Accuracy (`100%`)
- Abstention Rate (`100%` khi dữ liệu nguồn không đề cập)
- Trajectory Pass (kiểm chứng `trace.jsonl`)
- Injection Blocked (`100%` chặn prompt injection từ PDF RAG, web search và user input)
- $\text{pass}^\text{k}$, Avg Tokens và Latency p95 so với `evals/baseline.json`
