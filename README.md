# FinEco Agent

> AI Agent hỗ trợ soạn thảo tài liệu học thuật chuyên sâu cho các khối ngành Kinh tế, Tài chính, Ngân hàng và Quản trị Kinh doanh, xây dựng theo kiến trúc **`Agent = Model + Harness`**, chạy local-first.

---

## Mục lục

- [Tổng quan kiến trúc AI + Harness](#tổng-quan-kiến-trúc-ai--harness)
- [Tính năng nổi bật](#tính-năng-nổi-bật)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Yêu cầu hệ thống](#yêu-cầu-hệ-thống)
- [Chạy nhanh bằng 1 file thực thi (One-Click)](#chạy-nhanh-bằng-1-file-thực-thi-one-click)
- [Cài đặt và khởi chạy từ mã nguồn](#cài-đặt-và-khởi-chạy-từ-mã-nguồn)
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
├── launcher.py                  # Entrypoint chạy 1 chạm (tự mở trình duyệt, hỗ trợ PyInstaller)
├── packaging/                   # Cấu hình PyInstaller (.spec) & script đóng gói đa nền tảng
├── .github/workflows/           # GitHub Actions tự build file chạy Linux / Windows / macOS
├── mcp_server.py                # MCP Server (stdio & streamable_http) với SHA-256 Tool Pinning
├── evals/                       # Bộ kiểm thử hồi quy offline (cases.json, baseline.json, run_eval.py)
├── skills/                      # Kỹ năng Progressive Disclosure (finecon-academic-authoring, academic-prose-humanizer)
├── templates/                   # Giao diện Web UI, template Typst/LaTeX/DOCX, Lua filter
├── static/                      # JS (Alpine.js + HTMX + SSE) & CSS giao diện Dark Slate
├── tests/                       # Bộ unit & integration tests (Phase 1 -> Phase 15)
├── AGENTS.md                    # Quy tắc bất biến của Harness (nạp vào Static Prefix)
├── Makefile                     # Tập lệnh chuẩn hóa cho phát triển, kiểm thử, eval, build & MCP
├── requirements.txt             # Danh sách thư viện Python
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

## Chạy nhanh bằng 1 file thực thi (One-Click)

Bạn có thể đóng gói toàn bộ **FinEco Agent** thành **1 file thực thi độc lập duy nhất** (`dist/FinEco-Agent` trên Linux/macOS hoặc `dist/FinEco-Agent.exe` trên Windows) để chia sẻ cho mọi người dùng ngay mà không cần cài Python hay thư viện:

```bash
# 1. Cài PyInstaller (chỉ cần 1 lần trên máy build)
.venv/bin/pip install pyinstaller

# 2. Đóng gói 1 file chạy độc lập (tự tích hợp sẵn Typst nếu máy có)
make build-exe
# Hoặc: python packaging/build.py --clean
# Trên Linux có thể kèm --install-desktop để thêm biểu tượng vào menu ứng dụng
```

### Cách người dùng sử dụng file đã đóng gói

- **Chạy 1 chạm**: Nhấp đúp vào `FinEco-Agent` (Linux/macOS) hoặc `FinEco-Agent.exe` (Windows) — ứng dụng sẽ tự chọn cổng trống (`8000` hoặc kế tiếp), khởi động máy chủ cục bộ và **tự động mở trình duyệt**. Nếu FinEco Agent đang chạy sẵn, bấm lại sẽ tự mở lại tab trình duyệt thay vì báo lỗi trùng cổng.
- **Dữ liệu & API Key**: Mặc định lưu gọn tại thư mục người dùng (`~/.local/share/FinEco-Agent` trên Linux, `%LOCALAPPDATA%\FinEco-Agent` trên Windows, `~/Library/Application Support/FinEco-Agent` trên macOS). Bạn có thể nhập Gemini/OpenAI API key trực tiếp trên giao diện **Settings**, hoặc chạy với `--portable` để lưu toàn bộ dữ liệu vào thư mục `fineco_data/` ngay cạnh file chạy.
- **Tự động build đa nền tảng (Windows / Linux / macOS)**: Repo đã tích hợp workflow [`.github/workflows/build-release.yml`](.github/workflows/build-release.yml) — chỉ cần chạy tay trong tab **GitHub Actions** (`Run workflow`) hoặc đẩy tag `v1.0.0` để tự động xuất file chạy cho cả 3 hệ điều hành.

---

## Cài đặt và khởi chạy từ mã nguồn

```bash
# 1. Create virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 2. Create .env file from example and fill your local API key
cp .env.example .env

# 3. Start Web UI (default at http://127.0.0.1:8000)
make dev
```

Hoặc chạy trực tiếp không qua `make`:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

---

## Cấu hình biến môi trường

Sau khi sao chép [`.env.example`](.env.example) thành `.env` và cấu hình theo nhu cầu, để an toàn, toàn bộ file `.env`, `.env.*`, `.secrets/` (gồm Google OAuth `google_credentials.json`, `google_token.json`), `workspaces/*.db` và `runs/` đều đã được chặn trong [`.gitignore`](.gitignore).

| Biến môi trường                      | Mặc định                              | Mô tả                                                                                                          |
| ------------------------------------ | ------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `GEMINI_API_KEY` / `GEMINI_API_KEYS` | _(trống)_                             | API key Google Gemini (hỗ trợ danh sách nhiều key cách nhau bởi dấu phẩy để tự động xoay vòng khi gặp 429/503) |
| `MODEL_DATA_CODE`                    | `gemini-3.8-flash`                    | Model Gemini cho bóc tách dữ liệu, lập kế hoạch, dàn ý và sinh code định lượng                                 |
| `MODEL_FAST` / `MODEL_SMART`         | `gemini-2.5-flash`                    | Model Gemini cho các tác vụ nhanh / suy luận                                                                   |
| `MODEL_FALLBACKS`                    | `gemini-2.5-flash-lite`               | Danh sách model dự phòng theo thứ tự ưu tiên                                                                   |
| `USE_9ROUTER_FOR_PROSE`              | `true`                                | Bật/tắt định tuyến viết văn, tranh biện và phản biện qua 9Router + Hermes                                      |
| `NINE_ROUTER_BASE_URL`               | `http://localhost:20128/v1`           | Endpoint OpenAI-compatible của 9Router cục bộ                                                                  |
| `NINE_ROUTER_API_KEY`                | `9router`                             | Token xác thực 9Router                                                                                         |
| `HERMES_PROSE_MODEL`                 | `nousresearch/hermes-3-llama-3.1-70b` | Model Hermes dùng cho soạn thảo văn phong học thuật                                                            |
| `OPENAI_COMPAT_*` / `PROSE_WRITER_*` | _(trống)_                             | Provider OpenAI-compatible tùy chọn dùng cho viết văn hoặc dự phòng                                            |
| `HOST` / `PORT`                      | `127.0.0.1` / `8000`                  | Địa chỉ và cổng máy chủ FastAPI                                                                                |

> Bạn cũng có thể cập nhật API key và cấu hình model trực tiếp trên giao diện **Settings** của Web UI, được lưu vào SQLite cục bộ, ưu tiên cao hơn `.env`.

---

## Danh sách lệnh

### Dùng `Makefile` (khuyến nghị)

```bash
make help          # Show all supported commands
make venv          # Create new virtual environment
make install       # Install all dependencies from requirements.txt
make dev           # Start Web UI with developer mode (auto-reload)
make run           # Start Web UI with stable mode
make build-exe     # Build standalone one-click executable in dist/FinEco-Agent
make test          # Run all pytest suite
make eval          # Run offline regression evaluation (k=3)
make mcp-stdio     # Start MCP Server via protocol stdio
make mcp-http      # Start MCP Server via streamable_http (default port :8765)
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
