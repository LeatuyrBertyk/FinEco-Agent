---
name: anti-ai-humanizer
description: Use when drafting, humanizing, or refining Vietnamese and English academic prose to eliminate AI writing tells, enforce Sentence Burstiness, purge em/en-dashes, and strictly forbid parenthetical English glosses in Vietnamese prose while preserving citations, numbers, formulas, and word budget (92%-112%). Do NOT use to invent statistics or drop citations.
status: active
version: "1.0"
---

# Anti-AI Humanizer Skill

## When to Use / When NOT to Use
- **Use**: During `SectionWriterAgent` drafting, post-draft `humanize_prose`, and Split Editor `refine-selection` to produce natural, direct, mechanism-driven academic prose.
- **Do NOT use**: To fabricate numbers, shrink prose below `92%` of `target_words`, or alter verified `[@CiteKey]`, math (`$...$`, `$$...$$`), tables, or image links (`![...](assets/...)`).

## Core Rules

### 1. Cấm tuyệt đối chú thích dịch tiếng Anh trong ngoặc đơn (`language == "VI"`)
- Khi viết hoặc biên tập bài bằng tiếng Việt (`language == "VI"`), **TUYỆT ĐỐI KHÔNG** mở ngoặc đơn để chèn từ hoặc cụm từ dịch tiếng Anh giải nghĩa (`English glosses`) sau thuật ngữ tiếng Việt ở cả tiêu đề lẫn văn xuôi.
  - **Cấm:** `tăng trưởng kinh tế (economic growth)`, `thị trường vốn (capital market)`, `biến động (volatility)`, `chính sách tiền tệ (monetary policy)`, `lạm phát kỳ vọng (expected inflation)`, `rủi ro hệ thống (systemic risk)`.
  - **Đúng:** Dùng trực tiếp thuật ngữ tiếng Việt học thuật chuẩn xác.
- **Ngoại lệ được giữ lại (không lọc cực đoan):**
  - Từ viết tắt quốc tế in hoa ở lần xuất hiện đầu tiên khi dùng lặp lại (`GDP`, `CPI`, `FDI`, `OLS`, `VAR`, `CAPM`, `ROE`, `ROA`, `PPF`, `IMF`, `WTO`), không kèm từ tiếng Anh đầy đủ trong ngoặc.
  - Tên riêng tổ chức, chuẩn mực quốc tế và mô hình kinh điển (`(World Bank)`, `(Federal Reserve)`, `(Basel III)`, `(Cobb-Douglas)`, `(Taylor Rule)`).
  - Tối đa 1–2 thuật ngữ chuyên ngành hẹp trong văn xuôi khi thực sự chưa có từ dịch Việt thống nhất (không đặt trong tiêu đề).

### 2. Loại bỏ dấu hiệu văn phong AI & tạo nhịp câu tự nhiên (`Sentence Burstiness`)
- Luân phiên câu nhận định ngắn gọn (6–12 từ) với câu phân tích đa mệnh đề (25–35 từ); tránh 3 câu liên tiếp cùng cấu trúc mở đầu hoặc độ dài đều tăm tắp.
- Cấm cấu trúc song song phủ định (*"Không chỉ dừng lại ở X, mà còn là Y"*), câu mở đầu kịch tính (*"Hãy cùng đi sâu vào..."*), câu chốt sáo rỗng (*"Đây chính là yếu tố then chốt"*, *"Điều này cho thấy tầm quan trọng của..."*), và danh sách gạch đầu dòng in đậm lặp lại (`- **Nhãn:** ...`).
- Cấm hoàn toàn dấu gạch dài (`—`, `–`, `―`); dùng dấu phẩy, ` - ` cho mệnh đề phụ, và `-` cho khoảng số (`2020-2025`).
- Đa dạng hóa vị trí trích dẫn `[@CiteKey]` ở đầu, giữa và cuối câu thay vì gắn máy móc ở cuối mọi câu.

### 3. Bất biến học thuật (`Invariants`)
- Bảo toàn 100% mã trích dẫn `[@CiteKey]`, trích dẫn năm/trang `(Smith, 2020)`, số liệu thực nghiệm, công thức LaTeX (`$...$`, `$$...$$`), bảng biểu và đường dẫn ảnh `![...](assets/...)`.
- Giữ nguyên tiêu đề tiếng Việt theo chuẩn **Sentence case** bảo toàn danh từ riêng và từ viết tắt (`Đường Phillips`, `(PPF)`).
