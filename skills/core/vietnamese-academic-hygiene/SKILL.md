---
name: vietnamese-academic-hygiene
description: Use whenever outlining, drafting, or revising Vietnamese (`language == "VI"`) economics, finance, or academic prose and headings to enforce Vietnamese Sentence case orthography, zero em/en-dashes, and an absolute ban on English parenthetical glosses. Do NOT use for English-only essays (`language == "EN"`).
status: active
version: "1.0"
---

# Vietnamese Academic Hygiene Skill

## When to Use / When NOT to Use
- **Use**: Whenever `OutlinerAgent`, `SectionWriterAgent`, `WriterAgent`, or the Split Editor produces or polishes Vietnamese (`language == "VI"`) headings or academic prose.
- **Do NOT use**: To modify English-language manuscripts, LaTeX math expressions (`$...$`, `$$...$$`), code blocks, URLs, image paths, or academic citations.

## Mandatory Hygiene Rules (`language == "VI"`)

### 1. Cấm mở ngoặc ghi từ/cụm từ tiếng Anh giải nghĩa (`English glosses`)
- Khi viết bài bằng tiếng Việt (`language == "VI"`), **TUYỆT ĐỐI KHÔNG** mở ngoặc đơn để chèn từ hoặc cụm từ dịch tiếng Anh sau thuật ngữ tiếng Việt trong cả tiêu đề (`#`, `##`, `###`) lẫn nội dung văn xuôi.
- **Cấm viết:**
  - `chính sách tiền tệ (monetary policy)`
  - `lạm phát kỳ vọng (expected inflation)`
  - `rủi ro hệ thống (systemic risk)`
  - `tăng trưởng kinh tế (economic growth)`
  - `thị trường vốn (capital market)`
  - `biến động (volatility)`
  - `## 2. Cơ sở lý thuyết (Theoretical Framework)`
- **Viết đúng:** Sử dụng trực tiếp thuật ngữ tiếng Việt chuẩn mực (`chính sách tiền tệ`, `lạm phát kỳ vọng`, `rủi ro hệ thống`, `tăng trưởng kinh tế`, `thị trường vốn`, `biến động`, `## 2. Cơ sở lý thuyết`).

### 2. Quy tắc giữ lại các ngoại lệ hợp lệ (tránh lọc cực đoan)
- **Từ viết tắt quốc tế in hoa:** Giữ nguyên các từ viết tắt chuẩn mực toàn cầu ở lần xuất hiện đầu tiên khi thực sự dùng lặp lại về sau, ví dụ: `(GDP)`, `(CPI)`, `(FDI)`, `(OLS)`, `(VAR)`, `(CAPM)`, `(ROE)`, `(ROA)`, `(PPF)`, `(IMF)`, `(WTO)` — không kèm cụm từ tiếng Anh đầy đủ trong ngoặc (viết `Tổng sản phẩm quốc nội (GDP)`, không viết `(Gross Domestic Product - GDP)`).
- **Tên riêng tổ chức, chuẩn mực quốc tế & mô hình/tác giả kinh điển:** Được phép giữ nguyên khi cần định danh chuẩn xác, ví dụ: `(World Bank)`, `(Federal Reserve)`, `(Basel III)`, `(Cobb-Douglas)`, `(Mundell-Fleming)`, `(Taylor Rule)`, `(Modigliani-Miller)`.
- **Trích dẫn học thuật & ký hiệu toán học:** Giữ nguyên tuyệt đối `(Smith, 2020)`, `(Author et al., 2021, tr. 15)`, `(Nguồn: World Bank, 2024)` và `(1)`, `(2.1)`, `(X)`, `(t)`.
- **Thuật ngữ chuyên ngành hẹp không có bản dịch Việt tương đương rõ ràng:** Chỉ mở ngoặc ghi tối đa 1–2 cụm chuyên ngành hẹp thật sự cần thiết trong văn xuôi (không dùng trong tiêu đề); tuyệt đối không dịch đại trà các khái niệm phổ thông.

### 3. Quy chuẩn viết hoa tiếng Việt & dấu câu
- Áp dụng **Sentence case** cho mọi tiêu đề tiếng Việt: chỉ viết hoa chữ cái đầu tiêu đề, danh từ riêng và từ viết tắt quốc tế (`Đường giới hạn sản xuất (PPF)`, `Đường cong Phillips`, `Kinh tế vĩ mô Việt Nam`).
- Cấm hoàn toàn dấu gạch dài (`—`, `–`, `―`) trong văn xuôi và tiêu đề; thay bằng dấu phẩy, ` - ` hoặc `-` cho khoảng số (`2020-2024`).
