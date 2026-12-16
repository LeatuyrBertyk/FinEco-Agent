---
name: academic-paper-structure
description: Use when drafting or reviewing any section of an economics and finance research paper to enforce strict section-role discipline across Abstract, Introduction, Theoretical Framework and Core Concepts, Analysis, and Conclusion and Policy Implications. Do NOT use to fabricate missing statistics or override Professor Profile citation rules.
status: active
version: "1.0"
---

# Academic Paper Structure Discipline Skill

## When to Use / When NOT to Use
- **Use**: Whenever `SectionWriterAgent` or `WriterAgent` drafts or revises a section with `section_role` in `{"abstract", "introduction", "theoretical_concepts", "analysis", "conclusion"}`.
- **Do NOT use**: To invent new empirical figures in Abstract or Conclusion that were not verified in indexed sources or `working_memory`.

## Mandatory Role-Specific Writing Rules

### 1. `section_role == "abstract"` (Unnumbered: `Tóm tắt` / `Abstract`)
- Write **exactly 1 cohesive, concise paragraph** of **180–250 words** synthesizing all 4 elements in order:
  1. **Bối cảnh vấn đề** (Problem context and urgency)
  2. **Mục tiêu nghiên cứu** (Research objective)
  3. **Phương pháp & nguồn dữ liệu** (Methodology and data sources)
  4. **Phát hiện chính và hàm ý** (Key findings and policy/managerial implications)
- Immediately below the summary paragraph, leave one blank line and add the standard keywords line:
  - Vietnamese: `**Từ khóa:** cụm từ 1, cụm từ 2, cụm từ 3, cụm từ 4, cụm từ 5`
  - English: `**Keywords:** term 1, term 2, term 3, term 4, term 5`
  - Include **4–5 specialized domain terms** separated by commas.
- **Citation Density Cap (1–2 max):** Do NOT cram references into the Abstract. Limit citations strictly to **1 to at most 2** `[@CiteKey]` tokens (`0 <= citation_count <= 2`) only when anchoring the single most foundational context/source; concentrate detailed literature citations in Sections 2 and 3+.
- Do NOT include Markdown tables, figures, bullet lists, or subsection headings (`###`).

### 2. `section_role == "introduction"` (`1. Giới thiệu` / `1. Introduction`)
- Focus strictly on problem framing and research design across 4 clear subsections:
  - `(1.1)` Problem context and urgency
  - `(1.2)` Research objectives and explicit research questions
  - `(1.3)` Scope, data sources, and research methodology
  - `(1.4)` Contributions and roadmap paragraph at the end of the section (e.g., *"Phần còn lại của bài nghiên cứu được tổ chức như sau: Mục 2 hệ thống hóa cơ sở lý thuyết..."* or *"The remainder of this paper is organized as follows: Section 2..."*).
- **Citation Density Cap (1–2 max):** Limit citations strictly to **1 to at most 2** `[@CiteKey]` tokens (`0 <= citation_count <= 2`) across the entire Introduction (cite only the most foundational anchor source(s)). Concentrate deep literature synthesis and empirical citations in Section 2 (`theoretical_concepts`) and Sections 3 to `N-1` (`analysis`).
- **STRICTLY FORBID sprawling into detailed empirical data tables, deep econometric results, or extended debates** that belong to Section 2 and Sections 3+.

### 3. `section_role == "theoretical_concepts"` (`2. Cơ sở lý thuyết và khái niệm cốt lõi` / `2. Theoretical Framework and Core Concepts`)
- Explicitly define every central economic/financial concept before it is analyzed empirically.
- Explain the underlying theoretical framework, transmission mechanisms, and economic models (including clean LaTeX equations `$ ... $` / `$$ ... $$` when appropriate).
- Synthesize and contrast prior empirical studies (*Literature Review*) using verified `[@CiteKey]` citations to establish the analytical benchmark and research gap.

### 4. `section_role == "analysis"` (`3.` to `N-1.`)
- Dive directly into quantitative data analysis, empirical evidence, case studies, and balanced dialectical argumentation strictly within the assigned `sub_points`.
- **Do NOT repeat conceptual definitions** already established in Section 2; refer back concisely when needed and prioritize original empirical interpretation, trade-offs, and mechanism depth.

### 5. `section_role == "conclusion"` (`N. Kết luận và hàm ý chính sách` / `N. Conclusion and Policy Implications`)
- Reconcile findings **directly against the objectives and questions posed in Section 1**, drawing strictly from verified results retrieved from `working_memory` and prior drafts (NEVER fabricate new statistics or ratios).
- **Citation Density Cap (1–2 max):** Limit citations strictly to **1 to at most 2** `[@CiteKey]` tokens (`0 <= citation_count <= 2`) across the entire Conclusion (only when benchmarking main findings against a pivotal reference). Keep dense literature comparisons inside body chapters (`theoretical_concepts` and `analysis`).
- Structure clearly into 3 subsections:
  - `(N.1)` Summary of main research findings
  - `(N.2)` Concrete policy implications and managerial recommendations for policymakers/firms
  - `(N.3)` Candid data/methodological limitations and concrete directions for future research

## Vietnamese Terminology & Heading Discipline (`language == "VI"`)
- **Cấm mở ngoặc ghi từ/cụm từ tiếng Anh giải nghĩa (`English glosses`):** Khi viết bài bằng tiếng Việt (`language == "VI"`), tuyệt đối không viết kiểu `thuật ngữ tiếng Việt (English translation)` trong cả tiêu đề (`#`, `##`, `###`) lẫn văn xuôi (ví dụ: cấm viết `## 2. Cơ sở lý thuyết (Theoretical Framework)`, `tăng trưởng kinh tế (economic growth)`, `thị trường vốn (capital market)`, `biến động (volatility)`).
- **Quy tắc dùng từ viết tắt quốc tế:** Chỉ được giữ các từ viết tắt chuẩn mực toàn cầu in hoa hoàn toàn ở lần xuất hiện đầu tiên khi thực sự cần dùng lặp lại về sau (như `GDP`, `CPI`, `FDI`, `OLS`, `VAR`, `CAPM`, `ROE`, `ROA`, `PPF`, `IMF`, `WTO`), không kèm cụm từ tiếng Anh đầy đủ trong ngoặc.
