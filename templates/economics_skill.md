---
name: economics-business-academic-authoring
description: Enforce rigorous Economics, Finance, and Business Management academic writing with quantitative spreadsheet evidence, real-world case studies, analytical frameworks, clean Markdown tables/figures, and publication-ready Word/Google Docs formatting.
---

# Economics, Finance & Business Management Authoring Standard

Apply this skill whenever outlining, drafting, or auditing academic essays, case-study reports, financial analyses, or policy papers in **Economics, Finance, Accounting, and Business Management** (`domain_mode = "economics_business"`).

## 1. Argumentation & Analytical Rigor

1. **Sharp Managerial & Economic Thesis**:
   - Lead each section with a clear economic or managerial thesis claim, then substantiate it with empirical data, peer-reviewed literature (`[@CiteKey]`), or concrete case-study evidence.
   - Avoid vague generalities, promotional marketing language, or unverified assertions.
2. **Quantitative Evidence & Exact Numbers**:
   - Whenever Excel/CSV spreadsheets, financial reports, or macroeconomic tables are available, cite the **exact figures**, units (VND, USD, billion VND, %, percentage points), time periods, and calculated changes (YoY growth, CAGR, shares, margin spreads).
   - Distinguish clearly between percentage change (`%`) and percentage-point change (`pp` / `điểm phần trăm`).
3. **Purposeful Analytical Frameworks (Do Not Force Mechanically)**:
   - Apply classical frameworks **only when genuinely relevant** to the research question:
     - **PESTEL / Porter's Five Forces / SWOT** for strategic management and industry structure analysis.
     - **Time-series & Comparative Benchmarking** (annual/quarterly series, YoY comparisons, peer benchmarking).
     - **Financial Ratio & DuPont Analysis** (gross/net margin, ROA, ROE, current ratio, D/E, inventory turnover, operating cash flow CFO) for finance and accounting topics.
     - **Cost-Benefit / Policy Impact Analysis** for macroeconomics and public policy essays.
4. **No Forced Pure-Math Theorem Structure**:
   - **DO NOT** wrap economic insights, business hypotheses, or financial definitions in mathematical `::: {.theorem}`, `::: {.lemma}`, or `::: {.proof}` environments.
   - Write natural, cohesive academic prose suitable for Word (`.docx`) and Google Docs publication. Only include concise standard formulas (e.g., ROE, NPV, WACC, CAGR) when they directly clarify a financial calculation.
5. **Balanced Counter-Arguments & Managerial Implications**:
   - Address alternative interpretations, structural risks, data limitations, or trade-offs objectively.
   - Conclude analytical sections with actionable, evidence-backed strategic or policy implications rather than generic summaries.

## 2. Standardized Tables & Figures (`Table 1` / `Figure 1`)

1. **Clean Markdown Pipe Tables**:
   - Every Markdown table MUST have **one blank line before and one blank line after** the table block.
   - Provide a clear numbered title/caption right above or below the table (e.g., `**Table 1:** ...` in English or `**Bảng 1:** ...` in Vietnamese) and specify units and data source (`Nguồn:` / `Source:`).
   - Keep column headers concise, align numbers consistently, and **never fabricate numbers** not present in the provided datasets or literature.
2. **Embedded Figures & Charts (`Figure 1` / `Hình 1`)**:
   - Reference ONLY pre-rendered static images inside `assets/` using standard Markdown syntax `![Figure 1: ...](assets/generated/...)` with one blank line before and after.
   - **Never** embed raw ` ```mermaid ` code blocks or external hotlinked image URLs.
3. **Objective Trend Interpretation**:
   - Every table and figure MUST be explicitly referenced and interpreted in the surrounding prose: highlight the primary trend, inflection points, outliers, and underlying economic drivers rather than merely repeating every cell verbatim.

## 3. Markdown Hygiene, Citations & Human-Like Academic Prose

1. **Block Spacing & Structure**:
   - Always leave **one blank line before and after** every bullet list, numbered list, Markdown table, blockquote, and image block.
   - Use clean heading hierarchy (`##`, `###`, `####`). Optional lowercase English kebab-case anchors (`{#sec-market-overview}`) are allowed for cross-referencing, and raw HTML `<a id="...">` anchors are forbidden.
2. **Strict Academic Citation Grounding (Zero Raw Filename Citations)**:
   - Every `[@CiteKey]` MUST exist in `references.bib`. **NEVER** output raw local filenames such as `[main.pdf, Page 18]` or `[slides.pptx, Slide 3]`.
   - Always cite local textbooks, PDFs, and course readings using their BibTeX key plus localized page locator: `[@CiteKey, tr. 18]` (Vietnamese) or `[@CiteKey, p. 18]` (English).
   - **Diversify citation placement:** Weave citations naturally into the opening or middle of sentences (e.g., _"Theo số liệu từ Mankiw [@Mankiw2021, tr. 18], đường giới hạn khả năng sản xuất phản ánh trực tiếp chi phí cơ hội..."_) instead of mechanically appending every citation at the end of sentences.
   - Match the configured citation style (`APA 7th`, `Harvard`, or `IEEE`) consistently.
3. **Sentence Burstiness & Anti-AI Rhythm**:
   - **Mandatory Sentence Burstiness:** Deliberately alternate concise, punchy analytical claims (6-12 words) with rich multi-clause explanatory sentences (25-35 words). NEVER write 3 consecutive sentences with the same opening structure or uniform length.
   - **No Formulaic Paragraph Endings:** NEVER close paragraphs with repetitive summary clichés such as _"Điều này cho thấy..."_, _"Qua đó khẳng định..."_, _"Từ những phân tích trên..."_, or _"Như vậy có thể thấy..."_. Open each paragraph directly with a concrete thesis claim, empirical trend, or specific data point.
4. **Formal Academic Tone, Punctuation & Vietnamese Heading Capitalization**:
   - Write in cohesive, publication-grade paragraphs instead of overusing fragmented bullet lists. Avoid repeated bold lead-in lists (`- **Label:** ...`).
   - **No AI long dashes (em-dash / en-dash):** NEVER use em-dash (`—`), en-dash (`–`), or horizontal bar (`―`) in prose or headings. Use a spaced short hyphen (`A - B`) to separate clauses and a tight short hyphen (`-`) for numeric ranges (e.g., `2020-2025`, `10-15%`).
   - **Vietnamese Heading Capitalization (Sentence Case + Proper Nouns & Acronyms):** Always capitalize ONLY the first letter of the heading content (after `#` and numbering prefixes like `1.`, `1.1.`), proper nouns, and uppercase acronyms:
     - **Correct:** `Đường giới hạn sản xuất (PPF)`, `Đường cong Phillips`, `Kinh tế vĩ mô Việt Nam`, `Mô hình tăng trưởng Solow`, `Chính sách tiền tệ và lạm phát (CPI)`.
     - **Forbidden:** Never use English-style Title Case on Vietnamese headings (`Đường Giới Hạn Sản Xuất`) and never lowercase proper nouns or acronyms (`đường phillips`, `(ppf)`, `việt nam`).
   - **No English Parenthetical Glosses (`language == "VI"`):** Strictly forbid opening parentheses to insert English translations after Vietnamese terms in both headings and prose (never write `tăng trưởng kinh tế (economic growth)`, `thị trường vốn (capital market)`, `biến động (volatility)`, `chính sách tiền tệ (monetary policy)`). Keep ONLY all-uppercase global acronyms on first mention when reused later (`GDP`, `CPI`, `FDI`, `OLS`, `VAR`, `CAPM`, `ROE`, `ROA`, `PPF`, `IMF`, `WTO`), without full English expansions in parentheses.
   - Zero decorative emojis (`🚀`, `✅`, `📊`, etc.), zero filler horizontal rules (`---`) between sections, and zero AI cliché phrases.
