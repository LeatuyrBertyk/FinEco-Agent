---
name: academic-markdown-authoring
description: Enforce strict Pandoc/XeLaTeX-compatible Markdown formatting alongside formal academic prose, English slug cross-references, externalized diagram assets, and rigorous theorem-proof structure. Use whenever drafting, editing, or explaining technical, mathematical, or scientific content in .md files.
---

# Academic Markdown Authoring & Rigor

When writing or editing academic Markdown documents, strictly enforce both **formatting hygiene** and **logical rigor**:

## 1. Structural & Block Spacing

- Always insert **one blank line** before and after any bulleted list (`-`, `*`), numbered list (`1.`), blockquote (`>`), fenced code block, display math block (`$$`), or table. Never attach a list directly below a paragraph without an empty line.
- Use ATX-style headings (`#`, `##`, `###`) with a single space after `#`, preceded and followed by a blank line.
- **English-only cross-reference slugs:** Always assign concise, lowercase English kebab-case IDs to headings using `{#sec-english-slug}` (e.g., `## Chương 1: Giới thiệu {#sec-introduction}`, NOT `{#chuong1-gioi-thieu}`). Reference them via `[Section Title](#sec-introduction)` or `@sec-introduction`. Never use raw HTML `<a id="...">` or `<a name="...">` tags.
- **Vietnamese capitalization hygiene (Sentence Case + Proper Nouns & Acronyms):** Strictly follow standard Vietnamese orthography. Capitalize ONLY the first letter of the heading content after `#` and numbering prefixes (`1.`, `1.1.`, `2.3.`), proper nouns (including foreign scientists/economists and Vietnamese geographic names), and established acronyms:
  - **Correct:** `Đường giới hạn sản xuất (PPF)`, `Đường cong Phillips`, `Kinh tế vĩ mô Việt Nam`, `Phân tích phương pháp Bayes và chuỗi Markov`, `Ứng dụng API và SQL theo chuẩn IEEE`.
  - **Forbidden:** Never use English-style Title Case on Vietnamese headings (`Đường Giới Hạn Sản Xuất`, `Tổng Quan Về Phương Pháp Luận`), never use ALL CAPS, and never lowercase proper nouns or acronyms (`đường phillips`, `(ppf)`, `việt nam`).

## 2. Diagrams & External Image Assets

- **No raw diagram code in Markdown:** Never embed raw ` ```mermaid `, PlantUML, or ASCII-art blocks directly inside `.md` files.
- **Render to `assets/`:** Whenever a diagram, flowchart, or architecture figure is needed, write the diagram source to a temporary file, compile/render it to a high-resolution image (`.png` or `.svg`, e.g., via `mmdc` / Mermaid CLI, Graphviz `dot`, or a Python plotting script), and delete the temporary source file unless requested otherwise.
- **Directory management:** Save all generated images inside an `assets/` directory relative to the Markdown file. If `assets/` does not exist, create it automatically before generating the image.
- Embed the rendered image using standard Markdown syntax surrounded by blank lines: `![Concise descriptive caption](assets/diagram-name.png)`.

## 3. Typography, Sentence Burstiness & Academic Citations

- **Sentence Burstiness (Anti-AI Rhythm):** Deliberately alternate concise, crisp analytical claims (6-12 words) with multi-clause explanatory sentences (25-35 words). Never write 3 consecutive sentences sharing the same opening structure or uniform length.
- **No formulaic paragraph endings:** Never end paragraphs with mechanical wrap-up clichés such as _"Điều này cho thấy..."_, _"Qua đó khẳng định..."_, or _"Từ những phân tích trên..."_. Open every paragraph directly with a sharp claim, theorem consequence, or quantitative evidence.
- **Standard academic citations & diversified placement:** Never emit raw local filenames like `[main.pdf, Page 18]`. Always cite uploaded local books/papers via their verified BibTeX key with localized page locator: `[@CiteKey, tr. 18]` (Vietnamese) or `[@CiteKey, p. 18]` (English). Integrate citations naturally at the start or middle of sentences (e.g., _"Theo chứng minh của Euler [@Euler1748, tr. 12]..."_) rather than appending every citation at sentence end.
- **No indiscriminate bolding:** Never bold random phrases, full sentences, or entire bullet lead-ins merely for visual emphasis. Reserve `**bold**` strictly for formal definitions on first introduction and theorem/lemma labels.
- **No AI long dashes (em-dash / en-dash):** NEVER use em-dash (`—`), en-dash (`–`), or horizontal bar (`―`) in prose or headings. Use a short hyphen with one space on each side (`A - B`) to separate clauses, and a tight short hyphen (`-`) with no spaces for numeric ranges (e.g., `2020-2025`, `10-15%`).
- **No inline English parenthetical glosses (`language == "VI"`):** When writing in Vietnamese, strictly forbid opening parentheses to insert English translations after Vietnamese terms in both headings and prose (never write `hàm sinh (generating function)`, `tăng trưởng kinh tế (economic growth)`, `thị trường vốn (capital market)`, `biến động (volatility)`). Keep ONLY established all-uppercase global acronyms on first mention when genuinely reused later (`GDP`, `CPI`, `FDI`, `OLS`, `VAR`, `CAPM`, `ROE`, `ROA`, `PPF`, `IMF`, `WTO`), without full English expansions in parentheses.
- **Economy of words:** Write in an objective, precise register. Eliminate colloquialisms, hedging filler, dramatic adjectives ("cực kỳ quan trọng", "vô cùng thú vị"), decorative emojis, filler horizontal rules (`---`), and conversational meta-transitions ("Dưới đây là...", "Tóm lại...").

## 4. Mathematical Notation

- Use `$ ... $` for inline math with no spaces immediately inside the dollar signs (`$x^2 + y^2$`, not `$ x^2 + y^2 $`).
- Use `$$ ... $$` on standalone lines (surrounded by blank lines) for display equations.
- Use standard LaTeX environments (`\begin{aligned}`, `\begin{cases}`, `\begin{pmatrix}`) inside `$$ ... $$` rather than raw Unicode math symbols (`→`, `≤`, `∈`, `∑`).

## 5. Logical & Theorem-Proof Architecture

- State definitions, assumptions, domain constraints, and boundary conditions explicitly before invoking them in an argument.
- Keep each paragraph focused on a single logical step or claim.
- Clearly delineate **Definition / Định nghĩa**, **Lemma / Bổ đề**, **Theorem / Định lý**, **Corollary / Hệ quả**, and **Proof / Chứng minh** using bold lead-ins or Pandoc fenced divs (`::: {.theorem #thm-name}`).
- State the proof strategy upfront if non-trivial (e.g., induction on $n$, contradiction, double counting), justify every non-obvious step by referencing the exact hypothesis or equation label, and end proofs cleanly without conversational sign-offs.
