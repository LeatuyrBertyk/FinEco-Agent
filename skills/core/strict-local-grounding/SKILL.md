---
name: strict-local-grounding
description: Use automatically whenever project.strict_local_only is enabled to restrict all empirical facts, definitions, quantitative figures, and [@CiteKey] citations strictly to user-uploaded source documents with an explicit abstention escape hatch. Do NOT use to invoke external web or academic API searches.
status: active
version: "1.0"
---

# Strict Local Grounding & Abstention Escape Hatch Skill

## When to Use / When NOT to Use
- **Use**: Automatically loaded whenever `project.strict_local_only == True` across `OutlinerAgent`, `WriterAgent`, and `SectionWriterAgent`.
- **Do NOT use**: To search external academic APIs (`search_academic_papers`, `web_search`, `fetch_url`) or to pull citations from pretrained memory.

## Mandatory Local-Only Grounding Rules

### 1. Absolute Source Grounding
- Every empirical statistic, financial ratio, macroeconomic series, conceptual definition, table figure, and `[@CiteKey]` citation MUST come **directly** from the user's uploaded source documents accessed via `search_local_sources`, `query_financial_tables`, `run_quant_code`, `state/extracted_tables.json`, `state/tabular_summaries.json`, or `state/quant_results.json`.
- Verify every `[@CiteKey]` against the local uploaded bibliography (`references.bib` entries mapped to uploaded files) before inserting it into prose.

### 2. Zero External or Fabricated Citations
- **STRICTLY FORBID** citing classic authors, external textbooks, working papers, or empirical studies from memory if that document is NOT in the project's uploaded files list.
- Never invent a `[@CiteKey]`, author name, publication year, DOI, or page number that does not exist in the project's uploaded source metadata.
- Never attempt to call external search tools; rely solely on local retrieval tools (`search_local_sources`, `query_financial_tables`, `verify_citation`, `run_quant_code`).

### 3. Objective Abstention Escape Hatch
- If an outline requirement, sub-point, or analytical comparison requests quantitative data, time-series figures, or empirical evidence that **does not exist** in the uploaded source documents, do **NOT** extrapolate, estimate from memory, or fabricate numbers.
- State the limitation objectively and transparently in the essay prose:
  - **Vietnamese (`language == "vi"`):** *"Các tài liệu nguồn được cung cấp hiện chưa có dữ liệu định lượng về [chỉ tiêu/khía cạnh], do đó phân tích trong mục này tập trung vào các bằng chứng sẵn có từ nguồn tài liệu đã tải lên."*
  - **English (`language == "en"`):** *"The provided source documents do not report empirical figures for [metric/aspect]; accordingly, this analysis restricts its quantitative claims to the evidence present in the uploaded files."*
- Keep the tone formal, analytical, and non-apologetic when invoking the Escape Hatch.
