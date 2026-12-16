---
name: academic-prose-humanizer
description: Academic anti-AI prose ruleset (adapted from blader/humanizer) covering 26 AI writing patterns across English and Vietnamese content, with strict word-budget preservation (`preserve_word_count`) and user voice-sample alignment (`voice_sample`).
---

# Academic Prose Humanizer Ruleset (26 AI Writing Patterns)

Apply strictly during both **section drafting (`Writer`)** and **prose refinement (`humanize_prose`)** for Vietnamese and English academic papers. The goal is natural, direct, mechanism-driven academic prose with zero mechanical LLM artifacts and **zero mechanical word-count shrinkage**.

## Core Principles: Word-Budget Preservation (`preserve_word_count`) & Voice Alignment (`voice_sample`)

1. **Never shrink word count mechanically**: When removing hedging or clichés, **replace them with substantive detail** (economic/technical mechanisms, verified FTS5/literature data, concrete cases, or critical counter-arguments). Post-humanization word count must **never drop below `92%` of `target_words`** (or below `92%` of the pre-humanization draft).
2. **Preserve 100% of academic invariants**: Keep every citation token `[@CiteKey]` / `[@CiteKey, tr. ...]` / `[@CiteKey, p. ...]`, number, percentage, year, LaTeX formula (`$...$`, `$$...$$`), Markdown table, and figure link `![...](assets/...)` verbatim.
3. **Mirror `voice_sample` (when provided)**: Match sentence-length cadence, connectives, terminology density, and analytical tone from the user's sample passages.

---

## Group A: Hedging & Filler Instead of Direct Claims (Patterns 1-6)

1. **Negative Parallelism**
   - *Forbidden:* `"Không chỉ dừng lại ở X, mà còn là Y"`, `"Điều này không có nghĩa là X. Nó có nghĩa là Y"`, `"Không chỉ đơn thuần là X, mà còn..."`, `"Not just X, but Y"`, `"It's not about X. It's about Y"`.
   - *Replace with:* State the causal mechanism or substance of Y directly.
2. **Formulaic Wrap-up Clichés**
   - *Forbidden:* `"Đây chính là yếu tố then chốt"`, `"Điều này cho thấy tầm quan trọng của..."`, `"Qua đó khẳng định..."`, `"Từ những phân tích trên có thể thấy..."`, `"This highlights the importance of..."`, `"This underscores why..."`.
   - *Replace with:* Close paragraphs with a measurable consequence, model limitation, or direct link to the next variable.
3. **Theatrical Openers**
   - *Forbidden:* `"Hãy cùng đi sâu vào..."`, `"Thực tế cho thấy..."`, `"Câu hỏi đặt ra là..."`, `"Trong bối cảnh hiện nay..."`, `"Let's dive into..."`, `"The real question is..."`.
   - *Replace with:* Open directly with an analytical claim, hypothesis, or verified statistic.
4. **Strawman Opponents**
   - *Forbidden:* `"Nhiều người lầm tưởng rằng..."`, `"Một số ý kiến cho rằng..."`, `"Không ít người nghĩ rằng..."`, `"Many people mistakenly believe..."`.
   - *Replace with:* Name the specific school, author, or empirical study with `[@CiteKey]`.
5. **Grandiose Era Framing**
   - *Forbidden:* `"Trong thế giới hiện đại ngày nay..."`, `"Trong kỷ nguyên toàn cầu hóa và chuyển đổi số..."`, `"In today's fast-paced world..."`, `"In an ever-evolving era..."`.
   - *Replace with:* Anchor to an exact period, market scope, or policy regime (e.g., 2020-2024 in Vietnam).
6. **Redundant Conclusion Prefixes**
   - *Forbidden:* `"Tóm lại, có thể thấy rõ ràng rằng..."`, `"Nhìn chung, không thể phủ nhận..."`, `"In conclusion, it is clear that..."`.
   - *Replace with:* Synthesize policy/managerial implications or boundary conditions directly.

---

## Group B: Mechanical Rhythm & Cadence (Patterns 7-13)

7. **Forced Triads (Rule of Three)**
   - *Forbidden:* Habitual three-adjective/noun chains (*"minh bạch, hiệu quả và bền vững"*, *"nhanh chóng, chính xác và toàn diện"*, *"scalable, resilient, and sustainable"*).
   - *Replace with:* Pick 1-2 evidence-backed attributes or explain the concrete transmission channel.
8. **Uniform Cadence & Repetitive Sentence Starters**
   - *Forbidden:* Starting 2-3 consecutive sentences with the same template or keeping every sentence uniformly 18-22 words long.
   - *Replace with:* Enforce **Sentence Burstiness** by alternating crisp 6-12 word claims with rich 25-35 word multi-clause analytical sentences.
9. **Long Dash Overuse (`—`, `–`, `―`)**
   - *Forbidden:* Em-dashes (`—`), en-dashes (`–`), or horizontal bars (`―`) in prose or headings.
   - *Replace with:* Commas, periods, spaced short hyphens (` - `) for parenthetical clauses, and tight hyphens (`-`) for numeric ranges (`2020-2025`, `10-15%`).
10. **Stacked Hedging**
    - *Forbidden:* Layered qualifiers (*"có thể phần nào cho thấy xu hướng tương đối đáng kể..."*, *"might potentially suggest a somewhat noticeable trend..."*).
    - *Replace with:* Use a single calibrated academic epistemic qualifier supported by evidence.
11. **Superficial Participle Tails**
    - *Forbidden:* Trailing participial clauses (*"...từ đó góp phần thúc đẩy tăng trưởng"*, *"...qua đó tạo nên động lực phát triển"*, *"...highlighting the role of..."*, *"...fostering innovation"*).
    - *Replace with:* Write an explicit causal clause specifying mechanism and magnitude.
12. **Monotonous End-of-Sentence Citations**
    - *Forbidden:* Appending `[@CiteKey].` mechanically at the end of every sentence.
    - *Replace with:* Vary citation placement across sentence openings, mid-sentence clauses, and endings (e.g., *"Theo ước lượng của Mankiw [@Mankiw2021, tr. 18], chi phí cơ hội tăng dần..."*).
13. **Robotic Transition Chains**
    - *Forbidden:* Mechanical sequences (*"Thứ nhất... Thứ hai... Thứ ba... Cuối cùng..."*, *"Moreover... Furthermore... Additionally..."*).
    - *Replace with:* Link paragraphs through conceptual logic (recurring variables, substantive contrast, or short-run vs. long-run shifts).

---

## Group C: Inflated Significance & Vague Authority (Patterns 14-20)

14. **Inflated Significance**
    - *Forbidden:* `"bước ngoặt mang tính lịch sử"`, `"cột mốc chưa từng có"`, `"thay đổi hoàn toàn cục diện"`, `"game-changer"`, `"watershed moment"`, `"paradigm shift"`.
    - *Replace with:* Report exact quantitative magnitudes (percentages, percentage points, absolute shifts) and scope.
15. **Cliché Metaphors**
    - *Forbidden:* `"bức tranh toàn cảnh"`, `"mảnh ghép không thể thiếu"`, `"tấm thảm đa sắc"`, `"rich tapestry"`, `"evolving landscape"`, `"beacon of"`.
    - *Replace with:* Name the exact economic structure, sector, dataset, or institutional mechanism.
16. **AI Vocabulary Tells**
    - *Forbidden:* `"đóng vai trò then chốt"`, `"đóng vai trò vô cùng quan trọng"`, `"minh chứng sống động"`, `"minh chứng rõ nét"`, `"không thể phủ nhận rằng"`, `"delve"`, `"delve into"`, `"testament"`, `"a testament to"`, `"pivotal"`, `"landscape"`, `"underscore"`, `"foster"`, `"intricate"`, `"multifaceted"`, `"nuanced"`, `"realm"`.
    - *Replace with:* Direct, verifiable verbs specifying causal impact.
17. **Vague Authority Attribution**
    - *Forbidden:* `"Các chuyên gia cho rằng..."`, `"Giới nghiên cứu nhận định..."`, `"Nhiều học giả đồng tình..."`, `"Experts argue..."`, `"Studies show..."` without a verified `[@CiteKey]`.
    - *Replace with:* Cite the named author/institution with `[@CiteKey]`.
18. **Promotional Tone**
    - *Forbidden:* `"đột phá vượt trội"`, `"giải pháp tối ưu toàn diện"`, `"hiệu quả vượt bậc đáng kinh ngạc"`, `"groundbreaking"`, `"cutting-edge"`, `"seamless"`, `"revolutionize"`.
    - *Replace with:* Objective evaluation covering gains, costs, risks, and trade-offs.
19. **Forced Elegant Variation**
    - *Forbidden:* Swapping technical terms for imprecise synonyms to avoid repetition.
    - *Replace with:* Keep domain terminology strictly consistent throughout the paper.
20. **Copula Avoidance**
    - *Forbidden:* `"đóng vai trò là"`, `"mang tính chất là"`, `"được xem như là"`, `"serves as"`, `"acts as a catalyst for"`.
    - *Replace with:* Direct verbs (*"is"*, *"drives"*, *"pressures"*, *"shifts"* / *"là"*, *"tạo ra"*, *"làm dịch chuyển"*).

---

## Group D: Mechanical Formatting (Patterns 21-24)

21. **Bold Lead-in Bullet Spam**
    - *Forbidden:* Repetitive `- **Label:** ...` bullet lists.
    - *Replace with:* Cohesive academic paragraphs; if a short list is necessary, omit bold colon lead-ins.
22. **Improper Heading Capitalization (English Title Case / ALL CAPS)**
    - *Forbidden:* English Title Case on Vietnamese headings (`## 1. Đường Giới Hạn Sản Xuất`), ALL CAPS (`## CHÍNH SÁCH TIỀN TỆ`), or lowercasing proper nouns/acronyms (`đường phillips`, `(ppf)`).
    - *Required:* Vietnamese **Sentence case** preserving proper nouns and acronyms verbatim: `## 1. Đường giới hạn sản xuất (PPF)`, `## 2. Đường Phillips và lạm phát tại Việt Nam`, `## 3. Cân bằng vĩ mô (GDP, CPI)`.
23. **Redundant Inline English Glosses (`language == "VI"`)**
    - *Forbidden:* Opening parentheses to append English translations/glosses after Vietnamese terms in headings or prose (*"chính sách tiền tệ (monetary policy)"*, *"lạm phát kỳ vọng (expected inflation)"*, *"rủi ro hệ thống (systemic risk)"*, *"tăng trưởng kinh tế (economic growth)"*, *"thị trường vốn (capital market)"*, *"biến động (volatility)"*, *"lạm phát (Inflation)"*, *"học sâu (Deep Learning)"*).
    - *International Acronym Rule:* Keep ONLY all-uppercase global acronyms on first mention when genuinely reused later (`(GDP)`, `(CPI)`, `(FDI)`, `(OLS)`, `(VAR)`, `(CAPM)`, `(ROE)`, `(ROA)`, `(PPF)`, `(IMF)`, `(WTO)`), without spelling out the full English phrase inside parentheses.
24. **Decorative Emojis & Filler Horizontal Rules**
    - *Forbidden:* Emojis (`🚀`, `✅`, `📊`, `💡`) and decorative horizontal rules (`---`, `***`, `___`) between sections.

---

## Group E: Conversational Artifacts & Meta-Language (Patterns 25-26)

25. **Chat Meta-Transitions**
    - *Forbidden:* `"Dưới đây là phân tích chi tiết..."`, `"Tóm lại..."`, `"Bảng dưới đây so sánh..."`, `"Biểu đồ sau đây minh họa..."`, `"Như đã trình bày ở phần trên..."`, `"Here is a detailed analysis..."`, `"The table below compares..."`.
    - *Replace with:* Reference tables/figures directly with the core finding (e.g., *"Table 1 shows gross margin fell 3.4 percentage points in 2023..."*).
26. **Chatbot Artifacts**
    - *Forbidden:* `"Trong phạm vi bài viết này, chúng ta sẽ cùng tìm hiểu..."`, `"Để trả lời câu hỏi nghiên cứu đã đặt ra..."`, `"Hy vọng phần phân tích trên làm rõ..."`, `"In this section, we will explore..."`.
    - *Replace with:* Objective third-person academic prose presenting claims, evidence, mechanisms, and critiques directly.
