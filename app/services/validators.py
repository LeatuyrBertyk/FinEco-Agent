"""Stage 4 & Stage 5 Layer 1 Deterministic Validators & Academic Markdown Sanitizer.

Enforces citation grounding, cross-reference integrity (`@sec-`/`@fig-`/`@tbl-`/`@thm-`),
asset path resolution, banned phrases, Pandoc/XeLaTeX math & Markdown hygiene,
Vietnamese capitalization orthography, bold lead-in list bans, Mermaid ban,
and deterministic sanitization (`sanitize_academic_markdown`).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from typing import Any
from pathlib import Path

from pydantic import BaseModel, Field

from app.config import WorkspacePaths
from app.database import Database
from app.schemas.pipeline import Outline
from app.schemas.profile import ProfessorProfile
from app.services.research import extract_bibtex_keys

ALLOWED_ASSET_EXTENSIONS = frozenset({".png", ".svg", ".jpg", ".jpeg", ".webp"})
CROSS_REF_PREFIXES = ("sec-", "fig-", "tbl-", "thm-")

UNICODE_MATH_SYMBOLS: dict[str, str] = {
    "×": r"\times",
    "÷": r"\div",
    "·": r"\cdot",
    "±": r"\pm",
    "∈": r"\in",
    "∉": r"\notin",
    "⊂": r"\subset",
    "⊆": r"\subseteq",
    "∪": r"\cup",
    "∩": r"\cap",
    "→": r"\to",
    "←": r"\leftarrow",
    "↔": r"\leftrightarrow",
    "⇒": r"\Rightarrow",
    "⇔": r"\Leftrightarrow",
    "≤": r"\le",
    "≥": r"\ge",
    "≠": r"\neq",
    "≈": r"\approx",
    "≡": r"\equiv",
    "∀": r"\forall",
    "∃": r"\exists",
    "∑": r"\sum",
    "∏": r"\prod",
    "∫": r"\int",
    "∞": r"\infty",
}

_UNICODE_MATH_BIG_OPS = frozenset({"∑", "∏", "∫"})
_UNICODE_MATH_QUANTIFIERS = frozenset({"∀", "∃"})
_UNICODE_MATH_BINARY_OPS = frozenset(
    {
        "×",
        "÷",
        "·",
        "±",
        "∈",
        "∉",
        "⊂",
        "⊆",
        "∪",
        "∩",
        "→",
        "←",
        "↔",
        "⇒",
        "⇔",
        "≤",
        "≥",
        "≠",
        "≈",
        "≡",
    }
)
_UNICODE_MATH_CHARS_RE = re.compile(
    "[" + "".join(re.escape(ch) for ch in UNICODE_MATH_SYMBOLS) + "]"
)

_FENCED_CODE_BLOCK_RE = re.compile(
    r"(^|\n)([ \t]*)(`{3,}|~{3,})([^\n]*)\n.*?\n[ \t]*\3[ \t]*(?=\n|$)",
    flags=re.DOTALL,
)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_MERMAID_FENCE_RE = re.compile(
    r"^[ \t]*(?:`{3,}|~{3,})[ \t]*mermaid\b", flags=re.IGNORECASE | re.MULTILINE
)
_BRACKET_GROUP_RE = re.compile(r"(?<!!)\[([^\[\]\n]+)\](?!\s*\()")
_AT_CITE_KEY_RE = re.compile(r"(?:^|[\s;,(])@([A-Za-z][A-Za-z0-9_:-]*)")
_CROSS_REF_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])@((?:sec|fig|tbl|thm)-[^\s\]\)\},.;:!?\"'`<>]+)",
    flags=re.IGNORECASE,
)
_MD_INTERNAL_LINK_RE = re.compile(r"(?<!!)\[[^\]\n]+\]\(#([^)\s]+)\)")
_ATTR_BLOCK_RE = re.compile(r"\{([^{}\n]+)\}")
_ATTR_ID_TOKEN_RE = re.compile(r"(?:^|\s)#([^\s.#}]+)")
_VALID_CROSS_REF_SLUG_RE = re.compile(r"^(?:sec|fig|tbl|thm)-[a-z0-9]+(?:-[a-z0-9]+)*$")
_VALID_HEADING_SLUG_RE = re.compile(r"^sec-[a-z0-9]+(?:-[a-z0-9]+)*$")
_ATX_HEADING_RE = re.compile(r"^[ \t]*(#{1,6})[ \t]+(.+?)[ \t]*$")
_ATX_HEADING_PARTS_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<hashes>#{1,6})(?P<space>[ \t]+)(?P<body>.+?)(?P<attr>[ \t]+\{[^{}\n]+\})?[ \t]*$"
)
_FENCED_DIV_OPEN_RE = re.compile(r"^[ \t]*:{3,}[ \t]*(\{[^{}\n]+\})[ \t]*$")
_FENCED_DIV_MARKER_RE = re.compile(r"^[ \t]*:{3,}(?:[ \t]*.*)?$")
_HTML_ANCHOR_ID_RE = re.compile(
    r"<a\b[^>]*\b(?:id|name)\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s>]+)",
    flags=re.IGNORECASE,
)
_LOCAL_REF_RE = re.compile(
    r"^(?:(?P<source>[^,\[\]]+?),\s*)?(?P<loc>(?:(?:Slide|Page|Section|Table)\s+\d+(?:\s*[-–]\s*\d+)?|Bảng\s+\d+(?:\s*,\s*tr\.\s*\d+)?|Sheet\s+(?:\d+|'[^']+'|[A-Za-z0-9_.\-]+)))$",
    flags=re.IGNORECASE,
)
_MD_IMAGE_RE = re.compile(
    r"!\[[^\]]*\]\(\s*(?:<([^>\n]+)>|([^\s)\n]+))(?:\s+(?:\"[^\"]*\"|'[^']*'))?\s*\)"
)
_HTML_IMG_RE = re.compile(
    r"<img\b[^>]*\bsrc\s*=\s*(?:\"([^\"]+)\"|'([^']+)')", flags=re.IGNORECASE
)
_LIST_ITEM_RE = re.compile(r"^([ \t]*)(?:[-*+]|\d+[.)])[ \t]+\S")
_FENCE_LINE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})")
_TABLE_SEP_RE = re.compile(
    r"^[ \t]*\|?[ \t]*:?-{3,}:?[ \t]*(?:\|[ \t]*:?-{3,}:?[ \t]*)+\|?[ \t]*$"
)
_SINGLE_COL_TABLE_SEP_RE = re.compile(r"^[ \t]*\|[ \t]*:?-{3,}:?[ \t]*\|[ \t]*$")
_HR_LINE_RE = re.compile(
    r"^[ \t]*(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,})$"
)
_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u26FF\u2700-\u27BF]")
_SINGLE_DOLLAR_RE = re.compile(r"(?<!\\)(?<!\$)\$(?!\$)")
_CURRENCY_PAIR_RE = re.compile(
    r"^\d[\d,.]*(?:\s+(?:million|billion|thousand|k|m|b|usd|vnd|eur|and|to|or|vs|versus|per|–|-|đến|tới|và|hoặc)\b.*)?$",
    flags=re.IGNORECASE,
)
_BOLD_LEADIN_LIST_RE = re.compile(
    r"^[ \t]*(?:[-*+]|\d+[.)])[ \t]+(?:\*\*[^*\n]+?[:：]\*\*|\*\*[^*\n]+?\*\*[:：])"
)
_VI_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    flags=re.IGNORECASE,
)
_VI_EN_GLOSS_RE = re.compile(
    r"(?P<before>(?:\S+\s+){0,3}\S+)\s*\((?P<gloss>[A-Za-z][A-Za-z0-9\-/]*(?:\s+[A-Za-z][A-Za-z0-9\-/]*){0,4})\)"
)
_ALLOWED_SHORT_GLOSS_LOWER = frozenset(
    {"vi", "en", "eg", "ie", "etc", "vs", "cf", "eq", "fig", "sec", "tab", "thm"}
)
_GLOSS_URL_RE = re.compile(r"https?://[^\s<>)\]]+", flags=re.IGNORECASE)
_GLOSS_CITE_BRACKET_RE = re.compile(r"\[[^\[\]\n]*@[A-Za-z][^\[\]\n]*\]")
_GLOSS_PAREN_RE = re.compile(r"(?P<lead>[ \t]*)\((?P<inner>[^()\n]+)\)")
_GLOSS_YEAR_RE = re.compile(r"\b(?:1[6-9]\d{2}|20\d{2})[a-z]?\b")
_GLOSS_CITATION_MARKER_RE = re.compile(
    r"\b(?:et\s+al\.?|n\.d\.|ibid\.?|op\.?\s*cit\.?|cf\.|e\.g\.|i\.e\.|etc\.|vs\.|v\.v\.|"
    r"tr\.|trang|pp?\.|vol\.|no\.|eds?\.|figs?\.|table|tbl\.|sec\.|eq\.|ch\.|chap\.|"
    r"source|nguon|appendix|forthcoming)\b",
    flags=re.IGNORECASE,
)
_GLOSS_ROMAN_RE = re.compile(
    r"^(?:i|ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii)$",
    flags=re.IGNORECASE,
)
_GLOSS_VAR_TUPLE_RE = re.compile(r"^[A-Za-z](?:\s*,\s*[A-Za-z])+$")
_GLOSS_MATH_CHAR_RE = re.compile(r"[=<>+*^_%±≤≥≠≈→←↔⇒⇔∈∉⊂⊆∪∩∀∃∑∏∫∞\\]")
_GLOSS_ENGLISH_PHRASE_RE = re.compile(r"^[A-Za-z][A-Za-z\s\-/'&,]*[A-Za-z]$")
_GLOSS_TRAILING_ACRONYM_RE = re.compile(
    r"^(?P<phrase>[A-Za-z][A-Za-z\s\-/'&]+?)\s*(?:[-–—,:]|\s+or\s+)\s*(?P<acr>[A-Z]{2,6})$"
)
_GLOSS_LEADING_ACRONYM_RE = re.compile(
    r"^(?P<acr>[A-Z]{2,6})\s*[-–—,:]\s*(?P<phrase>[A-Za-z][A-Za-z\s\-/'&]+)$"
)
_GLOSS_LANG_PREFIX_RE = re.compile(r"^(?:english|en)\s*:\s*(.+)$", flags=re.IGNORECASE)
_GLOSS_VI_TONELESS_CUES = frozenset(
    {
        "theo",
        "xem",
        "trong",
        "sau",
        "cho",
        "nhung",
        "khong",
        "truoc",
        "giua",
        "duoi",
        "tren",
        "nguon",
        "trang",
        "chuong",
        "muc",
        "bang",
        "hinh",
    }
)
_GLOSS_ALLOWED_MIXED_CASE = frozenset(
    {
        "YoY",
        "QoQ",
        "MoM",
        "VaR",
        "CVaR",
        "Fed",
        "bps",
        "pp",
        "p.a.",
        "t-stat",
        "z-stat",
        "p-value",
        "F-stat",
        "R-squared",
        "vi",
        "en",
        "eg",
        "ie",
        "etc",
        "vs",
        "cf",
        "eq",
        "fig",
        "sec",
        "tab",
        "thm",
    }
)
_GLOSS_PROPER_INSTITUTIONS_AND_STANDARDS = frozenset(
    {
        "world bank",
        "federal reserve",
        "federal reserve system",
        "european central bank",
        "bank of japan",
        "bank of england",
        "bank for international settlements",
        "international monetary fund",
        "world trade organization",
        "asian development bank",
        "state bank of vietnam",
        "united nations",
        "bretton woods",
        "dow jones",
        "nasdaq",
        "moody's",
        "fitch",
        "bloomberg",
        "reuters",
        "eurostat",
        "eurozone",
        "european union",
        "united states",
        "wall street",
        "silicon valley",
        "new york",
        "london",
        "tokyo",
        "singapore",
        "hong kong",
    }
)
_GLOSS_REGULATORY_STANDARD_RE = re.compile(
    r"^(?:Basel(?:\s+(?:I|II|III|IV))?|Solvency(?:\s+(?:I|II))?|Dodd-Frank|Sarbanes-Oxley|Bretton\s+Woods|MiFID|MiCA)$",
    flags=re.IGNORECASE,
)
_GLOSS_EXTRA_PROPER_NAMES = frozenset(
    {
        "granger",
        "dickey",
        "fuller",
        "johansen",
        "hausman",
        "breusch",
        "pagan",
        "durbin",
        "watson",
        "perron",
        "hodrick",
        "prescott",
        "newey",
        "west",
        "arellano",
        "bond",
        "white",
        "heckman",
        "box",
        "jenkins",
        "engle",
        "bollerslev",
        "merton",
        "treynor",
        "jensen",
        "altman",
        "beneish",
        "piotroski",
        "laspeyres",
        "paasche",
        "herfindahl",
        "hirschman",
        "krugman",
        "mundell",
        "fleming",
    }
)
_GLOSS_EPONYMOUS_NOUNS = frozenset(
    {
        "model",
        "rule",
        "curve",
        "law",
        "theorem",
        "lemma",
        "index",
        "ratio",
        "effect",
        "paradox",
        "test",
        "causality",
        "equilibrium",
        "efficiency",
        "frontier",
        "filter",
        "process",
        "equation",
        "identity",
        "hypothesis",
        "principle",
        "forces",
        "five",
        "matrix",
        "analysis",
        "framework",
        "function",
        "cross",
        "q",
        "score",
        "and",
        "of",
        "the",
    }
)
_GLOSS_GENERIC_REDUNDANT_TERMS = frozenset(
    {
        "monetary policy",
        "fiscal policy",
        "inflation",
        "expected inflation",
        "core inflation",
        "economic growth",
        "capital market",
        "capital markets",
        "financial market",
        "financial markets",
        "stock market",
        "bond market",
        "labor market",
        "labour market",
        "money market",
        "volatility",
        "systemic risk",
        "credit risk",
        "market risk",
        "liquidity risk",
        "operational risk",
        "information asymmetry",
        "asymmetric information",
        "theoretical framework",
        "conceptual framework",
        "literature review",
        "empirical analysis",
        "methodology",
        "research methodology",
        "introduction",
        "conclusion",
        "policy implications",
        "supply-side",
        "demand-side",
        "interest rate",
        "interest rates",
        "exchange rate",
        "exchange rates",
        "credit growth",
        "money supply",
        "aggregate demand",
        "aggregate supply",
        "public debt",
        "budget deficit",
        "trade balance",
        "balance of payments",
        "foreign direct investment",
        "gross domestic product",
        "consumer price index",
        "unemployment",
        "unemployment rate",
        "productivity",
        "competitiveness",
        "sustainability",
        "corporate governance",
        "efficiency",
        "equilibrium",
        "elasticity",
        "transmission mechanism",
        "economic development",
        "financial stability",
        "macroeconomic stability",
        "digital transformation",
        "green finance",
        "deep learning",
        "machine learning",
        "self-attention",
        "artificial intelligence",
        "risk",
        "growth",
        "market",
        "policy",
        "theory",
        "framework",
        "analysis",
        "liquidity",
        "leverage",
        "diversification",
    }
)

# ---------------------------------------------------------------------------
# Sanitizer & Vietnamese Capitalization Constants
# ---------------------------------------------------------------------------

_MATH_FUNC_NAMES = frozenset(
    {
        "sin",
        "cos",
        "tan",
        "cot",
        "sec",
        "csc",
        "log",
        "ln",
        "exp",
        "lim",
        "max",
        "min",
        "sup",
        "inf",
        "det",
        "dim",
        "rank",
        "ker",
        "gcd",
        "lcm",
        "mod",
        "arg",
        "var",
        "cov",
    }
)

_PLAIN_MATH_TOKEN_RE = re.compile(
    r"(?P<ws>[ \t]+)"
    r"|(?P<umath_pre>[∀∃∑∏∫](?:[_^](?:\{[^{}\n]+\}|[A-Za-z0-9∞]))*)"
    r"|(?P<umath_atom>∞)"
    r"|(?P<umath_bin>[×÷·±∈∉⊂⊆∪∩→←↔⇒⇔≤≥≠≈≡])"
    r"|(?P<latex>\\[A-Za-z]+(?:\{[^{}\n]*\})*(?:[_^](?:\{[^{}\n]+\}|[A-Za-z0-9∞]))*)"
    r"|(?P<func>(?<![^\W_])(?:(?:sin|cos|tan|cot|log|ln|exp|lim|max|min|sup|inf|det|dim|rank|ker|gcd|lcm|mod)|[A-Za-z])(?:[_^](?:\{[^{}\n]+\}|[A-Za-z0-9]))*\([A-Za-z0-9_^{}\[\],.+\-*/=: \t']{1,40}\))"
    r"|(?P<group>\([A-Za-z0-9_^{}\[\],.+\-*/=: \t']{1,40}\)|\|[A-Za-z0-9_^{}()\[\],.+\-*/=: \t']{1,30}\|)"
    r"|(?P<subvar>(?<![^\W_])[A-Za-z0-9]+(?:[_^](?:\{[^{}\n]+\}|[A-Za-z0-9∞]))+(?![^\W_]))"
    r"|(?P<coeff>(?<![^\W_])\d+(?:\.\d+)?[A-Za-z](?:[_^](?:\{[^{}\n]+\}|[A-Za-z0-9]))*(?![^\W_]))"
    r"|(?P<num>(?<![^\W_])\d+(?:\.\d+)?(?![^\W_]))"
    r"|(?P<var>(?<![^\W_])[A-Za-z]'*(?![^\W_]))"
    r"|(?P<op>[=<>+\-/*:,])"
    r"|(?P<word>[^\W_]+)"
    r"|(?P<other>[^\s])",
    flags=re.UNICODE,
)

_LINE_PROTECTED_RE = re.compile(
    r"(?P<code>`[^`\n]+`)"
    r"|(?P<dmath>\$\$[^$\n]+\$\$)"
    r"|(?P<link>!?\[[^\]\n]*\]\([^)\n]+\))"
    r"|(?P<attr>\{[^{}\n]+\})"
)

_COMMON_ACRONYMS = frozenset(
    {
        "AI",
        "ALU",
        "APA",
        "API",
        "ASCII",
        "ASR",
        "AWS",
        "BERT",
        "BF16",
        "BIB",
        "BM25",
        "CD",
        "CDN",
        "CI",
        "CLI",
        "CNN",
        "CNTT",
        "COVID",
        "CPI",
        "CPU",
        "CSL",
        "CSS",
        "CSV",
        "CUDA",
        "CV",
        "DB",
        "DL",
        "DNA",
        "DNS",
        "DOC",
        "DOCX",
        "DOM",
        "DQN",
        "DRAM",
        "DRL",
        "ECG",
        "EEG",
        "EU",
        "FP16",
        "FP32",
        "FTS",
        "GAN",
        "GCP",
        "ASEAN",
        "B2B",
        "B2C",
        "CAGR",
        "CAPM",
        "CAR",
        "CEO",
        "CFO",
        "COO",
        "CRM",
        "DCF",
        "EBIT",
        "EBITDA",
        "EPS",
        "ERP",
        "ESG",
        "EUR",
        "FDI",
        "FED",
        "GDP",
        "GSO",
        "IFRS",
        "IPO",
        "IRR",
        "KPI",
        "NIM",
        "NPL",
        "NPV",
        "OECD",
        "OKR",
        "PESTEL",
        "QOQ",
        "ROA",
        "ROE",
        "ROI",
        "SBV",
        "SME",
        "SWOT",
        "USD",
        "VAS",
        "VND",
        "WACC",
        "WTO",
        "XLSX",
        "YOY",
        "VAR",
        "VECM",
        "OLS",
        "GLS",
        "GMM",
        "ARIMA",
        "GARCH",
        "ADF",
        "VIF",
        "LDR",
        "BCTC",
        "ROIC",
        "NOPAT",
        "HOSE",
        "HNX",
        "BIS",
        "FOMC",
        "ECB",
        "BOJ",
        "GIF",
        "GNN",
        "GPS",
        "GPT",
        "GPU",
        "GRPC",
        "GRU",
        "GUI",
        "HBM",
        "HCM",
        "HDD",
        "HDMI",
        "HIV",
        "HN",
        "HTML",
        "HTTP",
        "HTTPS",
        "IDE",
        "IEEE",
        "IMF",
        "INT8",
        "IO",
        "IP",
        "IT",
        "JPEG",
        "JPG",
        "JSON",
        "JWT",
        "KHCN",
        "KNN",
        "KPI",
        "LAN",
        "LCD",
        "LED",
        "LLM",
        "LSTM",
        "MAC",
        "MAN",
        "MDP",
        "ML",
        "MLA",
        "MLP",
        "MP3",
        "MP4",
        "MRI",
        "MT",
        "MVC",
        "NAT",
        "NER",
        "NFC",
        "NLP",
        "NOSQL",
        "NPU",
        "OCR",
        "OECD",
        "ONNX",
        "ORM",
        "OS",
        "PAN",
        "PCA",
        "PCR",
        "AD",
        "AS",
        "IS",
        "LM",
        "PDF",
        "PIN",
        "PPF",
        "PNG",
        "POS",
        "PPO",
        "PPT",
        "PPTX",
        "QA",
        "RAG",
        "RAM",
        "REST",
        "RL",
        "RNA",
        "RNN",
        "ROCM",
        "ROI",
        "ROM",
        "SDK",
        "SGD",
        "SIM",
        "SIMD",
        "SIMT",
        "SOA",
        "SOAP",
        "SQL",
        "SRAM",
        "SSD",
        "SSE",
        "SSH",
        "SSL",
        "STEM",
        "SVD",
        "SVG",
        "SVM",
        "TCP",
        "TEX",
        "THCS",
        "THPT",
        "TLS",
        "TP",
        "TPHCM",
        "TPU",
        "CSR",
        "GNI",
        "GNP",
        "HDI",
        "ODA",
        "PMI",
        "PPI",
        "PPP",
        "WB",
        "TTS",
        "TXT",
        "UBND",
        "UDP",
        "UI",
        "UK",
        "UN",
        "UNESCO",
        "URI",
        "URL",
        "US",
        "USB",
        "UTF",
        "UX",
        "VAE",
        "VN",
        "VPN",
        "WAN",
        "WAV",
        "WEBP",
        "WHO",
        "WIFI",
        "WTO",
        "XLS",
        "XLSX",
        "XML",
        "YAML",
    }
)

_ALLOWED_VI_ACRONYMS = frozenset(
    {
        "ĐH",
        "ĐHQG",
        "ĐHBK",
        "ĐHSP",
        "ĐHKHTN",
        "ĐHCN",
        "ĐHKT",
        "ĐHNN",
        "ĐHY",
        "ĐHQGHN",
        "ĐHQGTPHCM",
        "ĐB",
        "ĐBSCL",
        "ĐBSH",
    }
)

_ROMAN_NUMERALS = frozenset(
    {
        "I",
        "II",
        "III",
        "IV",
        "V",
        "VI",
        "VII",
        "VIII",
        "IX",
        "X",
        "XI",
        "XII",
        "XIII",
        "XIV",
        "XV",
        "XVI",
        "XVII",
        "XVIII",
        "XIX",
        "XX",
    }
)

# Vietnamese toneless ASCII-only syllables can only end in a vowel or nasal (`m`, `n`, `ng`, `nh`);
# stop-coda syllables (`-c`, `-ch`, `-p`, `-t`) always require a sắc/nặng diacritic in Vietnamese.
_VI_ASCII_SYLLABLE_RE = re.compile(
    r"^(?:ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdghklmnpqrstvx])?"
    r"(?:uya|uyu|oai|oao|oay|oeo|ai|ao|au|ay|eo|ia|ie|iu|oa|oe|oi|ua|ue|ui|uo|uy|[aeiouy])"
    r"(?:ng|nh|[mn])?$"
)

_VI_SURNAMES = frozenset(
    {
        "Nguyễn",
        "Trần",
        "Lê",
        "Hoàng",
        "Huỳnh",
        "Phan",
        "Vũ",
        "Võ",
        "Đặng",
        "Bùi",
        "Đỗ",
        "Hồ",
        "Ngô",
        "Dương",
        "Đinh",
        "Trịnh",
        "Đoàn",
        "Lâm",
        "Trương",
        "Phùng",
        "Vương",
        "Tô",
        "Tạ",
        "Mai",
        "Lưu",
        "Lương",
    }
)

_VI_FUNCTION_WORDS_LOWER = frozenset(
    {
        "về",
        "của",
        "các",
        "và",
        "trong",
        "cho",
        "với",
        "từ",
        "đến",
        "trên",
        "dưới",
        "theo",
        "bằng",
        "tại",
        "khi",
        "nếu",
        "là",
        "có",
        "được",
        "không",
        "một",
        "những",
        "để",
        "như",
        "hoặc",
        "hay",
        "nhưng",
        "mà",
        "này",
        "đó",
        "sau",
        "trước",
        "giữa",
        "qua",
        "bởi",
        "do",
        "vì",
        "nên",
        "thì",
        "đã",
        "đang",
        "sẽ",
        "cũng",
        "chỉ",
        "rất",
        "hơn",
        "nhất",
    }
)

_VI_PROPER_NOUN_PHRASES: tuple[tuple[str, ...], ...] = tuple(
    tuple(phrase.split())
    for phrase in (
        "Cộng Hòa Xã Hội Chủ Nghĩa Việt Nam",
        "Thành phố Hồ Chí Minh",
        "Đại Học Quốc Gia",
        "Đại Học Bách Khoa",
        "Đại Học Kinh Tế",
        "Đại Học Sư Phạm",
        "Đại Học Công Nghệ",
        "Liên Minh Châu Âu",
        "Thừa Thiên Huế",
        "Châu Đại Dương",
        "Liên Hợp Quốc",
        "Hồ Chí Minh",
        "Đông Nam Á",
        "Tây Ban Nha",
        "Bồ Đào Nha",
        "Việt Nam",
        "Hà Nội",
        "Đà Nẵng",
        "Hải Phòng",
        "Cần Thơ",
        "Nha Trang",
        "Vũng Tàu",
        "Đà Lạt",
        "Biên Hòa",
        "Bắc Ninh",
        "Quảng Ninh",
        "Thanh Hóa",
        "Nghệ An",
        "Bình Dương",
        "Đồng Nai",
        "Đắk Lắk",
        "Lâm Đồng",
        "Đông Á",
        "Nam Á",
        "Tây Á",
        "Trung Á",
        "Châu Á",
        "Châu Âu",
        "Châu Mỹ",
        "Châu Phi",
        "Bắc Mỹ",
        "Nam Mỹ",
        "Hoa Kỳ",
        "Trung Quốc",
        "Nhật Bản",
        "Hàn Quốc",
        "Triều Tiên",
        "Đài Loan",
        "Hồng Kông",
        "Thái Lan",
        "Ấn Độ",
        "Liên Xô",
        "Thế Chiến",
        "Quốc Hội",
        "Chính Phủ",
    )
)

_VI_CONTEXT_PROPER_CUES = frozenset(
    {
        "tiếng",
        "người",
        "nước",
        "chữ",
        "quốc",
        "tại",
        "ở",
        "sang",
        "văn",
        "miền",
        "vùng",
    }
)
_VI_CONTEXT_PROPER_TARGETS = frozenset(
    {
        "Việt",
        "Anh",
        "Pháp",
        "Đức",
        "Nga",
        "Nhật",
        "Trung",
        "Hàn",
        "Huế",
        "Úc",
        "Ý",
        "Mỹ",
        "Lào",
        "Thái",
    }
)
_VI_ALWAYS_PROPER_SINGLE = frozenset({"Huế", "Úc", "Lào"})

_VI_UNAMBIGUOUS_PROPER_PHRASES: tuple[tuple[str, ...], ...] = tuple(
    tuple(phrase.split())
    for phrase in (
        "Thành phố Hồ Chí Minh",
        "Hồ Chí Minh",
        "Đông Nam Á",
        "Việt Nam",
        "Hà Nội",
        "Đà Nẵng",
        "Hải Phòng",
        "Cần Thơ",
        "Hoa Kỳ",
        "Trung Quốc",
        "Nhật Bản",
        "Hàn Quốc",
        "Thái Lan",
        "Ấn Độ",
        "Đài Loan",
        "Hồng Kông",
        "Tây Ban Nha",
        "Bồ Đào Nha",
        "Thừa Thiên Huế",
        "Liên Hợp Quốc",
        "Liên Minh Châu Âu",
        "Châu Á",
        "Châu Âu",
        "Châu Mỹ",
        "Châu Phi",
    )
)

_FOREIGN_PROPER_NAMES: dict[str, str] = {
    name.lower(): name
    for name in (
        "Phillips",
        "Keynes",
        "Solow",
        "Nash",
        "Pareto",
        "Marshall",
        "Ricardo",
        "Smith",
        "Marx",
        "Mankiw",
        "Samuelson",
        "Friedman",
        "Hayek",
        "Porter",
        "Kotler",
        "Taylor",
        "Okun",
        "Lorenz",
        "Gini",
        "Laffer",
        "Fisher",
        "Mundell",
        "Fleming",
        "Euler",
        "Lagrange",
        "Gauss",
        "Bayes",
        "Markov",
        "Turing",
        "Cauchy",
        "Schwarz",
        "Leontief",
        "Kuznets",
        "Coase",
        "Schumpeter",
        "Veblen",
        "Arrow",
        "Debreu",
        "Stiglitz",
        "Krugman",
        "Piketty",
        "Acemoglu",
        "Lucas",
        "Sargent",
        "Bernanke",
        "Yellen",
        "Minsky",
        "Hicks",
        "Harrod",
        "Domar",
        "Cobb",
        "Douglas",
        "Heckscher",
        "Ohlin",
        "Walras",
        "Cournot",
        "Bertrand",
        "Stackelberg",
        "Black",
        "Scholes",
        "Modigliani",
        "Miller",
        "Markowitz",
        "Sharpe",
        "Fama",
        "French",
        "DuPont",
        "Tobin",
        "Engel",
        "Giffen",
        "Pigou",
        "Slutsky",
        "Kaldor",
        "Ramsey",
        "Romer",
        "Barro",
        "Malthus",
        "Shannon",
        "Fourier",
        "Laplace",
        "Newton",
        "Leibniz",
        "Riemann",
        "Hilbert",
        "Dijkstra",
        "Bellman",
        "Kalman",
    )
}

_NON_VI_FOREIGN_PATTERN_RE = re.compile(
    r"[fjwz]|(?:ll|tt|ss|nn|rr|mm|pp|cc|ff|gg|dd)",
    flags=re.IGNORECASE,
)

# Raw local filename citations like `[main.pdf, Page 18]` or `[slides.pptx, Slide 3]` (forbidden in prose)
_RAW_FILENAME_CITE_RE = re.compile(
    r"\[(?P<inner>[^\]\n]*\b[A-Za-z0-9_.-]+\.(?:pdf|pptx|docx|xlsx|csv|txt|md)\b[^\]\n]*)\](?!\()",
    flags=re.IGNORECASE,
)

_HEADING_STRUCTURAL_PREFIX_RE = re.compile(
    r"^(?:(?:chương|phần|mục|bài|phụ\s+lục)\s+(?:\d+(?:\.\d+)*|[IVX]+|[A-Za-z])\s*[:.\-–—]\s*"
    r"|(?:[IVX]+|\d+(?:\.\d+)*)\s*[.)]\s+"
    r"|\d+(?:\.\d+)+\s+)",
    flags=re.IGNORECASE | re.UNICODE,
)

_ALPHA_WORD_TOKEN_RE = re.compile(r"[^\W\d_]+", flags=re.UNICODE)

# AI-style long dashes (em-dash U+2014, en-dash U+2013, horizontal bar U+2015)
_AI_LONG_DASH_RE = re.compile(r"[—–―]")
_NUMERIC_LONG_DASH_RANGE_RE = re.compile(r"(?<=\d)[ \t]*[—–―][ \t]*(?=\d)")
_CLAUSE_LONG_DASH_RE = re.compile(r"[ \t]*[—–―]+[ \t]*")

# Hierarchical heading numbering helpers
_ABSTRACT_HEADING_TEXT_RE = re.compile(
    r"^(?:tóm\s+tắt|abstract)\s*$",
    flags=re.IGNORECASE | re.UNICODE,
)
_REF_HEADING_TEXT_RE = re.compile(
    r"^(?:tài\s+liệu\s+tham\s+khảo|references|bibliography|works\s+cited)\s*$",
    flags=re.IGNORECASE | re.UNICODE,
)
_EXISTING_NUMERIC_HEADING_PREFIX_RE = re.compile(
    r"^(?:(?P<num_punct>\d+(?:\.\d+)*)\s*[.)]\s+|(?P<num_multi>\d+(?:\.\d+)+)\s+)",
    flags=re.UNICODE,
)
_EXISTING_STRUCTURAL_HEADING_PREFIX_RE = re.compile(
    r"^(?:(?:chương|phần|mục|bài|phụ\s+lục|chapter|section|part|appendix)\s+(?:\d+(?:\.\d+)*|[IVX]+|[A-Za-z])\s*[:.\-–—](?:\s+|$)|[IVX]+\s*[.)]\s+)",
    flags=re.IGNORECASE | re.UNICODE,
)


class ValidationResult(BaseModel):
    """Deterministic validation report compatible with `CriticReport.deterministic_passed` / `deterministic_errors`."""

    passed: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    verified_cite_keys: list[str] = Field(default_factory=list)
    missing_cite_keys: list[str] = Field(default_factory=list)
    verified_cross_refs: list[str] = Field(default_factory=list)
    missing_cross_refs: list[str] = Field(default_factory=list)
    cross_ref_errors: list[str] = Field(default_factory=list)
    verified_image_paths: list[str] = Field(default_factory=list)
    missing_image_paths: list[str] = Field(default_factory=list)
    missing_assigned_figures: list[str] = Field(default_factory=list)
    found_banned_phrases: list[str] = Field(default_factory=list)
    markdown_spacing_errors: list[str] = Field(default_factory=list)
    mermaid_errors: list[str] = Field(default_factory=list)
    math_errors: list[str] = Field(default_factory=list)
    hygiene_errors: list[str] = Field(default_factory=list)
    style_warnings: list[str] = Field(default_factory=list)
    actual_word_count: int = 0
    word_count_errors: list[str] = Field(default_factory=list)
    word_count_warnings: list[str] = Field(default_factory=list)
    plagiarism_warnings: list[str] = Field(default_factory=list)
    quant_grounding_warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Reference, Code Masking & Local Index Loading Helpers
# ---------------------------------------------------------------------------


def is_cross_ref_key(key: str) -> bool:
    """Return True if a `@key` identifier belongs to an internal Pandoc cross-reference."""
    return key.strip().lower().startswith(CROSS_REF_PREFIXES)


def load_valid_bibtex_keys(bib_path: Path) -> set[str]:
    """Load all valid BibTeX citation keys from `references.bib`."""
    if not bib_path.exists():
        return set()
    return extract_bibtex_keys(bib_path.read_text(encoding="utf-8"))


def _normalize_local_ref(ref: str) -> str:
    return re.sub(r"\s+", " ", ref.strip()).lower()


def load_valid_local_citations(
    db: Database | None,
    project_id: str | None,
) -> set[str]:
    """Load valid local citation labels (e.g. `Slide 1`, `Page 2`, `file.pdf, Page 1`) from SQLite FTS5."""
    if db is None or not project_id:
        return set()
    refs: set[str] = set()
    for chunk in db.list_project_chunks(project_id):
        loc = (chunk.get("location_label") or "").strip()
        src = (chunk.get("source_file") or "").strip()
        if loc:
            refs.add(_normalize_local_ref(loc))
        if src and loc:
            refs.add(_normalize_local_ref(f"{src}, {loc}"))
    return refs


def _strip_code_segments(markdown_text: str) -> str:
    """Replace fenced and inline code blocks with spaces so code examples are not misparsed."""
    without_fences = _FENCED_CODE_BLOCK_RE.sub("\n", markdown_text)
    return _INLINE_CODE_RE.sub("", without_fences)


def _split_lines_normalized(markdown_text: str) -> list[str]:
    return markdown_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def _yaml_frontmatter_end_index(lines: Sequence[str]) -> int:
    """Return index of closing `---` line if document starts with YAML frontmatter, else -1."""
    if not lines or lines[0].strip() != "---":
        return -1
    for idx in range(1, len(lines)):
        if lines[idx].strip() in {"---", "..."}:
            return idx
    return -1


def _non_code_lines(markdown_text: str) -> list[tuple[int, str]]:
    """Yield `(1-indexed line_no, line_without_inline_code)` skipping YAML frontmatter and fenced code blocks."""
    lines = _split_lines_normalized(markdown_text)
    fm_end = _yaml_frontmatter_end_index(lines)
    out: list[tuple[int, str]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for idx, line in enumerate(lines):
        if idx <= fm_end:
            continue
        fence_match = _FENCE_LINE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
                fence_char = ""
                fence_len = 0
            continue
        if in_fence:
            continue
        out.append((idx + 1, _INLINE_CODE_RE.sub("", line)))
    return out


# ---------------------------------------------------------------------------
# Deterministic Academic Markdown Sanitizer (`sanitize_academic_markdown`)
# ---------------------------------------------------------------------------


def _replace_unicode_math_inside_math(expr: str) -> str:
    """Replace all Unicode math glyphs inside a math expression with LaTeX commands."""
    if not _UNICODE_MATH_CHARS_RE.search(expr):
        return expr

    out: list[str] = []
    n = len(expr)
    for idx, ch in enumerate(expr):
        macro = UNICODE_MATH_SYMBOLS.get(ch)
        if macro is None:
            out.append(ch)
            continue

        prev_out = out[-1][-1] if out and out[-1] else ""
        next_ch = expr[idx + 1] if idx + 1 < n else ""

        if ch in _UNICODE_MATH_BINARY_OPS:
            if prev_out and not prev_out.isspace() and prev_out not in "([{\n^_":
                out.append(" ")
            out.append(macro)
            if next_ch and not next_ch.isspace() and next_ch not in ")]}\n^_":
                out.append(" ")
        elif ch in _UNICODE_MATH_BIG_OPS:
            out.append(macro)
            if next_ch and not next_ch.isspace() and next_ch not in "_^{([])}\n":
                out.append(" ")
        elif ch in _UNICODE_MATH_QUANTIFIERS:
            out.append(macro)
            if next_ch and not next_ch.isspace() and next_ch not in ")]}\n":
                out.append(" ")
        else:
            # Standalone symbol such as `∞` -> `\infty`
            out.append(macro)
            if next_ch and next_ch.isascii() and next_ch.isalpha():
                out.append(" ")

    result = "".join(out)
    if "\n" not in result:
        result = re.sub(r"[ \t]{2,}", " ", result).strip()
    return result


def _is_pure_math_group(group_text: str) -> bool:
    """Return True if a parenthesized or pipe-delimited group looks like pure math rather than prose."""
    inner = group_text[1:-1].strip()
    if not inner:
        return False
    for word in re.findall(r"[A-Za-z]+", inner):
        if len(word) >= 2 and word.lower() not in _MATH_FUNC_NAMES:
            return False
    return True


def _wrap_plain_unicode_math(segment: str) -> str:
    """Find plain-text math expressions containing Unicode math glyphs, convert to LaTeX, and wrap in `$...$`."""
    if not _UNICODE_MATH_CHARS_RE.search(segment):
        return segment

    raw_tokens: list[tuple[str, str, int, int]] = []
    for m in _PLAIN_MATH_TOKEN_RE.finditer(segment):
        kind = m.lastgroup or "other"
        text = m.group(0)
        if kind == "group" and not _is_pure_math_group(text):
            # Re-emit as plain non-math characters so inner variables aren't swallowed as prose
            for sub_m in re.finditer(r"[ \t]+|[^\W_]+|[^\s]", text, flags=re.UNICODE):
                sub_text = sub_m.group(0)
                sub_start = m.start() + sub_m.start()
                sub_end = m.start() + sub_m.end()
                if sub_text[0].isspace():
                    raw_tokens.append(("ws", sub_text, sub_start, sub_end))
                else:
                    raw_tokens.append(("other", sub_text, sub_start, sub_end))
            continue

        if kind in {"umath_pre", "umath_atom", "umath_bin"}:
            cat = "umath"
        elif kind in {"latex", "func", "group", "subvar", "coeff", "num", "var"}:
            cat = "atom"
        elif kind == "ws":
            cat = "ws"
        elif kind == "op":
            cat = "op"
        else:
            cat = "other"
        raw_tokens.append((cat, text, m.start(), m.end()))

    total = len(raw_tokens)

    def _prev_non_ws(idx: int) -> int:
        j = idx - 1
        while j >= 0 and raw_tokens[j][0] == "ws":
            j -= 1
        return j

    def _next_non_ws(idx: int) -> int:
        j = idx + 1
        while j < total and raw_tokens[j][0] == "ws":
            j += 1
        return j

    spans: list[tuple[int, int]] = []
    for k, (cat, _text, _s, _e) in enumerate(raw_tokens):
        if cat != "umath":
            continue

        # Expand left
        left = k
        while True:
            j = _prev_non_ws(left)
            if j < 0:
                break
            j_cat, j_text, _, _ = raw_tokens[j]
            if j_cat in {"atom", "umath"}:
                left = j
                continue
            if j_cat == "op":
                p = _prev_non_ws(j)
                if p >= 0 and raw_tokens[p][0] in {"atom", "umath"}:
                    left = p
                    continue
                # Unary +/- attached directly to left token (avoid absorbing bullet `- `)
                if j_text in {"+", "-"} and j == left - 1:
                    left = j
                break
            break

        # Expand right
        right = k
        while True:
            j = _next_non_ws(right)
            if j >= total:
                break
            j_cat, j_text, _, _ = raw_tokens[j]
            if j_cat in {"atom", "umath"}:
                right = j
                continue
            if j_cat == "op" and j_text not in {",", ":"}:
                nxt = _next_non_ws(j)
                if nxt < total and raw_tokens[nxt][0] in {"atom", "umath"}:
                    right = nxt
                    continue
            break

        spans.append((left, right))

    if not spans:
        return segment

    # Merge overlapping or adjacent spans (including spans separated only by whitespace)
    merged: list[tuple[int, int]] = []
    for left, right in spans:
        if merged and left <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], right))
        else:
            merged.append((left, right))

    out_parts: list[str] = []
    cursor = 0
    for left, right in merged:
        span_start = raw_tokens[left][2]
        span_end = raw_tokens[right][3]
        if span_start > cursor:
            out_parts.append(segment[cursor:span_start])
        raw_expr = segment[span_start:span_end]
        converted = _replace_unicode_math_inside_math(raw_expr).strip()
        out_parts.append(f"${converted}$")
        cursor = span_end
    if cursor < len(segment):
        out_parts.append(segment[cursor:])
    return "".join(out_parts)


def _split_line_with_inline_math(line: str) -> list[tuple[str, str]]:
    """Split a single non-code Markdown line into `(kind, text)` segments.

    Segment kinds:
    - `'protected'`: inline code, links/images, Pandoc `{...}` attributes
    - `'dmath'`: single-line `$$...$$` display math
    - `'imath'`: valid inline `$...$` math span (excluding standalone currency pairs like `$5 and $10`)
    - `'text'`: ordinary prose outside math/code/attributes
    """
    segments: list[tuple[str, str]] = []

    def _process_plain_with_single_dollars(chunk: str) -> None:
        if "$" not in chunk:
            if chunk:
                segments.append(("text", chunk))
            return

        positions = [m.start() for m in _SINGLE_DOLLAR_RE.finditer(chunk)]
        if len(positions) < 2:
            segments.append(("text", chunk))
            return

        cursor = 0
        idx = 0
        while idx < len(positions):
            start = positions[idx]
            if idx + 1 >= len(positions):
                break
            end = positions[idx + 1]
            inner = chunk[start + 1 : end]

            # Skip standalone currency pairs like `$5 and $10` or `$5 đến $10`
            next_char = chunk[end + 1] if end + 1 < len(chunk) else ""
            if (
                inner
                and not inner[0].isspace()
                and inner[-1].isspace()
                and next_char.isdigit()
                and _CURRENCY_PAIR_RE.match(inner.strip())
            ):
                idx += 2
                continue

            if not inner.strip():
                idx += 2
                continue

            if start > cursor:
                segments.append(("text", chunk[cursor:start]))
            segments.append(("imath", chunk[start : end + 1]))
            cursor = end + 1
            idx += 2

        if cursor < len(chunk):
            segments.append(("text", chunk[cursor:]))

    cursor = 0
    for m in _LINE_PROTECTED_RE.finditer(line):
        if m.start() > cursor:
            _process_plain_with_single_dollars(line[cursor : m.start()])
        kind = m.lastgroup
        if kind == "dmath":
            segments.append(("dmath", m.group(0)))
        else:
            segments.append(("protected", m.group(0)))
        cursor = m.end()
    if cursor < len(line):
        _process_plain_with_single_dollars(line[cursor:])

    return segments


def _sanitize_unicode_math_line(line: str) -> str:
    """Convert Unicode math glyphs on a single Markdown line (outside fenced code/display blocks)."""
    if not _UNICODE_MATH_CHARS_RE.search(line):
        return line

    out: list[str] = []
    for kind, text in _split_line_with_inline_math(line):
        if kind == "protected":
            out.append(text)
        elif kind == "dmath":
            inner = text[2:-2]
            out.append(f"$${_replace_unicode_math_inside_math(inner)}$$")
        elif kind == "imath":
            inner = text[1:-1]
            out.append(f"${_replace_unicode_math_inside_math(inner)}$")
        else:
            out.append(_wrap_plain_unicode_math(text))
    return "".join(out)


def _is_acronym_or_special_case(word: str) -> bool:
    """Return True if a token is an ASCII acronym, CamelCase tech name, Roman numeral, or allowed VI acronym."""
    if not word:
        return False
    nfc = unicodedata.normalize("NFC", word)
    if nfc in _ALLOWED_VI_ACRONYMS:
        return True
    if nfc.isascii():
        if nfc in _COMMON_ACRONYMS or nfc in _ROMAN_NUMERALS:
            return True
        # CamelCase / mixed internal uppercase (e.g. FlashAttention, PyTorch, LaTeX, NoSQL)
        if any(ch.isupper() for ch in nfc[1:]) and any(ch.islower() for ch in nfc):
            return True
    return False


def _is_vietnamese_word_shape(word: str) -> bool:
    """Return True if an alphabetic word fits Vietnamese orthography (diacritic or valid toneless VI syllable)."""
    if not word or not word.isalpha():
        return False
    nfc = unicodedata.normalize("NFC", word)
    if _is_acronym_or_special_case(nfc):
        return False
    if _VI_DIACRITIC_RE.search(nfc):
        return True
    if not nfc.isascii():
        return False
    if len(nfc) > 7:
        return False
    return bool(_VI_ASCII_SYLLABLE_RE.fullmatch(nfc.lower()))


def _is_title_case_word(word: str) -> bool:
    """Return True if a word starts with uppercase and is not ALL CAPS (or is a 1-char uppercase diacritic like `Ý`)."""
    if not word or not word[0].isupper():
        return False
    if len(word) == 1:
        return bool(_VI_DIACRITIC_RE.search(word))
    return word[1:].islower()


def _is_all_caps_vietnamese_word(word: str) -> bool:
    """Return True if a word is an ALL-CAPS Vietnamese word (with diacritics) and not an allowed acronym."""
    nfc = unicodedata.normalize("NFC", word)
    if len(nfc) < 2 or not nfc.isalpha() or not nfc.isupper():
        return False
    if nfc in _ALLOWED_VI_ACRONYMS:
        return False
    return bool(_VI_DIACRITIC_RE.search(nfc))


def _is_all_caps_ascii_acronym(word: str) -> bool:
    """Return True if a word is an ALL-CAPS ASCII acronym/initialism (API, PDF, HTTP, SQL, GPU, ...)."""
    return len(word) >= 2 and word.isascii() and word.isalpha() and word.isupper()


def _lowercase_word(word: str) -> str:
    return unicodedata.normalize("NFC", word).lower()


def _sentence_case_word(word: str) -> str:
    nfc = unicodedata.normalize("NFC", word)
    if not nfc:
        return nfc
    return nfc[0].upper() + nfc[1:].lower()


def _find_protected_proper_noun_map(
    words: Sequence[tuple[str, int, int]],
    source_text: str,
    *,
    match_lowercase_unambiguous: bool = False,
) -> dict[int, str]:
    """Return `{word_idx: canonical_form}` for known Vietnamese proper nouns and likely personal names.

    When an input phrase is written in ALL CAPS (e.g., `VIỆT NAM`, `HỒ CHÍ MINH`, `ĐÔNG NAM Á`) or
    lowercase (when `match_lowercase_unambiguous=True`), maps each word to its canonical proper-noun
    casing (`Việt Nam`, `Hồ Chí Minh`, `Đông Nam Á`).
    """
    protected: dict[int, str] = {}
    n = len(words)
    lowers = [unicodedata.normalize("NFC", w[0]).lower() for w in words]
    nfcs = [unicodedata.normalize("NFC", w[0]) for w in words]

    def _register_phrase_list(
        phrases: Sequence[tuple[str, ...]], *, require_capitalized: bool
    ) -> None:
        for phrase in phrases:
            plen = len(phrase)
            if plen > n:
                continue
            phrase_low = tuple(p.lower() for p in phrase)
            for i in range(n - plen + 1):
                if tuple(lowers[i : i + plen]) != phrase_low:
                    continue
                adjacent = True
                for k in range(i, i + plen - 1):
                    gap = source_text[words[k][2] : words[k + 1][1]]
                    if not gap.isspace():
                        adjacent = False
                        break
                if not adjacent:
                    continue
                if require_capitalized and not all(
                    nfcs[k][0].isupper() for k in range(i, i + plen)
                ):
                    continue
                for offset, k in enumerate(range(i, i + plen)):
                    if k in protected:
                        continue
                    w_nfc = nfcs[k]
                    is_shouted = w_nfc.isupper() and len(w_nfc) >= 2
                    if is_shouted or w_nfc[0].islower():
                        protected[k] = phrase[offset]
                    else:
                        protected[k] = words[k][0]

    # 1. Exact multi-word Vietnamese proper nouns
    _register_phrase_list(_VI_PROPER_NOUN_PHRASES, require_capitalized=True)
    if match_lowercase_unambiguous:
        _register_phrase_list(
            _VI_UNAMBIGUOUS_PROPER_PHRASES, require_capitalized=False
        )

    # 2. Always-proper single words and context-cued single proper nouns (e.g. `tiếng Việt`, `nước Pháp`, `của Mỹ`)
    always_proper_by_lower = {w.lower(): w for w in _VI_ALWAYS_PROPER_SINGLE}
    context_proper_by_lower = {w.lower(): w for w in _VI_CONTEXT_PROPER_TARGETS}
    lowercase_country_cues = _VI_CONTEXT_PROPER_CUES | {"của", "từ", "giữa"}
    lowercase_country_targets = {"mỹ": "Mỹ", "pháp": "Pháp", "đức": "Đức", "nga": "Nga", "úc": "Úc", "lào": "Lào", "huế": "Huế"}
    my_non_country_prev = {"thẩm", "hoàn", "tuyệt", "duy"}
    my_non_country_next = {"thuật", "phẩm", "quan", "học", "vị", "miều", "nhân", "từ", "lệ"}
    for i, w in enumerate(nfcs):
        if i in protected:
            continue
        low = lowers[i]
        if w in _VI_ALWAYS_PROPER_SINGLE or (
            w.isupper() and len(w) >= 2 and low in always_proper_by_lower
        ) or (match_lowercase_unambiguous and low in always_proper_by_lower):
            protected[i] = always_proper_by_lower[low]
            continue
        if low == "mỹ" and w[0].isupper():
            prev_low = lowers[i - 1] if i > 0 else ""
            next_low = lowers[i + 1] if i + 1 < n else ""
            if prev_low not in my_non_country_prev and next_low not in my_non_country_next:
                protected[i] = "Mỹ"
                continue
        if i > 0:
            gap = source_text[words[i - 1][2] : words[i][1]]
            if gap.isspace():
                if (
                    w in _VI_CONTEXT_PROPER_TARGETS
                    or (w.isupper() and len(w) >= 2 and low in context_proper_by_lower)
                ) and lowers[i - 1] in _VI_CONTEXT_PROPER_CUES:
                    protected[i] = context_proper_by_lower[low]
                    continue
                if (
                    match_lowercase_unambiguous
                    and low in lowercase_country_targets
                    and lowers[i - 1] in lowercase_country_cues
                ):
                    protected[i] = lowercase_country_targets[low]

    # 3. Likely Vietnamese personal names (2-4 consecutive Title-Case words starting with a surname,
    #    containing no Vietnamese function words such as `Về`, `Của`, `Các`, `Trong`, ...)
    i = 0
    while i < n:
        if nfcs[i] in _VI_SURNAMES and _is_title_case_word(nfcs[i]):
            j = i + 1
            while j < n:
                gap = source_text[words[j - 1][2] : words[j][1]]
                if not gap.isspace():
                    break
                if not (
                    _is_title_case_word(nfcs[j]) and _is_vietnamese_word_shape(nfcs[j])
                ):
                    break
                j += 1
            run_len = j - i
            if 2 <= run_len <= 4:
                if not any(lowers[k] in _VI_FUNCTION_WORDS_LOWER for k in range(i, j)):
                    for k in range(i, j):
                        protected.setdefault(k, words[k][0])
            i = j
        else:
            i += 1

    return protected


def _find_protected_proper_noun_indices(
    words: Sequence[tuple[str, int, int]],
    source_text: str,
) -> set[int]:
    """Return word indices of properly cased Vietnamese proper nouns (excluding shouted ALL CAPS)."""
    proper_map = _find_protected_proper_noun_map(words, source_text)
    return {
        idx
        for idx in proper_map
        if not _is_all_caps_vietnamese_word(words[idx][0])
    }


def _is_sentence_or_clause_start(text: str, pos: int) -> bool:
    """Return True if `pos` is at the start of a line, heading, numbered prefix, sentence, or opening quote."""
    prefix = text[:pos]
    if not prefix.strip():
        return True
    if _HEADING_STRUCTURAL_PREFIX_RE.fullmatch(prefix.lstrip()):
        return True
    stripped = prefix.rstrip()
    if stripped.endswith(
        (".", "!", "?", ":", "—", "–", "-", '"', "'", "“", "‘", "(", "[", "**", "*")
    ):
        return True
    return False


def _is_foreign_proper_name_token(word: str) -> bool:
    """Return True if a token is a known or orthographically foreign proper name (e.g., Phillips, Keynes, Solow)."""
    if not word or not word.isascii():
        return False
    low = word.lower()
    if low in _FOREIGN_PROPER_NAMES:
        return True
    if word[0].isupper() and not (word.isupper() and len(word) >= 2):
        if _NON_VI_FOREIGN_PATTERN_RE.search(word):
            return True
        if not _is_vietnamese_word_shape(word):
            return True
    return False


def _is_protected_uppercase_acronym(
    word: str,
    start: int,
    end: int,
    source_text: str,
    *,
    has_all_caps_vi: bool,
) -> bool:
    """Return True if a token is an acronym/uppercase symbol (`(PPF)`, `GDP`, `IS-LM`, `COVID-19`, ...)."""
    nfc = unicodedata.normalize("NFC", word)
    if _is_acronym_or_special_case(nfc):
        return True
    if not (nfc.isascii() and len(nfc) >= 2 and nfc.isupper()):
        return False
    if not has_all_caps_vi:
        return True
    # Even inside an ALL-CAPS Vietnamese heading, preserve real acronyms, parenthesized codes like (PPF),
    # hyphenated codes like IS-LM / AD-AS / COVID-19, or non-Vietnamese letter sequences.
    prev_ch = source_text[start - 1] if start > 0 else ""
    next_ch = source_text[end] if end < len(source_text) else ""
    if prev_ch == "(" and next_ch == ")":
        return True
    if prev_ch == "-" or next_ch == "-":
        return True
    if not _is_vietnamese_word_shape(nfc):
        return True
    return False


def _normalize_vietnamese_title_body(body: str) -> str:
    """Normalize a heading/title body into Vietnamese sentence case without ever calling `.lower()` blindly.

    - Preserves leading numbering prefixes (`1.`, `1.1.`, `2.3.`, `Chương 1:`).
    - Always capitalizes the first content letter after the prefix.
    - Preserves 100% of acronyms and uppercase symbols even inside parentheses or hyphenated
      (`(PPF)`, `GDP`, `CPI`, `FDI`, `IS-LM`, `AD-AS`, `SWOT`, `PESTEL`, `AI`, `API`, `SQL`, `COVID-19`).
    - Preserves foreign proper names (`Phillips`, `Keynes`, `Solow`, `Nash`, `Mankiw`, ...) and
      Vietnamese geographic/organizational proper nouns (`Việt Nam`, `Hà Nội`, `TP. Hồ Chí Minh`,
      `Đông Nam Á`, `Châu Á`, `Châu Âu`, ...).
    - Only lowercases excessive Title Case when >= 60% of non-acronym content words are capitalized
      (or when shouted ALL-CAPS Vietnamese words are present).
    """
    if not body or not body.strip():
        return body

    # Mask protected segments (code, math, links, attributes) so we never mutate inside them
    placeholders: dict[str, str] = {}
    masked_parts: list[str] = []
    for idx, (kind, seg) in enumerate(_split_line_with_inline_math(body)):
        if kind == "text":
            masked_parts.append(seg)
        else:
            token = f" \x00P{idx}\x00 "
            placeholders[token.strip()] = seg
            masked_parts.append(token.strip())
    masked = "".join(masked_parts)

    # Extract alphabetic words outside placeholder tokens
    words: list[tuple[str, int, int]] = []
    for m in _ALPHA_WORD_TOKEN_RE.finditer(masked):
        start, end = m.start(), m.end()
        if start > 0 and masked[start - 1] == "\x00":
            continue
        words.append((m.group(0), start, end))

    if not words:
        return body

    # Identify leading structural prefix (e.g., `1. `, `1.1. `, `2.3. `, `Chương 1: `)
    prefix_match = _HEADING_STRUCTURAL_PREFIX_RE.match(masked)
    first_content_char = prefix_match.end() if prefix_match else 0

    first_content_word_idx: int | None = None
    for idx, (_w, start, _end) in enumerate(words):
        if start >= first_content_char:
            first_content_word_idx = idx
            break

    has_vi_diacritics = bool(_VI_DIACRITIC_RE.search(masked))
    has_all_caps_vi = has_vi_diacritics and any(
        _is_all_caps_vietnamese_word(w[0]) for w in words
    )

    # 1. Identify protected uppercase acronyms / symbols
    acronym_indices: set[int] = set()
    for idx, (word, start, end) in enumerate(words):
        if _is_protected_uppercase_acronym(
            word, start, end, masked, has_all_caps_vi=has_all_caps_vi
        ):
            acronym_indices.add(idx)

    # 2. Identify protected Vietnamese & foreign proper nouns with canonical casing
    protected_map: dict[int, str] = (
        _find_protected_proper_noun_map(
            words, masked, match_lowercase_unambiguous=True
        )
        if has_vi_diacritics
        else {}
    )
    for idx, (word, _start, _end) in enumerate(words):
        if idx in acronym_indices or idx in protected_map:
            continue
        nfc = unicodedata.normalize("NFC", word)
        low = nfc.lower()
        if low in _FOREIGN_PROPER_NAMES:
            protected_map[idx] = _FOREIGN_PROPER_NAMES[low]
        elif _is_foreign_proper_name_token(nfc):
            protected_map[idx] = word

    first_word_needs_cap = (
        first_content_word_idx is not None
        and first_content_word_idx not in acronym_indices
        and unicodedata.normalize("NFC", words[first_content_word_idx][0])[0].islower()
    )

    # 3. Evaluate 60% Title Case threshold over non-acronym content words
    content_start_idx = first_content_word_idx if first_content_word_idx is not None else 0
    eval_indices = [
        idx
        for idx in range(content_start_idx, len(words))
        if idx not in acronym_indices
    ]
    cap_eval_count = sum(
        1
        for idx in eval_indices
        if unicodedata.normalize("NFC", words[idx][0])[0].isupper()
    )
    # Also detect localized English-style Title Case runs (>= 3 consecutive unprotected Vietnamese words)
    # even when the rest of the heading was lowercased (e.g., `đường phillips và Đường Giới Hạn Sản Xuất (ppf)`).
    has_title_case_run = False
    if has_vi_diacritics:
        run_len = 0
        for idx in eval_indices:
            w_tok = words[idx][0]
            if (
                idx not in protected_map
                and _is_title_case_word(w_tok)
                and _is_vietnamese_word_shape(w_tok)
            ):
                run_len += 1
                if run_len >= 3:
                    has_title_case_run = True
                    break
            else:
                run_len = 0

    has_excessive_title_case = (
        has_vi_diacritics
        and len(eval_indices) >= 2
        and ((cap_eval_count / len(eval_indices)) >= 0.60 or has_title_case_run)
        and any(
            idx != first_content_word_idx
            and idx not in protected_map
            and _is_title_case_word(words[idx][0])
            and _is_vietnamese_word_shape(words[idx][0])
            for idx in eval_indices
        )
    )
    normalize_title_case = has_all_caps_vi or has_excessive_title_case
    has_protected_casing_fix = any(
        protected_map[idx] != words[idx][0] for idx in protected_map
    )

    should_normalize = (
        normalize_title_case or first_word_needs_cap or has_protected_casing_fix
    )
    if not should_normalize:
        return body

    # 4. Replace words left-to-right (never blindly lowercasing the entire string)
    out: list[str] = []
    cursor = 0
    for idx, (word, start, end) in enumerate(words):
        if start > cursor:
            out.append(masked[cursor:start])

        is_first_word = idx == 0 or idx == first_content_word_idx
        nfc = unicodedata.normalize("NFC", word)

        if idx in acronym_indices:
            replacement = word
        elif idx in protected_map:
            replacement = protected_map[idx]
            if is_first_word and replacement and replacement[0].islower():
                replacement = _sentence_case_word(replacement)
        elif _is_all_caps_ascii_acronym(nfc):
            if has_all_caps_vi and _is_vietnamese_word_shape(nfc):
                replacement = (
                    _sentence_case_word(nfc) if is_first_word else _lowercase_word(nfc)
                )
            else:
                replacement = word
        elif _is_all_caps_vietnamese_word(nfc):
            replacement = (
                _sentence_case_word(nfc) if is_first_word else _lowercase_word(nfc)
            )
        elif _is_title_case_word(nfc) and _is_vietnamese_word_shape(nfc):
            if is_first_word or not normalize_title_case:
                replacement = word
            else:
                replacement = _lowercase_word(nfc)
        elif is_first_word and nfc[0].islower():
            replacement = _sentence_case_word(nfc)
        else:
            replacement = word

        out.append(replacement)
        cursor = end

    if cursor < len(masked):
        out.append(masked[cursor:])

    result = "".join(out)
    for key, original in placeholders.items():
        result = result.replace(key, original)

    # Restore unambiguous acronyms even if the input heading was typed in all lowercase
    # (skipping short 2-letter tokens that could collide with common Vietnamese words unless hyphenated).
    _unambiguous_lower_acronyms = (
        "IS-LM",
        "AD-AS",
        "COVID-19",
        "PPF",
        "GDP",
        "CPI",
        "FDI",
        "SWOT",
        "PESTEL",
        "API",
        "SQL",
        "PDF",
        "IEEE",
        "APA",
        "OECD",
        "ASEAN",
        "WTO",
        "IMF",
        "WACC",
        "CAPM",
        "EBITDA",
        "EBIT",
        "ROE",
        "ROA",
        "ROI",
        "NPV",
        "IRR",
        "ESG",
        "SME",
        "LLM",
        "NLP",
        "RAG",
        "FTS5",
        "DOCX",
        "XLSX",
        "PPTX",
        "CSV",
        "HTML",
        "JSON",
        "HTTP",
        "HTTPS",
    )
    for acr in _unambiguous_lower_acronyms:
        result = re.sub(
            rf"(?<![A-Za-z0-9_]){re.escape(acr)}(?![A-Za-z0-9_])",
            acr,
            result,
            flags=re.IGNORECASE,
        )
    return result

def normalize_vietnamese_heading_case(heading: str) -> str:
    """Normalize a Markdown heading or plain title into Vietnamese sentence case.

    Preserves leading Markdown hashes (`#`, `##`, `###`, ...), section numbering prefixes
    (`1.`, `1.1.`, `2.3.`, `Chương 1:`), and trailing Pandoc `{#sec-...}` attributes, while
    forcing the first content letter to be capitalized and preserving acronyms (`GDP`, `CPI`,
    `AI`, `IT`, `SWOT`, `PESTEL`, `API`, `SQL`, `PDF`, `IEEE`, `APA`, `COVID-19`, ...) and
    common Vietnamese proper nouns (`Việt Nam`, `Hà Nội`, `TP. Hồ Chí Minh`, `Đông Nam Á`, ...).
    """
    if not heading or not heading.strip():
        return heading

    heading_match = _ATX_HEADING_PARTS_RE.match(heading)
    if heading_match:
        indent = heading_match.group("indent")
        hashes = heading_match.group("hashes")
        space = heading_match.group("space")
        body = heading_match.group("body")
        attr = heading_match.group("attr") or ""
        normalized_body = _normalize_vietnamese_title_body(body)
        return f"{indent}{hashes}{space}{normalized_body}{attr}"

    return _normalize_vietnamese_title_body(heading)


def _normalize_vietnamese_prose_segment(segment: str) -> str:
    """Normalize Vietnamese Title-Case runs (>= 3 words) and shouted ALL-CAPS Vietnamese words in prose."""
    if not _VI_DIACRITIC_RE.search(segment):
        return segment

    words = [
        (m.group(0), m.start(), m.end()) for m in _ALPHA_WORD_TOKEN_RE.finditer(segment)
    ]
    if not words:
        return segment

    protected_map = _find_protected_proper_noun_map(words, segment)
    protected_indices = {
        idx for idx in protected_map if not _is_all_caps_vietnamese_word(words[idx][0])
    }
    replacements: dict[int, str] = {}
    n = len(words)

    # Pass 1: ALL-CAPS Vietnamese runs (1+ words containing at least one ALL-CAPS VI word with diacritic)
    i = 0
    while i < n:
        w = unicodedata.normalize("NFC", words[i][0])
        is_caps_vi_candidate = (
            i not in protected_indices
            and not _is_acronym_or_special_case(w)
            and (
                _is_all_caps_vietnamese_word(w)
                or (_is_all_caps_ascii_acronym(w) and _is_vietnamese_word_shape(w))
            )
        )
        if not is_caps_vi_candidate:
            i += 1
            continue

        j = i + 1
        while j < n:
            gap = segment[words[j - 1][2] : words[j][1]]
            if not gap.isspace():
                break
            wj = unicodedata.normalize("NFC", words[j][0])
            if (
                j not in protected_indices
                and not _is_acronym_or_special_case(wj)
                and (
                    _is_all_caps_vietnamese_word(wj)
                    or (
                        _is_all_caps_ascii_acronym(wj) and _is_vietnamese_word_shape(wj)
                    )
                )
            ):
                j += 1
            else:
                break

        if any(_is_all_caps_vietnamese_word(words[k][0]) for k in range(i, j)):
            starts_clause = _is_sentence_or_clause_start(segment, words[i][1])
            for k in range(i, j):
                if k in protected_map:
                    replacements[k] = protected_map[k]
                elif k == i and starts_clause:
                    replacements[k] = _sentence_case_word(words[k][0])
                else:
                    replacements[k] = _lowercase_word(words[k][0])
        i = j

    # Pass 2: Consecutive Title-Case Vietnamese runs of >= 3 words (containing >= 1 Vietnamese diacritic)
    i = 0
    while i < n:
        w = words[i][0]
        if (
            i in replacements
            or i in protected_indices
            or not (_is_title_case_word(w) and _is_vietnamese_word_shape(w))
        ):
            i += 1
            continue

        j = i + 1
        while j < n:
            gap = segment[words[j - 1][2] : words[j][1]]
            if not gap.isspace():
                break
            wj = words[j][0]
            if (
                j not in replacements
                and j not in protected_indices
                and _is_title_case_word(wj)
                and _is_vietnamese_word_shape(wj)
            ):
                j += 1
            else:
                break

        run_len = j - i
        if run_len >= 3 and any(
            _VI_DIACRITIC_RE.search(words[k][0]) for k in range(i, j)
        ):
            starts_clause = _is_sentence_or_clause_start(segment, words[i][1])
            for k in range(i, j):
                if k == i and starts_clause:
                    replacements[k] = words[k][0]
                else:
                    replacements[k] = _lowercase_word(words[k][0])
        i = j

    if not replacements:
        return segment

    out: list[str] = []
    cursor = 0
    for idx, (_w, start, end) in enumerate(words):
        if idx not in replacements:
            continue
        if start > cursor:
            out.append(segment[cursor:start])
        out.append(replacements[idx])
        cursor = end
    if cursor < len(segment):
        out.append(segment[cursor:])
    return "".join(out)


def _normalize_long_dashes_segment(segment: str) -> str:
    """Normalize AI em-dash/en-dash/horizontal-bar characters in a prose text segment.

    - Adjacent numeric ranges (`2020–2025`, `10–15%`) become tight short hyphens (`2020-2025`, `10-15%`).
    - Clause-separating long dashes (`—`, `–`, `―`) become spaced short hyphens (` - `) with
      extra surrounding whitespace collapsed.
    """
    if not _AI_LONG_DASH_RE.search(segment):
        return segment
    normalized = _NUMERIC_LONG_DASH_RANGE_RE.sub("-", segment)
    normalized = _CLAUSE_LONG_DASH_RE.sub(" - ", normalized)
    return normalized


def _sanitize_long_dashes_line(line: str) -> str:
    """Convert AI long dashes (`—`, `–`, `―`) on a single non-code Markdown line.

    Skips Markdown table separator rows (`| --- |`), inline math (`$...$`), inline code,
    and Markdown links/images/attributes.
    """
    if not _AI_LONG_DASH_RE.search(line):
        return line
    if _TABLE_SEP_RE.match(line) or _SINGLE_COL_TABLE_SEP_RE.match(line):
        return line

    stripped_leading = line.lstrip(" \t")
    leading_ws = line[: len(line) - len(stripped_leading)]

    out: list[str] = []
    for kind, seg in _split_line_with_inline_math(stripped_leading):
        if kind == "text":
            out.append(_normalize_long_dashes_segment(seg))
        else:
            out.append(seg)
    cleaned_body = "".join(out)
    cleaned_body = re.sub(r"[ \t]{2,}-[ \t]+", " - ", cleaned_body)
    cleaned_body = re.sub(r"[ \t]+-[ \t]{2,}", " - ", cleaned_body)
    return f"{leading_ws}{cleaned_body}"


def _sanitize_capitalization_line(line: str, *, treat_as_title: bool = False) -> str:
    """Normalize Vietnamese Title Case, lowercase heading starts, and ALL-CAPS violations."""
    if _ATX_HEADING_PARTS_RE.match(line) or treat_as_title:
        return normalize_vietnamese_heading_case(line)

    if not _VI_DIACRITIC_RE.search(line):
        return line

    out: list[str] = []
    for kind, seg in _split_line_with_inline_math(line):
        if kind == "text":
            out.append(_normalize_vietnamese_prose_segment(seg))
        else:
            out.append(seg)
    return "".join(out)


def apply_hierarchical_heading_numbering(markdown_text: str) -> str:
    """Attach canonical hierarchical numbering (`1.`, `1.1.`, `1.2.`, `2.`, ...) to Markdown headings.

    - Leaves YAML frontmatter, fenced code blocks, H1 (`#`) document titles, and trailing
      `Tài liệu tham khảo` / `References` / `Bibliography` / `Works Cited` headings unnumbered.
    - Idempotent: headings that already begin with a numeric (`1.`, `1.1.`, `2.3.`) or structural
      (`Chương 1:`, `I.`) prefix are preserved without duplicating numbers, while internal counters
      sync cleanly to existing numeric prefixes.
    """
    if not markdown_text:
        return markdown_text

    normalized_input = markdown_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized_input.split("\n")
    fm_end = _yaml_frontmatter_end_index(lines)

    in_fence = False
    fence_char = ""
    fence_len = 0
    c2 = 0
    c3 = 0
    c4 = 0
    out_lines: list[str] = []

    for idx, line in enumerate(lines):
        if idx <= fm_end:
            out_lines.append(line)
            continue

        fence_match = _FENCE_LINE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
                fence_char = ""
                fence_len = 0
            out_lines.append(line)
            continue

        if in_fence:
            out_lines.append(line)
            continue

        heading_match = _ATX_HEADING_PARTS_RE.match(line)
        if not heading_match:
            out_lines.append(line)
            continue

        indent = heading_match.group("indent")
        hashes = heading_match.group("hashes")
        space = heading_match.group("space")
        body = heading_match.group("body").strip()
        attr = heading_match.group("attr") or ""
        level = len(hashes)

        if level == 1 or level > 4 or not body:
            out_lines.append(line)
            continue

        # Keep unnumbered Abstract / Tóm tắt and trailing References / Tài liệu tham khảo unnumbered
        if level == 2 and (
            _ABSTRACT_HEADING_TEXT_RE.match(body) or _REF_HEADING_TEXT_RE.match(body)
        ):
            out_lines.append(line)
            continue

        # If heading already starts with a numeric prefix, sync counters and keep as-is
        existing_num = _EXISTING_NUMERIC_HEADING_PREFIX_RE.match(body)
        if existing_num:
            raw_num = existing_num.group("num_punct") or existing_num.group("num_multi")
            parts = [int(p) for p in raw_num.split(".")]
            if parts[0] < 100:
                if len(parts) == 1:
                    c2, c3, c4 = parts[0], 0, 0
                elif len(parts) == 2:
                    c2, c3, c4 = parts[0], parts[1], 0
                else:
                    c2, c3, c4 = parts[0], parts[1], parts[2]
                out_lines.append(line)
                continue

        # Also preserve explicit structural prefixes like `Chương 1:` or `I.`
        if _EXISTING_STRUCTURAL_HEADING_PREFIX_RE.match(body):
            out_lines.append(line)
            continue

        if level == 2:
            c2 += 1
            c3 = 0
            c4 = 0
            prefix = f"{c2}. "
        elif level == 3:
            if c2 == 0:
                c2 = 1
            c3 += 1
            c4 = 0
            prefix = f"{c2}.{c3}. "
        else:  # level == 4
            if c2 == 0:
                c2 = 1
            if c3 == 0:
                c3 = 1
            c4 += 1
            prefix = f"{c2}.{c3}.{c4}. "

        out_lines.append(f"{indent}{hashes}{space}{prefix}{body}{attr}")

    return "\n".join(out_lines)


def _stash_protected_inline_spans_for_glosses(line: str) -> tuple[str, dict[str, str]]:
    """Replace inline code, LaTeX math, Markdown images/links, Pandoc attributes, citations, and URLs with PUA sentinels."""
    placeholders: dict[str, str] = {}

    def _put(raw: str) -> str:
        token = f"\uE000{len(placeholders)}\uE001"
        placeholders[token] = raw
        return token

    parts: list[str] = []
    for kind, seg in _split_line_with_inline_math(line):
        if kind != "text":
            parts.append(_put(seg))
            continue
        # Also shield bracketed citations `[@...]` and raw HTTP(S) URLs
        seg_shielded = _GLOSS_CITE_BRACKET_RE.sub(lambda m: _put(m.group(0)), seg)
        seg_shielded = _GLOSS_URL_RE.sub(lambda m: _put(m.group(0)), seg_shielded)
        parts.append(seg_shielded)

    return "".join(parts), placeholders


def _is_proper_international_entity_or_model(cleaned: str) -> bool:
    """Return True for international organizations, regulatory standards, and eponymous economist/model names."""
    norm = " ".join(cleaned.split()).lower()
    if norm in _GLOSS_PROPER_INSTITUTIONS_AND_STANDARDS:
        return True
    if _GLOSS_REGULATORY_STANDARD_RE.fullmatch(cleaned.strip()):
        return True

    # Tokenize eponymous names/models such as `(Cobb-Douglas)`, `(Mundell-Fleming)`, `(Taylor Rule)`, `(Okun's Law)`
    raw_tokens = re.findall(r"[A-Za-z]+(?:'s)?", cleaned)
    if not raw_tokens or len(raw_tokens) > 5:
        return False

    known_names = set(_FOREIGN_PROPER_NAMES.keys()) | _GLOSS_EXTRA_PROPER_NAMES
    has_proper_name = False
    for tok in raw_tokens:
        base = tok[:-2] if tok.lower().endswith("'s") else tok
        low = base.lower()
        if low in known_names and base[0].isupper():
            has_proper_name = True
            continue
        if low in _GLOSS_EPONYMOUS_NOUNS:
            continue
        return False

    return has_proper_name


def is_generic_redundant_english_gloss(raw_gloss: str) -> bool:
    """Return True if a parenthetical gloss is a common/redundant generic English translation."""
    cleaned = (raw_gloss or "").strip().strip("()").strip("*_\"'“”").strip()
    norm = " ".join(cleaned.split()).lower()
    if norm in _GLOSS_GENERIC_REDUNDANT_TERMS:
        return True
    # Single-word common capitalized/lowercase nouns (e.g., `(Inflation)`, `(Volatility)`) are generic
    if " " not in norm and "-" not in norm and "/" not in norm and norm.isalpha():
        return True
    return False


def _classify_english_parenthetical_gloss(raw_inner: str) -> tuple[str, str | None]:
    """Classify the inside of `(...)` on a Vietnamese line.

    Returns:
      - `("keep", None)`: preserve parenthetical verbatim (citations, math/vars, pure acronyms,
        international proper institutions/standards/eponymous models, VI notes).
      - `("strip", None)`: remove parenthetical completely (redundant English translation gloss).
      - `("keep_acronym", ACRONYM)`: replace `(Full English Name - ACR)` / `(ACR - Full English Name)` with `(ACR)`.
    """
    inner = (raw_inner or "").strip()
    if not inner or "\uE000" in inner or "\uE001" in inner:
        return "keep", None

    # Unwrap optional outer markdown emphasis or quotes around the gloss text
    cleaned = inner.strip("*_\"'“”").strip()
    if not cleaned:
        return "keep", None

    # Keep any Vietnamese parenthetical note containing diacritics
    if _VI_DIACRITIC_RE.search(cleaned):
        return "keep", None

    # Exclusion 1: Academic citations with 4-digit year or page/source/reference markers
    if _GLOSS_YEAR_RE.search(cleaned) or _GLOSS_CITATION_MARKER_RE.search(cleaned):
        return "keep", None

    # Exclusion 2: Math symbols, operators, digits, equation numbers, single-letter variables, Roman numerals
    if _GLOSS_MATH_CHAR_RE.search(cleaned):
        return "keep", None
    if any(ch.isdigit() for ch in cleaned):
        return "keep", None
    if len(cleaned) <= 1:
        return "keep", None
    if _GLOSS_ROMAN_RE.fullmatch(cleaned):
        return "keep", None
    if _GLOSS_VAR_TUPLE_RE.fullmatch(cleaned):
        return "keep", None

    # Exclusion 3: Pure uppercase acronyms (e.g. GDP, CPI, OLS, PPF, CAPM, ROE, ROA, IMF, WTO, GDP/CPI)
    if not any("a" <= ch <= "z" for ch in cleaned):
        return "keep", None
    if cleaned in _GLOSS_ALLOWED_MIXED_CASE or cleaned.lower() in _ALLOWED_SHORT_GLOSS_LOWER:
        return "keep", None

    # Exclusion 4: International institutions, regulatory standards & eponymous economist/model names
    if _is_proper_international_entity_or_model(cleaned):
        return "keep", None

    # Unwrap optional `en: ...` / `English: ...` gloss prefix
    lang_m = _GLOSS_LANG_PREFIX_RE.match(cleaned)
    if lang_m:
        cleaned = lang_m.group(1).strip().strip("*_\"'“”").strip()
        if not cleaned or not any("a" <= ch <= "z" for ch in cleaned):
            return "keep", None

    # Protect Vietnamese toneless cue phrases such as `(theo IMF)` or `(xem ...)`
    alpha_words = re.findall(r"[A-Za-z]+", cleaned)
    if not alpha_words or len(alpha_words) > 10:
        return "keep", None
    if alpha_words[0].lower() in _GLOSS_VI_TONELESS_CUES:
        return "keep", None

    # Handle `<English expansion> - <ACRONYM>` or `<ACRONYM> - <English expansion>` by preserving `(ACRONYM)`
    m_trail = _GLOSS_TRAILING_ACRONYM_RE.fullmatch(cleaned)
    if m_trail and any("a" <= ch <= "z" for ch in m_trail.group("phrase")):
        return "keep_acronym", m_trail.group("acr")
    m_lead = _GLOSS_LEADING_ACRONYM_RE.fullmatch(cleaned)
    if m_lead and any("a" <= ch <= "z" for ch in m_lead.group("phrase")):
        return "keep_acronym", m_lead.group("acr")

    # Match pure English word/phrase gloss containing lowercase ASCII letters
    if _GLOSS_ENGLISH_PHRASE_RE.fullmatch(cleaned):
        return "strip", None

    return "keep", None


def _strip_english_glosses_in_line(line: str) -> tuple[str, list[str]]:
    """Strip redundant English parenthetical glosses from a single non-code, non-math Vietnamese line.

    Returns `(cleaned_line, removed_gloss_tokens)`.
    """
    if "(" not in line or ")" not in line:
        return line, []

    shielded, placeholders = _stash_protected_inline_spans_for_glosses(line)
    # Only activate on lines that actually contain Vietnamese diacritics outside protected spans
    if not _VI_DIACRITIC_RE.search(shielded):
        return line, []

    is_heading = bool(_ATX_HEADING_RE.match(shielded))
    removed: list[str] = []
    out_parts: list[str] = []
    cursor = 0

    for m in _GLOSS_PAREN_RE.finditer(shielded):
        start, end = m.start(), m.end()
        lead = m.group("lead")
        inner = m.group("inner")

        # Must stand after a term/word (not at the very start of a line or right after opening delimiter)
        before_text = shielded[:start]
        if not before_text or not re.search(r"[^\s(\[{]\s*$", before_text):
            continue

        action, acronym = _classify_english_parenthetical_gloss(inner)
        if action == "keep":
            continue

        out_parts.append(shielded[cursor:start])
        removed.append(f"({inner.strip()})")

        if action == "keep_acronym" and acronym:
            sep = lead if lead else " "
            out_parts.append(f"{sep}({acronym})")
        else:
            # Avoid gluing adjacent words if a gloss sat between two words without trailing whitespace
            next_char = shielded[end] if end < len(shielded) else ""
            if lead and next_char and (next_char.isalnum() or next_char == "\uE000"):
                out_parts.append(" ")
        cursor = end

    if not removed:
        return line, []

    out_parts.append(shielded[cursor:])
    result = "".join(out_parts)

    # Clean redundant whitespace and stray spaces before punctuation while preserving leading indentation
    indent_len = len(result) - len(result.lstrip(" \t"))
    indent = result[:indent_len]
    body = result[indent_len:]
    body = re.sub(r"[ \t]{2,}", " ", body)
    body = re.sub(r"[ \t]+([,.;:!?])", r"\1", body)
    if is_heading:
        body = body.rstrip(" \t")
    result = indent + body

    for token, original in placeholders.items():
        result = result.replace(token, original)

    return result, removed


def strip_english_parenthetical_glosses(text: str, *, language: str = "vi") -> str:
    """Deterministically strip redundant English parenthetical glosses from Vietnamese Markdown (`language == 'VI'`).

    - Protects YAML frontmatter, fenced code blocks (`` ```...``` ``, `~~~...~~~`), inline code (`` `...` ``),
      LaTeX display/inline math (`$$...$$`, `$...$`), Markdown images/links (`![...](...)`, `[...](...)`),
      raw URLs (`http://...`, `https://...`), Pandoc `{#...}` attributes, and citation brackets (`[@...]`).
    - Strips English glosses containing lowercase letters after Vietnamese terms in both headings (`#`, `##`, `###`)
      and prose, cleaning stray whitespace before punctuation.
    - Strictly preserves:
      1. Academic citations with year or page/source markers: `(Smith, 2020)`, `(Author et al., 2021, tr. 15)`,
         `(Nguồn: World Bank, 2024)`.
      2. Math symbols, variables, equation/item numbers: `(1)`, `(2.1)`, `(X)`, `(t)`.
      3. Pure uppercase acronyms (2–6 chars): `(GDP)`, `(CPI)`, `(FDI)`, `(OLS)`, `(VAR)`, `(PPF)`, `(CAPM)`,
         `(ROE)`, `(ROA)`, `(NPL)`, `(SBV)`, `(FED)`, `(IMF)`, `(WTO)`, `(ESG)`.
    """
    if not text:
        return text
    if (language or "vi").strip().lower() != "vi":
        return text

    normalized_input = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized_input.split("\n")
    fm_end = _yaml_frontmatter_end_index(lines)

    in_fence = False
    fence_char = ""
    fence_len = 0
    in_display_math = False
    out_lines: list[str] = []

    for idx, line in enumerate(lines):
        if idx <= fm_end:
            out_lines.append(line)
            continue

        fence_match = _FENCE_LINE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
                fence_char = ""
                fence_len = 0
            out_lines.append(line)
            continue

        if in_fence:
            out_lines.append(line)
            continue

        stripped = line.strip()
        if not in_display_math and stripped.startswith("$$"):
            if not (len(stripped) >= 4 and stripped.endswith("$$")):
                in_display_math = True
            out_lines.append(line)
            continue

        if in_display_math:
            if stripped.endswith("$$"):
                in_display_math = False
            out_lines.append(line)
            continue

        if _FENCED_DIV_MARKER_RE.match(line) or _TABLE_SEP_RE.match(line) or _SINGLE_COL_TABLE_SEP_RE.match(line):
            out_lines.append(line)
            continue

        cleaned_line, _ = _strip_english_glosses_in_line(line)
        out_lines.append(cleaned_line)

    return "\n".join(out_lines)


def find_english_parenthetical_glosses(
    markdown_text: str,
    *,
    language: str = "vi",
) -> list[tuple[int, str]]:
    """Return `(line_no, '(gloss)')` pairs for all remaining non-excluded English parenthetical glosses in VI text."""
    if not markdown_text or (language or "vi").strip().lower() != "vi":
        return []

    normalized_input = markdown_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized_input.split("\n")
    fm_end = _yaml_frontmatter_end_index(lines)

    in_fence = False
    fence_char = ""
    fence_len = 0
    in_display_math = False
    findings: list[tuple[int, str]] = []

    for idx, line in enumerate(lines):
        if idx <= fm_end:
            continue

        fence_match = _FENCE_LINE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
                fence_char = ""
                fence_len = 0
            continue

        if in_fence:
            continue

        stripped = line.strip()
        if not in_display_math and stripped.startswith("$$"):
            if not (len(stripped) >= 4 and stripped.endswith("$$")):
                in_display_math = True
            continue

        if in_display_math:
            if stripped.endswith("$$"):
                in_display_math = False
            continue

        if _FENCED_DIV_MARKER_RE.match(line) or _TABLE_SEP_RE.match(line) or _SINGLE_COL_TABLE_SEP_RE.match(line):
            continue

        _, removed = _strip_english_glosses_in_line(line)
        for gloss_tok in removed:
            findings.append((idx + 1, gloss_tok))

    return findings


def sanitize_academic_markdown(
    markdown_text: str,
    *,
    treat_as_title: bool = False,
    domain_mode: str = "stem_math",
    language: str | None = None,
) -> str:
    """Deterministically normalize Unicode math symbols to LaTeX and fix Vietnamese capitalization.

    1. Replaces all 26 Unicode math symbols (`×`, `÷`, `·`, `±`, `∈`, `∉`, `⊂`, `⊆`, `∪`, `∩`,
       `→`, `←`, `↔`, `⇒`, `⇔`, `≤`, `≥`, `≠`, `≈`, `≡`, `∀`, `∃`, `∑`, `∏`, `∫`, `∞`) with
       standard LaTeX commands. Symbols outside `$...$` or `$$...$$` are automatically wrapped
       with their adjacent math operands in `$...$` for Pandoc/Typst/XeLaTeX rendering.
    2. Normalizes Vietnamese headings/titles/phrases written in English-style Title Case or
       shouted ALL CAPS into standard Vietnamese sentence case while preserving acronyms
       (`API`, `PDF`, `HTTP`, `SQL`, ...), CamelCase terms, and proper nouns.
    3. Leaves YAML frontmatter, fenced code blocks, inline code, URLs, and Pandoc `{#...}`
       attributes untouched.
    """
    if not markdown_text:
        return markdown_text

    normalized_input = markdown_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized_input.split("\n")
    fm_end = _yaml_frontmatter_end_index(lines)

    in_fence = False
    fence_char = ""
    fence_len = 0
    in_display_math = False
    out_lines: list[str] = []

    for idx, line in enumerate(lines):
        if idx <= fm_end:
            out_lines.append(line)
            continue

        fence_match = _FENCE_LINE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
                fence_char = ""
                fence_len = 0
            out_lines.append(line)
            continue

        if in_fence:
            out_lines.append(line)
            continue

        stripped = line.strip()
        if not in_display_math and stripped.startswith("$$"):
            if len(stripped) >= 4 and stripped.endswith("$$"):
                # Single-line `$$ ... $$`
                out_lines.append(_sanitize_unicode_math_line(line))
            else:
                in_display_math = True
                out_lines.append(_replace_unicode_math_inside_math(line))
            continue

        if in_display_math:
            if stripped.endswith("$$"):
                in_display_math = False
            out_lines.append(_replace_unicode_math_inside_math(line))
            continue

        # Skip Pandoc fenced div opening/closing lines (`::: {.theorem ...}`)
        if _FENCED_DIV_MARKER_RE.match(line):
            out_lines.append(line)
            continue

        cleaned = (
            _sanitize_unicode_math_line(line)
            if domain_mode == "stem_math"
            else line
        )
        cleaned = _sanitize_long_dashes_line(cleaned)
        cleaned = _sanitize_capitalization_line(cleaned, treat_as_title=treat_as_title)
        if language is not None and language.strip().lower() == "vi":
            cleaned, _ = _strip_english_glosses_in_line(cleaned)
        out_lines.append(cleaned)

    return "\n".join(out_lines)


# ---------------------------------------------------------------------------
# Individual Deterministic Checks
# ---------------------------------------------------------------------------


def extract_citations_from_markdown(
    markdown_text: str,
) -> tuple[list[str], list[str]]:
    """Extract ordered unique `(bibtex_cite_keys, local_slide_or_page_refs)` from Markdown text.

    Internal Pandoc cross-reference keys (`@sec-`, `@fig-`, `@tbl-`, `@thm-`) are
    explicitly excluded from `bibtex_cite_keys` so they are validated as cross-references
    instead of BibTeX entries.
    """
    cleaned = _strip_code_segments(markdown_text)
    bib_keys: list[str] = []
    local_refs: list[str] = []
    seen_bib: set[str] = set()
    seen_local: set[str] = set()

    for match in _BRACKET_GROUP_RE.finditer(cleaned):
        inner = match.group(1).strip()
        if not inner:
            continue

        at_matches = _AT_CITE_KEY_RE.findall(inner)
        if at_matches:
            for key in at_matches:
                if is_cross_ref_key(key):
                    continue
                if key not in seen_bib:
                    seen_bib.add(key)
                    bib_keys.append(key)
            continue

        local_match = _LOCAL_REF_RE.match(inner)
        if local_match:
            normalized_display = re.sub(r"\s+", " ", inner).strip()
            norm_key = _normalize_local_ref(normalized_display)
            if norm_key not in seen_local:
                seen_local.add(norm_key)
                local_refs.append(normalized_display)

    return bib_keys, local_refs


def check_citations(
    markdown_text: str,
    valid_bib_keys: set[str],
    valid_local_refs: set[str] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Verify every Markdown citation exists in `references.bib` or the local indexed slide/textbook catalog."""
    bib_keys, local_refs = extract_citations_from_markdown(markdown_text)
    normalized_local_valid = {
        _normalize_local_ref(ref) for ref in (valid_local_refs or set())
    }

    verified: list[str] = []
    missing: list[str] = []
    errors: list[str] = []

    for key in bib_keys:
        if key in valid_bib_keys:
            verified.append(key)
        else:
            missing.append(key)
            errors.append(
                f"Hallucinated or unknown citation key '[@{key}]': not found in references.bib."
            )

    valid_bib_lower = {k.strip().lower() for k in valid_bib_keys if k and k.strip()}
    for ref in local_refs:
        norm_ref = _normalize_local_ref(ref)
        parts = [p.strip() for p in norm_ref.split(",", 1)]
        source_prefix = parts[0] if len(parts) > 1 else ""
        loc_only = parts[-1]
        if (
            norm_ref in normalized_local_valid
            or loc_only in normalized_local_valid
            or (source_prefix and source_prefix in valid_bib_lower)
        ):
            verified.append(ref)
        else:
            missing.append(ref)
            errors.append(
                f"Unknown local citation '[{ref}]': not found in indexed local slides or textbooks."
            )

    return verified, missing, errors


def check_no_raw_filename_citations(markdown_text: str) -> list[str]:
    """Forbid raw local filename citations such as `[main.pdf, Page 18]` in essay prose.

    Academic citations to uploaded local files MUST use their BibTeX key with a localized page
    locator (`[@CiteKey, tr. 18]` in Vietnamese or `[@CiteKey, p. 18]` in English).
    """
    errors: list[str] = []
    seen: set[str] = set()
    for line_no, line in _non_code_lines(markdown_text):
        for kind, seg in _split_line_with_inline_math(line):
            if kind != "text":
                continue
            for match in _RAW_FILENAME_CITE_RE.finditer(seg):
                raw_cite = match.group(0).strip()
                if raw_cite in seen:
                    continue
                seen.add(raw_cite)
                errors.append(
                    f"Forbidden raw filename citation '{raw_cite}' at line {line_no}: "
                    "replace with standard academic citation syntax `[@CiteKey, tr. X]` (VI) "
                    "or `[@CiteKey, p. X]` (EN) using the source's BibTeX key from references.bib."
                )
    return errors


def extract_declared_cross_ref_ids(markdown_text: str) -> set[str]:
    """Extract all declared Pandoc `{#id}` anchor identifiers from headings, fenced divs, figures, and tables."""
    declared: set[str] = set()
    for _, line in _non_code_lines(markdown_text):
        for attr_match in _ATTR_BLOCK_RE.finditer(line):
            for id_match in _ATTR_ID_TOKEN_RE.finditer(attr_match.group(1)):
                declared.add(id_match.group(1).strip())
    return declared


def check_cross_references(
    markdown_text: str,
    known_ids: set[str] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Verify Pandoc cross-references (`@sec-`, `@fig-`, `@tbl-`, `@thm-`), slug syntax, and ban `<a id=...>`."""
    declared_ids: set[str] = set()
    errors: list[str] = []

    non_code = _non_code_lines(markdown_text)

    # 1. Inspect declared `{#...}` IDs and ban HTML `<a id="...">` / `<a name="...">` anchors.
    for line_no, line in non_code:
        if _HTML_ANCHOR_ID_RE.search(line):
            errors.append(
                f"Forbidden raw HTML anchor tag (`<a id=...>`/`<a name=...>`) at line {line_no}: "
                "use Pandoc heading/div attributes `{#sec-...}` or `{#thm-...}` instead."
            )

        is_heading = _ATX_HEADING_RE.match(line) is not None
        for attr_match in _ATTR_BLOCK_RE.finditer(line):
            attr_body = attr_match.group(1)
            for id_match in _ATTR_ID_TOKEN_RE.finditer(attr_body):
                raw_id = id_match.group(1).strip()
                declared_ids.add(raw_id)
                if is_heading:
                    if not _VALID_HEADING_SLUG_RE.fullmatch(raw_id):
                        errors.append(
                            f"Invalid heading slug '{{#{raw_id}}}' at line {line_no}: "
                            "headings must use English lowercase ASCII kebab-case prefixed with 'sec-' "
                            "(e.g., '{#sec-introduction}')."
                        )
                else:
                    if not _VALID_CROSS_REF_SLUG_RE.fullmatch(raw_id):
                        errors.append(
                            f"Invalid cross-reference slug '{{#{raw_id}}}' at line {line_no}: "
                            "IDs must use English lowercase ASCII kebab-case with prefix "
                            "'sec-', 'fig-', 'tbl-', or 'thm-'."
                        )

    available_ids = declared_ids | set(known_ids or set())

    # 2. Validate `@sec-`/`@fig-`/`@tbl-`/`@thm-` and internal `[...](#target)` references.
    verified: list[str] = []
    missing: list[str] = []
    seen_verified: set[str] = set()
    seen_missing: set[str] = set()

    for line_no, line in non_code:
        for ref_match in _CROSS_REF_TOKEN_RE.finditer(line):
            ref_id = ref_match.group(1)
            if not _VALID_CROSS_REF_SLUG_RE.fullmatch(ref_id):
                if ref_id not in seen_missing:
                    seen_missing.add(ref_id)
                    missing.append(ref_id)
                errors.append(
                    f"Invalid cross-reference key '@{ref_id}' at line {line_no}: "
                    "cross-reference slugs must be lowercase English ASCII kebab-case."
                )
                continue

            if ref_id in available_ids:
                if ref_id not in seen_verified:
                    seen_verified.add(ref_id)
                    verified.append(ref_id)
            else:
                if ref_id not in seen_missing:
                    seen_missing.add(ref_id)
                    missing.append(ref_id)
                errors.append(
                    f"Unresolved cross-reference '@{ref_id}' at line {line_no}: "
                    f"no matching '{{#{ref_id}}}' target declared in the document."
                )

        for link_match in _MD_INTERNAL_LINK_RE.finditer(line):
            target_id = link_match.group(1).strip()
            if not target_id:
                continue
            if not _VALID_CROSS_REF_SLUG_RE.fullmatch(target_id):
                if target_id not in seen_missing:
                    seen_missing.add(target_id)
                    missing.append(target_id)
                errors.append(
                    f"Invalid internal link anchor '#{target_id}' at line {line_no}: "
                    "anchor slugs must be lowercase English ASCII kebab-case prefixed with "
                    "'sec-', 'fig-', 'tbl-', or 'thm-'."
                )
                continue

            if target_id in available_ids:
                if target_id not in seen_verified:
                    seen_verified.add(target_id)
                    verified.append(target_id)
            else:
                if target_id not in seen_missing:
                    seen_missing.add(target_id)
                    missing.append(target_id)
                errors.append(
                    f"Unresolved internal anchor link '(#{target_id})' at line {line_no}: "
                    f"no matching '{{#{target_id}}}' target declared in the document."
                )

    return verified, missing, errors


def extract_image_paths_from_markdown(markdown_text: str) -> list[str]:
    """Extract ordered unique image paths from Markdown `![...](...)` and HTML `<img>` tags."""
    cleaned = _strip_code_segments(markdown_text)
    paths: list[str] = []
    seen: set[str] = set()

    for match in _MD_IMAGE_RE.finditer(cleaned):
        raw_path = (match.group(1) or match.group(2) or "").strip()
        if raw_path and raw_path not in seen:
            seen.add(raw_path)
            paths.append(raw_path)

    for match in _HTML_IMG_RE.finditer(cleaned):
        raw_path = (match.group(1) or match.group(2) or "").strip()
        if raw_path and raw_path not in seen:
            seen.add(raw_path)
            paths.append(raw_path)

    return paths


def resolve_workspace_asset_path(
    image_path: str,
    workspace: WorkspacePaths,
    base_dir: Path | None = None,
) -> tuple[Path | None, str | None]:
    """Resolve an image reference and verify it points to an existing static file inside `assets/`."""
    raw = image_path.strip()
    if not raw:
        return None, "Empty image path reference."

    lower = raw.lower()
    if lower.startswith(("http://", "https://", "data:", "ftp://")):
        return (
            None,
            f"External or inline image URL '{raw}' is forbidden; use a pre-rendered file inside assets/.",
        )

    rel_candidate = Path(raw)
    if rel_candidate.is_absolute():
        return (
            None,
            f"Absolute image path '{raw}' is forbidden; use a relative path inside assets/.",
        )

    allowed_roots = [
        workspace.assets.resolve(),
        (workspace.output / "assets").resolve(),
    ]
    workspace_root = workspace.root.resolve()
    anchor_dir = (base_dir or workspace.drafts).resolve()

    candidates: list[Path] = [(anchor_dir / rel_candidate).resolve()]
    if raw.startswith("assets/") or raw.startswith("./assets/"):
        candidates.append((workspace_root / rel_candidate).resolve())

    resolved: Path | None = None
    in_allowed_root = False
    for candidate in candidates:
        if any(
            root == candidate or root in candidate.parents for root in allowed_roots
        ):
            in_allowed_root = True
            if candidate.is_file():
                resolved = candidate
                break

    if resolved is None:
        if not in_allowed_root:
            return (
                None,
                f"Image path '{raw}' resolves outside the project's assets/ directory.",
            )
        return None, f"Missing image asset '{raw}': file does not exist on disk."

    if resolved.suffix.lower() not in ALLOWED_ASSET_EXTENSIONS:
        return (
            None,
            f"Unsupported image extension for '{raw}': allowed extensions are {sorted(ALLOWED_ASSET_EXTENSIONS)}.",
        )

    return resolved, None


def check_image_paths(
    markdown_text: str,
    workspace: WorkspacePaths,
    base_dir: Path | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Verify 100% of Markdown image references resolve to existing pre-rendered assets on disk."""
    image_paths = extract_image_paths_from_markdown(markdown_text)
    verified: list[str] = []
    missing: list[str] = []
    errors: list[str] = []

    for img_path in image_paths:
        resolved, err = resolve_workspace_asset_path(
            img_path, workspace=workspace, base_dir=base_dir
        )
        if resolved is not None and err is None:
            verified.append(img_path)
        else:
            missing.append(img_path)
            errors.append(err or f"Invalid image path '{img_path}'.")

    return verified, missing, errors


def _normalize_asset_ref_for_compare(path: str) -> str:
    cleaned = path.strip().replace("\\", "/")
    while cleaned.startswith("../"):
        cleaned = cleaned[3:]
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/")


def check_assigned_figures(
    markdown_text: str,
    assigned_figures: Sequence[str],
) -> tuple[list[str], list[str]]:
    """Verify every figure path assigned to a section appears in the drafted Markdown."""
    if not assigned_figures:
        return [], []

    embedded_raw = extract_image_paths_from_markdown(markdown_text)
    embedded_norm = {_normalize_asset_ref_for_compare(p) for p in embedded_raw}
    embedded_names = {Path(p).name for p in embedded_norm if p}

    missing_assigned: list[str] = []
    errors: list[str] = []
    seen: set[str] = set()

    for raw_fig in assigned_figures:
        norm_fig = _normalize_asset_ref_for_compare(raw_fig)
        if not norm_fig or norm_fig in seen:
            continue
        seen.add(norm_fig)
        filename = Path(norm_fig).name
        if norm_fig not in embedded_norm and filename not in embedded_names:
            missing_assigned.append(raw_fig)
            errors.append(
                f"Missing assigned figure '{raw_fig}' (file '{filename}'): "
                "every image in section.assigned_figures MUST be embedded using Markdown image syntax "
                f"`![Chú thích]({norm_fig})` and analyzed in the text."
            )

    return missing_assigned, errors


def check_banned_phrases(
    markdown_text: str,
    banned_phrases: Sequence[str],
) -> tuple[list[str], list[str]]:
    """Detect banned English/Vietnamese AI clichés using Unicode-aware case-insensitive matching."""
    normalized_text = unicodedata.normalize("NFC", _strip_code_segments(markdown_text))
    found: list[str] = []
    errors: list[str] = []
    seen: set[str] = set()

    for phrase in banned_phrases:
        cleaned_phrase = unicodedata.normalize("NFC", phrase.strip())
        if not cleaned_phrase:
            continue
        lower_key = cleaned_phrase.lower()
        if lower_key in seen:
            continue

        # Allow arbitrary whitespace/line-breaks between words of a multi-word phrase.
        parts = [re.escape(part) for part in cleaned_phrase.split()]
        pattern_body = r"\s+".join(parts)
        pattern = re.compile(
            rf"(?<!\w){pattern_body}(?!\w)",
            flags=re.IGNORECASE | re.UNICODE,
        )
        if pattern.search(normalized_text):
            seen.add(lower_key)
            found.append(cleaned_phrase)
            errors.append(
                f"Banned phrase detected: '{cleaned_phrase}'. Remove or rephrase in formal academic prose."
            )

    return found, errors


def check_unicode_math_symbols(markdown_text: str) -> list[str]:
    """Catch raw Unicode math glyphs (×, ÷, ·, ±, ∈, ∉, ⊂, ⊆, ∪, ∩, →, ←, ↔, ⇒, ⇔, ≤, ≥, ≠, ≈, ≡, ∀, ∃, ∑, ∏, ∫, ∞)."""
    errors: list[str] = []
    for line_no, line in _non_code_lines(markdown_text):
        found_on_line: list[str] = []
        for glyph, latex_macro in UNICODE_MATH_SYMBOLS.items():
            if glyph in line:
                found_on_line.append(f"'{glyph}' (use `${latex_macro}$`)")
        if found_on_line:
            errors.append(
                f"Raw Unicode math symbol(s) at line {line_no}: {', '.join(found_on_line)}. "
                "Replace with standard LaTeX math commands."
            )
    return errors


def check_inline_math_spacing(markdown_text: str) -> list[str]:
    """Catch Pandoc-breaking extra whitespace immediately inside inline math `$ x $` delimiters."""
    errors: list[str] = []
    lines = _split_lines_normalized(markdown_text)
    fm_end = _yaml_frontmatter_end_index(lines)

    in_fence = False
    fence_char = ""
    fence_len = 0
    in_display_math = False

    for idx, raw_line in enumerate(lines):
        if idx <= fm_end:
            continue

        fence_match = _FENCE_LINE_RE.match(raw_line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
                fence_char = ""
                fence_len = 0
            continue
        if in_fence:
            continue

        stripped = raw_line.strip()
        if stripped == "$$":
            in_display_math = not in_display_math
            continue
        if in_display_math:
            continue

        # Strip inline code, single-line `$$ ... $$`, and standalone currency amounts (`$100`, `$5.50`).
        line = _INLINE_CODE_RE.sub("", raw_line)
        line = re.sub(r"\$\$[^$\n]*\$\$", "", line)
        line = re.sub(r"(?<!\\)(?<!\$)\$\d[\d,.]*(?=$|[\s,.;:!?\)\]}])", "", line)

        positions = [m.start() for m in _SINGLE_DOLLAR_RE.finditer(line)]
        if len(positions) < 2:
            continue

        pair_idx = 0
        while pair_idx + 1 < len(positions):
            start = positions[pair_idx]
            end = positions[pair_idx + 1]
            inner = line[start + 1 : end]
            pair_idx += 2

            if not inner or not inner.strip():
                continue

            has_leading_ws = inner[0].isspace()
            has_trailing_ws = inner[-1].isspace()
            if not (has_leading_ws or has_trailing_ws):
                continue

            # Ignore currency pairs such as `$5 and $10` or `$100 million to $200 million`.
            next_char = line[end + 1] if end + 1 < len(line) else ""
            if (
                not has_leading_ws
                and has_trailing_ws
                and next_char.isdigit()
                and _CURRENCY_PAIR_RE.match(inner.strip())
            ):
                continue

            snippet = f"${inner}$"
            errors.append(
                f"Inline math spacing violation at line {idx + 1}: extra whitespace inside '{snippet[:60]}'. "
                "Remove spaces immediately adjacent to `$` delimiters (e.g. `$x$` instead of `$ x $`)."
            )

    return errors


def _is_table_header_at(lines: Sequence[str], idx: int) -> bool:
    if idx + 1 >= len(lines):
        return False
    header = lines[idx]
    sep = lines[idx + 1]
    if "|" not in header:
        return False
    return bool(_TABLE_SEP_RE.match(sep) or _SINGLE_COL_TABLE_SEP_RE.match(sep))


def _is_div_boundary(line: str) -> bool:
    return bool(_FENCED_DIV_MARKER_RE.match(line))


def check_markdown_block_spacing(markdown_text: str) -> list[str]:
    """Enforce blank lines before and after Markdown lists, pipe tables, and `$$` display math blocks."""
    errors: list[str] = []
    lines = _split_lines_normalized(markdown_text)
    fm_end = _yaml_frontmatter_end_index(lines)

    in_fence = False
    fence_char = ""
    fence_len = 0
    in_list = False
    in_table = False
    in_display_math = False
    n = len(lines)

    idx = 0
    while idx < n:
        line = lines[idx]
        if idx <= fm_end:
            idx += 1
            continue

        fence_match = _FENCE_LINE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                if in_list:
                    errors.append(
                        f"Markdown list spacing violation at line {idx + 1}: missing blank line after list."
                    )
                    in_list = False
                if in_table:
                    errors.append(
                        f"Markdown table spacing violation at line {idx + 1}: missing blank line after table."
                    )
                    in_table = False
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
                fence_char = ""
                fence_len = 0
            idx += 1
            continue

        if in_fence:
            idx += 1
            continue

        stripped = line.strip()

        # Display math blocks (`$$ ... $$` single-line or multi-line).
        if not in_display_math and stripped.startswith("$$"):
            if in_list:
                errors.append(
                    f"Markdown list spacing violation at line {idx + 1}: missing blank line after list before display math."
                )
                in_list = False
            if in_table:
                errors.append(
                    f"Markdown table spacing violation at line {idx + 1}: missing blank line after table before display math."
                )
                in_table = False

            if (
                idx > fm_end + 1
                and lines[idx - 1].strip()
                and not _is_div_boundary(lines[idx - 1])
            ):
                errors.append(
                    f"Display math spacing violation at line {idx + 1}: missing blank line before '$$' block."
                )

            # Single-line `$$ ... $$`
            if len(stripped) >= 4 and stripped.endswith("$$"):
                if (
                    idx + 1 < n
                    and lines[idx + 1].strip()
                    and not _is_div_boundary(lines[idx + 1])
                ):
                    errors.append(
                        f"Display math spacing violation at line {idx + 2}: missing blank line after '$$' block."
                    )
                idx += 1
                continue

            # Multi-line `$$` opening
            in_display_math = True
            idx += 1
            continue

        if in_display_math:
            if stripped.endswith("$$"):
                in_display_math = False
                if (
                    idx + 1 < n
                    and lines[idx + 1].strip()
                    and not _is_div_boundary(lines[idx + 1])
                ):
                    errors.append(
                        f"Display math spacing violation at line {idx + 2}: missing blank line after '$$' block."
                    )
            idx += 1
            continue

        if not stripped:
            in_list = False
            in_table = False
            idx += 1
            continue

        # Pipe tables
        if in_table:
            if "|" in line:
                idx += 1
                continue
            in_table = False
            if not _is_div_boundary(line):
                errors.append(
                    f"Markdown table spacing violation at line {idx + 1}: missing blank line after table before '{stripped[:60]}'."
                )
            # Fall through to classify current line normally

        if not in_table and _is_table_header_at(lines, idx):
            if in_list:
                errors.append(
                    f"Markdown list spacing violation at line {idx + 1}: missing blank line after list before table."
                )
                in_list = False
            if (
                idx > fm_end + 1
                and lines[idx - 1].strip()
                and not _is_div_boundary(lines[idx - 1])
            ):
                errors.append(
                    f"Markdown table spacing violation at line {idx + 1}: missing blank line before table."
                )
            in_table = True
            idx += 2  # Skip header + separator row
            continue

        # Lists
        list_match = _LIST_ITEM_RE.match(line)
        if list_match:
            if (
                not in_list
                and idx > fm_end + 1
                and lines[idx - 1].strip()
                and not _is_div_boundary(lines[idx - 1])
            ):
                errors.append(
                    f"Markdown list spacing violation at line {idx + 1}: missing blank line before list item '{stripped[:60]}'."
                )
            in_list = True
        else:
            if in_list:
                # Indented paragraph continuation inside an active list keeps list context open.
                if line.startswith("  ") or line.startswith("\t"):
                    idx += 1
                    continue
                in_list = False
                if not _is_div_boundary(line):
                    errors.append(
                        f"Markdown list spacing violation at line {idx + 1}: missing blank line after list before '{stripped[:60]}'."
                    )

        idx += 1

    return errors


def check_markdown_list_spacing(markdown_text: str) -> list[str]:
    """Enforce SPEC Section 3 & Academic Markdown block spacing around lists, tables, and `$$` blocks."""
    return check_markdown_block_spacing(markdown_text)


def check_no_inline_mermaid(markdown_text: str) -> list[str]:
    """Enforce SPEC Section 3: forbid inline Mermaid code blocks in Markdown outputs."""
    errors: list[str] = []
    for match in _MERMAID_FENCE_RE.finditer(markdown_text):
        line_no = markdown_text[: match.start()].count("\n") + 1
        errors.append(
            f"Forbidden inline Mermaid block at line {line_no}: pre-render all diagrams as static images in assets/."
        )
    return errors


def check_decorative_emojis(markdown_text: str) -> list[str]:
    """Forbid decorative Unicode emojis in formal academic Markdown prose."""
    errors: list[str] = []
    for line_no, line in _non_code_lines(markdown_text):
        matches = _EMOJI_RE.findall(line)
        if matches:
            unique = "".join(dict.fromkeys(matches))
            errors.append(
                f"Forbidden decorative emoji(s) '{unique}' at line {line_no}: "
                "remove all emojis from academic prose."
            )
    return errors


def check_filler_horizontal_rules(markdown_text: str) -> list[str]:
    """Forbid filler horizontal rule lines (`---`, `***`, `___`) outside YAML frontmatter and code blocks."""
    errors: list[str] = []
    in_display_math = False
    for line_no, line in _non_code_lines(markdown_text):
        stripped = line.strip()
        if stripped == "$$":
            in_display_math = not in_display_math
            continue
        if in_display_math:
            continue
        if _HR_LINE_RE.match(line):
            errors.append(
                f"Forbidden horizontal rule '{stripped}' at line {line_no}: "
                "use structured Markdown headings instead of decorative divider lines."
            )
    return errors


def check_ai_long_dashes(markdown_text: str) -> list[str]:
    """Flag AI-style long dashes (`—` U+2014, `–` U+2013, `―` U+2015) in prose outside math/code/tables."""
    errors: list[str] = []
    in_display_math = False
    for line_no, line in _non_code_lines(markdown_text):
        stripped = line.strip()
        if stripped == "$$":
            in_display_math = not in_display_math
            continue
        if in_display_math or _FENCED_DIV_MARKER_RE.match(line):
            continue
        if _TABLE_SEP_RE.match(line) or _SINGLE_COL_TABLE_SEP_RE.match(line):
            continue
        if not _AI_LONG_DASH_RE.search(line):
            continue

        offending: list[str] = []
        for kind, seg in _split_line_with_inline_math(line):
            if kind != "text":
                continue
            for ch in _AI_LONG_DASH_RE.findall(seg):
                if ch not in offending:
                    offending.append(ch)
        if offending:
            chars_repr = ", ".join(repr(c) for c in offending)
            errors.append(
                f"Forbidden AI long dash ({chars_repr}) at line {line_no}: "
                "use spaced short hyphen ' - ' for clauses or tight '-' for numeric ranges (e.g., 2020-2024)."
            )
    return errors


def check_vietnamese_capitalization(markdown_text: str) -> list[str]:
    """Catch abnormal Vietnamese capitalization (English-style Title Case >= 3 words or ALL-CAPS Vietnamese words)."""
    errors: list[str] = []
    in_display_math = False

    for line_no, line in _non_code_lines(markdown_text):
        stripped = line.strip()
        if stripped == "$$":
            in_display_math = not in_display_math
            continue
        if in_display_math or _FENCED_DIV_MARKER_RE.match(line):
            continue
        if not _VI_DIACRITIC_RE.search(line):
            continue

        for kind, seg in _split_line_with_inline_math(line):
            if kind != "text" or not _VI_DIACRITIC_RE.search(seg):
                continue

            words = [
                (m.group(0), m.start(), m.end())
                for m in _ALPHA_WORD_TOKEN_RE.finditer(seg)
            ]
            if not words:
                continue

            protected_indices = _find_protected_proper_noun_indices(words, seg)
            n = len(words)

            # 1. Check ALL-CAPS Vietnamese words (with diacritics, excluding allowed VI acronyms)
            all_caps_hits: list[str] = []
            seen_caps: set[str] = set()
            for idx, (word, _s, _e) in enumerate(words):
                if idx in protected_indices:
                    continue
                if _is_all_caps_vietnamese_word(word):
                    nfc = unicodedata.normalize("NFC", word)
                    if nfc not in seen_caps:
                        seen_caps.add(nfc)
                        all_caps_hits.append(nfc)
            if all_caps_hits:
                errors.append(
                    f"Abnormal ALL-CAPS Vietnamese word(s) at line {line_no}: "
                    f"{', '.join(repr(w) for w in all_caps_hits[:6])}. "
                    "Use standard Vietnamese sentence case instead of ALL CAPS emphasis."
                )

            # 2. Check English-style Title Case runs of >= 3 consecutive Vietnamese words
            i = 0
            while i < n:
                w = words[i][0]
                if i in protected_indices or not (
                    _is_title_case_word(w) and _is_vietnamese_word_shape(w)
                ):
                    i += 1
                    continue

                j = i + 1
                while j < n:
                    gap = seg[words[j - 1][2] : words[j][1]]
                    if not gap.isspace():
                        break
                    wj = words[j][0]
                    if (
                        j not in protected_indices
                        and _is_title_case_word(wj)
                        and _is_vietnamese_word_shape(wj)
                    ):
                        j += 1
                    else:
                        break

                run_len = j - i
                if run_len >= 3 and any(
                    _VI_DIACRITIC_RE.search(words[k][0]) for k in range(i, j)
                ):
                    phrase = seg[words[i][1] : words[j - 1][2]]
                    errors.append(
                        f"Vietnamese Title Case violation at line {line_no}: '{phrase}'. "
                        "Use standard Vietnamese sentence case (only capitalize the first word, "
                        "proper nouns, and acronyms)."
                    )
                i = j

    return errors


def check_bold_leadin_errors(markdown_text: str, min_occurrences: int = 2) -> list[str]:
    """Flag repeated `- **Label:**` bold lead-in list items as blocking academic prose violations."""
    hit_lines: list[int] = []
    for line_no, line in _non_code_lines(markdown_text):
        if _BOLD_LEADIN_LIST_RE.match(line):
            hit_lines.append(line_no)

    if len(hit_lines) >= min_occurrences:
        line_str = ", ".join(str(n) for n in hit_lines[:8])
        return [
            f"Repeated bold lead-in list pattern (`- **...:**`) detected {len(hit_lines)} times "
            f"(lines {line_str}). Synthesize into cohesive academic paragraphs or plain list items "
            "instead of bullet-point bold lead-ins."
        ]
    return []


# ---------------------------------------------------------------------------
# Style Warnings (Non-blocking feedback routed to Critic & Auto-Revise)
# ---------------------------------------------------------------------------


def check_bold_leadin_warnings(
    markdown_text: str, min_occurrences: int = 2
) -> list[str]:
    """Backwards-compatible alias returning bold lead-in list violations."""
    return check_bold_leadin_errors(markdown_text, min_occurrences=min_occurrences)


def check_english_parenthetical_glosses(markdown_text: str) -> list[str]:
    """Warn on redundant `<Vietnamese term> (<English gloss>)` parenthetical translations."""
    warnings: list[str] = []
    seen_glosses: set[str] = set()

    for line_no, gloss_tok in find_english_parenthetical_glosses(markdown_text, language="vi"):
        gloss = gloss_tok.strip("()").strip()
        key = gloss.lower()
        if key in seen_glosses:
            continue
        seen_glosses.add(key)
        warnings.append(
            f"Redundant English parenthetical gloss '({gloss})' after Vietnamese term at line {line_no}: "
            "use the standard Vietnamese academic term directly without translating it in parentheses "
            "(only keep an all-uppercase international acronym if genuinely required)."
        )

    return warnings


def check_academic_style_warnings(markdown_text: str) -> list[str]:
    """Collect academic style findings for Critic and Auto-Revise prompts."""
    return [
        *check_bold_leadin_warnings(markdown_text),
        *check_english_parenthetical_glosses(markdown_text),
    ]


# ---------------------------------------------------------------------------
# Prose Word Count & Minimum Word Count Floor Validator
# ---------------------------------------------------------------------------

WORD_COUNT_FLOOR_RATIO = 0.90
WORD_COUNT_TARGET_MIN_RATIO = 0.92
WORD_COUNT_CEILING_RATIO = 1.12

_RAW_URL_RE = re.compile(r"(?:https?://|www\.)[^\s)\]>]+", flags=re.IGNORECASE)
_MD_LINK_KEEP_LABEL_RE = re.compile(r"(?<!!)\[([^\]\n]+)\]\([^)\n]+\)")
_HTML_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_DISPLAY_MATH_STRIP_RE = re.compile(r"\$\$.*?\$\$", flags=re.DOTALL)


def _strip_inline_math_for_word_count(line: str) -> str:
    """Remove inline LaTeX `$...$` spans from a line while preserving standalone currency values."""
    positions = [m.start() for m in _SINGLE_DOLLAR_RE.finditer(line)]
    if len(positions) < 2:
        return line

    out: list[str] = []
    cursor = 0
    pair_idx = 0
    while pair_idx + 1 < len(positions):
        start = positions[pair_idx]
        end = positions[pair_idx + 1]
        inner = line[start + 1 : end]
        next_char = line[end + 1] if end + 1 < len(line) else ""
        # Preserve currency pairs such as `$5 and $10` or `$100 to $200`.
        if (
            inner.strip()
            and next_char.isdigit()
            and _CURRENCY_PAIR_RE.match(inner.strip())
        ):
            pair_idx += 2
            continue
        out.append(line[cursor:start])
        out.append(" ")
        cursor = end + 1
        pair_idx += 2

    out.append(line[cursor:])
    return "".join(out)


def count_prose_words(markdown_text: str) -> int:
    """Count actual prose words in a Markdown section, excluding Markdown/LaTeX/URL syntax."""
    if not markdown_text or not markdown_text.strip():
        return 0

    lines = _split_lines_normalized(markdown_text)
    fm_end = _yaml_frontmatter_end_index(lines)
    body = "\n".join(lines[fm_end + 1 :]) if fm_end >= 0 else "\n".join(lines)

    # Strip fenced code blocks, display math blocks, and inline code spans.
    body = _FENCED_CODE_BLOCK_RE.sub(" ", body)
    body = _DISPLAY_MATH_STRIP_RE.sub(" ", body)
    body = _INLINE_CODE_RE.sub(" ", body)

    # Process line-by-line to strip fenced divs, table separator rows, and inline LaTeX math.
    cleaned_lines: list[str] = []
    for raw_line in body.split("\n"):
        if _FENCED_DIV_MARKER_RE.match(raw_line):
            continue
        if _TABLE_SEP_RE.match(raw_line) or _SINGLE_COL_TABLE_SEP_RE.match(raw_line):
            continue
        if _HR_LINE_RE.match(raw_line):
            continue
        cleaned_lines.append(_strip_inline_math_for_word_count(raw_line))
    cleaned = "\n".join(cleaned_lines)

    # Strip Markdown images, replace Markdown links with label text, and remove URLs/attributes/HTML.
    cleaned = _MD_IMAGE_RE.sub(" ", cleaned)
    cleaned = _MD_LINK_KEEP_LABEL_RE.sub(r"\1", cleaned)
    cleaned = _ATTR_BLOCK_RE.sub(" ", cleaned)
    cleaned = _RAW_URL_RE.sub(" ", cleaned)
    cleaned = _HTML_TAG_STRIP_RE.sub(" ", cleaned)

    # Strip heading hashes and blockquote markers at line start.
    cleaned = re.sub(r"^[ \t]*#{1,6}[ \t]+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^[ \t]*>+[ \t]*", "", cleaned, flags=re.MULTILINE)

    return len(re.findall(r"[^\W_]+", cleaned, flags=re.UNICODE))


def check_word_count_floor(
    markdown_text: str,
    target_words: int | None,
    *,
    min_ratio: float = WORD_COUNT_FLOOR_RATIO,
) -> tuple[int, list[str]]:
    """Verify a drafted section meets at least `int(target_words * min_ratio)` actual prose words."""
    actual_words = count_prose_words(markdown_text)
    if target_words is None or target_words <= 0:
        return actual_words, []

    min_words = int(target_words * min_ratio)
    if actual_words < min_words:
        missing = max(1, target_words - actual_words)
        return actual_words, [
            f"Section thiếu từ: mới đạt {actual_words}/{target_words} từ (thiếu {missing} từ). "
            "Hãy mở rộng phân tích cơ chế, dẫn chứng dữ liệu và lập luận phản biện; cấm nhồi câu sáo rỗng."
        ]
    return actual_words, []


def check_word_count_band(
    markdown_text: str,
    target_words: int | None,
    *,
    min_ratio: float = WORD_COUNT_TARGET_MIN_RATIO,
    max_ratio: float = WORD_COUNT_CEILING_RATIO,
    strict: bool = False,
) -> tuple[int, list[str], list[str]]:
    """Evaluate the FinEcon 92%–112% prose word-count window (`errors`, `warnings`)."""
    actual_words = count_prose_words(markdown_text)
    if target_words is None or target_words <= 0:
        return actual_words, [], []

    min_target = int(target_words * min_ratio)
    max_target = int(target_words * max_ratio)
    errors: list[str] = []
    warnings: list[str] = []

    if actual_words < min_target:
        msg = (
            f"Biên độ số từ (92%–112%): section đạt {actual_words}/{target_words} từ "
            f"(dưới ngưỡng chuẩn {min_target} từ)."
        )
        if strict:
            errors.append(msg)
        else:
            warnings.append(msg)
    elif actual_words > max_target:
        excess = actual_words - max_target
        msg = (
            f"Section vượt trần độ dài (92%–112%): đạt {actual_words}/{target_words} từ "
            f"(vượt trần {max_target} từ khoảng {excess} từ). Hãy cô đọng lập luận, lược bỏ câu diễn đạt trùng lặp."
        )
        if strict:
            errors.append(msg)
        else:
            warnings.append(msg)

    return actual_words, errors, warnings


# ---------------------------------------------------------------------------
# Anti-Plagiarism N-Gram Duplication & Quantitative Number Cross-Checkers
# ---------------------------------------------------------------------------

_NGRAM_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
_QUANT_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:\s*%)?|[-+]?\d+\.\d+(?:\s*%)?|[-+]?\d+\s*%)",
    flags=re.UNICODE,
)
_SECTION_NUM_PREFIX_RE = re.compile(r"^\s*(?:#{1,6}\s+)?\d+(?:\.\d+)+\b")


def _extract_normalized_words(text: str) -> list[str]:
    stripped = _strip_code_segments(text)
    stripped = _DISPLAY_MATH_STRIP_RE.sub(" ", stripped)
    stripped = _MD_IMAGE_RE.sub(" ", stripped)
    stripped = _ATTR_BLOCK_RE.sub(" ", stripped)
    return [w.lower() for w in _NGRAM_WORD_RE.findall(stripped)]


def check_ngram_duplication(
    markdown_text: str,
    *,
    source_texts: Sequence[str] | None = None,
    n: int = 8,
    max_internal_repeats: int = 2,
    max_source_ngram_matches: int = 3,
) -> list[str]:
    """Detect repeated n-gram phrases inside the draft or verbatim copying from source documents."""
    words = _extract_normalized_words(markdown_text)
    if len(words) < n:
        return []

    warnings: list[str] = []
    ngram_counts: dict[tuple[str, ...], int] = {}
    for idx in range(len(words) - n + 1):
        gram = tuple(words[idx : idx + n])
        ngram_counts[gram] = ngram_counts.get(gram, 0) + 1

    repeated_internal = [
        (" ".join(gram), cnt)
        for gram, cnt in ngram_counts.items()
        if cnt > max_internal_repeats
    ]
    if repeated_internal:
        repeated_internal.sort(key=lambda item: item[1], reverse=True)
        top_phrase, top_cnt = repeated_internal[0]
        warnings.append(
            f"Phát hiện trùng lặp {n}-gram nội bộ ({len(repeated_internal)} cụm lặp > {max_internal_repeats} lần, "
            f"ví dụ '{top_phrase}' lặp {top_cnt} lần): hãy viết lại đa dạng cấu trúc câu."
        )

    if source_texts:
        source_grams: set[tuple[str, ...]] = set()
        for src in source_texts:
            src_words = _extract_normalized_words(src)
            for idx in range(len(src_words) - n + 1):
                source_grams.add(tuple(src_words[idx : idx + n]))

        if source_grams:
            overlap = [gram for gram in ngram_counts if gram in source_grams]
            if len(overlap) >= max_source_ngram_matches:
                sample = " ".join(overlap[0])
                warnings.append(
                    f"Cảnh báo trùng lặp nguyên văn với tài liệu nguồn ({len(overlap)} cụm {n}-gram khớp, "
                    f"ví dụ '{sample}'): hãy diễn giải lại (paraphrase) bằng văn phong học thuật của riêng bài viết."
                )

    return warnings


def _normalize_numeric_token(raw: str) -> set[str]:
    """Return normalized numeric strings (supporting rounding and comma/dot conventions)."""
    cleaned = raw.strip().replace(" ", "").rstrip("%")
    if not cleaned:
        return set()
    # Handle thousands commas like 1,234.56
    cleaned_no_commas = cleaned.replace(",", "")
    out: set[str] = {cleaned_no_commas.lstrip("+")}
    try:
        val = float(cleaned_no_commas)
        out.add(f"{val:.4f}".rstrip("0").rstrip("."))
        out.add(f"{val:.3f}".rstrip("0").rstrip("."))
        out.add(f"{val:.2f}".rstrip("0").rstrip("."))
        out.add(f"{val:.1f}".rstrip("0").rstrip("."))
        if abs(val) <= 1.0 and val != 0.0:
            # Also accept percentage representation (e.g., 0.145 -> 14.5%)
            pct = val * 100.0
            out.add(f"{pct:.2f}".rstrip("0").rstrip("."))
            out.add(f"{pct:.1f}".rstrip("0").rstrip("."))
        elif abs(val) <= 100.0:
            # Also accept decimal ratio representation (e.g., 14.5% -> 0.145)
            dec = val / 100.0
            out.add(f"{dec:.4f}".rstrip("0").rstrip("."))
            out.add(f"{dec:.3f}".rstrip("0").rstrip("."))
            out.add(f"{dec:.2f}".rstrip("0").rstrip("."))
    except ValueError:
        pass
    return {item for item in out if item}


def _collect_verified_numbers_from_obj(obj: Any, bucket: set[str]) -> None:
    if obj is None:
        return
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        bucket.update(_normalize_numeric_token(str(obj)))
        return
    if isinstance(obj, str):
        for m in _QUANT_NUM_RE.finditer(obj):
            bucket.update(_normalize_numeric_token(m.group(0)))
        for m in re.finditer(r"(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_])", obj):
            bucket.update(_normalize_numeric_token(m.group(0)))
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_verified_numbers_from_obj(v, bucket)
        return
    if isinstance(obj, (list, tuple, set)):
        for item in obj:
            _collect_verified_numbers_from_obj(item, bucket)
        return
    if hasattr(obj, "model_dump"):
        _collect_verified_numbers_from_obj(obj.model_dump(), bucket)


def check_quant_number_grounding(
    markdown_text: str,
    *,
    quant_results: Any | None = None,
    extracted_tables: Sequence[dict[str, Any]] | None = None,
    tabular_summaries: Sequence[dict[str, Any]] | None = None,
    max_unverified_examples: int = 5,
) -> list[str]:
    """Cross-check quantitative decimal/percentage claims in prose against verified quant & PDF table artifacts."""
    has_artifacts = bool(quant_results) or bool(extracted_tables) or bool(tabular_summaries)
    if not has_artifacts:
        return []

    verified_nums: set[str] = set()
    _collect_verified_numbers_from_obj(quant_results, verified_nums)
    _collect_verified_numbers_from_obj(extracted_tables, verified_nums)
    _collect_verified_numbers_from_obj(tabular_summaries, verified_nums)

    if not verified_nums:
        return []

    unverified: list[str] = []
    seen_raw: set[str] = set()
    # Common academic threshold numbers that are standard conventions (not dataset fabrications)
    standard_thresholds = {
        "0.01", "0.05", "0.1", "0.10", "1", "5", "10", "50", "90", "95", "99", "100",
        "0.001", "0.5", "0.95", "0.99",
    }

    for _, line in _non_code_lines(markdown_text):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        # Remove citations, image links, and math expressions containing formula constants
        cleaned = _MD_IMAGE_RE.sub(" ", line)
        cleaned = _BRACKET_GROUP_RE.sub(" ", cleaned)
        cleaned = _SECTION_NUM_PREFIX_RE.sub(" ", cleaned)

        for match in _QUANT_NUM_RE.finditer(cleaned):
            raw_token = match.group(0).strip()
            if raw_token in seen_raw:
                continue
            candidates = _normalize_numeric_token(raw_token)
            if not candidates:
                continue
            # Ignore calendar years 1900-2099
            base_num = raw_token.rstrip("%").replace(",", "").strip().lstrip("+")
            try:
                fval = float(base_num)
                if 1900 <= fval <= 2099 and "." not in base_num and "%" not in raw_token:
                    continue
            except ValueError:
                continue

            if candidates & standard_thresholds:
                continue
            if candidates & verified_nums:
                continue

            seen_raw.add(raw_token)
            unverified.append(raw_token)

    if not unverified:
        return []

    sample = ", ".join(unverified[:max_unverified_examples])
    return [
        f"Kiểm tra chéo số liệu định lượng: phát hiện {len(unverified)} con số ({sample}) "
        "chưa khớp trực tiếp với `state/quant_results.json` hoặc `state/extracted_tables.json`. "
        "Hãy đối chiếu lại nguồn số liệu hoặc bổ sung trích dẫn chính xác, tuyệt đối không bịa số liệu."
    ]


# ---------------------------------------------------------------------------
# Unified Validation Entry Points (Draft Sections & Outlines)
# ---------------------------------------------------------------------------


def validate_markdown_draft(
    markdown_text: str,
    workspace: WorkspacePaths,
    profile: ProfessorProfile | None = None,
    banned_phrases: Sequence[str] | None = None,
    valid_bib_keys: set[str] | None = None,
    valid_local_refs: set[str] | None = None,
    db: Database | None = None,
    project_id: str | None = None,
    base_dir: Path | None = None,
    check_list_spacing: bool = True,
    check_mermaid: bool = True,
    known_cross_ref_ids: set[str] | None = None,
    check_cross_refs: bool = True,
    check_academic_hygiene: bool | None = None,
    assigned_figures: Sequence[str] | None = None,
    target_words: int | None = None,
    quant_results: Any | None = None,
    extracted_tables: Sequence[dict[str, Any]] | None = None,
    tabular_summaries: Sequence[dict[str, Any]] | None = None,
    source_texts: Sequence[str] | None = None,
    strict_word_band: bool = False,
) -> ValidationResult:
    """Run all Stage 5 Layer 1 deterministic checks on a Markdown section draft."""
    bib_keys = (
        set(valid_bib_keys)
        if valid_bib_keys is not None
        else load_valid_bibtex_keys(workspace.references_bib)
    )
    local_refs = (
        set(valid_local_refs)
        if valid_local_refs is not None
        else load_valid_local_citations(db, project_id)
    )

    if banned_phrases is not None:
        phrases_to_check = list(banned_phrases)
    elif profile is not None:
        phrases_to_check = list(profile.banned_phrases)
    else:
        phrases_to_check = []

    enforce_skill = (
        check_academic_hygiene
        if check_academic_hygiene is not None
        else (profile.enforce_academic_markdown_skill if profile is not None else True)
    )

    verified_cites, missing_cites, cite_errors = check_citations(
        markdown_text,
        valid_bib_keys=bib_keys,
        valid_local_refs=local_refs,
    )
    cite_errors = [*cite_errors, *check_no_raw_filename_citations(markdown_text)]
    if check_cross_refs:
        verified_xrefs, missing_xrefs, xref_errors = check_cross_references(
            markdown_text,
            known_ids=known_cross_ref_ids,
        )
    else:
        verified_xrefs, missing_xrefs, xref_errors = [], [], []

    verified_imgs, missing_imgs, img_errors = check_image_paths(
        markdown_text,
        workspace=workspace,
        base_dir=base_dir or workspace.drafts,
    )
    missing_assigned_figs, assigned_fig_errors = check_assigned_figures(
        markdown_text,
        assigned_figures=assigned_figures or (),
    )
    found_banned, banned_errors = check_banned_phrases(
        markdown_text,
        banned_phrases=phrases_to_check,
    )
    spacing_errors = (
        check_markdown_block_spacing(markdown_text) if check_list_spacing else []
    )
    mermaid_errors = check_no_inline_mermaid(markdown_text) if check_mermaid else []

    domain_mode = profile.domain_mode if profile is not None else "stem_math"
    if enforce_skill:
        if domain_mode == "stem_math":
            math_errors = [
                *check_unicode_math_symbols(markdown_text),
                *check_inline_math_spacing(markdown_text),
            ]
        else:
            math_errors = []
        hygiene_errors = [
            *check_decorative_emojis(markdown_text),
            *check_filler_horizontal_rules(markdown_text),
            *check_ai_long_dashes(markdown_text),
            *check_vietnamese_capitalization(markdown_text),
            *check_bold_leadin_errors(markdown_text),
        ]
        style_warnings = check_english_parenthetical_glosses(markdown_text)
    else:
        math_errors = []
        hygiene_errors = []
        style_warnings = []

    actual_word_count, word_count_errors = check_word_count_floor(
        markdown_text,
        target_words=target_words,
    )
    _, band_errors, word_count_warnings = check_word_count_band(
        markdown_text,
        target_words=target_words,
        strict=strict_word_band,
    )
    if band_errors:
        word_count_errors = [*word_count_errors, *band_errors]

    plagiarism_warnings = check_ngram_duplication(
        markdown_text,
        source_texts=source_texts,
    )
    quant_grounding_warnings = check_quant_number_grounding(
        markdown_text,
        quant_results=quant_results,
        extracted_tables=extracted_tables,
        tabular_summaries=tabular_summaries,
    )

    all_errors = [
        *cite_errors,
        *xref_errors,
        *img_errors,
        *assigned_fig_errors,
        *banned_errors,
        *spacing_errors,
        *mermaid_errors,
        *math_errors,
        *hygiene_errors,
        *word_count_errors,
    ]
    all_warnings = [
        *style_warnings,
        *word_count_warnings,
        *plagiarism_warnings,
        *quant_grounding_warnings,
    ]

    return ValidationResult(
        passed=len(all_errors) == 0,
        errors=all_errors,
        warnings=all_warnings,
        verified_cite_keys=verified_cites,
        missing_cite_keys=missing_cites,
        verified_cross_refs=verified_xrefs,
        missing_cross_refs=missing_xrefs,
        cross_ref_errors=xref_errors,
        verified_image_paths=verified_imgs,
        missing_image_paths=missing_imgs,
        missing_assigned_figures=missing_assigned_figs,
        found_banned_phrases=found_banned,
        markdown_spacing_errors=spacing_errors,
        mermaid_errors=mermaid_errors,
        math_errors=math_errors,
        hygiene_errors=hygiene_errors,
        style_warnings=style_warnings,
        actual_word_count=actual_word_count,
        word_count_errors=word_count_errors,
        word_count_warnings=word_count_warnings,
        plagiarism_warnings=plagiarism_warnings,
        quant_grounding_warnings=quant_grounding_warnings,
    )


def validate_outline(
    outline: Outline,
    workspace: WorkspacePaths,
    db: Database | None = None,
    project_id: str | None = None,
    valid_bib_keys: set[str] | None = None,
    valid_local_refs: set[str] | None = None,
) -> ValidationResult:
    """Validate all `assigned_cite_keys` and `assigned_figures` in a Stage 4 `Outline` before HITL approval."""
    bib_keys = (
        set(valid_bib_keys)
        if valid_bib_keys is not None
        else load_valid_bibtex_keys(workspace.references_bib)
    )
    local_refs = {
        _normalize_local_ref(ref)
        for ref in (
            valid_local_refs
            if valid_local_refs is not None
            else load_valid_local_citations(db, project_id)
        )
    }

    verified_cites: list[str] = []
    missing_cites: list[str] = []
    verified_imgs: list[str] = []
    missing_imgs: list[str] = []
    errors: list[str] = []

    for section in outline.sections:
        for raw_key in section.assigned_cite_keys:
            key = raw_key.strip().lstrip("@")
            if not key or is_cross_ref_key(key):
                continue
            norm_local = _normalize_local_ref(key)
            loc_only = norm_local.split(",", 1)[-1].strip()
            if key in bib_keys or norm_local in local_refs or loc_only in local_refs:
                if key not in verified_cites:
                    verified_cites.append(key)
            else:
                if key not in missing_cites:
                    missing_cites.append(key)
                errors.append(
                    f"Outline section '{section.id}' references unknown citation key '{raw_key}'."
                )

        for fig_path in section.assigned_figures:
            resolved, err = resolve_workspace_asset_path(
                fig_path,
                workspace=workspace,
                base_dir=workspace.root,
            )
            if resolved is not None and err is None:
                if fig_path not in verified_imgs:
                    verified_imgs.append(fig_path)
            else:
                if fig_path not in missing_imgs:
                    missing_imgs.append(fig_path)
                errors.append(
                    f"Outline section '{section.id}' has invalid figure '{fig_path}': {err}"
                )

    return ValidationResult(
        passed=len(errors) == 0,
        errors=errors,
        verified_cite_keys=verified_cites,
        missing_cite_keys=missing_cites,
        verified_image_paths=verified_imgs,
        missing_image_paths=missing_imgs,
    )
