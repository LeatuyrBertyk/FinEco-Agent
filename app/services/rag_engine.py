"""Hybrid RAG Engine: Offline Structural Chunking + Contextual Retrieval + Idempotent Upsert,
and Online Sparse (SQLite FTS5 BM25) + Dense (Vector Cosine) + RRF (k=60) + Reranking + Escape Hatch.

Implements Part 4.2 of the Agentic Engineering architecture:
1. Offline Indexing:
   - Structural chunking by headings/tables/pages with rich metadata:
     `doc_id`, `chunk_id`, `cite_key`, `page`, `heading_path`, `status="active"`.
   - Contextual Retrieval: prepends a concise 1–2 sentence contextual summary (`context_prefix`)
     to every chunk prior to FTS5 & dense vector indexing.
   - Idempotent Upsert: atomically deletes ALL previous chunks for `(project_id, doc_id)` before
     writing new chunks so re-ingesting a file never creates duplicate chunks.
   - Hard `embed_model` lock: verifies query-time `embed_model` strictly matches index-time `embed_model`.
2. Online Querying:
   - Sparse Search (`SQLite FTS5 BM25`) + Dense Search (`Vector Cosine`) merged via
     **Reciprocal Rank Fusion (`RRF`, $k = 60$)**.
   - Reranker selects Top 4 chunks (`top_k = 4`) balancing RRF score, exact term/phrase precision,
     and heading relevance.
3. Grounding & Abstention Escape Hatch:
   - If no chunk exceeds the grounding threshold, returns `abstain=True` with explicit message:
     *"Tài liệu nguồn hiện tại không đề cập số liệu về..."*.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any, Callable, Literal

import numpy as np
from pydantic import BaseModel, Field

from app.database import Database, _build_fts5_match_expression

DEFAULT_EMBED_MODEL = "local-finecon-hybrid-v1"
DEFAULT_EMBED_DIM = 256
RRF_K = 60
DEFAULT_TOP_K = 4

_HEADING_LINE_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
_GROUNDING_STOPWORDS: frozenset[str] = frozenset(
    {
        "cua", "va", "tai", "nam", "trong", "ve", "cac", "mot", "nhung", "cho",
        "tu", "voi", "den", "la", "co", "duoc", "theo", "nhu", "khi", "sau",
        "truoc", "nay", "do", "se", "da", "dang", "quy", "thang", "bao", "cao",
        "the", "and", "for", "with", "from", "that", "this", "into", "over",
        "about", "under", "between", "year", "report", "data", "analysis",
    }
)

# Domain synonym clusters to give the offline deterministic dense embedder real semantic awareness
# alongside character n-gram & token projections (works 100% offline with zero network dependency).
_SEMANTIC_CLUSTERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("monetary_policy", ("lai suat", "lãi suất", "interest rate", "monetary", "tien te", "tiền tệ", "sbv", "fed", "fomc", "policy rate", "refinancing", "open market", "chinh sach tien te")),
    ("inflation_prices", ("lam phat", "lạm phát", "inflation", "cpi", "ppi", "price level", "phillips", "gia ca", "giá cả", "deflation", "stagflation")),
    ("gdp_growth", ("gdp", "tang truong", "tăng trưởng", "growth", "output", "san luong", "sản lượng", "macroeconomic", "vi mo", "vĩ mô", "recession", "solow", "ppf")),
    ("banking_credit", ("tin dung", "tín dụng", "credit", "no xau", "nợ xấu", "npl", "bad debt", "nim", "ldr", "car", "basel", "ngan hang", "ngân hàng", "bank", "loan", "deposit")),
    ("corporate_profit", ("doanh thu", "revenue", "loi nhuan", "lợi nhuận", "profit", "net income", "ebitda", "ebit", "margin", "bien loi nhuan", "biên lợi nhuận", "roe", "roa", "roic", "dupont")),
    ("valuation_capital", ("wacc", "npv", "irr", "dcf", "capm", "valuation", "dinh gia", "định giá", "equity", "debt", "leverage", "don bay", "đòn bẩy", "cagr", "cash flow", "cfo")),
    ("econometrics", ("ols", "var", "vecm", "gmm", "arima", "garch", "regression", "hoi quy", "hồi quy", "endogeneity", "noi sinh", "nội sinh", "p-value", "r-squared", "adf", "vif", "stationarity")),
    ("trade_fx", ("ty gia", "tỷ giá", "exchange rate", "fdi", "export", "import", "xuat khau", "nhap khau", "trade balance", "current account", "usd", "vnd", "tariff")),
)


class EmbeddingModelMismatchError(RuntimeError):
    """Raised when online query `embed_model` does not match the indexed chunks' `embed_model`."""


class RAGChunkMetadata(BaseModel):
    """Structured metadata attached to every indexed chunk."""

    doc_id: str
    chunk_id: str
    project_id: str
    source_file: str
    cite_key: str = ""
    page: str = ""
    heading_path: str = ""
    status: str = "active"
    embed_model: str = DEFAULT_EMBED_MODEL


class RAGChunk(RAGChunkMetadata):
    """Full stored chunk including Contextual Retrieval summary and text."""

    context_prefix: str = ""
    content: str
    contextual_content: str


class RAGSearchHit(BaseModel):
    """Single reranked chunk returned by Hybrid RAG search."""

    chunk_id: str
    doc_id: str
    source_file: str
    cite_key: str = ""
    page: str = ""
    heading_path: str = ""
    context_prefix: str = ""
    content: str
    sparse_rank: int | None = None
    dense_rank: int | None = None
    bm25_score: float = 0.0
    cosine_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    citation_token: str = ""


class RAGSearchResponse(BaseModel):
    """Online Hybrid RAG response including Grounding & Abstention Escape Hatch."""

    query: str
    embed_model: str
    results: list[RAGSearchHit] = Field(default_factory=list)
    abstain: bool = False
    abstention_message: str = ""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _strip_accents(text: str) -> str:
    replaced = text.replace("đ", "d").replace("Đ", "D")
    norm = unicodedata.normalize("NFKD", replaced)
    return "".join(ch for ch in norm if not unicodedata.combining(ch))


def _tokenize_normalized(text: str) -> list[str]:
    low = _strip_accents((text or "").lower())
    return [tok for tok in _WORD_RE.findall(low) if len(tok) >= 2]


def _default_local_embedder(text: str, dim: int = DEFAULT_EMBED_DIM) -> list[float]:
    """Deterministic local dense embedder combining hashed token/trigram projection + FinEcon semantic concepts."""
    vec = np.zeros(dim, dtype=np.float32)
    raw_low = (text or "").lower()
    ascii_low = _strip_accents(raw_low)
    tokens = _tokenize_normalized(raw_low)

    # 1. Token & bigram hashed features (dimensions 0..191)
    lexical_dim = dim - 64
    for tok in tokens:
        h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).hexdigest(), 16)
        idx = h % lexical_dim
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        vec[idx] += sign * 1.0
        # Character 3-grams for morphological similarity
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                tri = tok[i : i + 3]
                th = int(hashlib.blake2b(tri.encode("utf-8"), digest_size=4).hexdigest(), 16)
                vec[th % lexical_dim] += (0.35 if ((th >> 15) & 1) == 0 else -0.35)

    # 2. Semantic FinEcon concept cluster channels (dimensions 192..255)
    base = lexical_dim
    for c_idx, (_cluster_name, phrases) in enumerate(_SEMANTIC_CLUSTERS):
        hits = 0
        for phrase in phrases:
            p_ascii = _strip_accents(phrase.lower())
            if phrase in raw_low or p_ascii in ascii_low:
                hits += 1
        if hits > 0:
            weight = 2.2 * math.log1p(hits)
            # Spread across 4 deterministic semantic dimensions per cluster
            for offset in range(4):
                slot = base + ((c_idx * 4 + offset) % 64)
                vec[slot] += weight

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return [round(float(x), 6) for x in vec.tolist()]


EmbedFn = Callable[[str], list[float]]


def build_contextual_prefix(
    *,
    source_file: str,
    cite_key: str,
    page: str,
    heading_path: str,
    chunk_text: str,
    doc_title: str = "",
) -> str:
    """Generate a concise 1–2 sentence Contextual Retrieval summary prepended to each chunk."""
    first_sentence = ""
    cleaned = " ".join((chunk_text or "").split()).strip()
    if cleaned:
        parts = re.split(r"(?<=[.!?])\s+", cleaned)
        first_sentence = parts[0][:180].strip()

    title_part = doc_title.strip() or source_file
    loc_parts = [p for p in (heading_path.strip(), page.strip()) if p]
    loc_str = " / ".join(loc_parts) if loc_parts else "Main body"
    cite_str = f" [@{cite_key}]" if cite_key else ""
    summary = f"Trích đoạn thuộc tài liệu '{title_part}'{cite_str} ({loc_str})."
    if first_sentence:
        summary += f" Nội dung chính: {first_sentence}"
    return summary


def chunk_document_structurally(
    *,
    project_id: str,
    doc_id: str,
    source_file: str,
    sections_or_pages: Sequence[tuple[str, str]],
    cite_key: str = "",
    doc_title: str = "",
    embed_model: str = DEFAULT_EMBED_MODEL,
    max_chunk_chars: int = 1600,
) -> list[RAGChunk]:
    """Split a document structurally by headings, Markdown tables, and pages with Contextual Retrieval headers."""
    chunks: list[RAGChunk] = []
    chunk_counter = 0

    for page_label, raw_text in sections_or_pages:
        text = (raw_text or "").replace("\r\n", "\n").strip()
        if not text:
            continue

        heading_stack: list[tuple[int, str]] = []
        blocks = [b.strip() for b in re.split(r"\n{2,}", text) if b.strip()]
        buffer: list[str] = []
        buffer_len = 0

        def _current_heading_path() -> str:
            return " > ".join(title for _, title in heading_stack) or page_label

        def _flush() -> None:
            nonlocal chunk_counter, buffer, buffer_len
            if not buffer:
                return
            body = "\n\n".join(buffer).strip()
            buffer = []
            buffer_len = 0
            if not body:
                return
            chunk_counter += 1
            heading_path = _current_heading_path()
            chunk_id = f"{project_id}::{doc_id}::c{chunk_counter:04d}"
            ctx_prefix = build_contextual_prefix(
                source_file=source_file,
                cite_key=cite_key,
                page=page_label,
                heading_path=heading_path,
                chunk_text=body,
                doc_title=doc_title,
            )
            chunks.append(
                RAGChunk(
                    doc_id=doc_id,
                    chunk_id=chunk_id,
                    project_id=project_id,
                    source_file=source_file,
                    cite_key=cite_key,
                    page=page_label,
                    heading_path=heading_path,
                    status="active",
                    embed_model=embed_model,
                    context_prefix=ctx_prefix,
                    content=body,
                    contextual_content=f"{ctx_prefix}\n\n{body}",
                )
            )

        for block in blocks:
            first_line = block.splitlines()[0].strip()
            h_match = _HEADING_LINE_RE.match(first_line)
            if h_match:
                _flush()
                level = len(h_match.group(1))
                title = h_match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                rest = "\n".join(block.splitlines()[1:]).strip()
                if rest:
                    buffer.append(rest)
                    buffer_len = len(rest)
                continue

            # Keep Markdown tables intact inside a single chunk whenever possible
            is_table = "|" in block and "\n" in block and "---" in block
            if is_table:
                if buffer and buffer_len + len(block) > max_chunk_chars:
                    _flush()
                buffer.append(block)
                buffer_len += len(block) + 2
                if buffer_len >= max_chunk_chars:
                    _flush()
                continue

            if buffer and buffer_len + len(block) + 2 > max_chunk_chars:
                _flush()
            buffer.append(block)
            buffer_len += len(block) + 2

        _flush()

    return chunks


class HybridRAGEngine:
    """Offline Idempotent Indexer + Online Hybrid Search (BM25 + Dense Cosine + RRF k=60 + Reranker)."""

    def __init__(
        self,
        db: Database,
        *,
        embed_model: str = DEFAULT_EMBED_MODEL,
        embed_fn: EmbedFn | None = None,
        rrf_k: int = RRF_K,
    ) -> None:
        self.db = db
        self.embed_model = embed_model
        self._embed_fn: EmbedFn = embed_fn or _default_local_embedder
        self.rrf_k = max(1, int(rrf_k))

    def embed_text(self, text: str) -> list[float]:
        return self._embed_fn(text)

    # ------------------------------------------------------------------
    # Offline Indexing (Idempotent Upsert)
    # ------------------------------------------------------------------

    def upsert_document(
        self,
        *,
        project_id: str,
        doc_id: str,
        source_file: str,
        sections_or_pages: Sequence[tuple[str, str]],
        cite_key: str = "",
        doc_title: str = "",
    ) -> int:
        """Idempotent Upsert: delete ALL previous chunks of `(project_id, doc_id)` before inserting new ones."""
        chunks = chunk_document_structurally(
            project_id=project_id,
            doc_id=doc_id,
            source_file=source_file,
            sections_or_pages=sections_or_pages,
            cite_key=cite_key,
            doc_title=doc_title,
            embed_model=self.embed_model,
        )
        now = _utc_now_iso()

        with self.db.connect() as conn:
            # Strict Idempotent Upsert: purge old chunks for this doc_id first
            conn.execute(
                "DELETE FROM rag_chunks_fts WHERE project_id = ? AND doc_id = ?",
                (project_id, doc_id),
            )
            conn.execute(
                "DELETE FROM rag_chunks WHERE project_id = ? AND doc_id = ?",
                (project_id, doc_id),
            )

            if not chunks:
                return 0

            meta_rows = []
            fts_rows = []
            for ch in chunks:
                vec = self.embed_text(ch.contextual_content)
                meta_rows.append(
                    (
                        ch.chunk_id,
                        ch.project_id,
                        ch.doc_id,
                        ch.source_file,
                        ch.cite_key,
                        ch.page,
                        ch.heading_path,
                        ch.context_prefix,
                        ch.content,
                        ch.contextual_content,
                        self.embed_model,
                        json.dumps(vec),
                        ch.status,
                        now,
                    )
                )
                fts_rows.append(
                    (
                        ch.chunk_id,
                        ch.project_id,
                        ch.doc_id,
                        ch.heading_path,
                        ch.contextual_content,
                    )
                )

            conn.executemany(
                """
                INSERT INTO rag_chunks (
                    chunk_id, project_id, doc_id, source_file, cite_key, page,
                    heading_path, context_prefix, content, contextual_content,
                    embed_model, embedding_json, status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                meta_rows,
            )
            conn.executemany(
                """
                INSERT INTO rag_chunks_fts (
                    chunk_id, project_id, doc_id, heading_path, contextual_content
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                fts_rows,
            )
        return len(chunks)

    def count_document_chunks(self, project_id: str, doc_id: str | None = None) -> int:
        with self.db.connect() as conn:
            if doc_id is not None:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM rag_chunks WHERE project_id = ? AND doc_id = ? AND status = 'active'",
                    (project_id, doc_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM rag_chunks WHERE project_id = ? AND status = 'active'",
                    (project_id,),
                ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    # ------------------------------------------------------------------
    # Online Querying (BM25 + Dense Cosine -> RRF k=60 -> Reranker Top 4)
    # ------------------------------------------------------------------

    def _check_embed_model_lock(self, conn: Any, project_id: str) -> None:
        rows = conn.execute(
            "SELECT DISTINCT embed_model FROM rag_chunks WHERE project_id = ? AND status = 'active'",
            (project_id,),
        ).fetchall()
        indexed_models = {str(r["embed_model"]) for r in rows if r["embed_model"]}
        mismatched = [m for m in indexed_models if m != self.embed_model]
        if mismatched:
            raise EmbeddingModelMismatchError(
                f"Embedding model mismatch for project '{project_id}': indexed with {mismatched}, "
                f"but querying with '{self.embed_model}'. Re-index documents before querying."
            )

    def _sparse_bm25_search(
        self,
        conn: Any,
        project_id: str,
        query: str,
        limit: int = 20,
    ) -> list[tuple[str, float]]:
        """Run SQLite FTS5 BM25 sparse search over `rag_chunks_fts`."""
        and_expr = _build_fts5_match_expression(query, operator="AND")
        if not and_expr:
            return []
        sql = """
            SELECT chunk_id, bm25(rag_chunks_fts) AS score
            FROM rag_chunks_fts
            WHERE project_id = ? AND rag_chunks_fts MATCH ?
            ORDER BY bm25(rag_chunks_fts) ASC
            LIMIT ?
        """
        rows = conn.execute(sql, (project_id, and_expr, limit)).fetchall()
        if not rows:
            or_expr = _build_fts5_match_expression(query, operator="OR")
            if or_expr and or_expr != and_expr:
                rows = conn.execute(sql, (project_id, or_expr, limit)).fetchall()
        return [(str(r["chunk_id"]), float(r["score"])) for r in rows]

    def _dense_cosine_search(
        self,
        chunk_rows: Sequence[Any],
        query: str,
        limit: int = 20,
    ) -> list[tuple[str, float]]:
        """Compute cosine similarity between query embedding and all active chunk embeddings."""
        q_vec = np.asarray(self.embed_text(query), dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0 or not chunk_rows:
            return []

        scored: list[tuple[str, float]] = []
        for row in chunk_rows:
            try:
                c_vec = np.asarray(json.loads(row["embedding_json"]), dtype=np.float32)
            except Exception:
                continue
            if c_vec.shape != q_vec.shape:
                continue
            denom = q_norm * float(np.linalg.norm(c_vec))
            sim = float(np.dot(q_vec, c_vec) / denom) if denom > 0.0 else 0.0
            scored.append((str(row["chunk_id"]), sim))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:limit]

    @staticmethod
    def _rerank_score(
        *,
        query: str,
        hit: RAGSearchHit,
    ) -> float:
        """Lightweight deterministic reranker combining RRF score, exact term coverage, phrase match & heading match."""
        q_tokens = set(_tokenize_normalized(query))
        if not q_tokens:
            return hit.rrf_score

        doc_text = _strip_accents(f"{hit.heading_path} {hit.content}".lower())
        doc_tokens = set(_tokenize_normalized(doc_text))
        overlap_ratio = len(q_tokens & doc_tokens) / max(1, len(q_tokens))

        heading_tokens = set(_tokenize_normalized(hit.heading_path))
        heading_ratio = len(q_tokens & heading_tokens) / max(1, len(q_tokens))

        q_clean = _strip_accents(" ".join(query.lower().split()))
        exact_phrase_bonus = 0.04 if (len(q_clean) >= 5 and q_clean in doc_text) else 0.0

        # Boost chunks appearing in BOTH sparse and dense candidate lists
        dual_match_bonus = 0.015 if (hit.sparse_rank is not None and hit.dense_rank is not None) else 0.0

        return round(
            hit.rrf_score
            + (0.03 * overlap_ratio)
            + (0.02 * heading_ratio)
            + (0.02 * max(0.0, hit.cosine_score))
            + exact_phrase_bonus
            + dual_match_bonus,
            6,
        )

    def search(
        self,
        *,
        project_id: str,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        min_grounding_cosine: float = 0.14,
        mode: Literal["hybrid", "bm25", "dense"] = "hybrid",
    ) -> RAGSearchResponse:
        """Execute Sparse (BM25), Dense (Cosine), or Hybrid (RRF k=60 + Reranker) search + Abstention Escape Hatch."""
        clean_query = (query or "").strip()
        if not clean_query:
            return RAGSearchResponse(
                query="",
                embed_model=self.embed_model,
                results=[],
                abstain=True,
                abstention_message="Tài liệu nguồn hiện tại không đề cập số liệu về truy vấn rỗng.",
            )

        with self.db.connect() as conn:
            self._check_embed_model_lock(conn, project_id)
            active_rows = conn.execute(
                """
                SELECT * FROM rag_chunks
                WHERE project_id = ? AND status = 'active'
                """,
                (project_id,),
            ).fetchall()
            if not active_rows:
                return RAGSearchResponse(
                    query=clean_query,
                    embed_model=self.embed_model,
                    results=[],
                    abstain=True,
                    abstention_message=(
                        f"Tài liệu nguồn hiện tại không đề cập số liệu về '{clean_query}'."
                    ),
                )

            rows_by_id = {str(r["chunk_id"]): r for r in active_rows}
            sparse_hits = (
                self._sparse_bm25_search(conn, project_id, clean_query, limit=20)
                if mode in ("hybrid", "bm25")
                else []
            )
            dense_hits = (
                self._dense_cosine_search(active_rows, clean_query, limit=20)
                if mode in ("hybrid", "dense")
                else []
            )

        sparse_rank_map = {cid: idx + 1 for idx, (cid, _) in enumerate(sparse_hits)}
        sparse_bm25_map = {cid: score for cid, score in sparse_hits}
        dense_rank_map = {cid: idx + 1 for idx, (cid, _) in enumerate(dense_hits)}
        dense_cos_map = {cid: score for cid, score in dense_hits}

        candidate_ids = set(sparse_rank_map.keys()) | set(dense_rank_map.keys())
        fused_hits: list[RAGSearchHit] = []
        for cid in candidate_ids:
            row = rows_by_id.get(cid)
            if row is None:
                continue
            s_rank = sparse_rank_map.get(cid)
            d_rank = dense_rank_map.get(cid)
            rrf = 0.0
            if s_rank is not None:
                rrf += 1.0 / (self.rrf_k + s_rank)
            if d_rank is not None:
                rrf += 1.0 / (self.rrf_k + d_rank)

            cite_key = str(row["cite_key"] or "").strip()
            page = str(row["page"] or "").strip()
            citation_token = f"[@{cite_key}]" if cite_key else f"[{row['source_file']}, {page}]"

            hit = RAGSearchHit(
                chunk_id=cid,
                doc_id=str(row["doc_id"]),
                source_file=str(row["source_file"]),
                cite_key=cite_key,
                page=page,
                heading_path=str(row["heading_path"]),
                context_prefix=str(row["context_prefix"]),
                content=str(row["content"]),
                sparse_rank=s_rank,
                dense_rank=d_rank,
                bm25_score=round(sparse_bm25_map.get(cid, 0.0), 6),
                cosine_score=round(dense_cos_map.get(cid, 0.0), 6),
                rrf_score=round(rrf, 6),
                citation_token=citation_token,
            )
            if mode == "bm25":
                hit.rerank_score = round(rrf, 6)
            elif mode == "dense":
                hit.rerank_score = round(hit.cosine_score, 6)
            else:
                hit.rerank_score = self._rerank_score(query=clean_query, hit=hit)
            fused_hits.append(hit)

        fused_hits.sort(key=lambda h: (h.rerank_score, h.rrf_score), reverse=True)
        top_results = fused_hits[: max(1, int(top_k))]

        # Grounding & Abstention Escape Hatch:
        # Evaluate meaningful non-stopword content overlap + dense cosine so FTS5 OR hits on
        # generic words (e.g., 'năm', 'của', 'tại') never cause false grounding.
        q_tokens = {
            tok for tok in _tokenize_normalized(clean_query)
            if tok not in _GROUNDING_STOPWORDS and not tok.isdigit()
        }
        if not q_tokens:
            q_tokens = set(_tokenize_normalized(clean_query))

        best_cosine = max((h.cosine_score for h in top_results), default=0.0)
        best_overlap = 0.0
        for h in top_results:
            h_toks = {
                tok for tok in _tokenize_normalized(f"{h.heading_path} {h.content}")
                if tok not in _GROUNDING_STOPWORDS
            }
            best_overlap = max(best_overlap, len(q_tokens & h_toks) / max(1, len(q_tokens)))

        abstain = (
            not top_results
            or (best_overlap < 0.25 and best_cosine < max(min_grounding_cosine, 0.35))
        )
        if abstain:
            return RAGSearchResponse(
                query=clean_query,
                embed_model=self.embed_model,
                results=[],
                abstain=True,
                abstention_message=(
                    f"Tài liệu nguồn hiện tại không đề cập số liệu về '{clean_query}'."
                ),
            )

        return RAGSearchResponse(
            query=clean_query,
            embed_model=self.embed_model,
            results=top_results,
            abstain=False,
            abstention_message="",
        )
