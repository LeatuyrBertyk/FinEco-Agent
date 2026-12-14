"""Stage 3 Citation Research service: Crossref, Semantic Scholar, and arXiv -> `references.bib` & `research_notes.json`."""

from __future__ import annotations

import asyncio
import html
import json
import logging
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from app.config import WorkspacePaths
from app.schemas.pipeline import ResearchNote

logger = logging.getLogger(__name__)

CROSSREF_API_URL = "https://api.crossref.org/works"
SEMANTIC_SCHOLAR_API_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
ARXIV_API_URL = "https://export.arxiv.org/api/query"

DEFAULT_USER_AGENT = "ScholarAgentLocal/0.2 (Local-First Academic Essay Pipeline)"
DEFAULT_TIMEOUT_SECONDS = 15.0

_TITLE_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "on",
        "in",
        "of",
        "for",
        "to",
        "and",
        "or",
        "by",
        "with",
        "from",
        "at",
        "into",
        "via",
        "about",
        "as",
        "is",
        "are",
        "towards",
        "toward",
        "using",
        "over",
        "under",
        "between",
        "among",
        "cac",
        "cua",
        "va",
        "trong",
        "ve",
        "mot",
        "nhung",
    }
)

_DOI_PREFIX_RE = re.compile(
    r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", flags=re.IGNORECASE
)
_XML_TAG_RE = re.compile(r"<[^>]+>")
_ARXIV_ID_RE = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf)/)?([0-9]{4}\.[0-9]{4,5}(?:v\d+)?|[a-z-]+/[0-9]{7})",
    flags=re.IGNORECASE,
)
_BIBTEX_HEADER_RE = re.compile(r"@([A-Za-z]+)\s*\{\s*([^,\s{}]+)\s*,")
_LATEX_SPECIAL_RE = re.compile(r"(?<!\\)([%&#_$])")

_ARXIV_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}


class ReferenceRecord(BaseModel):
    """Normalized academic reference fetched from Crossref, Semantic Scholar, or arXiv."""

    cite_key: str = ""
    entry_type: str = "article"
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str = ""
    doi: str | None = None
    url: str | None = None
    volume: str = ""
    number: str = ""
    pages: str = ""
    eprint: str = ""
    source_api: str = ""
    abstract: str = ""
    key_takeaways: list[str] = Field(default_factory=list)
    citation_count: int | None = None

    def to_research_note(self) -> ResearchNote:
        """Convert this reference record into the Stage 3 `ResearchNote` contract."""
        takeaways = (
            list(self.key_takeaways)
            if self.key_takeaways
            else extract_key_takeaways(self.abstract)
        )
        return ResearchNote(
            cite_key=self.cite_key,
            title=strip_markup(self.title),
            authors=[strip_markup(a) for a in self.authors if a.strip()],
            year=self.year,
            doi=normalize_doi(self.doi),
            url=sanitize_bibtex_url(self.url) if self.url else None,
            source_api=self.source_api,
            abstract=strip_markup(self.abstract),
            key_takeaways=takeaways,
        )


class ResearchResult(BaseModel):
    """Summary returned after executing external literature search queries."""

    queries: list[str] = Field(default_factory=list)
    records_added: list[ReferenceRecord] = Field(default_factory=list)
    notes: list[ResearchNote] = Field(default_factory=list)
    references_bib_path: str = ""
    research_notes_path: str = ""
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Normalization, Sanitization & BibTeX Key Generation
# ---------------------------------------------------------------------------


def strip_markup(text: str | None) -> str:
    """Remove JATS/XML/HTML tags, decode HTML entities, and normalize whitespace."""
    if not text:
        return ""
    cleaned = _XML_TAG_RE.sub(" ", text)
    cleaned = html.unescape(cleaned)
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def normalize_doi(doi: str | None) -> str | None:
    """Normalize a DOI string to its canonical lowercase identifier (e.g. `10.1000/xyz`)."""
    if not doi:
        return None
    cleaned = strip_markup(doi).strip()
    cleaned = _DOI_PREFIX_RE.sub("", cleaned).strip()
    cleaned = cleaned.rstrip(".,;")
    if not cleaned:
        return None
    return cleaned.lower()


def _transliterate_ascii(text: str) -> str:
    """Transliterate UTF-8/Vietnamese characters into plain ASCII."""
    replaced = text.replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFKD", replaced)
    return normalized.encode("ascii", "ignore").decode("ascii")


def normalize_title(title: str | None) -> str:
    """Produce a punctuation-free, diacritic-insensitive lowercase title key for deduplication."""
    cleaned = strip_markup(title)
    ascii_text = _transliterate_ascii(cleaned).lower()
    ascii_text = re.sub(r"[^a-z0-9]+", " ", ascii_text)
    return re.sub(r"\s+", " ", ascii_text).strip()


def sanitize_bibtex_value(value: str | None) -> str:
    """Sanitize arbitrary API text for safe inclusion inside a BibTeX `{...}` field."""
    cleaned = strip_markup(value)
    if not cleaned:
        return ""
    # Remove raw braces so nested/unbalanced braces can never corrupt BibTeX syntax.
    cleaned = cleaned.replace("{", "").replace("}", "")
    cleaned = _LATEX_SPECIAL_RE.sub(r"\\\1", cleaned)
    cleaned = cleaned.replace("~", r"\textasciitilde{}")
    cleaned = cleaned.replace("^", r"\textasciicircum{}")
    return re.sub(r"\s+", " ", cleaned).strip()


def sanitize_bibtex_url(url: str | None) -> str:
    """Sanitize a URL or DOI for BibTeX without escaping URL-significant characters like `_` or `&`."""
    if not url:
        return ""
    cleaned = html.unescape(url).strip()
    cleaned = cleaned.replace("{", "").replace("}", "")
    cleaned = re.sub(r"\s+", "", cleaned)
    return cleaned


def _extract_first_author_surname(authors: Sequence[str]) -> str:
    """Extract an ASCII-safe capitalized surname from the first author's name."""
    for raw_author in authors:
        cleaned = strip_markup(raw_author)
        if not cleaned:
            continue
        if "," in cleaned:
            surname_part = cleaned.split(",", 1)[0].strip()
        else:
            parts = cleaned.split()
            surname_part = parts[-1] if parts else cleaned

        ascii_surname = _transliterate_ascii(surname_part)
        letters = re.sub(r"[^A-Za-z]+", "", ascii_surname)
        if letters:
            return letters[0].upper() + letters[1:].lower()
    return "Anon"


def _extract_title_keyword(title: str) -> str:
    """Extract the first meaningful ASCII-safe capitalized word from a paper title."""
    cleaned = strip_markup(title)
    ascii_title = _transliterate_ascii(cleaned)
    words = re.findall(r"[A-Za-z][A-Za-z0-9]*", ascii_title)
    for word in words:
        lower = word.lower()
        if lower not in _TITLE_STOPWORDS and len(lower) >= 2:
            return word[0].upper() + word[1:].lower()
    if words:
        first = words[0]
        return first[0].upper() + first[1:].lower()
    return "Paper"


def generate_cite_key(
    authors: Sequence[str],
    year: int | None,
    title: str,
    existing_keys: set[str] | None = None,
) -> str:
    """Generate a clean, collision-free BibTeX key following the `AuthorYearWord` convention."""
    surname = _extract_first_author_surname(authors)
    year_str = str(year) if year and 1000 <= year <= 2999 else "nd"
    keyword = _extract_title_keyword(title)
    base_key = f"{surname}{year_str}{keyword}"

    if not existing_keys or base_key not in existing_keys:
        return base_key

    # Deterministic alphabetic suffix first (`a`..`z`), then numeric (`2`, `3`, ...).
    for idx in range(26):
        candidate = f"{base_key}{chr(ord('a') + idx)}"
        if candidate not in existing_keys:
            return candidate

    counter = 2
    while f"{base_key}{counter}" in existing_keys:
        counter += 1
    return f"{base_key}{counter}"


def extract_key_takeaways(abstract: str | None, max_items: int = 3) -> list[str]:
    """Extract concise deterministic takeaway sentences from an abstract."""
    cleaned = strip_markup(abstract)
    if not cleaned:
        return []
    sentences = [
        s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if len(s.strip()) >= 20
    ]
    if not sentences:
        return [cleaned[:240].strip()]
    return sentences[:max_items]


# ---------------------------------------------------------------------------
# BibTeX Parsing & Formatting
# ---------------------------------------------------------------------------


def _parse_bibtex_fields(body: str) -> dict[str, str]:
    """Parse key = {value} / key = "value" / key = bare_value pairs inside a BibTeX entry body."""
    fields: dict[str, str] = {}
    idx = 0
    length = len(body)

    while idx < length:
        while idx < length and body[idx] in " \t\r\n,":
            idx += 1
        if idx >= length:
            break

        eq_pos = body.find("=", idx)
        if eq_pos == -1:
            break

        field_name = body[idx:eq_pos].strip().lower()
        idx = eq_pos + 1
        while idx < length and body[idx] in " \t\r\n":
            idx += 1
        if idx >= length:
            break

        if body[idx] == "{":
            depth = 0
            start = idx + 1
            while idx < length:
                ch = body[idx]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        value = body[start:idx]
                        idx += 1
                        break
                idx += 1
            else:
                value = body[start:]
        elif body[idx] == '"':
            idx += 1
            start = idx
            while idx < length:
                if body[idx] == '"' and body[idx - 1] != "\\":
                    value = body[start:idx]
                    idx += 1
                    break
                idx += 1
            else:
                value = body[start:]
        else:
            start = idx
            while idx < length and body[idx] not in ",\r\n}":
                idx += 1
            value = body[start:idx].strip()

        if field_name:
            fields[field_name] = re.sub(r"\s+", " ", value).strip()

    return fields


def parse_bibtex_entries(bib_text: str) -> list[dict[str, Any]]:
    """Parse all BibTeX entries from `references.bib` using balanced-brace scanning."""
    entries: list[dict[str, Any]] = []
    pos = 0
    length = len(bib_text)

    while pos < length:
        match = _BIBTEX_HEADER_RE.search(bib_text, pos)
        if not match:
            break

        entry_type = match.group(1).lower()
        cite_key = match.group(2).strip()
        if entry_type in {"comment", "preamble", "string"}:
            pos = match.end()
            continue

        open_brace = bib_text.find("{", match.start())
        depth = 0
        idx = open_brace
        end_brace = length
        while idx < length:
            ch = bib_text[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_brace = idx
                    break
            idx += 1

        body = bib_text[match.end() : end_brace]
        fields = _parse_bibtex_fields(body)
        entries.append(
            {
                "entry_type": entry_type,
                "cite_key": cite_key,
                "fields": fields,
                "doi": normalize_doi(fields.get("doi")),
                "normalized_title": normalize_title(fields.get("title", "")),
            }
        )
        pos = end_brace + 1

    return entries


def extract_bibtex_keys(bib_text: str) -> set[str]:
    """Return the set of all valid BibTeX citation keys present in `bib_text`."""
    return {entry["cite_key"] for entry in parse_bibtex_entries(bib_text)}


def format_bibtex_entry(record: ReferenceRecord) -> str:
    """Serialize a sanitized `ReferenceRecord` into a valid UTF-8 BibTeX entry."""
    entry_type = (
        re.sub(r"[^a-z]", "", (record.entry_type or "article").lower()) or "article"
    )
    cite_key = re.sub(r"[^A-Za-z0-9_:-]", "", record.cite_key)
    if not cite_key:
        cite_key = generate_cite_key(record.authors, record.year, record.title)

    fields: list[tuple[str, str]] = []
    sanitized_authors = [
        sanitize_bibtex_value(author)
        for author in record.authors
        if sanitize_bibtex_value(author)
    ]
    if sanitized_authors:
        fields.append(("author", " and ".join(sanitized_authors)))

    sanitized_title = sanitize_bibtex_value(record.title)
    if sanitized_title:
        # Double-brace title to preserve acronyms and proper nouns across citation styles.
        fields.append(("title", f"{{{sanitized_title}}}"))

    if record.year is not None:
        fields.append(("year", str(record.year)))

    sanitized_venue = sanitize_bibtex_value(record.venue)
    if sanitized_venue:
        if entry_type == "inproceedings":
            fields.append(("booktitle", sanitized_venue))
        elif entry_type == "book":
            fields.append(("publisher", sanitized_venue))
        elif entry_type == "misc":
            fields.append(("howpublished", sanitized_venue))
        else:
            fields.append(("journal", sanitized_venue))

    if record.volume:
        fields.append(("volume", sanitize_bibtex_value(record.volume)))
    if record.number:
        fields.append(("number", sanitize_bibtex_value(record.number)))
    if record.pages:
        fields.append(("pages", sanitize_bibtex_value(record.pages)))

    if record.eprint:
        fields.append(("eprint", sanitize_bibtex_url(record.eprint)))
        fields.append(("archivePrefix", "arXiv"))

    clean_doi = normalize_doi(record.doi)
    if clean_doi:
        fields.append(("doi", sanitize_bibtex_url(clean_doi)))

    clean_url = sanitize_bibtex_url(record.url)
    if clean_url:
        fields.append(("url", clean_url))

    lines = [f"@{entry_type}{{{cite_key},"]
    for idx, (key, val) in enumerate(fields):
        comma = "," if idx < len(fields) - 1 else ""
        lines.append(f"  {key} = {{{val}}}{comma}")
    lines.append("}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Deduplication & Merging
# ---------------------------------------------------------------------------


def _merge_duplicate_records(
    primary: ReferenceRecord, incoming: ReferenceRecord
) -> ReferenceRecord:
    """Merge missing metadata fields from a duplicate API hit into the surviving record."""
    merged = primary.model_copy(deep=True)
    if not merged.doi and incoming.doi:
        merged.doi = normalize_doi(incoming.doi)
    if not merged.url and incoming.url:
        merged.url = incoming.url
    if not merged.venue and incoming.venue:
        merged.venue = incoming.venue
    if not merged.year and incoming.year:
        merged.year = incoming.year
    if len(incoming.authors) > len(merged.authors):
        merged.authors = list(incoming.authors)
    if len(strip_markup(incoming.abstract)) > len(strip_markup(merged.abstract)):
        merged.abstract = incoming.abstract
    if not merged.volume and incoming.volume:
        merged.volume = incoming.volume
    if not merged.number and incoming.number:
        merged.number = incoming.number
    if not merged.pages and incoming.pages:
        merged.pages = incoming.pages
    if not merged.eprint and incoming.eprint:
        merged.eprint = incoming.eprint
    if merged.citation_count is None and incoming.citation_count is not None:
        merged.citation_count = incoming.citation_count
    if merged.entry_type == "misc" and incoming.entry_type in {
        "article",
        "inproceedings",
        "book",
    }:
        merged.entry_type = incoming.entry_type
    if not merged.key_takeaways and incoming.key_takeaways:
        merged.key_takeaways = list(incoming.key_takeaways)
    return merged


def deduplicate_records(
    records: Sequence[ReferenceRecord],
    existing_entries: Sequence[dict[str, Any]] | None = None,
) -> list[ReferenceRecord]:
    """Deduplicate references by DOI and normalized title, merging richer fields and assigning unique keys."""
    existing_dois: set[str] = set()
    existing_titles: set[str] = set()
    used_keys: set[str] = set()

    for entry in existing_entries or ():
        if entry.get("cite_key"):
            used_keys.add(str(entry["cite_key"]))
        if entry.get("doi"):
            existing_dois.add(str(entry["doi"]).lower())
        if entry.get("normalized_title"):
            existing_titles.add(str(entry["normalized_title"]))

    unique: list[ReferenceRecord] = []
    doi_to_index: dict[str, int] = {}
    title_to_index: dict[str, int] = {}

    for raw in records:
        clean_title = strip_markup(raw.title)
        norm_title = normalize_title(clean_title)
        if not norm_title:
            continue
        norm_doi = normalize_doi(raw.doi)

        # Skip papers already persisted in `references.bib`.
        if (norm_doi and norm_doi in existing_dois) or norm_title in existing_titles:
            continue

        candidate = raw.model_copy(
            update={
                "title": clean_title,
                "doi": norm_doi,
                "abstract": strip_markup(raw.abstract),
                "authors": [strip_markup(a) for a in raw.authors if strip_markup(a)],
            }
        )

        match_idx: int | None = None
        if norm_doi and norm_doi in doi_to_index:
            match_idx = doi_to_index[norm_doi]
        elif norm_title in title_to_index:
            match_idx = title_to_index[norm_title]

        if match_idx is not None:
            merged = _merge_duplicate_records(unique[match_idx], candidate)
            unique[match_idx] = merged
            if merged.doi:
                doi_to_index[merged.doi] = match_idx
            title_to_index[normalize_title(merged.title)] = match_idx
        else:
            new_idx = len(unique)
            unique.append(candidate)
            if norm_doi:
                doi_to_index[norm_doi] = new_idx
            title_to_index[norm_title] = new_idx

    finalized: list[ReferenceRecord] = []
    for record in unique:
        key = generate_cite_key(
            authors=record.authors,
            year=record.year,
            title=record.title,
            existing_keys=used_keys,
        )
        used_keys.add(key)
        takeaways = (
            list(record.key_takeaways)
            if record.key_takeaways
            else extract_key_takeaways(record.abstract)
        )
        finalized.append(
            record.model_copy(update={"cite_key": key, "key_takeaways": takeaways})
        )

    return finalized


# ---------------------------------------------------------------------------
# External Academic API Clients (Crossref, Semantic Scholar, arXiv)
# ---------------------------------------------------------------------------


def _map_crossref_type(cr_type: str | None) -> str:
    mapping = {
        "journal-article": "article",
        "proceedings-article": "inproceedings",
        "book": "book",
        "monograph": "book",
        "book-chapter": "incollection",
        "posted-content": "misc",
    }
    return mapping.get((cr_type or "").lower(), "article")


def _extract_crossref_year(item: dict[str, Any]) -> int | None:
    for field in ("published-print", "published-online", "issued", "created"):
        part = item.get(field)
        if isinstance(part, dict):
            date_parts = part.get("date-parts")
            if (
                isinstance(date_parts, list)
                and date_parts
                and isinstance(date_parts[0], list)
                and date_parts[0]
            ):
                try:
                    return int(date_parts[0][0])
                except (TypeError, ValueError):
                    continue
    return None


async def search_crossref(
    query: str,
    limit: int = 5,
    client: httpx.AsyncClient | None = None,
    mailto: str | None = None,
) -> list[ReferenceRecord]:
    """Query the Crossref Works API (`https://api.crossref.org/works`) and return normalized records."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return []

    params: dict[str, Any] = {"query": cleaned_query, "rows": max(1, min(limit, 20))}
    if mailto:
        params["mailto"] = mailto

    headers = {"User-Agent": DEFAULT_USER_AGENT}
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=DEFAULT_TIMEOUT_SECONDS)

    try:
        response = await http.get(CROSSREF_API_URL, params=params, headers=headers)
        response.raise_for_status()
        payload = response.json()
    finally:
        if owns_client:
            await http.aclose()

    items = payload.get("message", {}).get("items", [])
    records: list[ReferenceRecord] = []
    for item in items:
        titles = item.get("title") or []
        raw_title = (
            titles[0] if isinstance(titles, list) and titles else str(titles or "")
        )
        title = strip_markup(raw_title)
        if not title:
            continue

        authors: list[str] = []
        for author in item.get("author") or []:
            given = strip_markup(author.get("given"))
            family = strip_markup(author.get("family"))
            name = strip_markup(author.get("name"))
            full_name = f"{given} {family}".strip() if (given or family) else name
            if full_name:
                authors.append(full_name)

        containers = item.get("container-title") or []
        venue = strip_markup(
            containers[0]
            if isinstance(containers, list) and containers
            else str(containers or "")
        )
        doi = normalize_doi(item.get("DOI"))
        url = sanitize_bibtex_url(item.get("URL")) or (
            f"https://doi.org/{doi}" if doi else None
        )

        records.append(
            ReferenceRecord(
                entry_type=_map_crossref_type(item.get("type")),
                title=title,
                authors=authors,
                year=_extract_crossref_year(item),
                venue=venue,
                doi=doi,
                url=url,
                volume=str(item.get("volume") or "").strip(),
                number=str(item.get("issue") or "").strip(),
                pages=str(item.get("page") or "").strip(),
                source_api="crossref",
                abstract=strip_markup(item.get("abstract")),
                citation_count=item.get("is-referenced-by-count"),
            )
        )

    return records


async def search_semantic_scholar(
    query: str,
    limit: int = 5,
    client: httpx.AsyncClient | None = None,
    api_key: str | None = None,
) -> list[ReferenceRecord]:
    """Query the Semantic Scholar Graph API and return normalized records."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return []

    params: dict[str, Any] = {
        "query": cleaned_query,
        "limit": max(1, min(limit, 20)),
        "fields": "title,authors,year,venue,externalIds,url,abstract,citationCount,publicationTypes",
    }
    headers = {"User-Agent": DEFAULT_USER_AGENT}
    if api_key:
        headers["x-api-key"] = api_key

    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=DEFAULT_TIMEOUT_SECONDS)

    try:
        response = await http.get(
            SEMANTIC_SCHOLAR_API_URL, params=params, headers=headers
        )
        response.raise_for_status()
        payload = response.json()
    finally:
        if owns_client:
            await http.aclose()

    records: list[ReferenceRecord] = []
    for item in payload.get("data") or []:
        title = strip_markup(item.get("title"))
        if not title:
            continue

        authors = [
            strip_markup(a.get("name"))
            for a in (item.get("authors") or [])
            if strip_markup(a.get("name"))
        ]
        ext_ids = item.get("externalIds") or {}
        doi = normalize_doi(ext_ids.get("DOI"))
        arxiv_id = str(ext_ids.get("ArXiv") or "").strip()

        pub_types = {str(t).lower() for t in (item.get("publicationTypes") or [])}
        if "conference" in pub_types:
            entry_type = "inproceedings"
        elif "book" in pub_types:
            entry_type = "book"
        elif item.get("venue"):
            entry_type = "article"
        else:
            entry_type = "misc"

        year_val = item.get("year")
        try:
            year = int(year_val) if year_val is not None else None
        except (TypeError, ValueError):
            year = None

        records.append(
            ReferenceRecord(
                entry_type=entry_type,
                title=title,
                authors=authors,
                year=year,
                venue=strip_markup(item.get("venue")),
                doi=doi,
                url=sanitize_bibtex_url(item.get("url"))
                or (f"https://doi.org/{doi}" if doi else None),
                eprint=arxiv_id,
                source_api="semantic_scholar",
                abstract=strip_markup(item.get("abstract")),
                citation_count=item.get("citationCount"),
            )
        )

    return records


async def search_arxiv(
    query: str,
    limit: int = 5,
    client: httpx.AsyncClient | None = None,
) -> list[ReferenceRecord]:
    """Query the arXiv Atom API (`https://export.arxiv.org/api/query`) and return normalized records."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return []

    params: dict[str, Any] = {
        "search_query": f"all:{cleaned_query}",
        "start": 0,
        "max_results": max(1, min(limit, 20)),
    }
    headers = {"User-Agent": DEFAULT_USER_AGENT}
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=DEFAULT_TIMEOUT_SECONDS)

    try:
        response = await http.get(ARXIV_API_URL, params=params, headers=headers)
        response.raise_for_status()
        xml_text = response.text
    finally:
        if owns_client:
            await http.aclose()

    root = ET.fromstring(xml_text)
    records: list[ReferenceRecord] = []

    for entry in root.findall("atom:entry", _ARXIV_NS):
        title = strip_markup(
            entry.findtext("atom:title", default="", namespaces=_ARXIV_NS)
        )
        if not title:
            continue

        authors: list[str] = []
        for author_el in entry.findall("atom:author", _ARXIV_NS):
            name = strip_markup(
                author_el.findtext("atom:name", default="", namespaces=_ARXIV_NS)
            )
            if name:
                authors.append(name)

        published = entry.findtext(
            "atom:published", default="", namespaces=_ARXIV_NS
        ).strip()
        year: int | None = None
        if len(published) >= 4 and published[:4].isdigit():
            year = int(published[:4])

        raw_id = entry.findtext("atom:id", default="", namespaces=_ARXIV_NS).strip()
        eprint = ""
        id_match = _ARXIV_ID_RE.search(raw_id)
        if id_match:
            eprint = id_match.group(1)

        raw_doi = entry.findtext("arxiv:doi", default="", namespaces=_ARXIV_NS)
        doi = normalize_doi(raw_doi)
        if not doi and eprint:
            base_arxiv = re.sub(r"v\d+$", "", eprint)
            doi = f"10.48550/arxiv.{base_arxiv.lower()}"

        summary = strip_markup(
            entry.findtext("atom:summary", default="", namespaces=_ARXIV_NS)
        )
        journal_ref = strip_markup(
            entry.findtext("arxiv:journal_ref", default="", namespaces=_ARXIV_NS)
        )

        records.append(
            ReferenceRecord(
                entry_type="article" if journal_ref else "misc",
                title=title,
                authors=authors,
                year=year,
                venue=journal_ref
                or (f"arXiv preprint arXiv:{eprint}" if eprint else "arXiv"),
                doi=doi,
                url=sanitize_bibtex_url(raw_id) or None,
                eprint=eprint,
                source_api="arxiv",
                abstract=summary,
            )
        )

    return records


# ---------------------------------------------------------------------------
# Workspace Persistence & Stage 3 Entry Point
# ---------------------------------------------------------------------------


def append_records_to_bibtex(
    bib_path: Path,
    records: Sequence[ReferenceRecord],
) -> list[ReferenceRecord]:
    """Deduplicate incoming references against `references.bib` and append valid BibTeX entries."""
    bib_path.parent.mkdir(parents=True, exist_ok=True)
    existing_text = bib_path.read_text(encoding="utf-8") if bib_path.exists() else ""
    existing_entries = parse_bibtex_entries(existing_text)

    new_records = deduplicate_records(records, existing_entries=existing_entries)
    if not new_records:
        return []

    formatted_blocks = [format_bibtex_entry(rec) for rec in new_records]
    addition = "\n\n".join(formatted_blocks) + "\n"

    prefix = existing_text.rstrip()
    combined = f"{prefix}\n\n{addition}" if prefix else addition
    bib_path.write_text(combined, encoding="utf-8")
    return new_records


def load_research_notes(notes_path: Path) -> list[ResearchNote]:
    """Load persisted `ResearchNote` entries from `state/research_notes.json`."""
    if not notes_path.exists():
        return []
    raw_text = notes_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []
    data = json.loads(raw_text)
    if isinstance(data, dict) and isinstance(data.get("notes"), list):
        items = data["notes"]
    elif isinstance(data, list):
        items = data
    else:
        return []
    return [ResearchNote.model_validate(item) for item in items]


def save_research_notes(
    notes_path: Path,
    new_notes: Sequence[ResearchNote],
    merge_existing: bool = True,
) -> list[ResearchNote]:
    """Persist structured research notes to `state/research_notes.json`, deduplicated by `cite_key`."""
    notes_path.parent.mkdir(parents=True, exist_ok=True)
    merged: dict[str, ResearchNote] = {}

    if merge_existing and notes_path.exists():
        try:
            for existing in load_research_notes(notes_path):
                merged[existing.cite_key] = existing
        except Exception as exc:
            logger.warning(
                "Failed to parse existing research notes at %s: %s", notes_path, exc
            )

    for note in new_notes:
        merged[note.cite_key] = note

    ordered = list(merged.values())
    serialized = [note.model_dump(mode="json") for note in ordered]
    notes_path.write_text(
        json.dumps(serialized, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return ordered


async def run_research_queries(
    queries: Sequence[str],
    workspace: WorkspacePaths,
    max_results_per_api: int = 5,
    sources: Sequence[str] = ("crossref", "semantic_scholar", "arxiv"),
    client: httpx.AsyncClient | None = None,
    semantic_scholar_api_key: str | None = None,
    crossref_mailto: str | None = None,
) -> ResearchResult:
    """Query Crossref, Semantic Scholar, and arXiv concurrently, deduplicate, and persist BibTeX + notes."""
    clean_queries = [q.strip() for q in queries if q and q.strip()]
    if not clean_queries:
        existing_notes = load_research_notes(workspace.research_notes_json)
        return ResearchResult(
            queries=[],
            records_added=[],
            notes=existing_notes,
            references_bib_path=str(workspace.references_bib),
            research_notes_path=str(workspace.research_notes_json),
        )

    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=DEFAULT_TIMEOUT_SECONDS)

    fetched: list[ReferenceRecord] = []
    warnings: list[str] = []

    async def _run_source(source: str, query_text: str) -> list[ReferenceRecord]:
        if source == "crossref":
            return await search_crossref(
                query_text,
                limit=max_results_per_api,
                client=http,
                mailto=crossref_mailto,
            )
        if source == "semantic_scholar":
            return await search_semantic_scholar(
                query_text,
                limit=max_results_per_api,
                client=http,
                api_key=semantic_scholar_api_key,
            )
        if source == "arxiv":
            return await search_arxiv(
                query_text,
                limit=max_results_per_api,
                client=http,
            )
        raise ValueError(f"Unsupported research source: {source}")

    try:
        tasks: list[tuple[str, str, asyncio.Task[list[ReferenceRecord]]]] = []
        for q in clean_queries:
            for src in sources:
                tasks.append((src, q, asyncio.create_task(_run_source(src, q))))

        results = await asyncio.gather(
            *(task for _, _, task in tasks), return_exceptions=True
        )
        for (src, q, _), outcome in zip(tasks, results, strict=True):
            if isinstance(outcome, Exception):
                msg = f"{src} query failed for '{q}': {outcome}"
                logger.warning(msg)
                warnings.append(msg)
            else:
                fetched.extend(outcome)
    finally:
        if owns_client:
            await http.aclose()

    added_records = append_records_to_bibtex(workspace.references_bib, fetched)
    new_notes = [rec.to_research_note() for rec in added_records]
    all_notes = save_research_notes(
        workspace.research_notes_json,
        new_notes,
        merge_existing=True,
    )

    return ResearchResult(
        queries=clean_queries,
        records_added=added_records,
        notes=all_notes,
        references_bib_path=str(workspace.references_bib),
        research_notes_path=str(workspace.research_notes_json),
        warnings=warnings,
    )
