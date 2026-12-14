"""Stage 1 Ingestion service: Zero-LLM PDF (PyMuPDF), PPTX (python-pptx), Markdown/Text, FTS5 indexing, spatial caption extraction, junk filtering, and vector diagram cropping."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pymupdf
from PIL import Image, UnidentifiedImageError
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.shapes.base import BaseShape

from app.config import (
    Settings,
    WorkspacePaths,
    get_settings,
    init_project_workspace,
    slugify,
)
from app.database import Database
import unicodedata

from app.schemas.project import AssetCatalog, AssetItem, IngestionResult, SourceMetadata

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".pptx", ".md", ".txt", ".xlsx", ".csv"}
WEB_SAFE_FORMATS = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}

MAX_ASPECT_RATIO = 5.0
MIN_ASPECT_RATIO = 0.2
CAPTION_SEARCH_RADIUS_PT = 100.0
PAGE_CONTEXT_MAX_CHARS = 500
VECTOR_MIN_BAND_HEIGHT_PT = 120.0
VECTOR_MAX_BAND_HEIGHT_PT = 320.0
VECTOR_MIN_DRAWING_COUNT = 15
VECTOR_RENDER_DPI = 250

_ACADEMIC_CAPTION_RE = re.compile(
    r"^(?:Hình|Figure|Fig\.|Sơ đồ|Biểu đồ|Bảng|Table)\s*\d+[\.\d]*",
    flags=re.IGNORECASE,
)
_VECTOR_CAPTION_RE = re.compile(
    r"^(?:Hình|Figure|Fig\.)\s*\d+[\.\d]*",
    flags=re.IGNORECASE,
)

ImageCaptioner = Callable[[Path, str, str, str], str]


@dataclass(frozen=True, slots=True)
class _TextBlock:
    rect: pymupdf.Rect
    text: str


def _normalize_whitespace(text: str) -> str:
    """Collapse excessive blank lines while preserving UTF-8 academic text."""
    lines = [
        line.rstrip()
        for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    ]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _compact_inline_text(text: str, max_chars: int | None = None) -> str:
    """Collapse newlines/spaces to single spaces and optionally truncate at a word boundary."""
    compact = " ".join(text.split()).strip()
    if max_chars is not None and len(compact) > max_chars:
        truncated = compact[:max_chars].rsplit(" ", 1)[0].strip()
        return (truncated or compact[:max_chars]).rstrip(" ,;:") + "..."
    return compact


def _fallback_caption(
    source_file: str, location_label: str, surrounding_text: str
) -> str:
    """Deterministic contextual description used when no explicit figure caption is matched."""
    snippet = _compact_inline_text(surrounding_text, max_chars=160)
    if snippet:
        return f"Figure extracted from {source_file} ({location_label}): {snippet}"
    return f"Figure extracted from {source_file} ({location_label})."


def generate_gemini_image_caption(
    image_path: Path,
    source_file: str,
    location_label: str,
    surrounding_text: str,
    settings: Settings | None = None,
) -> str:
    """Disabled Vision LLM stub kept for backward-compatible imports (Stage 1 always uses 0 LLM calls)."""
    del image_path, settings
    return _fallback_caption(source_file, location_label, surrounding_text)


def _is_eligible_dimensions(
    width: int,
    height: int,
    *,
    min_width: int,
    min_height: int,
) -> bool:
    """Return True if dimensions meet minimum size (>= 150x150px) and non-extreme aspect ratio."""
    if width < min_width or height < min_height or width <= 0 or height <= 0:
        return False
    aspect_ratio = width / height
    if aspect_ratio > MAX_ASPECT_RATIO or aspect_ratio < MIN_ASPECT_RATIO:
        return False
    return True


def _save_image_if_eligible(
    raw_bytes: bytes,
    output_dir: Path,
    stem_prefix: str,
    min_width: int,
    min_height: int,
    seen_hashes: set[str],
) -> tuple[Path, int, int] | None:
    """Validate image dimensions (`>= min_width x min_height`, aspect ratio in `[0.2, 5.0]`), deduplicate, and write web-safe image."""
    content_hash = hashlib.sha256(raw_bytes).hexdigest()
    if content_hash in seen_hashes:
        return None

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            width, height = img.size
            if not _is_eligible_dimensions(
                width, height, min_width=min_width, min_height=min_height
            ):
                return None

            seen_hashes.add(content_hash)
            img_format = (img.format or "PNG").upper()
            ext = WEB_SAFE_FORMATS.get(img_format, "png")
            target_path = output_dir / f"{stem_prefix}.{ext}"

            if ext == "jpg":
                rgb_img = img.convert("RGB")
                rgb_img.save(target_path, format="JPEG", quality=92)
            else:
                converted = (
                    img.convert("RGBA")
                    if img.mode in {"P", "LA", "RGBA"}
                    else img.convert("RGB")
                )
                converted.save(target_path, format="PNG")

            return target_path, width, height
    except (UnidentifiedImageError, OSError) as exc:
        logger.warning("Skipping undecodable embedded image (%s): %s", stem_prefix, exc)
        return None


def _extract_page_text_blocks(page: pymupdf.Page) -> list[_TextBlock]:
    """Extract normalized non-empty text blocks with bounding rects from a PDF page."""
    blocks: list[_TextBlock] = []
    for raw in page.get_text("blocks"):
        if len(raw) < 7:
            continue
        x0, y0, x1, y1, text, _block_no, block_type = raw[:7]
        if block_type != 0:
            continue
        cleaned = _compact_inline_text(str(text))
        if not cleaned:
            continue
        blocks.append(_TextBlock(rect=pymupdf.Rect(x0, y0, x1, y1), text=cleaned))
    return blocks


def _vertical_gap_between(
    img_rect: pymupdf.Rect, blk_rect: pymupdf.Rect
) -> tuple[str, float] | None:
    """Compute vertical direction ('below' | 'above') and distance in points between image and text block."""
    # Below image (allow slight baseline overlap up to 12pt)
    if blk_rect.y0 >= img_rect.y1 - 12.0:
        gap = max(0.0, blk_rect.y0 - img_rect.y1)
        return ("below", gap)
    # Above image (allow slight overlap up to 12pt)
    if blk_rect.y1 <= img_rect.y0 + 12.0:
        gap = max(0.0, img_rect.y0 - blk_rect.y1)
        return ("above", gap)
    return None


def _horizontal_overlap_or_near(
    rect_a: pymupdf.Rect, rect_b: pymupdf.Rect, margin: float = 120.0
) -> bool:
    """Return True if two rects overlap horizontally or lie within `margin` points horizontally."""
    return (rect_b.x1 >= rect_a.x0 - margin) and (rect_b.x0 <= rect_a.x1 + margin)


def _find_spatial_caption(
    img_rect: pymupdf.Rect | None,
    text_blocks: list[_TextBlock],
    *,
    radius_pt: float = CAPTION_SEARCH_RADIUS_PT,
) -> str | None:
    """Find the closest text block within `radius_pt` below/above `img_rect`, prioritizing academic figure captions."""
    if img_rect is None or not text_blocks:
        return None

    academic_candidates: list[tuple[float, int, str]] = []
    nearby_candidates: list[tuple[float, int, str]] = []

    for block in text_blocks:
        if not _horizontal_overlap_or_near(img_rect, block.rect):
            continue
        vertical = _vertical_gap_between(img_rect, block.rect)
        if vertical is None:
            continue
        direction, gap = vertical
        if gap > radius_pt:
            continue
        # Prefer captions immediately below the image over blocks above on ties.
        dir_rank = 0 if direction == "below" else 1
        if _ACADEMIC_CAPTION_RE.match(block.text):
            academic_candidates.append((gap, dir_rank, block.text))
        else:
            nearby_candidates.append((gap, dir_rank, block.text))

    if academic_candidates:
        academic_candidates.sort(key=lambda item: (item[0], item[1]))
        return academic_candidates[0][2]
    if nearby_candidates:
        nearby_candidates.sort(key=lambda item: (item[0], item[1]))
        return nearby_candidates[0][2]
    return None


def _build_page_context_for_rect(
    img_rect: pymupdf.Rect | None,
    text_blocks: list[_TextBlock],
    full_page_text: str,
    *,
    max_chars: int = PAGE_CONTEXT_MAX_CHARS,
) -> str:
    """Build ~500-char surrounding page context prioritizing blocks closest to `img_rect`."""
    if img_rect is None or not text_blocks:
        return _compact_inline_text(full_page_text, max_chars=max_chars)

    img_cy = (img_rect.y0 + img_rect.y1) / 2.0
    ordered_blocks = sorted(
        text_blocks,
        key=lambda blk: abs(((blk.rect.y0 + blk.rect.y1) / 2.0) - img_cy),
    )

    collected: list[str] = []
    total_len = 0
    for block in ordered_blocks:
        piece = block.text
        if not piece:
            continue
        sep = 1 if collected else 0
        if total_len + sep + len(piece) <= max_chars:
            collected.append(piece)
            total_len += sep + len(piece)
        else:
            remaining = max_chars - total_len - sep
            if remaining >= 40:
                collected.append(_compact_inline_text(piece, max_chars=remaining))
            break

    if not collected:
        return _compact_inline_text(full_page_text, max_chars=max_chars)
    return " ".join(collected).strip()


def _format_caption_description(
    caption_text: str | None,
    source_file: str,
    location_label: str,
    fallback_text: str,
) -> str:
    """Format a clean description string carrying both the matched caption and source page/slide label."""
    if caption_text:
        clean_cap = _compact_inline_text(caption_text, max_chars=260)
        return f"{clean_cap} ({source_file}, {location_label})"
    return _fallback_caption(source_file, location_label, fallback_text)


def _has_bitmap_above_caption(
    cap_rect: pymupdf.Rect, bitmap_rects: list[pymupdf.Rect]
) -> bool:
    """Return True if a bitmap image sits immediately above `cap_rect`."""
    for rect in bitmap_rects:
        if rect.y1 <= cap_rect.y0 + 18.0 and (cap_rect.y0 - rect.y1) <= 130.0:
            if _horizontal_overlap_or_near(rect, cap_rect, margin=140.0):
                return True
    return False


def _extract_vector_diagrams_from_page(
    *,
    page: pymupdf.Page,
    page_idx: int,
    source_file: str,
    safe_stem: str,
    location_label: str,
    text_blocks: list[_TextBlock],
    page_text: str,
    bitmap_rects: list[pymupdf.Rect],
    workspace: WorkspacePaths,
    min_width: int,
    min_height: int,
    seen_hashes: set[str],
) -> list[AssetItem]:
    """Detect figure captions lacking bitmap images above them and crop vector diagrams (`> 15` drawings) at 250 DPI."""
    caption_blocks = [blk for blk in text_blocks if _VECTOR_CAPTION_RE.match(blk.text)]
    if not caption_blocks:
        return []

    drawings = page.get_drawings()
    if not drawings:
        return []

    page_rect = page.rect
    page_area = max(1.0, page_rect.width * page_rect.height)

    vector_assets: list[AssetItem] = []
    vec_counter = 0

    for cap_block in caption_blocks:
        cap_rect = cap_block.rect
        if _has_bitmap_above_caption(cap_rect, bitmap_rects):
            continue

        band_top = max(page_rect.y0, cap_rect.y0 - VECTOR_MAX_BAND_HEIGHT_PT)
        band_bottom = max(band_top, cap_rect.y0 - 2.0)
        if band_bottom - band_top < 30.0:
            continue

        search_band = pymupdf.Rect(
            page_rect.x0,
            band_top,
            page_rect.x1,
            band_bottom + 4.0,
        )

        matched_drawings: list[tuple[pymupdf.Rect, int]] = []
        for drawing in drawings:
            d_rect = drawing.get("rect")
            if d_rect is None:
                continue
            rect_obj = pymupdf.Rect(d_rect)
            if (
                rect_obj.is_infinite
                or rect_obj.x1 < rect_obj.x0
                or rect_obj.y1 < rect_obj.y0
            ):
                continue
            # Horizontal and vertical vector lines have zero height or zero width in PyMuPDF,
            # which makes `Rect.is_empty` return True. Inflate 1D strokes slightly so arrows,
            # connectors, and axes are counted and included in the cropped bounding box.
            if rect_obj.width <= 0.0 and rect_obj.height <= 0.0:
                continue
            if rect_obj.width == 0.0:
                rect_obj = pymupdf.Rect(
                    rect_obj.x0 - 0.5, rect_obj.y0, rect_obj.x1 + 0.5, rect_obj.y1
                )
            if rect_obj.height == 0.0:
                rect_obj = pymupdf.Rect(
                    rect_obj.x0, rect_obj.y0 - 0.5, rect_obj.x1, rect_obj.y1 + 0.5
                )
            # Ignore full-page background / outer page frame rectangles.
            if (rect_obj.width * rect_obj.height) > (0.85 * page_area):
                continue
            if not rect_obj.intersects(search_band):
                continue
            # Ensure drawing is predominantly above the caption.
            if rect_obj.y0 >= cap_rect.y0 + 4.0:
                continue
            item_count = max(1, len(drawing.get("items") or ()))
            matched_drawings.append((rect_obj, item_count))

        drawing_object_count = max(
            len(matched_drawings),
            sum(count for _, count in matched_drawings),
        )
        if drawing_object_count <= VECTOR_MIN_DRAWING_COUNT:
            continue

        # Compute bounding box of vector objects inside the band above the caption.
        union_rect = pymupdf.Rect(matched_drawings[0][0])
        for d_rect, _ in matched_drawings[1:]:
            union_rect |= d_rect

        # Include any text labels situated inside/immediately next to the diagram bounding box.
        expanded_for_labels = pymupdf.Rect(
            max(page_rect.x0, union_rect.x0 - 10.0),
            max(band_top, union_rect.y0 - 10.0),
            min(page_rect.x1, union_rect.x1 + 10.0),
            min(band_bottom, union_rect.y1 + 10.0),
        )
        for blk in text_blocks:
            if blk is cap_block:
                continue
            if blk.rect.y1 <= cap_rect.y0 - 2.0 and blk.rect.intersects(
                expanded_for_labels
            ):
                union_rect |= blk.rect

        # Pad the vector bounding box and clamp to a reasonable diagram height (120pt-320pt when available).
        pad = 12.0
        clip_x0 = max(page_rect.x0, union_rect.x0 - pad)
        clip_y0 = max(band_top, union_rect.y0 - pad)
        clip_x1 = min(page_rect.x1, union_rect.x1 + pad)
        clip_y1 = min(band_bottom, union_rect.y1 + pad)

        if (clip_y1 - clip_y0) < VECTOR_MIN_BAND_HEIGHT_PT:
            clip_y0 = max(page_rect.y0, clip_y1 - VECTOR_MIN_BAND_HEIGHT_PT)

        clip_rect = pymupdf.Rect(clip_x0, clip_y0, clip_x1, clip_y1)
        if clip_rect.width <= 10.0 or clip_rect.height <= 10.0:
            continue

        pix = page.get_pixmap(clip=clip_rect, dpi=VECTOR_RENDER_DPI)
        raw_png = pix.tobytes("png")
        vec_counter += 1
        stem_prefix = f"{safe_stem}_p{page_idx:03d}_vec{vec_counter:02d}"
        saved = _save_image_if_eligible(
            raw_bytes=raw_png,
            output_dir=workspace.assets_extracted,
            stem_prefix=stem_prefix,
            min_width=min_width,
            min_height=min_height,
            seen_hashes=seen_hashes,
        )
        if saved is None:
            continue

        saved_path, width, height = saved
        description = _format_caption_description(
            cap_block.text, source_file, location_label, page_text
        )
        page_context = _build_page_context_for_rect(clip_rect, text_blocks, page_text)
        vector_assets.append(
            AssetItem(
                filename=saved_path.name,
                source_file=source_file,
                location_label=location_label,
                description=description,
                page_context=page_context,
                category="extracted",
                relative_path=f"assets/extracted/{saved_path.name}",
                width=width,
                height=height,
            )
        )

    return vector_assets


def _iter_pptx_shapes(shapes: Iterable[BaseShape]) -> Iterable[BaseShape]:
    """Recursively yield all shapes in a PPTX slide, including nested group shapes."""
    for shape in shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from _iter_pptx_shapes(shape.shapes)
        else:
            yield shape


def _find_pptx_caption(text_parts: list[str]) -> str | None:
    """Return the first line matching an academic figure/table caption in a PPTX slide, if any."""
    for part in text_parts:
        for line in part.splitlines():
            cleaned = _compact_inline_text(line)
            if cleaned and _ACADEMIC_CAPTION_RE.match(cleaned):
                return cleaned
    return None


def _extract_pdf(
    pdf_path: Path,
    project_id: str,
    workspace: WorkspacePaths,
    min_width: int,
    min_height: int,
    captioner: ImageCaptioner | None,
    seen_hashes: set[str],
) -> tuple[list[tuple[str, str, str, str]], list[AssetItem]]:
    """Extract page-by-page text chunks, filtered bitmap figures with spatial captions, and vector diagrams from a PDF."""
    chunks: list[tuple[str, str, str, str]] = []
    assets: list[AssetItem] = []
    source_file = pdf_path.name
    safe_stem = slugify(pdf_path.stem, max_length=40)

    with pymupdf.open(pdf_path) as doc:
        # Pass 1: Count page frequency for each xref and image byte hash across the entire PDF
        # so repeated logos, watermarks, headers, and footers (>= 2 pages) are filtered out.
        xref_page_counts: dict[int, set[int]] = defaultdict(set)
        hash_page_counts: dict[str, set[int]] = defaultdict(set)
        extracted_cache: dict[int, tuple[bytes, str]] = {}

        for page_idx, page in enumerate(doc, start=1):
            for img_info in page.get_images(full=True):
                xref = int(img_info[0])
                xref_page_counts[xref].add(page_idx)
                cached = extracted_cache.get(xref)
                if cached is None:
                    extracted = doc.extract_image(xref)
                    raw_img = extracted.get("image") if extracted else None
                    if not raw_img:
                        continue
                    img_hash = hashlib.sha256(raw_img).hexdigest()
                    cached = (raw_img, img_hash)
                    extracted_cache[xref] = cached
                hash_page_counts[cached[1]].add(page_idx)

        repeated_xrefs = {
            xref for xref, pages in xref_page_counts.items() if len(pages) >= 2
        }
        repeated_hashes = {
            img_hash for img_hash, pages in hash_page_counts.items() if len(pages) >= 2
        }

        seen_xrefs: set[int] = set()

        # Pass 2: Extract text, valid bitmap images with spatial captions, and vector diagrams.
        for page_idx, page in enumerate(doc, start=1):
            location_label = f"Page {page_idx}"
            page_text = _normalize_whitespace(page.get_text("text"))
            if page_text:
                chunks.append((project_id, source_file, location_label, page_text))

            text_blocks = _extract_page_text_blocks(page)
            image_list = page.get_images(full=True)
            bitmap_rects: list[pymupdf.Rect] = []
            img_counter = 0

            for img_info in image_list:
                xref = int(img_info[0])
                # Record placement rects of non-repeated images so vector detection knows bitmap positions.
                rects = page.get_image_rects(xref)
                primary_rect: pymupdf.Rect | None = next(
                    (r for r in rects if not r.is_empty and not r.is_infinite),
                    None,
                )

                if xref in repeated_xrefs:
                    continue
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)

                cached = extracted_cache.get(xref)
                if cached is None:
                    continue
                raw_bytes, img_hash = cached
                if img_hash in repeated_hashes:
                    continue

                img_counter += 1
                stem_prefix = f"{safe_stem}_p{page_idx:03d}_img{img_counter:02d}"
                saved = _save_image_if_eligible(
                    raw_bytes=raw_bytes,
                    output_dir=workspace.assets_extracted,
                    stem_prefix=stem_prefix,
                    min_width=min_width,
                    min_height=min_height,
                    seen_hashes=seen_hashes,
                )
                if saved is None:
                    continue

                if primary_rect is not None:
                    bitmap_rects.append(primary_rect)

                saved_path, width, height = saved
                page_context = _build_page_context_for_rect(
                    primary_rect, text_blocks, page_text
                )
                if captioner is not None:
                    description = captioner(
                        saved_path, source_file, location_label, page_context
                    )
                else:
                    matched_caption = _find_spatial_caption(primary_rect, text_blocks)
                    description = _format_caption_description(
                        matched_caption, source_file, location_label, page_context
                    )

                assets.append(
                    AssetItem(
                        filename=saved_path.name,
                        source_file=source_file,
                        location_label=location_label,
                        description=description,
                        page_context=page_context,
                        category="extracted",
                        relative_path=f"assets/extracted/{saved_path.name}",
                        width=width,
                        height=height,
                    )
                )

            # Detect and crop vector-drawn diagrams associated with Figure/Hình captions.
            vector_assets = _extract_vector_diagrams_from_page(
                page=page,
                page_idx=page_idx,
                source_file=source_file,
                safe_stem=safe_stem,
                location_label=location_label,
                text_blocks=text_blocks,
                page_text=page_text,
                bitmap_rects=bitmap_rects,
                workspace=workspace,
                min_width=min_width,
                min_height=min_height,
                seen_hashes=seen_hashes,
            )
            assets.extend(vector_assets)

    return chunks, assets


def _extract_pptx(
    pptx_path: Path,
    project_id: str,
    workspace: WorkspacePaths,
    min_width: int,
    min_height: int,
    captioner: ImageCaptioner | None,
    seen_hashes: set[str],
) -> tuple[list[tuple[str, str, str, str]], list[AssetItem]]:
    """Extract slide text, tables, speaker notes, and embedded images from a PPTX deck (0 LLM calls)."""
    chunks: list[tuple[str, str, str, str]] = []
    assets: list[AssetItem] = []
    source_file = pptx_path.name
    safe_stem = slugify(pptx_path.stem, max_length=40)

    presentation = Presentation(str(pptx_path))

    # Count image hashes across slides to filter repeated slide master / footer logos.
    slide_blobs: list[tuple[int, str, list[str], list[bytes]]] = []
    hash_slide_counts: dict[str, set[int]] = defaultdict(set)

    for slide_idx, slide in enumerate(presentation.slides, start=1):
        location_label = f"Slide {slide_idx}"
        text_parts: list[str] = []
        image_blobs: list[bytes] = []

        for shape in _iter_pptx_shapes(slide.shapes):
            if shape.has_text_frame:
                shape_text = _normalize_whitespace(shape.text_frame.text)
                if shape_text:
                    text_parts.append(shape_text)

            if shape.has_table:
                row_lines: list[str] = []
                for row in shape.table.rows:
                    cells = [_normalize_whitespace(cell.text) for cell in row.cells]
                    if any(cells):
                        row_lines.append(" | ".join(cells))
                if row_lines:
                    text_parts.append("\n".join(row_lines))

            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                try:
                    blob = shape.image.blob
                    image_blobs.append(blob)
                    hash_slide_counts[hashlib.sha256(blob).hexdigest()].add(slide_idx)
                except Exception as exc:
                    logger.warning(
                        "Could not read picture blob on %s %s: %s",
                        source_file,
                        location_label,
                        exc,
                    )

        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            notes_text = _normalize_whitespace(slide.notes_slide.notes_text_frame.text)
            if notes_text:
                text_parts.append(f"[Speaker Notes]\n{notes_text}")

        slide_blobs.append((slide_idx, location_label, text_parts, image_blobs))

    repeated_hashes = {
        img_hash for img_hash, slides in hash_slide_counts.items() if len(slides) >= 2
    }

    for slide_idx, location_label, text_parts, image_blobs in slide_blobs:
        combined_text = _normalize_whitespace("\n\n".join(text_parts))
        if combined_text:
            chunks.append((project_id, source_file, location_label, combined_text))

        page_context = _compact_inline_text(
            combined_text, max_chars=PAGE_CONTEXT_MAX_CHARS
        )
        matched_caption = _find_pptx_caption(text_parts)

        img_counter = 0
        for raw_bytes in image_blobs:
            if hashlib.sha256(raw_bytes).hexdigest() in repeated_hashes:
                continue
            img_counter += 1
            stem_prefix = f"{safe_stem}_s{slide_idx:03d}_img{img_counter:02d}"
            saved = _save_image_if_eligible(
                raw_bytes=raw_bytes,
                output_dir=workspace.assets_extracted,
                stem_prefix=stem_prefix,
                min_width=min_width,
                min_height=min_height,
                seen_hashes=seen_hashes,
            )
            if saved is None:
                continue

            saved_path, width, height = saved
            if captioner is not None:
                description = captioner(
                    saved_path, source_file, location_label, page_context
                )
            else:
                description = _format_caption_description(
                    matched_caption, source_file, location_label, page_context
                )
            assets.append(
                AssetItem(
                    filename=saved_path.name,
                    source_file=source_file,
                    location_label=location_label,
                    description=description,
                    page_context=page_context,
                    category="extracted",
                    relative_path=f"assets/extracted/{saved_path.name}",
                    width=width,
                    height=height,
                )
            )

    return chunks, assets


def _extract_text_document(
    text_path: Path,
    project_id: str,
    max_chunk_chars: int = 2000,
) -> list[tuple[str, str, str, str]]:
    """Extract UTF-8 chunks from Markdown or plain-text source files."""
    raw = text_path.read_text(encoding="utf-8", errors="replace")
    normalized = _normalize_whitespace(raw)
    if not normalized:
        return []

    paragraphs = [p.strip() for p in normalized.split("\n\n") if p.strip()]
    chunks: list[tuple[str, str, str, str]] = []
    buffer: list[str] = []
    buffer_len = 0
    chunk_idx = 1

    for para in paragraphs:
        if buffer and buffer_len + len(para) + 2 > max_chunk_chars:
            chunks.append(
                (
                    project_id,
                    text_path.name,
                    f"Section {chunk_idx}",
                    "\n\n".join(buffer),
                )
            )
            chunk_idx += 1
            buffer = [para]
            buffer_len = len(para)
        else:
            buffer.append(para)
            buffer_len += len(para) + 2

    if buffer:
        chunks.append(
            (project_id, text_path.name, f"Section {chunk_idx}", "\n\n".join(buffer))
        )

    return chunks



_TIME_COL_NAME_RE = re.compile(
    r"(?:^|[\s_\-/])(?:year|nam|năm|quarter|quy|quý|month|thang|tháng|date|ngay|ngày|period|ky|kỳ|time|thoi\s*gian|thời\s*gian)(?:$|[\s_\-/\d])",
    flags=re.IGNORECASE,
)
_TIME_VAL_RE = re.compile(
    r"^(?:(?:19|20)\d{2}(?:[-/]\d{1,2}(?:[-/]\d{1,2})?)?|Q[1-4][\s\-/]?(?:19|20)\d{2}|(?:19|20)\d{2}[\s\-/]?Q[1-4]|Quý\s*[1-4](?:\s*/?\s*(?:19|20)\d{2})?|T\d{1,2}/(?:19|20)\d{2})$",
    flags=re.IGNORECASE,
)
_NUMERIC_CLEAN_RE = re.compile(r"[\s,$€£₫%]")


def _safe_float(val: Any) -> float | None:
    """Convert cell value to finite float, tolerating commas, currency symbols, and percent signs."""
    if val is None:
        return None
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    raw = str(val).strip()
    if not raw or raw.lower() in {"nan", "none", "null", "n/a", "-", "--"}:
        return None
    cleaned = _NUMERIC_CLEAN_RE.sub("", raw)
    # Handle European/Vietnamese decimal commas like "12,5" when no dot exists
    if "," in cleaned and "." not in cleaned and cleaned.count(",") == 1:
        parts = cleaned.split(",")
        if len(parts[1]) <= 2:
            cleaned = f"{parts[0]}.{parts[1]}"
    try:
        f = float(cleaned)
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def _format_compact_number(val: Any) -> str:
    """Format numeric values cleanly for Markdown tables and FTS5 summaries."""
    if val is None:
        return ""
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, int):
        return f"{val:,}"
    if isinstance(val, float):
        if not math.isfinite(val):
            return ""
        if abs(val - round(val)) < 1e-9:
            return f"{int(round(val)):,}"
        return f"{val:,.2f}"
    return " ".join(str(val).split()).strip()


def _detect_time_column(df: Any, columns: list[str]) -> str | None:
    """Detect the primary time/period column (Year, Quarter, Month, Date) if present."""
    for col in columns:
        if _TIME_COL_NAME_RE.search(col):
            return col
    for col in columns[:3]:
        series = df[col].dropna().astype(str).str.strip()
        if len(series) < 2:
            continue
        matches = sum(1 for v in series.head(20) if _TIME_VAL_RE.match(v))
        if matches >= max(2, int(len(series.head(20)) * 0.7)):
            return col
    return None


def _build_markdown_table_preview(
    columns: list[str],
    records: list[dict[str, Any]],
    max_rows: int = 15,
) -> str:
    """Render a compact standard Markdown pipe table for prompts and summaries."""
    if not columns or not records:
        return ""
    shown_cols = columns[:10]
    header = "| " + " | ".join(c.replace("|", "/") for c in shown_cols) + " |"
    sep = "| " + " | ".join("---" for _ in shown_cols) + " |"
    lines = [header, sep]
    for row in records[:max_rows]:
        cells = [
            _format_compact_number(row.get(col, "")).replace("|", "/")
            for col in shown_cols
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _summarize_dataframe(
    *,
    df: Any,
    source_file: str,
    sheet_name: str,
    project_id: str,
    location_label: str,
) -> tuple[list[tuple[str, str, str, str]], dict[str, Any] | None]:
    """Compute column statistics, growth rates, compact records, and FTS5 chunks for one sheet/table."""
    import pandas as pd

    cleaned_df = df.dropna(how="all").dropna(axis=1, how="all").copy()
    if cleaned_df.empty:
        return [], None

    columns = [
        str(c).strip() or f"Column_{idx + 1}"
        for idx, c in enumerate(cleaned_df.columns)
    ]
    cleaned_df.columns = columns
    row_count = int(len(cleaned_df))

    time_col = _detect_time_column(cleaned_df, columns)
    numeric_stats: dict[str, dict[str, Any]] = {}
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []

    for col in columns:
        raw_vals = list(cleaned_df[col].tolist())
        parsed_nums = [_safe_float(v) for v in raw_vals]
        valid_nums = [v for v in parsed_nums if v is not None]
        is_time_year = col == time_col and all(
            v is not None and 1800 <= v <= 2200 and abs(v - round(v)) < 1e-6
            for v in valid_nums
        )
        if (
            not is_time_year
            and len(valid_nums) >= max(1, int(len(raw_vals) * 0.6))
        ):
            numeric_cols.append(col)
            col_sum = round(sum(valid_nums), 4)
            col_mean = round(col_sum / len(valid_nums), 4)
            col_min = round(min(valid_nums), 4)
            col_max = round(max(valid_nums), 4)
            stat: dict[str, Any] = {
                "count": len(valid_nums),
                "sum": col_sum,
                "mean": col_mean,
                "min": col_min,
                "max": col_max,
            }
            if time_col is not None and len(valid_nums) >= 2:
                first_v = valid_nums[0]
                last_v = valid_nums[-1]
                prev_v = valid_nums[-2]
                stat["first_value"] = round(first_v, 4)
                stat["last_value"] = round(last_v, 4)
                if abs(first_v) > 1e-12:
                    stat["growth_rate_pct"] = round(
                        ((last_v - first_v) / abs(first_v)) * 100.0, 2
                    )
                if abs(prev_v) > 1e-12:
                    stat["latest_period_growth_pct"] = round(
                        ((last_v - prev_v) / abs(prev_v)) * 100.0, 2
                    )
                periods = len(valid_nums) - 1
                if periods >= 2 and first_v > 0 and last_v > 0:
                    stat["cagr_pct"] = round(
                        (((last_v / first_v) ** (1.0 / periods)) - 1.0) * 100.0, 2
                    )
            numeric_stats[col] = stat
        else:
            categorical_cols.append(col)

    label_col = time_col or (categorical_cols[0] if categorical_cols else columns[0])

    # Serialize up to 60 compact rows for downstream charting & table rendering
    records: list[dict[str, Any]] = []
    for _, row in cleaned_df.head(60).iterrows():
        rec: dict[str, Any] = {}
        for col in columns:
            val = row[col]
            if pd.isna(val):
                rec[col] = None
            elif col in numeric_stats:
                parsed = _safe_float(val)
                rec[col] = round(parsed, 4) if parsed is not None else str(val).strip()
            else:
                if isinstance(val, float) and abs(val - round(val)) < 1e-9:
                    rec[col] = str(int(round(val)))
                else:
                    rec[col] = str(val).strip()
        records.append(rec)

    md_preview = _build_markdown_table_preview(columns, records, max_rows=15)

    summary_entry: dict[str, Any] = {
        "source_file": source_file,
        "sheet_name": sheet_name,
        "location_label": location_label,
        "row_count": row_count,
        "columns": columns,
        "time_column": time_col,
        "label_column": label_col,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "numeric_stats": numeric_stats,
        "markdown_preview": md_preview,
        "records": records,
    }

    # Build FTS5 chunks: 1 rich statistical overview chunk + batched row-level data chunks
    chunks: list[tuple[str, str, str, str]] = []
    stat_lines: list[str] = [
        f"Tabular dataset from {source_file} ({location_label}, sheet '{sheet_name}'): "
        f"{row_count} rows, columns: {', '.join(columns)}."
    ]
    if time_col:
        first_t = records[0].get(time_col) if records else ""
        last_t = records[-1].get(time_col) if records else ""
        stat_lines.append(f"Time dimension column: {time_col} (from {first_t} to {last_t}).")
    for col, st in numeric_stats.items():
        parts = [
            f"sum={_format_compact_number(st['sum'])}",
            f"mean={_format_compact_number(st['mean'])}",
            f"min={_format_compact_number(st['min'])}",
            f"max={_format_compact_number(st['max'])}",
        ]
        if "growth_rate_pct" in st:
            parts.append(f"growth_rate={st['growth_rate_pct']:+.2f}%")
        if "cagr_pct" in st:
            parts.append(f"CAGR={st['cagr_pct']:+.2f}%")
        stat_lines.append(f"- {col}: {', '.join(parts)}.")

    chunks.append(
        (
            project_id,
            source_file,
            location_label,
            "\n".join(stat_lines),
        )
    )

    batch_size = 15
    for start_idx in range(0, len(records), batch_size):
        batch = records[start_idx : start_idx + batch_size]
        row_lines = [
            f"Exact data rows ({start_idx + 1}-{start_idx + len(batch)}) from {source_file} ({location_label}):"
        ]
        for row in batch:
            kv = ", ".join(
                f"{col}={_format_compact_number(row.get(col))}"
                for col in columns
                if row.get(col) is not None and str(row.get(col)).strip() != ""
            )
            if kv:
                row_lines.append(f"- {kv}")
        chunks.append(
            (
                project_id,
                source_file,
                location_label,
                "\n".join(row_lines),
            )
        )

    return chunks, summary_entry


def _extract_tabular_file(
    file_path: Path,
    project_id: str,
) -> tuple[list[tuple[str, str, str, str]], list[dict[str, Any]], list[str]]:
    """Parse an `.xlsx` workbook (all sheets) or `.csv` file into FTS5 chunks and structured summaries."""
    import pandas as pd

    chunks: list[tuple[str, str, str, str]] = []
    summaries: list[dict[str, Any]] = []
    warnings: list[str] = []
    suffix = file_path.suffix.lower()

    try:
        if suffix == ".xlsx":
            sheets_dict = pd.read_excel(file_path, sheet_name=None, engine="openpyxl")
            for sheet_idx, (sheet_name, df) in enumerate(sheets_dict.items(), start=1):
                clean_sheet = str(sheet_name).strip() or f"Sheet{sheet_idx}"
                loc_label = f"Sheet '{clean_sheet}'"
                s_chunks, s_summary = _summarize_dataframe(
                    df=df,
                    source_file=file_path.name,
                    sheet_name=clean_sheet,
                    project_id=project_id,
                    location_label=loc_label,
                )
                chunks.extend(s_chunks)
                if s_summary is not None:
                    summaries.append(s_summary)
        elif suffix == ".csv":
            df = None
            last_exc: Exception | None = None
            for enc in ("utf-8-sig", "utf-8", "cp1258", "latin1"):
                try:
                    df = pd.read_csv(file_path, encoding=enc, sep=None, engine="python")
                    break
                except Exception as exc:
                    last_exc = exc
            if df is None:
                warnings.append(
                    f"Failed reading CSV file '{file_path.name}': {last_exc}"
                )
                return chunks, summaries, warnings

            s_chunks, s_summary = _summarize_dataframe(
                df=df,
                source_file=file_path.name,
                sheet_name=file_path.stem,
                project_id=project_id,
                location_label="Table 1",
            )
            chunks.extend(s_chunks)
            if s_summary is not None:
                summaries.append(s_summary)
    except Exception as exc:
        logger.warning("Failed parsing tabular file %s: %s", file_path.name, exc)
        warnings.append(f"Failed parsing tabular file '{file_path.name}': {exc}")

    return chunks, summaries, warnings


def load_tabular_summaries(workspace: WorkspacePaths) -> list[dict[str, Any]]:
    """Load persisted spreadsheet summaries from `state/tabular_summaries.json`."""
    if not workspace.tabular_summaries_json.is_file():
        return []
    try:
        raw = json.loads(workspace.tabular_summaries_json.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(raw, dict) and isinstance(raw.get("tables"), list):
        return [item for item in raw["tables"] if isinstance(item, dict)]
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    return []


# ---------------------------------------------------------------------------
# Stage 1 Coordinate-Accurate Financial/Macro PDF Table Extraction (pdfplumber)
# ---------------------------------------------------------------------------


def _clean_pdf_table_cell(value: Any) -> str:
    if value is None:
        return ""
    cleaned = " ".join(str(value).replace("\r", " ").replace("\n", " ").split()).strip()
    return cleaned.replace("|", r"\|")


def _render_rows_as_markdown_table(rows: list[list[Any]]) -> tuple[str, int, int]:
    """Convert raw pdfplumber table rows into a clean Markdown pipe table."""
    cleaned_rows: list[list[str]] = []
    for raw_row in rows:
        if not raw_row:
            continue
        cells = [_clean_pdf_table_cell(c) for c in raw_row]
        if any(cells):
            cleaned_rows.append(cells)

    if len(cleaned_rows) < 2:
        return "", 0, 0

    max_cols = max(len(r) for r in cleaned_rows)
    if max_cols < 2:
        return "", 0, 0

    normalized = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]

    # Drop completely empty columns
    keep_cols = [
        col_idx
        for col_idx in range(max_cols)
        if any(row[col_idx].strip() for row in normalized)
    ]
    if len(keep_cols) < 2:
        return "", 0, 0

    pruned = [[row[c] for c in keep_cols] for row in normalized]
    header = [cell or f"Cột {idx + 1}" for idx, cell in enumerate(pruned[0])]
    body = pruned[1:]
    if not body:
        return "", 0, 0

    sep = ["---"] * len(header)
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in body:
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines), len(body), len(header)


def _extract_pdf_tables_with_pdfplumber(
    pdf_path: Path,
    *,
    cite_key: str,
    project_id: str,
) -> tuple[list[dict[str, Any]], list[tuple[str, str, str, str]], list[str]]:
    """Extract coordinate-anchored tables from financial/macro PDFs via pdfplumber.

    Each extracted table is converted into a clean Markdown table, tagged with
    `[CiteKey, Bảng X, tr. Y]`, returned as a structured JSON record for
    `state/extracted_tables.json`, and indexed as an FTS5 chunk.
    """
    records: list[dict[str, Any]] = []
    chunks: list[tuple[str, str, str, str]] = []
    warnings: list[str] = []

    try:
        import pdfplumber  # type: ignore[import-untyped]
    except Exception as exc:
        warnings.append(
            f"pdfplumber is unavailable for coordinate table extraction on '{pdf_path.name}': {exc}"
        )
        return records, chunks, warnings

    safe_cite_key = (cite_key or "").strip() or _ascii_alnum_token(pdf_path.stem) or "Source"
    table_counter = 0

    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            for page_idx, page in enumerate(pdf.pages, start=1):
                found_tables = []
                try:
                    found_tables = page.find_tables() or []
                except Exception:
                    found_tables = []

                extracted_items: list[tuple[list[list[Any]], list[float] | None]] = []
                if found_tables:
                    for tbl in found_tables:
                        try:
                            raw_rows = tbl.extract() or []
                        except Exception:
                            raw_rows = []
                        raw_bbox = getattr(tbl, "bbox", None)
                        bbox_coords = (
                            [round(float(v), 2) for v in raw_bbox]
                            if raw_bbox and len(raw_bbox) == 4
                            else None
                        )
                        if raw_rows:
                            extracted_items.append((raw_rows, bbox_coords))
                else:
                    try:
                        fallback_tables = page.extract_tables() or []
                    except Exception:
                        fallback_tables = []
                    for raw_rows in fallback_tables:
                        if raw_rows:
                            extracted_items.append((raw_rows, None))

                for raw_rows, bbox_coords in extracted_items:
                    md_table, row_count, col_count = _render_rows_as_markdown_table(raw_rows)
                    if not md_table:
                        continue
                    table_counter += 1
                    source_label = f"[{safe_cite_key}, Bảng {table_counter}, tr. {page_idx}]"
                    location_label = f"Bảng {table_counter}, tr. {page_idx}"
                    record: dict[str, Any] = {
                        "source_file": pdf_path.name,
                        "cite_key": safe_cite_key,
                        "table_index": table_counter,
                        "page_number": page_idx,
                        "bbox": bbox_coords,
                        "source_label": source_label,
                        "location_label": location_label,
                        "row_count": row_count,
                        "col_count": col_count,
                        "markdown_table": md_table,
                    }
                    records.append(record)

                    bbox_note = f", bbox={bbox_coords}" if bbox_coords else ""
                    chunk_text = (
                        f"{source_label} (Nguồn PDF: {pdf_path.name}{bbox_note})\n"
                        f"{md_table}"
                    )
                    chunks.append((project_id, pdf_path.name, location_label, chunk_text))
    except Exception as exc:
        logger.warning(
            "pdfplumber table extraction failed for %s: %s", pdf_path.name, exc
        )
        warnings.append(
            f"pdfplumber table extraction warning for '{pdf_path.name}': {exc}"
        )

    return records, chunks, warnings


def load_extracted_tables(workspace: WorkspacePaths) -> list[dict[str, Any]]:
    """Load persisted coordinate-anchored PDF tables from `state/extracted_tables.json`."""
    if not workspace.extracted_tables_json.is_file():
        return []
    try:
        raw = json.loads(workspace.extracted_tables_json.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(raw, dict) and isinstance(raw.get("tables"), list):
        return [item for item in raw["tables"] if isinstance(item, dict)]
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    return []


def format_extracted_tables_for_prompt(
    tables: list[dict[str, Any]],
    *,
    max_tables: int = 10,
    max_chars: int = 6500,
) -> str:
    """Render `extracted_tables.json` into a compact verified prompt block for Writer/Critic."""
    if not tables:
        return "(Không có bảng số liệu PDF bóc tách bằng tọa độ trong project này.)"

    blocks: list[str] = []
    total_chars = 0
    for idx, tbl in enumerate(tables[:max_tables], start=1):
        label = str(tbl.get("source_label") or f"[Bảng {idx}]")
        src_file = str(tbl.get("source_file") or "")
        bbox = tbl.get("bbox")
        md_table = str(tbl.get("markdown_table") or "").strip()
        if not md_table:
            continue
        bbox_str = f" | bbox={bbox}" if bbox else ""
        block = f"### {label} ({src_file}{bbox_str})\n{md_table}"
        if total_chars + len(block) > max_chars and blocks:
            blocks.append(f"... ({len(tables) - len(blocks)} bảng bổ sung khác trong state/extracted_tables.json)")
            break
        blocks.append(block)
        total_chars += len(block) + 2

    return "\n\n".join(blocks) if blocks else "(Không có bảng số liệu PDF hợp lệ.)"




# ---------------------------------------------------------------------------
# Local Source Bibliographic Metadata Extraction & BibTeX Synchronization
# ---------------------------------------------------------------------------

_PDF_YEAR_RE = re.compile(r"(?:D:|\b)(19[5-9]\d|20[0-3]\d)\b")
_BOGUS_TITLE_RE = re.compile(
    r"^(?:untitled|microsoft\s+word|powerpoint|presentation\d*|document\d*|slide\s*\d*|book\d*|sheet\d*)$",
    flags=re.IGNORECASE,
)
_BOGUS_AUTHOR_RE = re.compile(
    r"^(?:user|admin|administrator|owner|hp|dell|lenovo|asus|acer|macbook|pc|windows|unknown|author|default)$",
    flags=re.IGNORECASE,
)
_VALID_SOURCE_TYPES = {"book", "article", "report", "inbook", "inproceedings", "misc"}


def _ascii_alnum_token(value: str) -> str:
    """Fold Unicode/Vietnamese text into clean ASCII PascalCase identifier tokens."""
    folded = value.replace("Đ", "D").replace("đ", "d")
    normalized = unicodedata.normalize("NFKD", folded)
    ascii_only = "".join(ch for ch in normalized if ord(ch) < 128)
    parts = re.findall(r"[A-Za-z0-9]+", ascii_only)
    return "".join(part.capitalize() for part in parts if part)


def _clean_bib_field(value: str | None) -> str:
    if not value:
        return ""
    return " ".join(str(value).split()).strip()


def _extract_primary_surname(authors: str) -> str:
    """Extract a concise ASCII surname/organization token from an author string."""
    cleaned = _clean_bib_field(authors)
    if not cleaned:
        return ""
    first_author = re.split(r"\s+and\s+|;|\s*&\s*", cleaned, maxsplit=1)[0].strip()
    if "," in first_author:
        surname_part = first_author.split(",", 1)[0].strip()
    else:
        tokens = [t for t in re.split(r"\s+", first_author) if t]
        if not tokens:
            return ""
        inst_keywords = {
            "bank", "fund", "ministry", "department", "organization", "institute",
            "university", "association", "committee", "bureau", "agency", "group",
            "bộ", "tổng", "cục", "viện", "ngân", "hàng", "nhà", "xuất", "bản",
            "đại", "học", "trung", "tâm", "ủy", "ban",
        }
        if any(tok.lower().strip(".,:") in inst_keywords for tok in tokens) or (
            len(tokens) == 1 and tokens[0].isupper()
        ):
            surname_part = " ".join(tokens[:2])
        else:
            vi_surnames = {
                "nguyễn", "trần", "lê", "phạm", "hoàng", "huỳnh", "phan", "vũ",
                "võ", "đặng", "bùi", "đỗ", "hồ", "ngô", "dương", "lý", "đinh",
                "đoàn", "trương", "lâm", "vương", "mai", "tô", "châu", "tạ",
                "nguyen", "tran", "le", "pham", "hoang", "huynh", "phan", "vu",
                "vo", "dang", "bui", "do", "ho", "ngo", "duong", "ly",
            }
            if len(tokens) >= 2 and tokens[0].lower() in vi_surnames:
                surname_part = tokens[0]
            else:
                surname_part = tokens[-1]
    return _ascii_alnum_token(surname_part)


def generate_source_cite_key(
    *,
    authors: str,
    year: str,
    title: str,
    filename: str,
    existing_keys: set[str] | None = None,
) -> str:
    """Build a clean, deterministic BibTeX cite key such as `Mankiw2021` or `WorldBank2024`."""
    used = {k.strip() for k in (existing_keys or set()) if k and k.strip()}
    author_token = _extract_primary_surname(authors)
    year_match = re.search(r"(19\d{2}|20\d{2})", str(year or ""))
    year_token = year_match.group(1) if year_match else ""

    if not author_token:
        stem_source = title or Path(filename).stem
        words = [w for w in re.findall(r"[\w]+", stem_source) if len(w) >= 2]
        author_token = "".join(_ascii_alnum_token(w) for w in words[:2]) or "Source"

    author_token = author_token[:24]
    if not author_token[0].isalpha():
        author_token = f"Src{author_token}"

    base_key = f"{author_token}{year_token}" if year_token else author_token
    if base_key not in used:
        return base_key

    for suffix_ch in "abcdefghijklmnopqrstuvwxyz":
        candidate = f"{base_key}{suffix_ch}"
        if candidate not in used:
            return candidate
    idx = 2
    while f"{base_key}_{idx}" in used:
        idx += 1
    return f"{base_key}_{idx}"


def _escape_bib_value(value: str) -> str:
    cleaned = _clean_bib_field(value)
    cleaned = cleaned.replace("\\", "\\textbackslash{}")
    cleaned = cleaned.replace("{", "\\{").replace("}", "\\}")
    cleaned = cleaned.replace("%", "\\%").replace("&", "\\&").replace("#", "\\#")
    return cleaned


def format_source_bibtex_entry(meta: SourceMetadata) -> str:
    """Serialize a local `SourceMetadata` record into a standard BibTeX entry."""
    entry_type = (meta.source_type or "misc").strip().lower()
    if entry_type not in _VALID_SOURCE_TYPES:
        entry_type = "misc"
    cite_key = re.sub(r"[^A-Za-z0-9_:-]+", "", (meta.cite_key or "").strip()) or "LocalSource"

    authors = _clean_bib_field(meta.authors) or "Unknown Author"
    title = _clean_bib_field(meta.title) or Path(meta.filename).stem
    year = _clean_bib_field(meta.year)
    pub = _clean_bib_field(meta.publisher_or_journal)

    lines = [f"@{entry_type}{{{cite_key},"]
    lines.append(f"  author = {{{_escape_bib_value(authors)}}},")
    lines.append(f"  title = {{{{{_escape_bib_value(title)}}}}},")
    if year:
        lines.append(f"  year = {{{_escape_bib_value(year)}}},")
    if pub:
        if entry_type == "article":
            lines.append(f"  journal = {{{_escape_bib_value(pub)}}},")
        elif entry_type == "inproceedings":
            lines.append(f"  booktitle = {{{_escape_bib_value(pub)}}},")
        elif entry_type == "misc":
            lines.append(f"  howpublished = {{{_escape_bib_value(pub)}}},")
        else:
            lines.append(f"  publisher = {{{_escape_bib_value(pub)}}},")
    lines.append(f"  note = {{Local source: {_escape_bib_value(meta.filename)}}}")
    lines.append("}")
    return "\n".join(lines)


def load_source_metadata(workspace: WorkspacePaths) -> dict[str, SourceMetadata]:
    """Load persisted bibliographic metadata for uploaded local sources from `state/source_metadata.json`."""
    if not workspace.source_metadata_json.is_file():
        return {}
    try:
        raw = json.loads(workspace.source_metadata_json.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed reading %s: %s", workspace.source_metadata_json, exc)
        return {}

    items_raw: dict[str, Any] = {}
    if isinstance(raw, dict) and isinstance(raw.get("sources"), dict):
        items_raw = raw["sources"]
    elif isinstance(raw, dict):
        items_raw = raw
    elif isinstance(raw, list):
        for entry in raw:
            if isinstance(entry, dict) and entry.get("filename"):
                items_raw[str(entry["filename"])] = entry

    result: dict[str, SourceMetadata] = {}
    for fname, payload in items_raw.items():
        if not isinstance(payload, dict):
            continue
        merged = dict(payload)
        merged.setdefault("filename", fname)
        try:
            meta = SourceMetadata.model_validate(merged)
            result[meta.filename] = meta
        except Exception as exc:
            logger.warning("Skipping invalid source metadata for %s: %s", fname, exc)
    return result


def save_source_metadata(
    workspace: WorkspacePaths,
    metadata_map: dict[str, SourceMetadata],
) -> Path:
    """Persist local source bibliographic metadata to `state/source_metadata.json`."""
    workspace.state.mkdir(parents=True, exist_ok=True)
    payload = {
        "sources": {
            fname: meta.model_dump(mode="json")
            for fname, meta in sorted(metadata_map.items())
        }
    }
    workspace.source_metadata_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return workspace.source_metadata_json


def upsert_source_bibtex(
    workspace: WorkspacePaths,
    meta: SourceMetadata,
    *,
    old_cite_key: str | None = None,
) -> Path:
    """Insert or update the BibTeX entry for a local source in `references.bib`, preserving other entries."""
    from app.services.research import parse_bibtex_entries

    workspace.references_bib.parent.mkdir(parents=True, exist_ok=True)
    existing_text = (
        workspace.references_bib.read_text(encoding="utf-8")
        if workspace.references_bib.is_file()
        else ""
    )
    entries = parse_bibtex_entries(existing_text)
    new_block = format_source_bibtex_entry(meta)

    target_keys = {meta.cite_key}
    if old_cite_key:
        target_keys.add(old_cite_key)
    local_note_marker = f"local source: {meta.filename.lower()}"

    rebuilt_blocks: list[str] = []
    replaced = False
    for entry in entries:
        note_val = str(entry.get("fields", {}).get("note", "")).strip().lower()
        is_same = entry.get("cite_key") in target_keys or (note_val == local_note_marker)
        if is_same:
            if not replaced:
                rebuilt_blocks.append(new_block)
                replaced = True
            continue
        raw_block = str(entry.get("raw", "")).strip()
        if raw_block:
            rebuilt_blocks.append(raw_block)

    if not replaced:
        rebuilt_blocks.append(new_block)

    final_text = "\n\n".join(rebuilt_blocks).strip() + "\n"
    workspace.references_bib.write_text(final_text, encoding="utf-8")
    return workspace.references_bib


def _clean_filename_to_title(filename: str) -> str:
    stem = Path(filename).stem
    stem = re.sub(r"[_-]+", " ", stem)
    stem = re.sub(r"\s+", " ", stem).strip()
    if not stem:
        return filename
    return stem[0].upper() + stem[1:]


def _is_meaningful_title(val: str) -> bool:
    cleaned = _clean_bib_field(val)
    if len(cleaned) < 4:
        return False
    if _BOGUS_TITLE_RE.match(cleaned):
        return False
    if re.fullmatch(
        r"[\w.-]+\.(?:pdf|docx?|pptx?|xlsx?|csv)", cleaned, flags=re.IGNORECASE
    ):
        return False
    return True


def _is_meaningful_author(val: str) -> bool:
    cleaned = _clean_bib_field(val)
    if len(cleaned) < 2:
        return False
    if _BOGUS_AUTHOR_RE.match(cleaned):
        return False
    return True


def _extract_raw_file_bib_hints(file_path: Path) -> dict[str, Any]:
    """Extract bibliographic hints from PDF/PPTX/XLSX/CSV/MD/TXT metadata and initial pages."""
    suffix = file_path.suffix.lower()
    authors = ""
    year = ""
    title = ""
    publisher_or_journal = ""
    source_type = "book" if suffix == ".pdf" else "misc"
    preview_text = ""

    if suffix == ".pdf":
        try:
            with pymupdf.open(file_path) as doc:
                meta = doc.metadata or {}
                raw_author = _clean_bib_field(meta.get("author"))
                raw_title = _clean_bib_field(meta.get("title"))
                raw_subject = _clean_bib_field(meta.get("subject"))
                raw_date = _clean_bib_field(
                    meta.get("creationDate") or meta.get("modDate")
                )

                if _is_meaningful_author(raw_author):
                    authors = raw_author
                if _is_meaningful_title(raw_title):
                    title = raw_title
                if raw_date:
                    ym = _PDF_YEAR_RE.search(raw_date)
                    if ym:
                        year = ym.group(1)

                page_snippets: list[str] = []
                for p_idx in range(min(2, len(doc))):
                    p_text = _normalize_whitespace(doc[p_idx].get_text("text") or "")
                    if p_text:
                        page_snippets.append(f"[Page {p_idx + 1}]\n{p_text[:1800]}")
                preview_text = "\n\n".join(page_snippets)

                if preview_text:
                    if not year:
                        ym_text = re.search(
                            r"(?:©|Copyright|Xuất bản|Năm|Edition|Published|\()\s*(19[5-9]\d|20[0-3]\d)\b",
                            preview_text,
                            flags=re.IGNORECASE,
                        )
                        if not ym_text:
                            ym_text = re.search(
                                r"\b(19[6-9]\d|20[0-3]\d)\b", preview_text[:1200]
                            )
                        if ym_text:
                            year = ym_text.group(1)

                    if not publisher_or_journal:
                        pub_m = re.search(
                            r"(?:Publisher|Published by|Nhà xuất bản|NXB|Journal of|Tạp chí)[:\s]+([^\n]{3,90})",
                            preview_text,
                            flags=re.IGNORECASE,
                        )
                        if pub_m:
                            publisher_or_journal = _clean_bib_field(pub_m.group(1)).strip(".,;")
                        elif raw_subject and len(raw_subject) <= 90:
                            publisher_or_journal = raw_subject

                    if not authors:
                        auth_m = re.search(
                            r"(?:Author(?:s)?|Tác giả|Biên soạn|By)[:\s]+([^\n]{3,90})",
                            preview_text,
                            flags=re.IGNORECASE,
                        )
                        if auth_m and _is_meaningful_author(auth_m.group(1)):
                            authors = _clean_bib_field(auth_m.group(1)).strip(".,;")

                    if not title:
                        for line in preview_text.splitlines():
                            cand = _clean_bib_field(line)
                            if not cand or cand.startswith("[Page "):
                                continue
                            if 8 <= len(cand) <= 160 and _is_meaningful_title(cand):
                                title = cand
                                break
        except Exception as exc:
            logger.warning(
                "Failed extracting PDF bibliographic hints for %s: %s",
                file_path.name,
                exc,
            )

    elif suffix == ".pptx":
        try:
            prs = Presentation(str(file_path))
            props = prs.core_properties
            if _is_meaningful_author(props.author):
                authors = _clean_bib_field(props.author)
            if _is_meaningful_title(props.title):
                title = _clean_bib_field(props.title)
            if props.created and getattr(props.created, "year", None):
                year = str(props.created.year)
            slide_texts: list[str] = []
            for s_idx, slide in enumerate(prs.slides):
                if s_idx >= 2:
                    break
                lines = [
                    _clean_bib_field(sh.text)
                    for sh in slide.shapes
                    if getattr(sh, "has_text_frame", False) and sh.text
                ]
                if lines:
                    slide_texts.append(f"[Slide {s_idx + 1}] " + " | ".join(lines))
            preview_text = "\n".join(slide_texts)[:2400]
            if not title and slide_texts:
                first_title = (
                    slide_texts[0].replace("[Slide 1] ", "").split(" | ")[0].strip()
                )
                if _is_meaningful_title(first_title):
                    title = first_title
            if not publisher_or_journal:
                publisher_or_journal = "Course Lecture Slides"
        except Exception as exc:
            logger.warning(
                "Failed extracting PPTX bibliographic hints for %s: %s",
                file_path.name,
                exc,
            )

    elif suffix == ".xlsx":
        try:
            import openpyxl

            wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
            try:
                props = wb.properties
                if props is not None:
                    if _is_meaningful_author(props.creator):
                        authors = _clean_bib_field(props.creator)
                    if _is_meaningful_title(props.title):
                        title = _clean_bib_field(props.title)
                    if props.created and getattr(props.created, "year", None):
                        year = str(props.created.year)
                sheet_names = list(wb.sheetnames[:5])
                preview_text = (
                    f"Excel workbook: {file_path.name}. Sheets: {', '.join(sheet_names)}"
                )
                if not publisher_or_journal:
                    publisher_or_journal = "Dataset Spreadsheet"
            finally:
                wb.close()
        except Exception as exc:
            logger.warning(
                "Failed extracting XLSX bibliographic hints for %s: %s",
                file_path.name,
                exc,
            )

    else:
        try:
            raw_txt = file_path.read_text(encoding="utf-8", errors="replace")[:2000]
            preview_text = raw_txt
            ym = re.search(r"\b(19[6-9]\d|20[0-3]\d)\b", raw_txt)
            if ym:
                year = ym.group(1)
            for line in raw_txt.splitlines():
                cand = line.strip().lstrip("#").strip()
                if 6 <= len(cand) <= 140 and _is_meaningful_title(cand):
                    title = cand
                    break
        except Exception:
            pass

    needs_llm = not (bool(authors) and bool(year) and bool(title))
    return {
        "authors": authors,
        "year": year,
        "title": title,
        "publisher_or_journal": publisher_or_journal,
        "source_type": source_type,
        "preview_text": preview_text,
        "needs_llm": needs_llm,
    }


def _parse_json_object_from_text(raw_text: str) -> dict[str, Any] | None:
    cleaned = raw_text.strip()
    if not cleaned:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    candidate = fenced.group(1) if fenced else cleaned
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(candidate[start : end + 1])
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _finalize_source_metadata(
    *,
    filename: str,
    workspace: WorkspacePaths,
    authors: str,
    year: str,
    title: str,
    publisher_or_journal: str,
    source_type: str,
    llm_extracted: bool,
    existing: SourceMetadata | None = None,
) -> SourceMetadata:
    from app.services.research import parse_bibtex_entries

    all_meta = load_source_metadata(workspace)
    existing_keys: set[str] = set()
    if workspace.references_bib.is_file():
        for entry in parse_bibtex_entries(
            workspace.references_bib.read_text(encoding="utf-8")
        ):
            ck = str(entry.get("cite_key", "")).strip()
            if ck:
                existing_keys.add(ck)
    for fname, meta_item in all_meta.items():
        if fname != filename and meta_item.cite_key:
            existing_keys.add(meta_item.cite_key)

    final_title = _clean_bib_field(title) or _clean_filename_to_title(filename)
    final_authors = _clean_bib_field(authors) or "Unknown Author"
    final_year = _clean_bib_field(year)
    final_pub = _clean_bib_field(publisher_or_journal)
    final_type = (source_type or "misc").strip().lower()
    if final_type not in _VALID_SOURCE_TYPES:
        final_type = "book" if filename.lower().endswith(".pdf") else "misc"

    if existing and existing.cite_key and existing.cite_key not in existing_keys:
        if existing.authors and existing.authors != "Unknown Author":
            cite_key = existing.cite_key
        else:
            cite_key = generate_source_cite_key(
                authors=final_authors,
                year=final_year,
                title=final_title,
                filename=filename,
                existing_keys=existing_keys,
            )
    else:
        cite_key = generate_source_cite_key(
            authors=final_authors,
            year=final_year,
            title=final_title,
            filename=filename,
            existing_keys=existing_keys,
        )

    meta = SourceMetadata(
        filename=filename,
        cite_key=cite_key,
        authors=final_authors,
        year=final_year,
        title=final_title,
        publisher_or_journal=final_pub,
        source_type=final_type,  # type: ignore[arg-type]
        llm_extracted=llm_extracted,
    )
    old_key = existing.cite_key if existing and existing.cite_key != cite_key else None
    all_meta[filename] = meta
    save_source_metadata(workspace, all_meta)
    upsert_source_bibtex(workspace, meta, old_cite_key=old_key)
    return meta


def extract_source_metadata_sync(
    file_path: Path,
    workspace: WorkspacePaths,
    *,
    existing: SourceMetadata | None = None,
) -> SourceMetadata:
    """Deterministically extract bibliographic metadata (0 LLM calls) and sync `references.bib`."""
    hints = _extract_raw_file_bib_hints(file_path)
    return _finalize_source_metadata(
        filename=file_path.name,
        workspace=workspace,
        authors=hints["authors"],
        year=hints["year"],
        title=hints["title"],
        publisher_or_journal=hints["publisher_or_journal"],
        source_type=hints["source_type"],
        llm_extracted=bool(existing.llm_extracted) if existing else False,
        existing=existing,
    )


async def extract_source_metadata_for_file(
    file_path: Path,
    workspace: WorkspacePaths,
    *,
    llm: Any | None = None,
    existing: SourceMetadata | None = None,
    allow_llm: bool = True,
) -> SourceMetadata:
    """Extract bibliographic metadata for a newly uploaded file, calling MODEL_FAST at most once if needed."""
    hints = _extract_raw_file_bib_hints(file_path)
    authors = hints["authors"]
    year = hints["year"]
    title = hints["title"]
    publisher_or_journal = hints["publisher_or_journal"]
    source_type = hints["source_type"]
    llm_extracted = bool(existing.llm_extracted) if existing else False

    if (
        allow_llm
        and llm is not None
        and hints["needs_llm"]
        and not llm_extracted
        and hints["preview_text"].strip()
    ):
        prompt = (
            "Extract bibliographic citation metadata from the uploaded academic file below. "
            "Return ONLY a single compact JSON object with keys: "
            '"authors" (string, e.g. "N. Gregory Mankiw" or "World Bank"), '
            '"year" (4-digit string or ""), '
            '"title" (string), '
            '"publisher_or_journal" (string), '
            '"source_type" (one of: "book", "article", "report", "inbook", "inproceedings", "misc"). '
            "Do NOT hallucinate unknown values; leave empty string if genuinely unavailable.\n\n"
            f"Filename: {file_path.name}\n"
            f"Existing Metadata Hints: authors={authors!r}, year={year!r}, title={title!r}, publisher={publisher_or_journal!r}\n\n"
            f"Opening Pages Text:\n{hints['preview_text'][:3200]}"
        )
        try:
            from app.services.llm_client import call_llm_text

            raw_reply = await call_llm_text(
                llm,
                prompt,
                tier="fast",
                task_role="data_code",
                system_instruction="You extract accurate bibliographic metadata as strict JSON only.",
                temperature=0.1,
                max_output_tokens=350,
            )
            parsed = _parse_json_object_from_text(str(raw_reply or ""))
            if parsed:
                llm_extracted = True
                if not authors and _is_meaningful_author(str(parsed.get("authors") or "")):
                    authors = _clean_bib_field(str(parsed.get("authors")))
                if not year:
                    ym = re.search(r"(19\d{2}|20\d{2})", str(parsed.get("year") or ""))
                    if ym:
                        year = ym.group(1)
                if not title and _is_meaningful_title(str(parsed.get("title") or "")):
                    title = _clean_bib_field(str(parsed.get("title")))
                if not publisher_or_journal and _clean_bib_field(
                    str(parsed.get("publisher_or_journal") or "")
                ):
                    publisher_or_journal = _clean_bib_field(
                        str(parsed.get("publisher_or_journal"))
                    )
                cand_type = str(parsed.get("source_type") or "").strip().lower()
                if cand_type in _VALID_SOURCE_TYPES:
                    source_type = cand_type
        except Exception as exc:
            logger.warning(
                "MODEL_FAST metadata extraction failed for %s (using deterministic fallback): %s",
                file_path.name,
                exc,
            )

    return _finalize_source_metadata(
        filename=file_path.name,
        workspace=workspace,
        authors=authors,
        year=year,
        title=title,
        publisher_or_journal=publisher_or_journal,
        source_type=source_type,
        llm_extracted=llm_extracted,
        existing=existing,
    )


def ingest_project(
    project_id: str,
    project_slug: str,
    db: Database,
    workspaces_dir: Path | None = None,
    settings: Settings | None = None,
    use_vision_captioning: bool = False,
    image_captioner: ImageCaptioner | None = None,
) -> IngestionResult:
    """Ingest all supported files in `workspaces/<slug>/inputs/` into SQLite FTS5 and `assets/extracted/` with 0 LLM calls."""
    del (
        use_vision_captioning
    )  # Vision LLM captioning is intentionally disabled in Stage 1 (0 LLM calls).
    cfg = settings or get_settings()
    workspace = init_project_workspace(project_slug, workspaces_dir=workspaces_dir)

    all_chunks: list[tuple[str, str, str, str]] = []
    all_assets: list[AssetItem] = []
    all_tables: list[dict[str, Any]] = []
    all_pdf_tables: list[dict[str, Any]] = []
    files_processed: list[str] = []
    warnings: list[str] = []
    seen_image_hashes: set[str] = set()

    existing_source_meta = load_source_metadata(workspace)

    input_files = sorted(p for p in workspace.inputs.iterdir() if p.is_file())
    for file_path in input_files:
        suffix = file_path.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            warnings.append(f"Skipped unsupported file: {file_path.name}")
            continue

        # Ensure bibliographic cite_key is ready before PDF coordinate table tagging
        meta_entry = existing_source_meta.get(file_path.name)
        if meta_entry is None:
            meta_entry = extract_source_metadata_sync(file_path, workspace)
            existing_source_meta[file_path.name] = meta_entry
        else:
            upsert_source_bibtex(workspace, meta_entry)

        if suffix == ".pdf":
            chunks, assets = _extract_pdf(
                pdf_path=file_path,
                project_id=project_id,
                workspace=workspace,
                min_width=cfg.min_extracted_image_width,
                min_height=cfg.min_extracted_image_height,
                captioner=image_captioner,
                seen_hashes=seen_image_hashes,
            )
            all_chunks.extend(chunks)
            all_assets.extend(assets)

            pdf_table_records, pdf_table_chunks, pdf_table_warnings = (
                _extract_pdf_tables_with_pdfplumber(
                    pdf_path=file_path,
                    cite_key=meta_entry.cite_key,
                    project_id=project_id,
                )
            )
            all_pdf_tables.extend(pdf_table_records)
            all_chunks.extend(pdf_table_chunks)
            warnings.extend(pdf_table_warnings)

            files_processed.append(file_path.name)
        elif suffix == ".pptx":
            chunks, assets = _extract_pptx(
                pptx_path=file_path,
                project_id=project_id,
                workspace=workspace,
                min_width=cfg.min_extracted_image_width,
                min_height=cfg.min_extracted_image_height,
                captioner=image_captioner,
                seen_hashes=seen_image_hashes,
            )
            all_chunks.extend(chunks)
            all_assets.extend(assets)
            files_processed.append(file_path.name)
        elif suffix in {".xlsx", ".csv"}:
            t_chunks, t_summaries, t_warnings = _extract_tabular_file(
                file_path=file_path,
                project_id=project_id,
            )
            all_chunks.extend(t_chunks)
            all_tables.extend(t_summaries)
            warnings.extend(t_warnings)
            files_processed.append(file_path.name)
        else:
            chunks = _extract_text_document(text_path=file_path, project_id=project_id)
            all_chunks.extend(chunks)
            files_processed.append(file_path.name)

    # Replace existing project chunks cleanly so repeated ingestion stays idempotent.
    db.delete_project_chunks(project_id)
    indexed_count = db.insert_document_chunks(all_chunks)

    # Also idempotently upsert into the Hybrid RAG index (BM25 + Dense Cosine + Contextual Retrieval).
    try:
        from app.services.rag_engine import HybridRAGEngine

        rag_engine = HybridRAGEngine(db)
        by_source: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for _pid, src_file, loc_label, chunk_text in all_chunks:
            by_source[src_file].append((loc_label, chunk_text))
        for src_file, page_pairs in by_source.items():
            meta_obj = existing_source_meta.get(src_file)
            rag_engine.upsert_document(
                project_id=project_id,
                doc_id=src_file,
                source_file=src_file,
                sections_or_pages=page_pairs,
                cite_key=meta_obj.cite_key if meta_obj else "",
                doc_title=meta_obj.title if meta_obj else src_file,
            )
    except Exception as exc:
        logger.warning("Hybrid RAG upsert skipped for project %s: %s", project_id, exc)

    # Persist asset catalog (`state/asset_catalog.json`), preserving any non-extracted assets if present.
    preserved_assets: list[AssetItem] = []
    if workspace.asset_catalog_json.exists():
        try:
            existing_catalog = AssetCatalog.model_validate_json(
                workspace.asset_catalog_json.read_text(encoding="utf-8")
            )
            preserved_assets = [
                a for a in existing_catalog.assets if a.category != "extracted"
            ]
        except Exception:
            preserved_assets = []

    catalog = AssetCatalog(
        project_id=project_id, assets=[*all_assets, *preserved_assets]
    )
    workspace.asset_catalog_json.write_text(
        catalog.model_dump_json(indent=2),
        encoding="utf-8",
    )

    tabular_summaries_path = ""
    if all_tables:
        workspace.state.mkdir(parents=True, exist_ok=True)
        workspace.tabular_summaries_json.write_text(
            json.dumps(
                {"project_id": project_id, "tables": all_tables},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        tabular_summaries_path = str(workspace.tabular_summaries_json)
    elif workspace.tabular_summaries_json.exists():
        workspace.tabular_summaries_json.unlink()

    extracted_tables_path = ""
    if all_pdf_tables:
        workspace.state.mkdir(parents=True, exist_ok=True)
        workspace.extracted_tables_json.write_text(
            json.dumps(
                {"project_id": project_id, "tables": all_pdf_tables},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        extracted_tables_path = str(workspace.extracted_tables_json)
    elif workspace.extracted_tables_json.exists():
        workspace.extracted_tables_json.unlink()

    return IngestionResult(
        project_id=project_id,
        files_processed=files_processed,
        chunks_indexed=indexed_count,
        assets_extracted=all_assets,
        asset_catalog_path=str(workspace.asset_catalog_json),
        tables_extracted=len(all_tables),
        tabular_summaries_path=tabular_summaries_path,
        pdf_tables_extracted=len(all_pdf_tables),
        extracted_tables_path=extracted_tables_path,
        warnings=warnings,
    )
