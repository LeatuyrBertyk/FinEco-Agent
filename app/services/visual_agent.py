"""Stage 3 Visual Agent service: local catalog matching, Wikimedia Commons fetcher, and safe Matplotlib subprocess runner."""

from __future__ import annotations

import ast
import asyncio
import html
import hashlib
import io
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import httpx
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from app.config import WorkspacePaths, slugify
from app.schemas.pipeline import VisualPlanItem
from app.schemas.project import AssetCatalog, AssetItem

logger = logging.getLogger(__name__)

WIKIMEDIA_API_URL = "https://commons.wikimedia.org/w/api.php"
DEFAULT_USER_AGENT = (
    "FinEcoAgent/1.0 (https://localhost; local-first academic essay tool)"
)
DEFAULT_HTTP_TIMEOUT = 15.0
DEFAULT_MATPLOTLIB_TIMEOUT = 15
DEFAULT_CHART_DPI = 300

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_TOKEN_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)

_MATCH_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "into",
        "about",
        "show",
        "figure",
        "image",
        "diagram",
        "chart",
        "reuse",
        "extract",
        "extracted",
        "hinh",
        "anh",
        "bieu",
        "do",
        "cua",
        "trong",
        "va",
        "cac",
    }
)

_ALLOWED_IMAGE_MIMES = {
    "image/png": ("PNG", "png"),
    "image/jpeg": ("JPEG", "jpg"),
    "image/webp": ("WEBP", "webp"),
}

_OPEN_LICENSE_MARKERS = (
    "cc",
    "creative commons",
    "public domain",
    "pd",
    "cc0",
    "gfdl",
    "mit",
    "apache",
    "bsd",
    "attribution",
    "free",
)

_RESTRICTED_LICENSE_MARKERS = (
    "fair use",
    "copyrighted",
    "all rights reserved",
    "non-free",
)

_ALLOWED_MATPLOTLIB_IMPORT_ROOTS = frozenset(
    {
        "matplotlib",
        "numpy",
        "math",
        "statistics",
        "collections",
        "itertools",
        "datetime",
        "decimal",
        "fractions",
        "json",
        "re",
        "colorsys",
    }
)

_FORBIDDEN_CALL_NAMES = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "breakpoint",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "memoryview",
    }
)

_FORBIDDEN_DUNDER_ATTRS = frozenset(
    {
        "__subclasses__",
        "__builtins__",
        "__import__",
        "__globals__",
        "__code__",
        "__class__",
        "__bases__",
        "__mro__",
        "__loader__",
        "__spec__",
        "__dict__",
    }
)


class WikimediaCandidate(BaseModel):
    """Candidate open-license image returned from Wikimedia Commons search."""

    title: str
    image_url: str
    description_url: str = ""
    width: int = 0
    height: int = 0
    mime: str = ""
    license_name: str = ""
    license_url: str = ""
    artist: str = ""
    description: str = ""
    attribution: str = ""


class ChartGenerationResult(BaseModel):
    """Structured outcome from running a Matplotlib chart script in an isolated subprocess."""

    success: bool
    asset: AssetItem | None = None
    output_path: str = ""
    dpi: tuple[float, float] | None = None
    timed_out: bool = False
    error: str = ""
    stdout: str = ""
    stderr: str = ""


class DiagramRenderResult(BaseModel):
    """Structured outcome from rendering an externalized Mermaid (`mmdc`) or Graphviz (`dot`) diagram."""

    success: bool
    engine: Literal["mermaid", "graphviz"]
    asset: AssetItem | None = None
    output_path: str = ""
    output_format: Literal["png", "svg"] = "png"
    timed_out: bool = False
    binary_available: bool = True
    error: str = ""
    stdout: str = ""
    stderr: str = ""


class VisualGatheringResult(BaseModel):
    """Summary returned after processing a Stage 2 `visual_plan`."""

    matched_local: list[AssetItem] = Field(default_factory=list)
    downloaded: list[AssetItem] = Field(default_factory=list)
    generated: list[AssetItem] = Field(default_factory=list)
    catalog_path: str = ""
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Asset Catalog Persistence Helpers
# ---------------------------------------------------------------------------


def load_asset_catalog(
    workspace: WorkspacePaths,
    project_id: str = "",
) -> AssetCatalog:
    """Load `state/asset_catalog.json` if present, or return an empty `AssetCatalog`."""
    if workspace.asset_catalog_json.exists():
        raw = workspace.asset_catalog_json.read_text(encoding="utf-8").strip()
        if raw:
            return AssetCatalog.model_validate_json(raw)
    return AssetCatalog(project_id=project_id, assets=[])


def save_asset_catalog(
    workspace: WorkspacePaths,
    catalog: AssetCatalog,
) -> Path:
    """Persist `state/asset_catalog.json` as formatted UTF-8 JSON."""
    workspace.state.mkdir(parents=True, exist_ok=True)
    workspace.asset_catalog_json.write_text(
        catalog.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return workspace.asset_catalog_json


def upsert_catalog_asset(
    workspace: WorkspacePaths,
    project_id: str,
    asset: AssetItem,
) -> AssetCatalog:
    """Insert or replace an `AssetItem` in `state/asset_catalog.json` keyed by `relative_path`."""
    catalog = load_asset_catalog(workspace, project_id=project_id)
    if not catalog.project_id and project_id:
        catalog.project_id = project_id

    updated = False
    for idx, existing in enumerate(catalog.assets):
        if existing.relative_path == asset.relative_path:
            catalog.assets[idx] = asset
            updated = True
            break
    if not updated:
        catalog.assets.append(asset)

    save_asset_catalog(workspace, catalog)
    return catalog


# ---------------------------------------------------------------------------
# Local Asset Catalog Matcher (`reuse_from_slide`)
# ---------------------------------------------------------------------------


def _fold_text(text: str) -> str:
    """Fold Unicode/Vietnamese diacritics and lowercase for robust lexical matching."""
    replaced = text.replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFKD", replaced)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"\s+", " ", ascii_text).strip()


def _tokenize_for_matching(text: str) -> set[str]:
    folded = _fold_text(text)
    tokens = {
        tok
        for tok in _TOKEN_RE.findall(folded)
        if len(tok) >= 2 and tok not in _MATCH_STOPWORDS
    }
    return tokens


DEFAULT_MAX_FIGURES_PER_SECTION = 3


def _normalize_asset_path_key(path: str) -> str:
    cleaned = path.strip().replace("\\", "/")
    if cleaned.startswith("../assets/"):
        return cleaned[len("../") :]
    if cleaned.startswith("./assets/"):
        return cleaned[len("./") :]
    return cleaned.lstrip("/")


def match_local_assets(
    query: str,
    catalog: AssetCatalog,
    top_k: int = DEFAULT_MAX_FIGURES_PER_SECTION,
    categories: Sequence[str] | None = ("extracted",),
    min_score: float = 0.05,
    exclude_paths: Sequence[str] | set[str] | None = None,
) -> list[tuple[AssetItem, float]]:
    """Rank matching local visual assets from `asset_catalog.json` using both `description` and `page_context`, excluding already-assigned paths."""
    query_folded = _fold_text(query)
    query_tokens = _tokenize_for_matching(query)
    if not query_folded:
        return []

    allowed_categories = set(categories) if categories is not None else None
    excluded = {
        _normalize_asset_path_key(p)
        for p in (exclude_paths or ())
        if isinstance(p, str) and p.strip()
    }
    scored: list[tuple[AssetItem, float]] = []

    for asset in catalog.assets:
        if allowed_categories is not None and asset.category not in allowed_categories:
            continue
        asset_key = _normalize_asset_path_key(asset.relative_path or asset.filename)
        if asset_key and asset_key in excluded:
            continue

        desc_tokens = _tokenize_for_matching(asset.description)
        context_tokens = _tokenize_for_matching(getattr(asset, "page_context", "") or "")
        meta_text = f"{asset.source_file} {asset.location_label} {asset.filename}"
        meta_tokens = _tokenize_for_matching(meta_text)
        primary_tokens = desc_tokens | meta_tokens
        all_tokens = primary_tokens | context_tokens

        score = 0.0
        if query_tokens and all_tokens:
            overlap = query_tokens & all_tokens
            if overlap:
                recall = len(overlap) / len(query_tokens)
                jaccard = len(overlap) / len(query_tokens | all_tokens)
                score += 0.65 * recall + 0.35 * jaccard
                # Prefer direct caption/description hits over purely surrounding-context hits on ties.
                primary_overlap = query_tokens & primary_tokens
                if primary_overlap:
                    score += 0.12 * (len(primary_overlap) / len(query_tokens))
                context_overlap = query_tokens & context_tokens
                if context_overlap:
                    score += 0.08 * (len(context_overlap) / len(query_tokens))

        # Explicit source filename or location label reference bonus (e.g., "Slide 1", "Page 2").
        loc_folded = _fold_text(asset.location_label)
        src_folded = _fold_text(asset.source_file)
        if loc_folded and loc_folded in query_folded:
            score += 0.50
        if src_folded and src_folded in query_folded:
            score += 0.40

        if score >= min_score:
            scored.append((asset, round(score, 4)))

    scored.sort(key=lambda pair: (-pair[1], pair[0].filename))
    return scored[: max(1, top_k)]


def find_best_local_asset(
    purpose: str,
    details: str,
    catalog: AssetCatalog,
    categories: Sequence[str] | None = ("extracted",),
    min_score: float = 0.10,
    exclude_paths: Sequence[str] | set[str] | None = None,
) -> AssetItem | None:
    """Return the highest-scoring local asset matching a `VisualPlanItem`'s purpose and details."""
    combined_query = f"{purpose} {details}".strip()
    matches = match_local_assets(
        query=combined_query,
        catalog=catalog,
        top_k=1,
        categories=categories,
        min_score=min_score,
        exclude_paths=exclude_paths,
    )
    return matches[0][0] if matches else None


def select_section_figures(
    query: str,
    catalog: AssetCatalog,
    *,
    max_figures: int = DEFAULT_MAX_FIGURES_PER_SECTION,
    exclude_paths: set[str] | Sequence[str] | None = None,
    categories: Sequence[str] | None = ("extracted", "downloaded", "generated"),
    min_score: float = 0.08,
) -> list[AssetItem]:
    """Select up to 2-3 relevant distinct visual assets for a section using `description` + `page_context`, excluding previously assigned figures."""
    if max_figures <= 0:
        return []
    matches = match_local_assets(
        query=query,
        catalog=catalog,
        top_k=max_figures,
        categories=categories,
        min_score=min_score,
        exclude_paths=exclude_paths,
    )
    return [asset for asset, _score in matches]


def assign_figures_to_sections(
    sections: Sequence[Any],
    catalog: AssetCatalog,
    *,
    max_figures_per_section: int = DEFAULT_MAX_FIGURES_PER_SECTION,
    categories: Sequence[str] | None = ("extracted", "downloaded", "generated"),
    min_score: float = 0.08,
) -> dict[str, list[str]]:
    """Deterministically select up to 2-3 non-overlapping figures per section across an outline."""
    assigned_global: set[str] = set()
    section_map: dict[str, list[str]] = {}

    for sec in sections:
        sec_id = getattr(sec, "id", "")
        existing = [
            _normalize_asset_path_key(p)
            for p in (getattr(sec, "assigned_figures", None) or [])
            if isinstance(p, str) and p.strip()
        ]
        for p in existing:
            assigned_global.add(p)
        section_map[sec_id] = list(existing)

    for sec in sections:
        sec_id = getattr(sec, "id", "")
        current = section_map.get(sec_id, [])
        slots = max(0, max_figures_per_section - len(current))
        if slots <= 0:
            continue
        title = str(getattr(sec, "title", "") or "")
        key_args = list(getattr(sec, "key_arguments", None) or [])
        query = " ".join([title, *key_args]).strip()
        picked = select_section_figures(
            query=query,
            catalog=catalog,
            max_figures=slots,
            exclude_paths=assigned_global,
            categories=categories,
            min_score=min_score,
        )
        for asset in picked:
            rel = _normalize_asset_path_key(asset.relative_path or f"assets/extracted/{asset.filename}")
            if rel and rel not in assigned_global:
                assigned_global.add(rel)
                current.append(rel)
        section_map[sec_id] = current

    return section_map


# ---------------------------------------------------------------------------
# Open-License Wikimedia Commons Image Fetcher (`fetch_open_image`)
# ---------------------------------------------------------------------------


def _clean_html_text(value: str | None) -> str:
    if not value:
        return ""
    stripped = _HTML_TAG_RE.sub(" ", value)
    stripped = html.unescape(stripped)
    return re.sub(r"\s+", " ", stripped).strip()


def _is_open_license(license_name: str) -> bool:
    lower = license_name.strip().lower()
    if not lower:
        return True
    if any(bad in lower for bad in _RESTRICTED_LICENSE_MARKERS):
        return False
    return any(ok in lower for ok in _OPEN_LICENSE_MARKERS)


async def search_wikimedia_images(
    query: str,
    limit: int = 5,
    min_width: int = 200,
    min_height: int = 200,
    client: httpx.AsyncClient | None = None,
) -> list[WikimediaCandidate]:
    """Search Wikimedia Commons for open-license academic bitmap images with attribution metadata."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return []

    params: dict[str, Any] = {
        "action": "query",
        "generator": "search",
        "gsrnamespace": 6,
        "gsrsearch": f"{cleaned_query} filetype:bitmap",
        "gsrlimit": max(1, min(limit * 2, 20)),
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "format": "json",
    }
    headers = {"User-Agent": DEFAULT_USER_AGENT}

    owns_client = client is None
    http = client or httpx.AsyncClient(
        timeout=DEFAULT_HTTP_TIMEOUT, follow_redirects=True
    )
    try:
        response = await http.get(WIKIMEDIA_API_URL, params=params, headers=headers)
        response.raise_for_status()
        payload = response.json()
    finally:
        if owns_client:
            await http.aclose()

    pages = (payload.get("query") or {}).get("pages") or {}
    candidates: list[WikimediaCandidate] = []

    for page in pages.values():
        title = str(page.get("title") or "").strip()
        info_list = page.get("imageinfo") or []
        if not info_list:
            continue

        info = info_list[0]
        mime = str(info.get("mime") or "").lower()
        if mime not in _ALLOWED_IMAGE_MIMES:
            continue

        width = int(info.get("width") or 0)
        height = int(info.get("height") or 0)
        if width < min_width or height < min_height:
            continue

        image_url = str(info.get("url") or "").strip()
        if not image_url:
            continue

        extmeta = info.get("extmetadata") or {}
        license_name = _clean_html_text(
            (extmeta.get("LicenseShortName") or {}).get("value")
        )
        if not _is_open_license(license_name):
            continue

        license_url = _clean_html_text((extmeta.get("LicenseUrl") or {}).get("value"))
        artist = _clean_html_text((extmeta.get("Artist") or {}).get("value"))
        if not artist:
            artist = _clean_html_text((extmeta.get("Credit") or {}).get("value"))
        if not artist:
            artist = "Wikimedia Commons Contributor"

        desc = _clean_html_text((extmeta.get("ImageDescription") or {}).get("value"))
        desc_url = str(info.get("descriptionurl") or "").strip()

        attribution_parts = [artist]
        if license_name:
            attribution_parts.append(license_name)
        else:
            attribution_parts.append("Open License (Wikimedia Commons)")
        if desc_url:
            attribution_parts.append(desc_url)
        elif license_url:
            attribution_parts.append(license_url)
        attribution = " — ".join(attribution_parts)

        candidates.append(
            WikimediaCandidate(
                title=title,
                image_url=image_url,
                description_url=desc_url,
                width=width,
                height=height,
                mime=mime,
                license_name=license_name,
                license_url=license_url,
                artist=artist,
                description=desc or f"Wikimedia Commons figure: {title}",
                attribution=attribution,
            )
        )

    candidates.sort(key=lambda c: -(c.width * c.height))
    return candidates[: max(1, limit)]


async def download_wikimedia_image(
    query: str,
    workspace: WorkspacePaths,
    project_id: str = "",
    filename_stem: str | None = None,
    description: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> AssetItem | None:
    """Download the best open-license Wikimedia Commons image into `assets/downloaded/` and update `asset_catalog.json`."""
    workspace.assets_downloaded.mkdir(parents=True, exist_ok=True)
    owns_client = client is None
    http = client or httpx.AsyncClient(
        timeout=DEFAULT_HTTP_TIMEOUT, follow_redirects=True
    )
    headers = {"User-Agent": DEFAULT_USER_AGENT}

    try:
        candidates = await search_wikimedia_images(query=query, limit=5, client=http)
        for candidate in candidates:
            try:
                img_resp = await http.get(candidate.image_url, headers=headers)
                img_resp.raise_for_status()
                raw_bytes = img_resp.content
            except Exception as exc:
                logger.warning(
                    "Failed downloading Wikimedia image %s: %s",
                    candidate.image_url,
                    exc,
                )
                continue

            try:
                with Image.open(io.BytesIO(raw_bytes)) as img:
                    width, height = img.size
                    if width < 150 or height < 150:
                        continue

                    pil_fmt, ext = _ALLOWED_IMAGE_MIMES.get(
                        candidate.mime, ("PNG", "png")
                    )
                    base_stem = slugify(
                        filename_stem
                        or candidate.title.removeprefix("File:").rsplit(".", 1)[0]
                        or query,
                        max_length=48,
                    )
                    target_path = workspace.assets_downloaded / f"{base_stem}.{ext}"
                    suffix = 2
                    while target_path.exists():
                        target_path = (
                            workspace.assets_downloaded / f"{base_stem}_{suffix}.{ext}"
                        )
                        suffix += 1

                    if pil_fmt == "JPEG":
                        img.convert("RGB").save(target_path, format="JPEG", quality=92)
                    elif pil_fmt == "WEBP":
                        img.save(target_path, format="WEBP", quality=90)
                    else:
                        mode = "RGBA" if img.mode in {"P", "LA", "RGBA"} else "RGB"
                        img.convert(mode).save(target_path, format="PNG")
            except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
                logger.warning(
                    "Downloaded Wikimedia image %s was unreadable: %s",
                    candidate.title,
                    exc,
                )
                continue

            asset = AssetItem(
                filename=target_path.name,
                source_file="wikimedia_commons",
                location_label=candidate.title or query,
                description=(description or candidate.description or query).strip(),
                category="downloaded",
                relative_path=f"assets/downloaded/{target_path.name}",
                width=width,
                height=height,
                attribution=candidate.attribution,
            )
            upsert_catalog_asset(workspace, project_id=project_id, asset=asset)
            return asset

        return None
    finally:
        if owns_client:
            await http.aclose()


# ---------------------------------------------------------------------------
# Safe Matplotlib Subprocess Runner (`generate_chart_matplotlib`)
# ---------------------------------------------------------------------------


def validate_matplotlib_script(script_code: str) -> list[str]:
    """Perform static AST validation to reject unsafe imports, builtins, or dunder escapes."""
    errors: list[str] = []
    if not script_code or not script_code.strip():
        return ["Matplotlib script is empty."]

    try:
        tree = ast.parse(script_code, mode="exec")
    except SyntaxError as exc:
        return [f"SyntaxError in Matplotlib script at line {exc.lineno}: {exc.msg}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".", 1)[0]
                if root_pkg not in _ALLOWED_MATPLOTLIB_IMPORT_ROOTS:
                    errors.append(f"Disallowed import: '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                errors.append("Relative imports are not allowed in chart scripts.")
                continue
            mod_name = node.module or ""
            root_pkg = mod_name.split(".", 1)[0]
            if root_pkg not in _ALLOWED_MATPLOTLIB_IMPORT_ROOTS:
                errors.append(f"Disallowed import from: '{mod_name}'")
        elif isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Name)
                and node.func.id in _FORBIDDEN_CALL_NAMES
            ):
                errors.append(f"Disallowed builtin call: '{node.func.id}()'")
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_DUNDER_ATTRS:
                errors.append(f"Disallowed dunder attribute access: '{node.attr}'")
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_DUNDER_ATTRS:
                errors.append(f"Disallowed identifier: '{node.id}'")

    return errors


def _sanitize_chart_filename(output_filename: str) -> str:
    """Return a safe `.png` filename with no directory traversal components."""
    clean_name = Path(output_filename).name.strip()
    stem = slugify(Path(clean_name).stem or "chart", max_length=60)
    return f"{stem}.png"


def _build_subprocess_wrapper(
    user_script_path: Path,
    output_path: Path,
    dpi: int,
) -> str:
    """Build the headless Matplotlib wrapper script executed inside the isolated subprocess."""
    return (
        "import matplotlib\n"
        "matplotlib.use('Agg')\n"
        "import matplotlib.pyplot as plt\n"
        "try:\n"
        "    import numpy as np\n"
        "except Exception:\n"
        "    np = None\n"
        f"OUTPUT_PATH = {str(output_path)!r}\n"
        f"OUTPUT_DPI = {int(dpi)}\n"
        "matplotlib.rcParams['figure.dpi'] = OUTPUT_DPI\n"
        "matplotlib.rcParams['savefig.dpi'] = OUTPUT_DPI\n"
        "matplotlib.rcParams['font.family'] = 'sans-serif'\n"
        "matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans']\n"
        "matplotlib.rcParams['axes.unicode_minus'] = False\n"
        f"with open({str(user_script_path)!r}, 'r', encoding='utf-8') as _f:\n"
        "    _source = _f.read()\n"
        "_namespace = {\n"
        "    '__name__': '__main__',\n"
        "    'matplotlib': matplotlib,\n"
        "    'plt': plt,\n"
        "    'np': np,\n"
        "    'OUTPUT_PATH': OUTPUT_PATH,\n"
        "    'OUTPUT_DPI': OUTPUT_DPI,\n"
        "}\n"
        "exec(compile(_source, 'chart_script.py', 'exec'), _namespace)\n"
        "import os as _os\n"
        "if not _os.path.exists(OUTPUT_PATH) and plt.get_fignums():\n"
        "    plt.savefig(OUTPUT_PATH, dpi=OUTPUT_DPI, bbox_inches='tight')\n"
        "plt.close('all')\n"
    )


def generate_matplotlib_chart(
    script_code: str,
    workspace: WorkspacePaths,
    output_filename: str,
    description: str = "",
    project_id: str = "",
    timeout_seconds: int = DEFAULT_MATPLOTLIB_TIMEOUT,
    dpi: int = DEFAULT_CHART_DPI,
) -> ChartGenerationResult:
    """Validate and execute a Matplotlib script in an isolated subprocess (`timeout=15s`) producing a 300 DPI PNG."""
    safety_errors = validate_matplotlib_script(script_code)
    if safety_errors:
        return ChartGenerationResult(
            success=False,
            error="Unsafe Matplotlib script rejected: " + "; ".join(safety_errors),
        )

    workspace.assets_generated.mkdir(parents=True, exist_ok=True)
    safe_filename = _sanitize_chart_filename(output_filename)
    output_path = (workspace.assets_generated / safe_filename).resolve()

    # Defense-in-depth: guarantee output stays inside `assets/generated/`.
    generated_root = workspace.assets_generated.resolve()
    if generated_root not in output_path.parents:
        return ChartGenerationResult(
            success=False,
            error="Output chart path escaped assets/generated/.",
        )

    if output_path.exists():
        output_path.unlink()

    mpl_cache_dir = Path(tempfile.gettempdir()) / "scholar_agent_mpl_cache"
    mpl_cache_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="scholar_mpl_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        user_script_path = tmp_dir / "user_chart.py"
        runner_script_path = tmp_dir / "run_chart.py"
        user_script_path.write_text(script_code, encoding="utf-8")
        runner_script_path.write_text(
            _build_subprocess_wrapper(user_script_path, output_path, dpi=dpi),
            encoding="utf-8",
        )

        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": tmp_dir_str,
            "TMPDIR": tmp_dir_str,
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": str(mpl_cache_dir),
            "PYTHONIOENCODING": "utf-8",
        }

        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(runner_script_path)],
                cwd=tmp_dir_str,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return ChartGenerationResult(
                success=False,
                timed_out=True,
                error=f"Matplotlib subprocess timed out after {timeout_seconds}s.",
                stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                stderr=(exc.stderr or "") if isinstance(exc.stderr, str) else "",
            )

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-1000:]
        return ChartGenerationResult(
            success=False,
            error=f"Matplotlib subprocess exited with code {proc.returncode}: {err_tail}",
            stdout=proc.stdout,
            stderr=proc.stderr,
        )

    if not output_path.is_file() or output_path.stat().st_size == 0:
        return ChartGenerationResult(
            success=False,
            error="Matplotlib script completed without producing a PNG image at OUTPUT_PATH.",
            stdout=proc.stdout,
            stderr=proc.stderr,
        )

    try:
        with Image.open(output_path) as img:
            if (img.format or "").upper() != "PNG":
                return ChartGenerationResult(
                    success=False,
                    error=f"Expected PNG output, got {img.format}.",
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                )
            width, height = img.size
            raw_dpi = img.info.get("dpi")
            detected_dpi: tuple[float, float] | None = None
            if isinstance(raw_dpi, tuple) and len(raw_dpi) == 2:
                detected_dpi = (
                    round(float(raw_dpi[0]), 1),
                    round(float(raw_dpi[1]), 1),
                )
    except (UnidentifiedImageError, OSError) as exc:
        return ChartGenerationResult(
            success=False,
            error=f"Generated chart file is not a valid PNG image: {exc}",
            stdout=proc.stdout,
            stderr=proc.stderr,
        )

    asset = AssetItem(
        filename=output_path.name,
        source_file="matplotlib_script",
        location_label="Generated Chart",
        description=description.strip() or f"Generated chart: {output_path.stem}",
        category="generated",
        relative_path=f"assets/generated/{output_path.name}",
        width=width,
        height=height,
        attribution="Generated locally via Matplotlib (300 DPI PNG)",
    )
    upsert_catalog_asset(workspace, project_id=project_id, asset=asset)

    return ChartGenerationResult(
        success=True,
        asset=asset,
        output_path=str(output_path),
        dpi=detected_dpi,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )


def build_bar_chart_script(
    title: str,
    labels: Sequence[str],
    values: Sequence[float],
    x_label: str = "",
    y_label: str = "",
    color: str = "#14b8a6",
) -> str:
    """Build a clean, UTF-8 safe publication-quality Matplotlib bar chart script."""
    return (
        "import matplotlib.pyplot as plt\n\n"
        f"labels = {list(labels)!r}\n"
        f"values = {list(values)!r}\n"
        "fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=OUTPUT_DPI)\n"
        f"bars = ax.bar(labels, values, color={color!r}, edgecolor='#0f172a', linewidth=0.8)\n"
        f"ax.set_title({title!r}, fontsize=13, fontweight='bold', pad=12)\n"
        f"ax.set_xlabel({x_label!r}, fontsize=10)\n"
        f"ax.set_ylabel({y_label!r}, fontsize=10)\n"
        "ax.grid(axis='y', linestyle='--', alpha=0.35)\n"
        "ax.set_axisbelow(True)\n"
        "ax.spines['top'].set_visible(False)\n"
        "ax.spines['right'].set_visible(False)\n"
        "for bar, val in zip(bars, values):\n"
        "    ax.text(\n"
        "        bar.get_x() + bar.get_width() / 2.0,\n"
        "        bar.get_height(),\n"
        "        f'{val:g}',\n"
        "        ha='center',\n"
        "        va='bottom',\n"
        "        fontsize=9,\n"
        "    )\n"
        "fig.tight_layout()\n"
        "fig.savefig(OUTPUT_PATH, dpi=OUTPUT_DPI, bbox_inches='tight')\n"
    )


_ECON_PALETTE = ("#1e3a8a", "#0d9488", "#d97706", "#6366f1", "#e11d48")


def build_time_series_chart_script(
    title: str,
    x_labels: Sequence[str],
    series: dict[str, Sequence[float]],
    x_label: str = "",
    y_label: str = "",
) -> str:
    """Build a publication-quality Matplotlib time-series line chart with direct data labels."""
    clean_series = {str(k): [float(v) for v in vals] for k, vals in series.items() if vals}
    return (
        "import matplotlib.pyplot as plt\n"
        "import numpy as np\n\n"
        f"x_labels = {list(x_labels)!r}\n"
        f"series_map = {clean_series!r}\n"
        f"palette = {list(_ECON_PALETTE)!r}\n"
        "x_idx = np.arange(len(x_labels))\n"
        "fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=OUTPUT_DPI)\n"
        "for s_idx, (s_name, vals) in enumerate(series_map.items()):\n"
        "    color = palette[s_idx % len(palette)]\n"
        "    ax.plot(x_idx[:len(vals)], vals, marker='o', linewidth=2.2, markersize=6, label=s_name, color=color)\n"
        "    if len(vals) <= 12:\n"
        "        for xi, yv in zip(x_idx[:len(vals)], vals):\n"
        "            ax.annotate(\n"
        "                f'{yv:,.1f}' if abs(yv - round(yv)) > 1e-6 else f'{int(round(yv)):,}',\n"
        "                (xi, yv),\n"
        "                textcoords='offset points',\n"
        "                xytext=(0, 7),\n"
        "                ha='center',\n"
        "                fontsize=8,\n"
        "                color=color,\n"
        "            )\n"
        f"ax.set_title({title!r}, fontsize=12.5, fontweight='bold', pad=12)\n"
        f"ax.set_xlabel({x_label!r}, fontsize=10)\n"
        f"ax.set_ylabel({y_label!r}, fontsize=10)\n"
        "ax.set_xticks(x_idx)\n"
        "ax.set_xticklabels(x_labels, rotation=25 if len(x_labels) > 6 else 0, ha='right' if len(x_labels) > 6 else 'center', fontsize=9)\n"
        "ax.grid(axis='y', linestyle='--', alpha=0.35)\n"
        "ax.set_axisbelow(True)\n"
        "ax.spines['top'].set_visible(False)\n"
        "ax.spines['right'].set_visible(False)\n"
        "if len(series_map) > 1:\n"
        "    ax.legend(frameon=False, fontsize=9, loc='best')\n"
        "fig.tight_layout()\n"
        "fig.savefig(OUTPUT_PATH, dpi=OUTPUT_DPI, bbox_inches='tight')\n"
    )


def build_grouped_bar_chart_script(
    title: str,
    categories: Sequence[str],
    series: dict[str, Sequence[float]],
    x_label: str = "",
    y_label: str = "",
) -> str:
    """Build a publication-quality Matplotlib grouped bar comparison chart with value annotations."""
    clean_series = {str(k): [float(v) for v in vals] for k, vals in series.items() if vals}
    return (
        "import matplotlib.pyplot as plt\n"
        "import numpy as np\n\n"
        f"categories = {list(categories)!r}\n"
        f"series_map = {clean_series!r}\n"
        f"palette = {list(_ECON_PALETTE)!r}\n"
        "x_idx = np.arange(len(categories))\n"
        "n_series = max(1, len(series_map))\n"
        "bar_width = min(0.75 / n_series, 0.34)\n"
        "fig, ax = plt.subplots(figsize=(8.2, 4.7), dpi=OUTPUT_DPI)\n"
        "for s_idx, (s_name, vals) in enumerate(series_map.items()):\n"
        "    offset = (s_idx - (n_series - 1) / 2.0) * bar_width\n"
        "    color = palette[s_idx % len(palette)]\n"
        "    bars = ax.bar(x_idx[:len(vals)] + offset, vals, width=bar_width * 0.92, label=s_name, color=color, edgecolor='#0f172a', linewidth=0.5)\n"
        "    if len(categories) * n_series <= 24:\n"
        "        for bar, yv in zip(bars, vals):\n"
        "            ax.annotate(\n"
        "                f'{yv:,.1f}' if abs(yv - round(yv)) > 1e-6 else f'{int(round(yv)):,}',\n"
        "                (bar.get_x() + bar.get_width() / 2.0, bar.get_height()),\n"
        "                textcoords='offset points',\n"
        "                xytext=(0, 3),\n"
        "                ha='center',\n"
        "                va='bottom',\n"
        "                fontsize=7.5,\n"
        "            )\n"
        f"ax.set_title({title!r}, fontsize=12.5, fontweight='bold', pad=12)\n"
        f"ax.set_xlabel({x_label!r}, fontsize=10)\n"
        f"ax.set_ylabel({y_label!r}, fontsize=10)\n"
        "ax.set_xticks(x_idx)\n"
        "ax.set_xticklabels(categories, rotation=22 if len(categories) > 5 else 0, ha='right' if len(categories) > 5 else 'center', fontsize=9)\n"
        "ax.grid(axis='y', linestyle='--', alpha=0.35)\n"
        "ax.set_axisbelow(True)\n"
        "ax.spines['top'].set_visible(False)\n"
        "ax.spines['right'].set_visible(False)\n"
        "if len(series_map) > 1:\n"
        "    ax.legend(frameon=False, fontsize=9, loc='best')\n"
        "fig.tight_layout()\n"
        "fig.savefig(OUTPUT_PATH, dpi=OUTPUT_DPI, bbox_inches='tight')\n"
    )


def build_composition_chart_script(
    title: str,
    labels: Sequence[str],
    values: Sequence[float],
    x_label: str = "",
) -> str:
    """Build a horizontal share/composition bar chart displaying exact values and percentage share."""
    clean_vals = [float(v) for v in values]
    return (
        "import matplotlib.pyplot as plt\n"
        "import numpy as np\n\n"
        f"labels = {list(labels)!r}\n"
        f"values = {clean_vals!r}\n"
        f"palette = {list(_ECON_PALETTE)!r}\n"
        "total = sum(v for v in values if v > 0) or 1.0\n"
        "shares = [(v / total) * 100.0 for v in values]\n"
        "y_idx = np.arange(len(labels))\n"
        "colors = [palette[i % len(palette)] for i in range(len(labels))]\n"
        "fig, ax = plt.subplots(figsize=(8.0, max(3.8, 0.55 * len(labels) + 1.4)), dpi=OUTPUT_DPI)\n"
        "bars = ax.barh(y_idx, shares, color=colors, edgecolor='#0f172a', linewidth=0.5)\n"
        "ax.set_yticks(y_idx)\n"
        "ax.set_yticklabels(labels, fontsize=9.5)\n"
        "ax.invert_yaxis()\n"
        "max_share = max(shares) if shares else 100.0\n"
        "ax.set_xlim(0, max_share * 1.25)\n"
        "for bar, val, pct in zip(bars, values, shares):\n"
        "    val_str = f'{val:,.1f}' if abs(val - round(val)) > 1e-6 else f'{int(round(val)):,}'\n"
        "    ax.text(bar.get_width() + max_share * 0.02, bar.get_y() + bar.get_height() / 2.0, f'{pct:.1f}% ({val_str})', va='center', ha='left', fontsize=8.5)\n"
        f"ax.set_title({title!r}, fontsize=12.5, fontweight='bold', pad=12)\n"
        f"ax.set_xlabel({x_label!r} or 'Share (%)', fontsize=10)\n"
        "ax.grid(axis='x', linestyle='--', alpha=0.35)\n"
        "ax.set_axisbelow(True)\n"
        "ax.spines['top'].set_visible(False)\n"
        "ax.spines['right'].set_visible(False)\n"
        "fig.tight_layout()\n"
        "fig.savefig(OUTPUT_PATH, dpi=OUTPUT_DPI, bbox_inches='tight')\n"
    )


def _select_comparable_numeric_columns(
    numeric_cols: Sequence[str],
    numeric_stats: dict[str, Any],
    max_series: int = 3,
) -> list[str]:
    """Select up to `max_series` numeric columns with compatible value magnitudes so chart axes stay readable."""
    if not numeric_cols:
        return []
    primary = numeric_cols[0]
    chosen = [primary]
    primary_max = abs(float((numeric_stats.get(primary) or {}).get("max", 0.0) or 0.0))
    for col in numeric_cols[1:]:
        if len(chosen) >= max_series:
            break
        col_max = abs(float((numeric_stats.get(col) or {}).get("max", 0.0) or 0.0))
        if primary_max > 0 and col_max > 0:
            ratio = max(primary_max, col_max) / max(1e-9, min(primary_max, col_max))
            if ratio <= 12.0:
                chosen.append(col)
        else:
            chosen.append(col)
    return chosen


def generate_economic_charts_from_tabular_summaries(
    workspace: WorkspacePaths,
    project_id: str = "",
    *,
    max_charts: int = 3,
    language: str = "vi",
    timeout_seconds: int = DEFAULT_MATPLOTLIB_TIMEOUT,
) -> list[AssetItem]:
    """Auto-generate publication-grade 300 DPI Matplotlib economic charts from `state/tabular_summaries.json`."""
    from app.services.ingestion import load_tabular_summaries

    tables = load_tabular_summaries(workspace)
    if not tables or max_charts <= 0:
        return []

    generated_assets: list[AssetItem] = []

    for tbl_idx, tbl in enumerate(tables, start=1):
        if len(generated_assets) >= max_charts:
            break

        source_file = str(tbl.get("source_file") or f"dataset_{tbl_idx}")
        sheet_name = str(tbl.get("sheet_name") or f"Sheet{tbl_idx}")
        records = tbl.get("records") or []
        numeric_cols = [str(c) for c in (tbl.get("numeric_columns") or [])]
        numeric_stats = tbl.get("numeric_stats") or {}
        time_col = tbl.get("time_column")
        label_col = str(tbl.get("label_column") or time_col or "")

        if not records or not numeric_cols or not label_col:
            continue

        plot_rows = records[:14]
        x_labels = [str(row.get(label_col, "")) for row in plot_rows]
        if len(x_labels) < 2:
            continue

        comparable_cols = _select_comparable_numeric_columns(
            numeric_cols, numeric_stats, max_series=3
        )
        if not comparable_cols:
            continue

        series_data: dict[str, list[float]] = {}
        for col in comparable_cols:
            vals: list[float] = []
            valid = True
            for row in plot_rows:
                raw_v = row.get(col)
                if raw_v is None:
                    valid = False
                    break
                try:
                    vals.append(float(raw_v))
                except (TypeError, ValueError):
                    valid = False
                    break
            if valid and len(vals) == len(plot_rows):
                series_data[col] = vals

        if not series_data:
            continue

        slug_base = slugify(f"{Path(source_file).stem}_{sheet_name}", max_length=28)
        col_list_str = ", ".join(series_data.keys())

        if time_col:
            title = (
                f"Xu hướng {col_list_str} theo {time_col} ({sheet_name})"
                if language == "vi"
                else f"Trend of {col_list_str} by {time_col} ({sheet_name})"
            )
            script = build_time_series_chart_script(
                title=title,
                x_labels=x_labels,
                series=series_data,
                x_label=str(time_col),
                y_label=comparable_cols[0] if len(series_data) == 1 else "",
            )
            fname = f"econ_trend_{tbl_idx:02d}_{slug_base}.png"
            desc = (
                f"Biểu đồ đường xu hướng {col_list_str} theo {time_col} từ {source_file} ({sheet_name})"
                if language == "vi"
                else f"Time-series trend chart of {col_list_str} by {time_col} from {source_file} ({sheet_name})"
            )
            outcome = generate_matplotlib_chart(
                script_code=script,
                workspace=workspace,
                output_filename=fname,
                description=desc,
                project_id=project_id,
                timeout_seconds=timeout_seconds,
            )
            if outcome.success and outcome.asset is not None:
                generated_assets.append(outcome.asset)

            # If dataset also has >= 2 comparable metrics and room left, add grouped bar comparison
            if len(series_data) >= 2 and len(generated_assets) < max_charts and len(tables) == 1:
                cmp_title = (
                    f"So sánh {col_list_str} qua các kỳ ({sheet_name})"
                    if language == "vi"
                    else f"Comparison of {col_list_str} across periods ({sheet_name})"
                )
                cmp_script = build_grouped_bar_chart_script(
                    title=cmp_title,
                    categories=x_labels,
                    series=series_data,
                    x_label=str(time_col),
                    y_label="",
                )
                cmp_fname = f"econ_compare_{tbl_idx:02d}_{slug_base}.png"
                cmp_desc = (
                    f"Biểu đồ cột nhóm so sánh {col_list_str} theo {time_col} từ {source_file} ({sheet_name})"
                    if language == "vi"
                    else f"Grouped bar comparison of {col_list_str} by {time_col} from {source_file} ({sheet_name})"
                )
                cmp_out = generate_matplotlib_chart(
                    script_code=cmp_script,
                    workspace=workspace,
                    output_filename=cmp_fname,
                    description=cmp_desc,
                    project_id=project_id,
                    timeout_seconds=timeout_seconds,
                )
                if cmp_out.success and cmp_out.asset is not None:
                    generated_assets.append(cmp_out.asset)
        elif len(series_data) >= 2:
            title = (
                f"So sánh {col_list_str} theo {label_col} ({sheet_name})"
                if language == "vi"
                else f"Comparison of {col_list_str} by {label_col} ({sheet_name})"
            )
            script = build_grouped_bar_chart_script(
                title=title,
                categories=x_labels,
                series=series_data,
                x_label=label_col,
                y_label="",
            )
            fname = f"econ_grouped_{tbl_idx:02d}_{slug_base}.png"
            desc = (
                f"Biểu đồ cột nhóm so sánh {col_list_str} theo {label_col} từ {source_file} ({sheet_name})"
                if language == "vi"
                else f"Grouped bar chart comparing {col_list_str} by {label_col} from {source_file} ({sheet_name})"
            )
            outcome = generate_matplotlib_chart(
                script_code=script,
                workspace=workspace,
                output_filename=fname,
                description=desc,
                project_id=project_id,
                timeout_seconds=timeout_seconds,
            )
            if outcome.success and outcome.asset is not None:
                generated_assets.append(outcome.asset)
        else:
            only_col, only_vals = next(iter(series_data.items()))
            all_non_neg = all(v >= 0 for v in only_vals) and sum(only_vals) > 0
            if all_non_neg and len(only_vals) <= 10:
                title = (
                    f"Cơ cấu tỷ trọng {only_col} theo {label_col} ({sheet_name})"
                    if language == "vi"
                    else f"Composition share of {only_col} by {label_col} ({sheet_name})"
                )
                script = build_composition_chart_script(
                    title=title,
                    labels=x_labels,
                    values=only_vals,
                    x_label="Tỷ trọng (%)" if language == "vi" else "Share (%)",
                )
                fname = f"econ_share_{tbl_idx:02d}_{slug_base}.png"
                desc = (
                    f"Biểu đồ cơ cấu tỷ trọng {only_col} theo {label_col} từ {source_file} ({sheet_name})"
                    if language == "vi"
                    else f"Composition share chart of {only_col} by {label_col} from {source_file} ({sheet_name})"
                )
            else:
                title = (
                    f"{only_col} theo {label_col} ({sheet_name})"
                    if language == "vi"
                    else f"{only_col} by {label_col} ({sheet_name})"
                )
                script = build_bar_chart_script(
                    title=title,
                    labels=x_labels,
                    values=only_vals,
                    x_label=label_col,
                    y_label=only_col,
                    color="#1e3a8a",
                )
                fname = f"econ_bar_{tbl_idx:02d}_{slug_base}.png"
                desc = (
                    f"Biểu đồ cột {only_col} theo {label_col} từ {source_file} ({sheet_name})"
                    if language == "vi"
                    else f"Bar chart of {only_col} by {label_col} from {source_file} ({sheet_name})"
                )
            outcome = generate_matplotlib_chart(
                script_code=script,
                workspace=workspace,
                output_filename=fname,
                description=desc,
                project_id=project_id,
                timeout_seconds=timeout_seconds,
            )
            if outcome.success and outcome.asset is not None:
                generated_assets.append(outcome.asset)

    return generated_assets


# ---------------------------------------------------------------------------
# Externalized Diagram Renderers: Mermaid CLI (`mmdc`) & Graphviz (`dot`)
# ---------------------------------------------------------------------------

DEFAULT_DIAGRAM_TIMEOUT = 20


def find_diagram_binaries() -> dict[str, str | None]:
    """Detect available local diagram renderer binaries (`mmdc`, `dot`) on PATH."""
    return {
        "mmdc": shutil.which("mmdc"),
        "dot": shutil.which("dot"),
    }


def _sanitize_diagram_filename(
    output_filename: str,
    output_format: Literal["png", "svg"] = "png",
) -> str:
    """Return a safe `.png` or `.svg` filename with no directory traversal components."""
    clean_name = Path(output_filename).name.strip()
    stem = slugify(Path(clean_name).stem or "diagram", max_length=60)
    ext = "svg" if output_format == "svg" else "png"
    return f"{stem}.{ext}"


def _inspect_rendered_diagram(
    output_path: Path,
    output_format: Literal["png", "svg"],
) -> tuple[int, int, str | None]:
    """Verify rendered PNG/SVG integrity and return `(width, height, error_or_none)`."""
    if not output_path.is_file() or output_path.stat().st_size == 0:
        return 0, 0, f"Diagram renderer completed without producing a {output_format.upper()} file."

    if output_format == "svg":
        try:
            svg_text = output_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return 0, 0, f"Failed reading rendered SVG file: {exc}"
        if "<svg" not in svg_text.lower():
            return 0, 0, "Rendered SVG file does not contain a valid <svg> element."
        w_match = re.search(r"\bwidth\s*=\s*[\x22\x27](\d+)", svg_text)
        h_match = re.search(r"\bheight\s*=\s*[\x22\x27](\d+)", svg_text)
        width = int(w_match.group(1)) if w_match else 0
        height = int(h_match.group(1)) if h_match else 0
        return width, height, None

    try:
        with Image.open(output_path) as img:
            if (img.format or "").upper() != "PNG":
                return 0, 0, f"Expected PNG output, got {img.format}."
            return img.size[0], img.size[1], None
    except (UnidentifiedImageError, OSError) as exc:
        return 0, 0, f"Rendered PNG file is unreadable: {exc}"


def render_mermaid_diagram(
    mermaid_source: str,
    workspace: WorkspacePaths,
    output_filename: str,
    *,
    output_format: Literal["png", "svg"] = "png",
    description: str = "",
    project_id: str = "",
    timeout_seconds: int = DEFAULT_DIAGRAM_TIMEOUT,
    mmdc_bin: str | None = None,
) -> DiagramRenderResult:
    """Render Mermaid syntax to `assets/generated/*.png|svg` via `mmdc`, deleting temp `.mmd` immediately."""
    fmt: Literal["png", "svg"] = "svg" if output_format == "svg" else "png"
    if not mermaid_source or not mermaid_source.strip():
        return DiagramRenderResult(
            success=False,
            engine="mermaid",
            output_format=fmt,
            error="Mermaid diagram source is empty.",
        )

    resolved_bin = mmdc_bin or shutil.which("mmdc")
    if not resolved_bin:
        return DiagramRenderResult(
            success=False,
            engine="mermaid",
            output_format=fmt,
            binary_available=False,
            error="Mermaid CLI (`mmdc`) was not found on PATH; install `@mermaid-js/mermaid-cli` to render Mermaid diagrams.",
        )

    workspace.assets_generated.mkdir(parents=True, exist_ok=True)
    safe_filename = _sanitize_diagram_filename(output_filename, fmt)
    output_path = (workspace.assets_generated / safe_filename).resolve()
    generated_root = workspace.assets_generated.resolve()
    if generated_root not in output_path.parents:
        return DiagramRenderResult(
            success=False,
            engine="mermaid",
            output_format=fmt,
            error="Output diagram path escaped assets/generated/.",
        )

    if output_path.exists():
        output_path.unlink()

    with tempfile.TemporaryDirectory(prefix="scholar_mmdc_") as tmp_dir_str:
        src_path = Path(tmp_dir_str) / "diagram.mmd"
        src_path.write_text(mermaid_source.strip() + "\n", encoding="utf-8")
        cmd = [resolved_bin, "-i", str(src_path), "-o", str(output_path)]
        if fmt == "png":
            cmd.extend(["-b", "white"])
        try:
            proc = subprocess.run(
                cmd,
                cwd=tmp_dir_str,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return DiagramRenderResult(
                success=False,
                engine="mermaid",
                output_format=fmt,
                timed_out=True,
                error=f"Mermaid CLI (`mmdc`) timed out after {timeout_seconds}s.",
                stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                stderr=(exc.stderr or "") if isinstance(exc.stderr, str) else "",
            )

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-1000:]
        return DiagramRenderResult(
            success=False,
            engine="mermaid",
            output_format=fmt,
            error=f"Mermaid CLI (`mmdc`) exited with code {proc.returncode}: {err_tail}",
            stdout=proc.stdout,
            stderr=proc.stderr,
        )

    width, height, inspect_err = _inspect_rendered_diagram(output_path, fmt)
    if inspect_err:
        return DiagramRenderResult(
            success=False,
            engine="mermaid",
            output_format=fmt,
            error=inspect_err,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )

    asset = AssetItem(
        filename=output_path.name,
        source_file="mermaid_cli",
        location_label="Generated Diagram (Mermaid)",
        description=description.strip() or f"Generated Mermaid diagram: {output_path.stem}",
        category="generated",
        relative_path=f"assets/generated/{output_path.name}",
        width=width,
        height=height,
        attribution=f"Generated locally via Mermaid CLI ({fmt.upper()})",
    )
    upsert_catalog_asset(workspace, project_id=project_id, asset=asset)
    return DiagramRenderResult(
        success=True,
        engine="mermaid",
        asset=asset,
        output_path=str(output_path),
        output_format=fmt,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )


def render_graphviz_diagram(
    dot_source: str,
    workspace: WorkspacePaths,
    output_filename: str,
    *,
    output_format: Literal["png", "svg"] = "png",
    description: str = "",
    project_id: str = "",
    timeout_seconds: int = DEFAULT_DIAGRAM_TIMEOUT,
    dot_bin: str | None = None,
) -> DiagramRenderResult:
    """Render Graphviz DOT source to `assets/generated/*.png|svg` via `dot`, deleting temp `.dot` immediately."""
    fmt: Literal["png", "svg"] = "svg" if output_format == "svg" else "png"
    if not dot_source or not dot_source.strip():
        return DiagramRenderResult(
            success=False,
            engine="graphviz",
            output_format=fmt,
            error="Graphviz DOT source is empty.",
        )

    resolved_bin = dot_bin or shutil.which("dot")
    if not resolved_bin:
        return DiagramRenderResult(
            success=False,
            engine="graphviz",
            output_format=fmt,
            binary_available=False,
            error="Graphviz (`dot`) was not found on PATH; install Graphviz to render DOT diagrams.",
        )

    workspace.assets_generated.mkdir(parents=True, exist_ok=True)
    safe_filename = _sanitize_diagram_filename(output_filename, fmt)
    output_path = (workspace.assets_generated / safe_filename).resolve()
    generated_root = workspace.assets_generated.resolve()
    if generated_root not in output_path.parents:
        return DiagramRenderResult(
            success=False,
            engine="graphviz",
            output_format=fmt,
            error="Output diagram path escaped assets/generated/.",
        )

    if output_path.exists():
        output_path.unlink()

    with tempfile.TemporaryDirectory(prefix="scholar_dot_") as tmp_dir_str:
        src_path = Path(tmp_dir_str) / "diagram.dot"
        src_path.write_text(dot_source.strip() + "\n", encoding="utf-8")
        cmd = [resolved_bin, f"-T{fmt}"]
        if fmt == "png":
            cmd.append("-Gdpi=300")
        cmd.extend([str(src_path), "-o", str(output_path)])
        try:
            proc = subprocess.run(
                cmd,
                cwd=tmp_dir_str,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return DiagramRenderResult(
                success=False,
                engine="graphviz",
                output_format=fmt,
                timed_out=True,
                error=f"Graphviz (`dot`) timed out after {timeout_seconds}s.",
                stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                stderr=(exc.stderr or "") if isinstance(exc.stderr, str) else "",
            )

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-1000:]
        return DiagramRenderResult(
            success=False,
            engine="graphviz",
            output_format=fmt,
            error=f"Graphviz (`dot`) exited with code {proc.returncode}: {err_tail}",
            stdout=proc.stdout,
            stderr=proc.stderr,
        )

    width, height, inspect_err = _inspect_rendered_diagram(output_path, fmt)
    if inspect_err:
        return DiagramRenderResult(
            success=False,
            engine="graphviz",
            output_format=fmt,
            error=inspect_err,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )

    asset = AssetItem(
        filename=output_path.name,
        source_file="graphviz_dot",
        location_label="Generated Diagram (Graphviz)",
        description=description.strip() or f"Generated Graphviz diagram: {output_path.stem}",
        category="generated",
        relative_path=f"assets/generated/{output_path.name}",
        width=width,
        height=height,
        attribution=f"Generated locally via Graphviz ({fmt.upper()})",
    )
    upsert_catalog_asset(workspace, project_id=project_id, asset=asset)
    return DiagramRenderResult(
        success=True,
        engine="graphviz",
        asset=asset,
        output_path=str(output_path),
        output_format=fmt,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )


# ---------------------------------------------------------------------------
# Stage 3 Visual Plan Executor
# ---------------------------------------------------------------------------


async def execute_visual_plan(
    visual_plan: Sequence[VisualPlanItem],
    workspace: WorkspacePaths,
    project_id: str = "",
    chart_scripts: dict[int, str] | None = None,
    diagram_sources: dict[int, str] | None = None,
    diagram_format: Literal["png", "svg"] = "png",
    client: httpx.AsyncClient | None = None,
    timeout_seconds: int = DEFAULT_MATPLOTLIB_TIMEOUT,
    strict_local_only: bool = False,
) -> VisualGatheringResult:
    """Execute Stage 2 `VisualPlanItem` directives across local matching, Wikimedia, Matplotlib, Mermaid, and Graphviz."""
    result = VisualGatheringResult(catalog_path=str(workspace.asset_catalog_json))
    catalog = load_asset_catalog(workspace, project_id=project_id)
    scripts = chart_scripts or {}
    diagrams = diagram_sources or {}

    used_local_paths: set[str] = set()

    for idx, item in enumerate(visual_plan):
        if item.strategy == "reuse_from_slide":
            combined_query = f"{item.purpose} {item.details}".strip()
            matched_pairs = match_local_assets(
                query=combined_query,
                catalog=catalog,
                top_k=DEFAULT_MAX_FIGURES_PER_SECTION,
                categories=("extracted",),
                min_score=0.10,
                exclude_paths=used_local_paths,
            )
            if matched_pairs:
                for asset, _score in matched_pairs:
                    result.matched_local.append(asset)
                    used_local_paths.add(
                        _normalize_asset_path_key(asset.relative_path or asset.filename)
                    )
            else:
                result.warnings.append(
                    f"No local asset matched visual plan #{idx + 1} ('{item.purpose}')."
                )
        elif item.strategy == "fetch_open_image":
            if strict_local_only:
                continue
            query = item.details.strip() or item.purpose.strip()
            try:
                downloaded = await download_wikimedia_image(
                    query=query,
                    workspace=workspace,
                    project_id=project_id,
                    filename_stem=slugify(item.purpose, max_length=40),
                    description=item.purpose,
                    client=client,
                )
                if downloaded is not None:
                    result.downloaded.append(downloaded)
                    catalog = load_asset_catalog(workspace, project_id=project_id)
                else:
                    result.warnings.append(
                        f"No open-license Wikimedia image found for '{query}'."
                    )
            except Exception as exc:
                result.warnings.append(
                    f"Wikimedia download failed for '{query}': {exc}"
                )
        elif item.strategy == "generate_chart_matplotlib":
            script = scripts.get(idx)
            if not script:
                result.warnings.append(
                    f"Missing Matplotlib script for visual plan #{idx + 1} ('{item.purpose}')."
                )
                continue
            chart_filename = (
                f"chart_{idx + 1:02d}_{slugify(item.purpose, max_length=32)}.png"
            )
            chart_outcome = await asyncio.to_thread(
                generate_matplotlib_chart,
                script_code=script,
                workspace=workspace,
                output_filename=chart_filename,
                description=item.purpose,
                project_id=project_id,
                timeout_seconds=timeout_seconds,
            )
            if chart_outcome.success and chart_outcome.asset is not None:
                result.generated.append(chart_outcome.asset)
                catalog = load_asset_catalog(workspace, project_id=project_id)
            else:
                result.warnings.append(
                    f"Chart generation failed for '{item.purpose}': {chart_outcome.error}"
                )
        elif item.strategy == "generate_diagram_mermaid":
            mmd_src = (diagrams.get(idx) or item.details or "").strip()
            if not mmd_src:
                result.warnings.append(
                    f"Missing Mermaid diagram source for visual plan #{idx + 1} ('{item.purpose}')."
                )
                continue
            diag_filename = (
                f"diagram_{idx + 1:02d}_{slugify(item.purpose, max_length=32)}.{diagram_format}"
            )
            diag_outcome = await asyncio.to_thread(
                render_mermaid_diagram,
                mermaid_source=mmd_src,
                workspace=workspace,
                output_filename=diag_filename,
                output_format=diagram_format,
                description=item.purpose,
                project_id=project_id,
                timeout_seconds=timeout_seconds,
            )
            if diag_outcome.success and diag_outcome.asset is not None:
                result.generated.append(diag_outcome.asset)
                catalog = load_asset_catalog(workspace, project_id=project_id)
            else:
                result.warnings.append(
                    f"Mermaid diagram rendering failed for '{item.purpose}': {diag_outcome.error}"
                )
        elif item.strategy == "generate_diagram_graphviz":
            dot_src = (diagrams.get(idx) or item.details or "").strip()
            if not dot_src:
                result.warnings.append(
                    f"Missing Graphviz DOT source for visual plan #{idx + 1} ('{item.purpose}')."
                )
                continue
            diag_filename = (
                f"diagram_{idx + 1:02d}_{slugify(item.purpose, max_length=32)}.{diagram_format}"
            )
            diag_outcome = await asyncio.to_thread(
                render_graphviz_diagram,
                dot_source=dot_src,
                workspace=workspace,
                output_filename=diag_filename,
                output_format=diagram_format,
                description=item.purpose,
                project_id=project_id,
                timeout_seconds=timeout_seconds,
            )
            if diag_outcome.success and diag_outcome.asset is not None:
                result.generated.append(diag_outcome.asset)
                catalog = load_asset_catalog(workspace, project_id=project_id)
            else:
                result.warnings.append(
                    f"Graphviz diagram rendering failed for '{item.purpose}': {diag_outcome.error}"
                )

    # When Excel/CSV tabular summaries exist, ensure publication-grade Matplotlib economic charts
    # are generated automatically into `assets/generated/` even if Stage 2 omitted explicit scripts.
    if workspace.tabular_summaries_json.is_file():
        existing_gen_paths = {a.relative_path for a in result.generated}
        auto_charts = await asyncio.to_thread(
            generate_economic_charts_from_tabular_summaries,
            workspace=workspace,
            project_id=project_id,
            max_charts=3,
            timeout_seconds=timeout_seconds,
        )
        for chart_asset in auto_charts:
            if chart_asset.relative_path not in existing_gen_paths:
                result.generated.append(chart_asset)
                existing_gen_paths.add(chart_asset.relative_path)

    return result
# ---------------------------------------------------------------------------
# Manual Figure Replacement (Instant Update, 0 LLM Calls)
# ---------------------------------------------------------------------------

ALLOWED_CUSTOM_FIGURE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".svg"}


def _inspect_custom_image_bytes(
    image_bytes: bytes,
    extension: str,
) -> tuple[int, int]:
    """Validate uploaded custom figure bytes and return `(width, height)`."""
    if not image_bytes:
        raise ValueError("Uploaded image file is empty.")
    ext = extension.lower()
    if ext not in ALLOWED_CUSTOM_FIGURE_EXTENSIONS:
        raise ValueError(
            f"Unsupported image extension '{ext}'. Allowed: .png, .jpg, .jpeg, .svg."
        )
    if ext == ".svg":
        svg_text = image_bytes.decode("utf-8", errors="replace")
        if "<svg" not in svg_text.lower():
            raise ValueError("Uploaded SVG file does not contain a valid <svg> element.")
        w_m = re.search(r'\bwidth\s*=\s*["\x27](\d+)', svg_text)
        h_m = re.search(r'\bheight\s*=\s*["\x27](\d+)', svg_text)
        return (int(w_m.group(1)) if w_m else 0, int(h_m.group(1)) if h_m else 0)

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(image_bytes)) as img2:
            return img2.size[0], img2.size[1]
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Uploaded file is not a valid raster image: {exc}") from exc


def _normalize_rel_figure_path(raw_path: str) -> str:
    cleaned = str(raw_path or "").strip().replace("\\", "/")
    cleaned = re.sub(r"^(?:\.\./|\./)+", "", cleaned)
    cleaned = cleaned.lstrip("/")
    if cleaned and not cleaned.startswith("assets/"):
        if "/" not in cleaned:
            return cleaned
    return cleaned


def replace_project_figure(
    workspace: WorkspacePaths,
    *,
    project_id: str,
    old_figure_path: str,
    new_filename: str,
    new_bytes: bytes,
) -> dict[str, Any]:
    """Replace an existing project figure with a manually edited image across catalog, outline, and drafts (0 LLM calls)."""
    old_norm = _normalize_rel_figure_path(old_figure_path)
    if not old_norm:
        raise ValueError("old_figure_path is required.")
    old_basename = Path(old_norm).name

    clean_upload_name = Path(new_filename or "custom_figure.png").name.strip()
    ext = Path(clean_upload_name).suffix.lower()
    width, height = _inspect_custom_image_bytes(new_bytes, ext)

    workspace.assets_custom.mkdir(parents=True, exist_ok=True)
    stem_base = slugify(Path(clean_upload_name).stem or "custom-figure", max_length=48)
    digest = hashlib.sha256(new_bytes).hexdigest()[:8]
    dest_name = f"{stem_base}_{digest}{ext}"
    dest_path = (workspace.assets_custom / dest_name).resolve()
    custom_root = workspace.assets_custom.resolve()
    if custom_root not in dest_path.parents:
        raise ValueError("Destination image path escaped assets/custom/.")

    dest_path.write_bytes(new_bytes)
    new_rel_path = f"assets/custom/{dest_name}"

    # 1. Update `state/asset_catalog.json`
    catalog = load_asset_catalog(workspace, project_id=project_id)
    updated_asset: AssetItem | None = None
    for idx, item in enumerate(catalog.assets):
        item_norm = _normalize_rel_figure_path(item.relative_path)
        if item_norm == old_norm or item.filename == old_basename:
            updated_asset = item.model_copy(
                update={
                    "filename": dest_name,
                    "category": "custom",
                    "relative_path": new_rel_path,
                    "width": width,
                    "height": height,
                    "attribution": "Manually replaced custom figure",
                }
            )
            catalog.assets[idx] = updated_asset
            break

    if updated_asset is None:
        updated_asset = AssetItem(
            filename=dest_name,
            source_file="manual_upload",
            location_label="Custom Figure",
            description=f"Custom replacement for {old_basename}",
            category="custom",
            relative_path=new_rel_path,
            width=width,
            height=height,
            attribution="Manually replaced custom figure",
        )
        catalog.assets.append(updated_asset)
    save_asset_catalog(workspace, catalog)

    # 2. Update `state/outline.json`
    updated_outline = False
    if workspace.outline_json.is_file():
        try:
            outline_data = json.loads(workspace.outline_json.read_text(encoding="utf-8"))
            sections = outline_data.get("sections", [])
            if isinstance(sections, list):
                for sec in sections:
                    if not isinstance(sec, dict):
                        continue
                    figs = sec.get("assigned_figures", [])
                    if not isinstance(figs, list):
                        continue
                    new_figs: list[str] = []
                    sec_changed = False
                    for fig in figs:
                        fig_norm = _normalize_rel_figure_path(str(fig))
                        if fig_norm == old_norm or Path(fig_norm).name == old_basename:
                            if new_rel_path not in new_figs:
                                new_figs.append(new_rel_path)
                            sec_changed = True
                        else:
                            if str(fig) not in new_figs:
                                new_figs.append(str(fig))
                    if sec_changed:
                        sec["assigned_figures"] = new_figs
                        updated_outline = True
            if updated_outline:
                workspace.outline_json.write_text(
                    json.dumps(outline_data, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
        except Exception as exc:
            logger.warning("Failed updating outline.json during figure replacement: %s", exc)

    # 3. Update every draft Markdown file in `drafts/`
    img_link_re = re.compile(r"""(!\[[^\]]*\]\()([^)\s]+)(\s*(?:"[^"]*"|'[^']*')?\))""")
    updated_drafts: list[str] = []
    if workspace.drafts.is_dir():
        for draft_file in sorted(workspace.drafts.glob("*.md")):
            original_md = draft_file.read_text(encoding="utf-8")

            def _replace_img(match: re.Match[str]) -> str:
                prefix, target_raw, suffix = match.group(1), match.group(2), match.group(3)
                target_norm = _normalize_rel_figure_path(target_raw)
                if target_norm == old_norm or Path(target_norm).name == old_basename:
                    if target_raw.startswith("../"):
                        replacement_target = f"../{new_rel_path}"
                    else:
                        replacement_target = new_rel_path
                    return f"{prefix}{replacement_target}{suffix}"
                return match.group(0)

            patched_md = img_link_re.sub(_replace_img, original_md)
            if patched_md != original_md:
                draft_file.write_text(patched_md, encoding="utf-8")
                updated_drafts.append(draft_file.stem)

    # 4. Mirror custom assets into `output/assets/` for instant export/preview availability
    output_custom_dir = workspace.output / "assets" / "custom"
    output_custom_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dest_path, output_custom_dir / dest_name)

    return {
        "old_figure_path": old_norm,
        "new_figure_path": new_rel_path,
        "asset": updated_asset.model_dump(mode="json"),
        "updated_outline": updated_outline,
        "updated_drafts": updated_drafts,
    }


def upload_custom_figure(
    workspace: WorkspacePaths,
    *,
    project_id: str,
    filename: str,
    image_bytes: bytes,
    caption: str = "",
) -> dict[str, Any]:
    """Save a user-uploaded custom figure to `assets/custom/`, mirror to `output/assets/custom/`, and register in `asset_catalog.json`."""
    clean_upload_name = Path(filename or "custom_figure.png").name.strip()
    ext = Path(clean_upload_name).suffix.lower()
    width, height = _inspect_custom_image_bytes(image_bytes, ext)

    workspace.assets_custom.mkdir(parents=True, exist_ok=True)
    stem_base = slugify(Path(clean_upload_name).stem or "custom-figure", max_length=48)
    digest = hashlib.sha256(image_bytes).hexdigest()[:8]
    dest_name = f"{stem_base}_{digest}{ext}"
    dest_path = (workspace.assets_custom / dest_name).resolve()
    custom_root = workspace.assets_custom.resolve()
    if custom_root not in dest_path.parents:
        raise ValueError("Destination image path escaped assets/custom/.")

    dest_path.write_bytes(image_bytes)
    new_rel_path = f"assets/custom/{dest_name}"

    output_custom_dir = workspace.output / "assets" / "custom"
    output_custom_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dest_path, output_custom_dir / dest_name)

    desc = (caption or Path(clean_upload_name).stem or "Custom uploaded figure").strip()
    asset = AssetItem(
        filename=dest_name,
        source_file="manual_upload",
        location_label="Custom Figure",
        description=desc,
        category="custom",
        relative_path=new_rel_path,
        width=width,
        height=height,
        attribution="Uploaded via Split Editor",
    )
    upsert_catalog_asset(workspace, project_id=project_id, asset=asset)

    return {
        "relative_path": new_rel_path,
        "filename": dest_name,
        "url": f"/api/projects/{project_id}/assets/custom/{dest_name}",
        "markdown": f"![{desc}]({new_rel_path})",
        "asset": asset.model_dump(mode="json"),
    }
