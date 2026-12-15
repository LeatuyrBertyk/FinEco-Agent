# -*- mode: python ; coding: utf-8 -*-
"""Cross-platform PyInstaller --onefile spec for FinEco Agent."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)

REPO_ROOT = Path(SPECPATH).resolve().parent
APP_NAME = "FinEco-Agent"

datas: list[tuple[str, str]] = [
    (str(REPO_ROOT / "templates"), "templates"),
    (str(REPO_ROOT / "static"), "static"),
    (str(REPO_ROOT / "AGENTS.md"), "."),
    (str(REPO_ROOT / ".env.example"), "."),
]

# Include built-in skills while excluding local learned/system runtime folders
skills_root = REPO_ROOT / "skills"
if skills_root.is_dir():
    for skill_dir in sorted(skills_root.iterdir()):
        if skill_dir.is_dir() and skill_dir.name not in {"learned", "system"}:
            datas.append((str(skill_dir), f"skills/{skill_dir.name}"))

# Collect required package data files and metadata
for pkg in (
    "certifi",
    "docx",
    "pptx",
    "googleapiclient",
    "matplotlib",
    "pdfminer",
    "charset_normalizer",
    "tzdata",
):
    try:
        datas += collect_data_files(pkg)
    except Exception:
        pass

for meta_pkg in ("google-genai", "fastapi", "pydantic", "uvicorn", "pymupdf"):
    try:
        datas += copy_metadata(meta_pkg)
    except Exception:
        pass

binaries: list[tuple[str, str]] = []
for dyn_pkg in ("pymupdf", "fitz"):
    try:
        binaries += collect_dynamic_libs(dyn_pkg)
    except Exception:
        pass

# Optionally bundle standalone `typst` binary for offline PDF compilation
bundle_typst = os.environ.get("FINECO_BUNDLE_TYPST", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
if bundle_typst:
    typst_override = os.environ.get("FINECO_TYPST_BIN", "").strip()
    typst_path = typst_override if (typst_override and Path(typst_override).is_file()) else shutil.which("typst")
    if typst_path:
        binaries.append((typst_path, "bin"))

hiddenimports: list[str] = [
    # Uvicorn dynamic loaders
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.loops.asyncio",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.http.httptools_impl",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.protocols.websockets.websockets_impl",
    "uvicorn.protocols.websockets.wsproto_impl",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",
    # FastAPI / Pydantic / multipart
    "fastapi",
    "starlette",
    "jinja2",
    "multipart",
    "python_multipart",
    "pydantic",
    "pydantic_settings",
    "email.mime.text",
    "email.mime.multipart",
    # LLM & HTTP
    "google.genai",
    "google.auth",
    "google.auth.transport.requests",
    "google_auth_oauthlib",
    "google_auth_oauthlib.flow",
    "googleapiclient.discovery",
    "googleapiclient.http",
    "httpx",
    "httpcore",
    "h11",
    "anyio",
    "anyio._backends._asyncio",
    "yaml",
    # Document & Quant stack (also needed for --internal-exec-script!)
    "fitz",
    "pymupdf",
    "pdfplumber",
    "pdfminer",
    "pdfminer.high_level",
    "docx",
    "pptx",
    "PIL",
    "PIL.Image",
    "openpyxl",
    "xlsxwriter",
    "pandas",
    "numpy",
    "scipy",
    "scipy.stats",
    "scipy.optimize",
    "scipy.linalg",
    "scipy.special",
    "statsmodels",
    "statsmodels.api",
    "statsmodels.formula.api",
    "statsmodels.tsa.stattools",
    "matplotlib",
    "matplotlib.pyplot",
    "matplotlib.backends.backend_agg",
    "matplotlib.backends.backend_svg",
    "sqlite3",
]

hiddenimports += collect_submodules("app")
for sub_pkg in ("uvicorn", "statsmodels.tsa", "statsmodels.regression", "statsmodels.stats"):
    try:
        hiddenimports += collect_submodules(sub_pkg)
    except Exception:
        pass

excludes: list[str] = [
    "tkinter",
    "_tkinter",
    "PyQt5",
    "PyQt6",
    "PySide2",
    "PySide6",
    "wx",
    "IPython",
    "ipykernel",
    "jupyter",
    "notebook",
    "pytest",
    "_pytest",
    "tests",
    "evals",
]

icon_path: str | None = None
if sys.platform == "win32" and (REPO_ROOT / "packaging" / "icon.ico").is_file():
    icon_path = str(REPO_ROOT / "packaging" / "icon.ico")
elif sys.platform == "darwin" and (REPO_ROOT / "packaging" / "icon.icns").is_file():
    icon_path = str(REPO_ROOT / "packaging" / "icon.icns")

block_cipher = None

a = Analysis(
    [str(REPO_ROOT / "launcher.py")],
    pathex=[str(REPO_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=sorted(set(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=icon_path,
)
