"""One-click standalone launcher entrypoint for FinEco Agent.

Supports both source execution (`python launcher.py`) and PyInstaller `--onefile`
standalone executables on Linux, Windows, and macOS:
- Handles `--internal-exec-script <script.py>` so AST-validated quantitative and
  matplotlib subprocesses work in frozen builds without requiring system Python.
- Automatically prepares the user data directory (`workspaces/`, `runs/`, `skills/`,
  `.secrets/`, `.env`) while reading bundled `templates/`, `static/`, and `AGENTS.md`.
- Detects an already-running FinEco Agent instance on the target port and reopens it
  in the browser instead of failing with "Address already in use"; if another app
  occupies the port, automatically selects the next free port.
- Waits until `/health` responds before opening the default browser.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import runpy
import shutil
import socket
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

APP_VERSION = "1.0.0"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000


def _configure_stdio_utf8() -> None:
    """Ensure UTF-8 output on Windows consoles without crashing when stdio is detached."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is None:
            setattr(sys, stream_name, open(os.devnull, "w", encoding="utf-8"))
        elif hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _run_internal_script(script_path: str) -> int:
    """Execute a sandboxed quant/chart Python script inside the frozen interpreter."""
    target = Path(script_path)
    if not target.is_file():
        sys.stderr.write(f"Internal script not found: {script_path}\n")
        return 2
    # Present clean argv to the child script just like `python <script.py>`.
    sys.argv = [str(target)]
    try:
        runpy.run_path(str(target), run_name="__main__")
        return 0
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        return code if isinstance(code, int) else 1
    except Exception:
        traceback.print_exc(file=sys.stderr)
        return 1


def _is_fineco_running(host: str, port: int, timeout: float = 1.0) -> bool:
    """Return True if a FinEco Agent server is already answering on `host:port`."""
    probe_host = "127.0.0.1" if host in {"0.0.0.0", "::", ""} else host
    url = f"http://{probe_host}:{port}/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status != 200:
                return False
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            return isinstance(payload, dict) and payload.get("status") == "ok" and "typst_available" in payload
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False


def _is_port_free(host: str, port: int) -> bool:
    """Check whether TCP `host:port` can be bound locally."""
    bind_host = "127.0.0.1" if host in {"0.0.0.0", ""} else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((bind_host, port))
            return True
        except OSError:
            return False


def _pick_available_port(host: str, preferred_port: int, max_attempts: int = 100) -> int:
    """Return `preferred_port` if free, otherwise the next available port in range."""
    for offset in range(max_attempts):
        candidate = preferred_port + offset
        if candidate > 65535:
            break
        if _is_port_free(host, candidate):
            return candidate
    return preferred_port


def _open_browser_when_ready(url: str, health_url: str, timeout_sec: float = 30.0) -> None:
    """Background daemon thread that waits for `/health` before opening the browser."""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.0) as resp:
                if resp.status == 200:
                    webbrowser.open(url)
                    return
        except Exception:
            time.sleep(0.25)


def _bootstrap_runtime_dir() -> tuple[Path, Path]:
    """Initialize writable runtime directories, sync bundled skills, and seed `.env`."""
    from app.config import (
        get_bundle_root,
        get_default_data_dir,
        get_env_file_path,
        is_frozen,
        sync_bundled_skills,
    )

    bundle_root = get_bundle_root()
    data_dir = get_default_data_dir()

    for sub in ("workspaces", "runs", ".secrets", "skills", "skills/learned"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)

    if is_frozen():
        sync_bundled_skills(bundle_root / "skills", data_dir / "skills")
        env_path = get_env_file_path()
        env_example = bundle_root / ".env.example"
        if not env_path.exists() and env_example.is_file():
            try:
                env_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(env_example, env_path)
            except OSError:
                pass

    return bundle_root, data_dir


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="FinEco-Agent",
        description="FinEco Agent — One-Click Academic Authoring Workbench for Finance & Economics",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("HOST", DEFAULT_HOST),
        help=f"Bind host (default: {DEFAULT_HOST})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", str(DEFAULT_PORT))),
        help=f"Preferred port (default: {DEFAULT_PORT}; auto-increments if occupied)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the web browser on startup.",
    )
    parser.add_argument(
        "--portable",
        action="store_true",
        help="Store projects, SQLite DB, and settings inside ./fineco_data next to the executable.",
    )
    parser.add_argument(
        "--data-dir",
        default="",
        help="Custom directory for workspaces, runs, database, and .env.",
    )
    parser.add_argument(
        "--allow-multiple",
        action="store_true",
        help="Start a new instance on another port even if FinEco Agent is already running.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"FinEco Agent {APP_VERSION}",
    )
    return parser


def _print_banner(url: str, data_dir: Path, typst_ok: bool, pandoc_ok: bool) -> None:
    line = "=" * 66
    print(f"\n{line}")
    print(f"  FinEco Agent v{APP_VERSION} — Local-First Academic AI Workbench")
    print(line)
    print(f"  Web UI URL   : {url}")
    print(f"  Data Folder  : {data_dir}")
    print(f"  Typst PDF    : {'San sang (Available)' if typst_ok else 'Chua cai (Fallback Markdown/DOCX)'}")
    print(f"  Pandoc Export: {'San sang (Available)' if pandoc_ok else 'Dung Python fallback'}")
    print("  Huong dan    : Trinh duyet se tu dong mo. Nhan Ctrl+C de dung.")
    print(f"{line}\n", flush=True)


def main(argv: list[str] | None = None) -> int:
    _configure_stdio_utf8()
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    # Fast-path for frozen subprocess script execution (quant_analyst, run_quant_code, visual_agent)
    if len(raw_argv) >= 2 and raw_argv[0] == "--internal-exec-script":
        return _run_internal_script(raw_argv[1])

    parser = _build_parser()
    args = parser.parse_args(raw_argv)

    # Set runtime data directory BEFORE importing `app.config` / `app.main`
    if args.data_dir:
        os.environ["FINECO_DATA_DIR"] = str(Path(args.data_dir).expanduser().resolve())
    elif args.portable:
        os.environ["FINECO_PORTABLE"] = "1"
        if getattr(sys, "frozen", False):
            exe_dir = Path(sys.executable).resolve().parent
        else:
            exe_dir = Path(__file__).resolve().parent
        os.environ["FINECO_DATA_DIR"] = str((exe_dir / "fineco_data").resolve())

    # If FinEco Agent is already running on the requested port, just open the browser!
    browser_host = "127.0.0.1" if args.host in {"0.0.0.0", "::", ""} else args.host
    if not args.allow_multiple and _is_fineco_running(args.host, args.port):
        existing_url = f"http://{browser_host}:{args.port}"
        print(f"FinEco Agent dang chay tai {existing_url} — dang mo trinh duyet...")
        if not args.no_browser:
            webbrowser.open(existing_url)
        return 0

    port = _pick_available_port(args.host, args.port)
    if port != args.port:
        print(f"Cong {args.port} dang duoc su dung, tu dong chuyen sang cong {port}.")

    _, data_dir = _bootstrap_runtime_dir()

    # Import heavy web stack only after runtime paths are configured
    import uvicorn
    from app.main import app as fastapi_app
    from app.services.compiler import find_typst_binary

    url = f"http://{browser_host}:{port}"
    health_url = f"{url}/health"

    _print_banner(
        url=url,
        data_dir=data_dir,
        typst_ok=find_typst_binary() is not None,
        pandoc_ok=shutil.which("pandoc") is not None,
    )

    if not args.no_browser:
        opener = threading.Thread(
            target=_open_browser_when_ready,
            args=(url, health_url),
            daemon=True,
        )
        opener.start()

    try:
        uvicorn.run(
            fastapi_app,
            host=args.host,
            port=port,
            log_level="info",
            use_colors=bool(sys.stdout and sys.stdout.isatty()),
        )
        return 0
    except KeyboardInterrupt:
        print("\nDa dung FinEco Agent.")
        return 0
    except Exception:
        traceback.print_exc()
        if sys.platform == "win32" and sys.stdin and sys.stdin.isatty():
            try:
                input("\nNhan Enter de dong cua so...")
            except EOFError:
                pass
        return 1


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
