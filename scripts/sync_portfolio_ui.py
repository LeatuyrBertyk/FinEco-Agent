"""Render FinEco Agent's Jinja2 Web UI into a standalone static bundle for the Portfolio GitHub Pages site.

Usage:
    python scripts/sync_portfolio_ui.py
    python scripts/sync_portfolio_ui.py --target /path/to/portfolio/public/fineco-agent/workbench
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TARGET = PROJECT_ROOT.parent / "portfolio" / "public" / "fineco-agent" / "workbench"


def render_static_workbench(target_dir: Path) -> None:
    """Compile `templates/index.html` + `static/` assets into a relative-path static bundle."""
    env = Environment(
        loader=FileSystemLoader(str(PROJECT_ROOT / "templates")),
        autoescape=False,
    )
    template = env.get_template("index.html")
    rendered = template.render(
        app_title="FinEco Agent",
        model_fast="gemini-2.5-flash",
        model_smart="gemini-2.5-flash",
        model_fallbacks=["gemini-2.5-flash", "gemini-2.5-flash-lite"],
        model_data_code="gemini-2.5-flash",
        model_prose_writer="gemini-2.5-flash",
        prose_writer_base_url="",
        prose_writer_api_key_configured=False,
        prose_writer_active_provider="gemini",
        nine_router_base_url="http://localhost:20128/v1",
        nine_router_api_key="9router",
        hermes_prose_model="nousresearch/hermes-3-llama-3.1-70b",
        use_9router_for_prose=False,
        typst_available=True,
    )

    # Rewrite root-relative `/static/...` references to relative `./static/...`
    rendered = rendered.replace('href="/static/', 'href="./static/')
    rendered = rendered.replace('src="/static/', 'src="./static/')

    # Inject Portfolio static backend bridge right before `./static/js/app.js`
    bridge_tags = (
        '    <!-- Static GitHub Pages Backend Bridge -->\n'
        '    <script src="../config.js"></script>\n'
        '    <script src="../bridge.js"></script>\n'
        '    <script src="./static/js/app.js'
    )
    if 'src="../bridge.js"' not in rendered:
        rendered = rendered.replace('    <script src="./static/js/app.js', bridge_tags, 1)

    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "index.html").write_text(rendered, encoding="utf-8")

    static_src = PROJECT_ROOT / "static"
    static_dst = target_dir / "static"
    if static_dst.exists():
        shutil.rmtree(static_dst)
    shutil.copytree(static_src, static_dst)

    print(f"Synced static FinEco Agent workbench -> {target_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync FinEco Agent static UI to Portfolio.")
    parser.add_argument(
        "--target",
        type=Path,
        default=DEFAULT_TARGET,
        help=f"Output directory (default: {DEFAULT_TARGET})",
    )
    args = parser.parse_args()
    render_static_workbench(args.target.resolve())


if __name__ == "__main__":
    main()
