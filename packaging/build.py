"""Cross-platform one-click standalone executable builder for FinEco Agent.

Usage:
    python packaging/build.py                   # Build dist/FinEco-Agent (or .exe on Windows)
    python packaging/build.py --no-bundle-typst # Build without bundling local typst binary
    python packaging/build.py --clean           # Clean build caches before packaging
    python packaging/build.py --install-desktop # (Linux) Install desktop application shortcut
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKAGING_DIR = REPO_ROOT / "packaging"
SPEC_PATH = PACKAGING_DIR / "fineco_agent.spec"
DIST_DIR = REPO_ROOT / "dist"


def generate_app_icons() -> tuple[Path, Path]:
    """Generate crisp vector-like FinEco Agent PNG and ICO icons via Pillow if missing."""
    png_path = PACKAGING_DIR / "icon.png"
    ico_path = PACKAGING_DIR / "icon.ico"
    if png_path.is_file() and ico_path.is_file():
        return png_path, ico_path

    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return png_path, ico_path

    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Dark Slate rounded badge with Emerald/Sky accent bars (representing finance & econometrics)
    draw.rounded_rectangle([(12, 12), (244, 244)], radius=48, fill=(15, 23, 42, 255))
    draw.rounded_rectangle(
        [(18, 18), (238, 238)],
        radius=44,
        outline=(56, 189, 248, 255),
        width=5,
    )

    # Stylized rising econometric bar chart + trend line
    bars = [
        (54, 152, 82, 200, (56, 189, 248, 255)),
        (96, 124, 124, 200, (14, 165, 233, 255)),
        (138, 96, 166, 200, (16, 185, 129, 255)),
        (180, 64, 208, 200, (52, 211, 153, 255)),
    ]
    for x0, y0, x1, y1, color in bars:
        draw.rounded_rectangle([(x0, y0), (x1, y1)], radius=6, fill=color)

    # Trend line with data points
    pts = [(68, 134), (110, 108), (152, 80), (194, 48)]
    draw.line(pts, fill=(248, 250, 252, 255), width=7)
    for x, y in pts:
        draw.ellipse([(x - 8, y - 8), (x + 8, y + 8)], fill=(248, 250, 252, 255))

    PACKAGING_DIR.mkdir(parents=True, exist_ok=True)
    img.save(png_path, format="PNG")
    img.save(
        ico_path,
        format="ICO",
        sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)],
    )
    return png_path, ico_path


def install_linux_desktop_entry(exe_path: Path, icon_path: Path) -> Path:
    """Create a one-click Linux desktop application launcher (`~/.local/share/applications`)."""
    apps_dir = Path.home() / ".local" / "share" / "applications"
    apps_dir.mkdir(parents=True, exist_ok=True)
    desktop_file = apps_dir / "fineco-agent.desktop"
    content = (
        "[Desktop Entry]\n"
        "Version=1.0\n"
        "Type=Application\n"
        "Name=FinEco Agent\n"
        "Comment=AI Agent Academic Authoring Workbench for Finance & Economics\n"
        f"Exec=\"{exe_path.resolve()}\"\n"
        f"Icon={icon_path.resolve()}\n"
        "Terminal=true\n"
        "Categories=Education;Office;Science;\n"
        "StartupNotify=true\n"
    )
    desktop_file.write_text(content, encoding="utf-8")
    desktop_file.chmod(0o755)
    return desktop_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build standalone FinEco Agent executable.")
    parser.add_argument(
        "--no-bundle-typst",
        action="store_true",
        help="Do not embed the local `typst` binary inside the executable.",
    )
    parser.add_argument(
        "--typst-bin",
        default="",
        help="Explicit path to a `typst` binary to bundle.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Pass --clean to PyInstaller and remove previous build/ output.",
    )
    parser.add_argument(
        "--install-desktop",
        action="store_true",
        help="(Linux) Also install ~/.local/share/applications/fineco-agent.desktop shortcut.",
    )
    args = parser.parse_args(argv)

    if importlib.util.find_spec("PyInstaller") is None:
        print(
            "PyInstaller chua duoc cai dat trong moi truong Python hien tai.\n"
            f"Hay chay: {sys.executable} -m pip install pyinstaller",
            file=sys.stderr,
        )
        return 1

    png_icon, _ = generate_app_icons()

    env = os.environ.copy()
    env["FINECO_BUNDLE_TYPST"] = "0" if args.no_bundle_typst else "1"
    if args.typst_bin:
        env["FINECO_TYPST_BIN"] = args.typst_bin

    typst_detected = (
        args.typst_bin
        if args.typst_bin
        else (shutil.which("typst") if not args.no_bundle_typst else None)
    )
    print(f"Building FinEco Agent standalone executable on {sys.platform}...")
    print(f"  Spec       : {SPEC_PATH}")
    print(f"  BundleTypst: {typst_detected or 'No (will detect system typst at runtime)'}")

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--distpath",
        str(DIST_DIR),
        "--workpath",
        str(REPO_ROOT / "build" / "pyinstaller"),
    ]
    if args.clean:
        cmd.append("--clean")
    cmd.append(str(SPEC_PATH))

    result = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=False)
    if result.returncode != 0:
        return result.returncode

    exe_name = "FinEco-Agent.exe" if sys.platform == "win32" else "FinEco-Agent"
    exe_path = DIST_DIR / exe_name
    if not exe_path.is_file():
        print(f"Build finished but expected output not found: {exe_path}", file=sys.stderr)
        return 1

    size_mb = exe_path.stat().st_size / (1024 * 1024)
    print(f"\nBuild thanh cong: {exe_path} ({size_mb:.1f} MB)")

    if args.install_desktop and sys.platform.startswith("linux"):
        desktop_file = install_linux_desktop_entry(exe_path, png_icon)
        print(f"Da tao shortcut ung dung: {desktop_file}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
