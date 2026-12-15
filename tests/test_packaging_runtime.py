"""Tests for frozen-mode runtime helpers and one-click launcher utilities."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from app.config import (
    Settings,
    build_python_script_cmd,
    get_default_data_dir,
    sync_bundled_skills,
)
import launcher


def test_build_python_script_cmd_dev_and_frozen(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    script = tmp_path / "run_me.py"

    monkeypatch.setattr("app.config.is_frozen", lambda: False)
    assert build_python_script_cmd(script) == [sys.executable, str(script)]
    assert build_python_script_cmd(script, isolated=True) == [sys.executable, "-I", str(script)]

    monkeypatch.setattr("app.config.is_frozen", lambda: True)
    assert build_python_script_cmd(script) == [sys.executable, "--internal-exec-script", str(script)]
    assert build_python_script_cmd(script, isolated=True) == [
        sys.executable,
        "--internal-exec-script",
        str(script),
    ]


def test_get_default_data_dir_respects_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom = tmp_path / "my_fineco_data"
    monkeypatch.setenv("FINECO_DATA_DIR", str(custom))
    assert get_default_data_dir() == custom.resolve()


def test_settings_splits_bundle_and_data_roots(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    data = tmp_path / "data"
    cfg = Settings(base_dir=data, bundle_dir=bundle)
    assert cfg.templates_dir == bundle / "templates"
    assert cfg.static_dir == bundle / "static"
    assert cfg.agents_md_path == bundle / "AGENTS.md"
    assert cfg.resolve_path(Path("workspaces")) == (data / "workspaces").resolve()


def test_sync_bundled_skills_preserves_learned(tmp_path: Path) -> None:
    bundle_skills = tmp_path / "bundle_skills"
    (bundle_skills / "finecon-academic-authoring").mkdir(parents=True)
    (bundle_skills / "finecon-academic-authoring" / "SKILL.md").write_text("builtin", encoding="utf-8")
    (bundle_skills / "learned" / "should_not_copy").mkdir(parents=True)
    (bundle_skills / "learned" / "should_not_copy" / "SKILL.md").write_text("ignored", encoding="utf-8")

    target_skills = tmp_path / "runtime_skills"
    (target_skills / "learned" / "user-style").mkdir(parents=True)
    (target_skills / "learned" / "user-style" / "SKILL.md").write_text("user_draft", encoding="utf-8")

    sync_bundled_skills(bundle_skills, target_skills)

    assert (target_skills / "finecon-academic-authoring" / "SKILL.md").read_text(encoding="utf-8") == "builtin"
    assert (target_skills / "learned" / "user-style" / "SKILL.md").read_text(encoding="utf-8") == "user_draft"
    assert not (target_skills / "learned" / "should_not_copy").exists()


def test_launcher_internal_exec_script_runs_script(tmp_path: Path) -> None:
    out_file = tmp_path / "result.txt"
    script = tmp_path / "calc.py"
    script.write_text(
        f"from pathlib import Path\nPath({str(out_file)!r}).write_text('42', encoding='utf-8')\n",
        encoding="utf-8",
    )
    rc = launcher._run_internal_script(str(script))
    assert rc == 0
    assert out_file.read_text(encoding="utf-8") == "42"


def test_launcher_internal_exec_script_missing_file(tmp_path: Path) -> None:
    rc = launcher._run_internal_script(str(tmp_path / "missing.py"))
    assert rc == 2


def test_launcher_pick_available_port() -> None:
    port = launcher._pick_available_port("127.0.0.1", 19100)
    assert 19100 <= port < 19200
