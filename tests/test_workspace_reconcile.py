"""Tests for automatic workspace-to-SQLite project reconciliation."""

from __future__ import annotations

import json
from pathlib import Path

from app.database import Database
from app.schemas.project import StageStatus


def test_reconcile_workspaces_recovers_existing_projects(tmp_path: Path) -> None:
    ws_root = tmp_path / "workspaces"
    proj_dir = ws_root / "thuong-mai-dien-tu"
    (proj_dir / "state").mkdir(parents=True)
    (proj_dir / "drafts").mkdir(parents=True)
    (proj_dir / "output").mkdir(parents=True)
    (proj_dir / "inputs").mkdir(parents=True)

    (proj_dir / "state" / "outline.json").write_text(
        json.dumps(
            {
                "title": "Đánh giá tài chính doanh nghiệp thương mại điện tử",
                "sections": [
                    {"id": "sec_01", "title": "Mở đầu", "target_words": 1000},
                    {"id": "sec_02", "title": "Phân tích", "target_words": 2000},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (proj_dir / "drafts" / "sec_01.md").write_text("# Mở đầu\nNội dung.", encoding="utf-8")
    (proj_dir / "output" / "final_essay.md").write_text("# Full Essay", encoding="utf-8")
    (proj_dir / "inputs" / "data.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    db = Database(ws_root / "scholar_agent.db")
    db.init_db()
    assert db.list_projects() == []

    recovered = db.reconcile_workspaces(ws_root)
    assert len(recovered) == 1
    proj = recovered[0]
    assert proj.slug == "thuong-mai-dien-tu"
    assert proj.title == "Đánh giá tài chính doanh nghiệp thương mại điện tử"
    assert proj.target_word_count == 3000
    assert proj.stage == StageStatus.EXPORTED
    assert len(proj.files) == 1
    assert proj.files[0].filename == "data.csv"

    # Second call is idempotent
    assert db.reconcile_workspaces(ws_root) == []
    assert len(db.list_projects()) == 1
