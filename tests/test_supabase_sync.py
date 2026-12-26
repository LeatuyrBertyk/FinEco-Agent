"""Unit & integration tests for Supabase Storage sync (`fineco_agent.db` + `workspace/`)."""

from __future__ import annotations

import json
import sqlite3
import urllib.parse
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from app.config import Settings
from app.database import Database
from app.main import create_app
from app.services.supabase_sync import SupabaseStorageClient, SupabaseStorageSync


class _InMemorySupabaseStorageTransport(httpx.BaseTransport):
    """Minimal Supabase Storage v1 mock supporting bucket creation, recursive list, upload, download, and delete."""

    def __init__(self, expected_key: str = "sb_secret_demo_key") -> None:
        self.expected_key = expected_key
        self.buckets: set[str] = set()
        self.objects: dict[str, dict[str, bytes]] = {}

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        assert request.headers.get("apikey") == self.expected_key
        if self.expected_key.startswith("sb_"):
            assert "authorization" not in request.headers, (
                "Opaque sb_secret_* keys must not be sent as Bearer JWTs"
            )
        else:
            assert request.headers.get("authorization") == f"Bearer {self.expected_key}"

        path = urllib.parse.unquote(request.url.path)

        # POST /storage/v1/bucket
        if path == "/storage/v1/bucket" and request.method == "POST":
            body = json.loads(request.read().decode("utf-8"))
            bname = body["name"]
            if bname in self.buckets:
                return httpx.Response(409, json={"error": "Duplicate", "message": "already exists"})
            self.buckets.add(bname)
            self.objects.setdefault(bname, {})
            return httpx.Response(200, json={"name": bname})

        # POST /storage/v1/object/list/{bucket}
        if path.startswith("/storage/v1/object/list/") and request.method == "POST":
            bucket = path[len("/storage/v1/object/list/") :].strip("/")
            if bucket not in self.buckets:
                return httpx.Response(404, json={"error": "Bucket not found"})
            body = json.loads(request.read().decode("utf-8"))
            prefix = str(body.get("prefix") or "").strip("/")
            prefix_slash = f"{prefix}/" if prefix else ""

            dirs: set[str] = set()
            files: list[str] = []
            for key in sorted(self.objects.get(bucket, {}).keys()):
                if prefix_slash:
                    if not key.startswith(prefix_slash):
                        continue
                    rem = key[len(prefix_slash) :]
                else:
                    rem = key
                if "/" in rem:
                    dirs.add(rem.split("/", 1)[0])
                elif rem:
                    files.append(rem)

            entries = [{"name": d, "id": None, "metadata": None} for d in sorted(dirs)]
            entries.extend(
                {"name": f, "id": f"id-{f}", "metadata": {"size": len(self.objects[bucket][f"{prefix_slash}{f}"])}}
                for f in files
            )
            return httpx.Response(200, json=entries)

        # DELETE /storage/v1/object/{bucket}
        if path.startswith("/storage/v1/object/") and request.method == "DELETE":
            bucket = path[len("/storage/v1/object/") :].strip("/")
            body = json.loads(request.read().decode("utf-8"))
            store = self.objects.get(bucket, {})
            for key in body.get("prefixes", []):
                store.pop(key, None)
            return httpx.Response(200, json=[])

        # GET / POST /storage/v1/object/{bucket}/{key}
        if path.startswith("/storage/v1/object/"):
            rest = path[len("/storage/v1/object/") :]
            bucket, key = rest.split("/", 1)
            store = self.objects.setdefault(bucket, {})
            if request.method == "POST":
                store[key] = request.read()
                return httpx.Response(200, json={"Key": f"{bucket}/{key}"})
            if request.method == "GET":
                if key not in store:
                    return httpx.Response(400, json={"statusCode": "404", "error": "not_found"})
                return httpx.Response(200, content=store[key])

        return httpx.Response(404)


def _make_client(
    transport: _InMemorySupabaseStorageTransport,
    bucket: str = "fineco-agent",
) -> SupabaseStorageClient:
    return SupabaseStorageClient(
        supabase_url="https://demo-proj.supabase.co",
        service_role_key=transport.expected_key,
        bucket=bucket,
        transport=transport,
    )


def test_supabase_sync_uploads_db_and_workspace_and_restores_into_fresh_container(
    tmp_path: Path,
) -> None:
    transport = _InMemorySupabaseStorageTransport()
    client = _make_client(transport)

    # Container 1: SQLite WAL DB + nested workspace files
    c1_ws = tmp_path / "c1" / "workspaces"
    c1_db = c1_ws / "scholar_agent.db"
    db1 = Database(c1_db)
    db1.init_db()
    with db1.connect() as conn:
        conn.execute(
            "INSERT INTO app_settings (key, value, updated_at) VALUES (?, ?, ?)",
            ("marker", "saved-on-supabase", "2026-12-26T00:00:00+00:00"),
        )

    proj = c1_ws / "kinh-te-luong"
    (proj / "inputs").mkdir(parents=True)
    (proj / "drafts").mkdir(parents=True)
    (proj / "inputs" / "data.csv").write_text("x,y\n1,2\n", encoding="utf-8")
    (proj / "drafts" / "sec_01.md").write_text("# Kinh tế lượng\nMô hình OLS.", encoding="utf-8")

    sync1 = SupabaseStorageSync(db_path=c1_db, workspaces_dir=c1_ws, client=client)
    res1 = sync1.sync_all_sync()
    assert res1["synced"] is True
    assert res1["db_uploaded"] is True
    assert res1["files_uploaded"] == 2
    assert set(transport.objects["fineco-agent"].keys()) == {
        "fineco_agent.db",
        "_sync_manifest.json",
        "workspace/kinh-te-luong/inputs/data.csv",
        "workspace/kinh-te-luong/drafts/sec_01.md",
    }

    # Incremental re-sync with no changes -> 0 uploads
    res2 = sync1.sync_all_sync()
    assert res2["db_uploaded"] is False
    assert res2["files_uploaded"] == 0
    assert res2["files_deleted"] == 0

    # Delete a local file -> pruned on Supabase
    (proj / "inputs" / "data.csv").unlink()
    res3 = sync1.sync_all_sync()
    assert res3["files_deleted"] == 1
    assert "workspace/kinh-te-luong/inputs/data.csv" not in transport.objects["fineco-agent"]

    # Container 2 (simulating Render restart): restores DB + workspace recursively
    c2_ws = tmp_path / "c2" / "workspaces"
    c2_db = c2_ws / "scholar_agent.db"
    sync2 = SupabaseStorageSync(db_path=c2_db, workspaces_dir=c2_ws, client=client)
    restored = sync2.restore_all_sync()
    assert restored["restored"] is True
    assert restored["db_restored"] is True
    assert restored["workspace_files_restored"] == 1

    conn2 = sqlite3.connect(str(c2_db))
    row = conn2.execute("SELECT value FROM app_settings WHERE key = 'marker'").fetchone()
    conn2.close()
    assert row is not None and row[0] == "saved-on-supabase"
    assert (c2_ws / "kinh-te-luong" / "drafts" / "sec_01.md").read_text(encoding="utf-8") == (
        "# Kinh tế lượng\nMô hình OLS."
    )


def test_fastapi_lifespan_supabase_restore_and_shutdown_flush(tmp_path: Path) -> None:
    transport = _InMemorySupabaseStorageTransport()
    client = _make_client(transport)

    ws1 = tmp_path / "run1" / "workspaces"
    db1_path = ws1 / "scholar_agent.db"
    cfg1 = Settings(
        GEMINI_API_KEY="",
        APP_ACCESS_KEY="owner-secret",
        WORKSPACES_DIR=ws1,
        RUNS_DIR=tmp_path / "run1" / "runs",
        DATABASE_PATH=db1_path,
    )
    sync1 = SupabaseStorageSync(db_path=db1_path, workspaces_dir=ws1, client=client)
    app1 = create_app(settings=cfg1, storage_sync=sync1)

    auth_headers = {"Authorization": "Bearer owner-secret"}
    with TestClient(app1) as tc1:
        verified = tc1.get("/api/auth/verify", headers=auth_headers).json()
        assert verified["storage_sync"]["enabled"] is True
        assert verified["storage_sync"]["provider"] == "supabase"

        created = tc1.post(
            "/api/projects",
            headers=auth_headers,
            json={
                "title": "Kinh tế lượng ứng dụng",
                "topic": "Phân tích chuỗi thời gian",
                "target_word_count": 2000,
                "language": "vi",
            },
        )
        assert created.status_code == 201
    # Shutdown flush ran automatically
    assert "fineco_agent.db" in transport.objects["fineco-agent"]

    # Boot fresh FastAPI instance -> auto-restores project from Supabase Storage
    ws2 = tmp_path / "run2" / "workspaces"
    db2_path = ws2 / "scholar_agent.db"
    cfg2 = Settings(
        GEMINI_API_KEY="",
        APP_ACCESS_KEY="owner-secret",
        WORKSPACES_DIR=ws2,
        RUNS_DIR=tmp_path / "run2" / "runs",
        DATABASE_PATH=db2_path,
    )
    sync2 = SupabaseStorageSync(db_path=db2_path, workspaces_dir=ws2, client=client)
    app2 = create_app(settings=cfg2, storage_sync=sync2)

    with TestClient(app2) as tc2:
        projects = tc2.get("/api/projects", headers=auth_headers).json()
        assert len(projects) == 1
        assert projects[0]["title"] == "Kinh tế lượng ứng dụng"
