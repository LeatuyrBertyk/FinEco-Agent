"""Unit & integration tests for optional `APP_ACCESS_KEY` owner authentication and CORS."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_owner_access_key_protects_api_with_cors_and_allows_bearer_and_query_token(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "auth_ws"
    db_path = ws / "scholar_agent.db"
    cfg = Settings(
        GEMINI_API_KEY="",
        APP_ACCESS_KEY="my-super-secret-owner-key",
        CORS_ORIGINS="https://leatuyrbertyk.github.io",
        SUPABASE_SYNC_ENABLED=False,
        WORKSPACES_DIR=ws,
        RUNS_DIR=tmp_path / "auth_runs",
        DATABASE_PATH=db_path,
    )
    app = create_app(settings=cfg)

    with TestClient(app) as tc:
        # 1. /health stays public, flags auth_required=True, and redacts model_config
        h = tc.get("/health", headers={"Origin": "https://leatuyrbertyk.github.io"})
        assert h.status_code == 200
        assert h.headers.get("access-control-allow-origin") == "https://leatuyrbertyk.github.io"
        h_data = h.json()
        assert h_data["auth_required"] is True
        assert "model_config" not in h_data

        # 2. Unauthenticated /api/* returns 401 WITH CORS header intact
        unauth = tc.get("/api/projects", headers={"Origin": "https://leatuyrbertyk.github.io"})
        assert unauth.status_code == 401
        assert unauth.headers.get("access-control-allow-origin") == "https://leatuyrbertyk.github.io"

        # 3. Wrong Bearer token returns 401
        bad = tc.get(
            "/api/auth/verify",
            headers={"Authorization": "Bearer wrong-key"},
        )
        assert bad.status_code == 401

        # 4. Valid Bearer token succeeds and unlocks /api/auth/verify & /api/projects
        ok_verify = tc.get(
            "/api/auth/verify",
            headers={
                "Authorization": "Bearer my-super-secret-owner-key",
                "Origin": "https://leatuyrbertyk.github.io",
            },
        )
        assert ok_verify.status_code == 200
        v_data = ok_verify.json()
        assert v_data["authenticated"] is True
        assert "model_config" in v_data

        # 5. Valid ?access_key= query token works for SSE / image / export links
        ok_query = tc.get("/api/projects?access_key=my-super-secret-owner-key")
        assert ok_query.status_code == 200
        assert ok_query.json() == []
