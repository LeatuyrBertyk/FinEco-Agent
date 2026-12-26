"""CLI helper to push local `workspaces/` + `scholar_agent.db` to Supabase Storage (or pull back).

Usage:
    python scripts/sync_supabase.py push   # Upload your local 8 projects to Supabase Storage
    python scripts/sync_supabase.py pull   # Download latest Supabase Storage snapshot to local disk
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.services.supabase_sync import SupabaseStorageClient, SupabaseStorageSync


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Push or pull FinEco Agent local SQLite DB & workspaces with Supabase Storage."
    )
    parser.add_argument(
        "action",
        choices=["push", "pull"],
        help="`push` uploads local DB & workspaces to Supabase; `pull` restores from Supabase to local.",
    )
    args = parser.parse_args()

    cfg = get_settings()
    if not cfg.has_supabase_sync_config:
        print(
            "Error: SUPABASE_URL and SUPABASE_SECRET_KEY (or SUPABASE_SERVICE_ROLE_KEY) must be set in `.env` or environment.",
            file=sys.stderr,
        )
        sys.exit(1)

    client = SupabaseStorageClient(
        supabase_url=cfg.resolved_supabase_url,
        service_role_key=cfg.supabase_service_role_key,
        bucket=cfg.supabase_bucket,
    )
    sync = SupabaseStorageSync(
        db_path=cfg.resolved_database_path,
        workspaces_dir=cfg.resolved_workspaces_dir,
        client=client,
        prefix=cfg.supabase_prefix,
        db_key_name=cfg.supabase_db_key,
        workspace_folder=cfg.supabase_workspace_folder,
    )

    if args.action == "push":
        print(f"Pushing {cfg.resolved_database_path} & {cfg.resolved_workspaces_dir} -> Supabase bucket '{cfg.supabase_bucket}'...")
        result = sync.sync_all_sync(prune_deleted=False, force_check_remote=True)
        print("Result:", result)
        if not result.get("synced"):
            sys.exit(1)
    else:
        print(f"Pulling Supabase bucket '{cfg.supabase_bucket}' -> {cfg.resolved_workspaces_dir}...")
        result = sync.restore_all_sync()
        print("Result:", result)
        if not result.get("restored"):
            sys.exit(1)


if __name__ == "__main__":
    main()
