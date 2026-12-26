"""Supabase Storage persistent sync for SQLite (`fineco_agent.db`) and `workspace/`.

Designed for free, stateless cloud runtimes (such as Render Free Web Services) paired
with Supabase Storage's free 1 GB tier (GitHub login, no credit card required):
- Zero extra third-party dependencies (uses `httpx` + stdlib `sqlite3.backup()`).
- Restores `fineco_agent.db` and `workspace/**` from a private Supabase bucket on startup.
- Incrementally syncs modified/new/deleted files and WAL-safe SQLite snapshots via
  debounced post-write hooks, periodic background checks, and graceful SIGTERM flush.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import hashlib
import json
import logging
import mimetypes
import shutil
import sqlite3
import tempfile
import threading
import urllib.parse
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_IGNORED_FILENAMES = frozenset({".DS_Store", "Thumbs.db", ".gitkeep"})
_MANIFEST_FILENAME = "_sync_manifest.json"


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _encode_object_path(path: str) -> str:
    return urllib.parse.quote(path.lstrip("/"), safe="/-_.~")


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class SupabaseStorageClient:
    """Lightweight REST client for Supabase Storage v1 (private bucket with service-role/secret key)."""

    def __init__(
        self,
        *,
        supabase_url: str,
        service_role_key: str,
        bucket: str = "fineco-agent",
        timeout_sec: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.supabase_url = supabase_url.strip().rstrip("/")
        self.service_role_key = service_role_key.strip()
        self.bucket = bucket.strip().strip("/") or "fineco-agent"
        self.timeout_sec = timeout_sec
        self._transport = transport

        parsed = urllib.parse.urlparse(self.supabase_url)
        if not parsed.scheme or not parsed.netloc:
            raise ValueError(f"Invalid SUPABASE_URL: {supabase_url!r}")

        self._shared_client: httpx.Client | None = None

    @property
    def _base(self) -> str:
        return f"{self.supabase_url}/storage/v1"

    @property
    def _is_legacy_jwt(self) -> bool:
        """Legacy `service_role` keys are 3-segment JWTs; new `sb_secret_*` keys are opaque."""
        key = self.service_role_key
        return key.count(".") == 2 and not key.startswith("sb_")

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        # New `sb_secret_*` keys must ONLY use `apikey` (sending them in `Authorization: Bearer` triggers Invalid JWT 401).
        headers: dict[str, str] = {"apikey": self.service_role_key}
        if self._is_legacy_jwt:
            headers["Authorization"] = f"Bearer {self.service_role_key}"
        if extra:
            headers.update(extra)
        return headers

    def _client(self) -> httpx.Client:
        if self._shared_client is None or self._shared_client.is_closed:
            timeout = httpx.Timeout(
                connect=20.0,
                read=self.timeout_sec,
                write=self.timeout_sec,
                pool=20.0,
            )
            limits = httpx.Limits(max_connections=16, max_keepalive_connections=16)
            self._shared_client = httpx.Client(
                timeout=timeout,
                limits=limits,
                transport=self._transport,
            )
        return self._shared_client

    def ensure_bucket(self) -> None:
        """Create the private bucket if it does not already exist (idempotent)."""
        client = self._client()
        resp = client.post(
            f"{self._base}/bucket",
            headers=self._headers({"Content-Type": "application/json"}),
            json={"id": self.bucket, "name": self.bucket, "public": False},
        )
        if resp.status_code in (200, 201, 409):
            return
        # Supabase sometimes returns 400 with "already exists"
        if resp.status_code == 400 and "exist" in resp.text.lower():
            return
        resp.raise_for_status()

    def list_objects_recursive(self, prefix: str = "") -> list[str]:
        """Recursively list all object keys under `prefix` in the bucket."""
        clean_prefix = prefix.strip("/")
        found: list[str] = []
        queue: list[str] = [clean_prefix]
        client = self._client()

        while queue:
            current_prefix = queue.pop(0)
            offset = 0
            limit = 1000
            while True:
                resp = client.post(
                    f"{self._base}/object/list/{urllib.parse.quote(self.bucket, safe='')}",
                    headers=self._headers({"Content-Type": "application/json"}),
                    json={
                        "prefix": current_prefix,
                        "limit": limit,
                        "offset": offset,
                        "sortBy": {"column": "name", "order": "asc"},
                    },
                )
                if resp.status_code == 404:
                    return found
                resp.raise_for_status()
                entries = resp.json()
                if not isinstance(entries, list) or not entries:
                    break

                for item in entries:
                    if not isinstance(item, dict):
                        continue
                    name = str(item.get("name") or "").strip("/")
                    if not name or name == ".emptyFolderPlaceholder":
                        continue
                    full_key = f"{current_prefix}/{name}" if current_prefix else name
                    # Supabase marks virtual directories with id=None and metadata=None
                    if item.get("id") is None and item.get("metadata") is None:
                        queue.append(full_key)
                    else:
                        found.append(full_key)

                if len(entries) < limit:
                    break
                offset += limit

        return found

    def download_object(self, key: str) -> bytes | None:
        """Download object bytes from the private bucket, returning `None` if not found."""
        url = f"{self._base}/object/{urllib.parse.quote(self.bucket, safe='')}/{_encode_object_path(key)}"
        client = self._client()
        for attempt in range(3):
            try:
                resp = client.get(url, headers=self._headers())
                if resp.status_code == 404:
                    return None
                if resp.status_code == 400 and (
                    "not_found" in resp.text.lower() or "not found" in resp.text.lower()
                ):
                    return None
                resp.raise_for_status()
                return resp.content
            except (httpx.TimeoutException, httpx.TransportError):
                if attempt == 2:
                    raise
        return None

    def upload_object(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str | None = None,
    ) -> None:
        """Create or overwrite (`x-upsert: true`) an object in the bucket with retries."""
        guessed_ct = content_type or mimetypes.guess_type(key)[0] or "application/octet-stream"
        url = f"{self._base}/object/{urllib.parse.quote(self.bucket, safe='')}/{_encode_object_path(key)}"
        client = self._client()
        for attempt in range(3):
            try:
                resp = client.post(
                    url,
                    headers=self._headers(
                        {
                            "Content-Type": guessed_ct,
                            "x-upsert": "true",
                        }
                    ),
                    content=data,
                )
                resp.raise_for_status()
                return
            except (httpx.TimeoutException, httpx.TransportError):
                if attempt == 2:
                    raise

    def delete_objects(self, keys: list[str]) -> None:
        """Batch-delete object keys from the bucket (ignores empty list or 404)."""
        clean_keys = [k.lstrip("/") for k in keys if k and k.strip()]
        if not clean_keys:
            return
        url = f"{self._base}/object/{urllib.parse.quote(self.bucket, safe='')}"
        client = self._client()
        resp = client.request(
            "DELETE",
            url,
            headers=self._headers({"Content-Type": "application/json"}),
            json={"prefixes": clean_keys},
        )
        if resp.status_code not in (200, 204, 404):
            resp.raise_for_status()


class SupabaseStorageSync:
    """Manages startup restore & incremental backup of `fineco_agent.db` + `workspace/` on Supabase Storage."""

    def __init__(
        self,
        *,
        db_path: Path,
        workspaces_dir: Path,
        client: SupabaseStorageClient | None = None,
        prefix: str = "",
        db_key_name: str = "fineco_agent.db",
        workspace_folder: str = "workspace",
        sync_interval_sec: float = 30.0,
    ) -> None:
        self.db_path = Path(db_path)
        self.workspaces_dir = Path(workspaces_dir)
        self.client = client
        self.prefix = prefix.strip().strip("/")
        self.db_key_name = db_key_name.strip().lstrip("/") or "fineco_agent.db"
        self.workspace_folder = workspace_folder.strip().strip("/") or "workspace"
        self.sync_interval_sec = max(5.0, float(sync_interval_sec))

        self._lock = threading.Lock()
        self._remote_md5s: dict[str, str] = {}
        self._last_db_md5: str = ""
        self._last_restore_at: str | None = None
        self._last_sync_at: str | None = None
        self._last_error: str | None = None
        self._synced_files_count: int = 0

        self._debounced_task: asyncio.Task[Any] | None = None
        self._periodic_task: asyncio.Task[Any] | None = None

    @property
    def enabled(self) -> bool:
        return self.client is not None

    @property
    def db_remote_key(self) -> str:
        return f"{self.prefix}/{self.db_key_name}" if self.prefix else self.db_key_name

    @property
    def manifest_remote_key(self) -> str:
        return f"{self.prefix}/{_MANIFEST_FILENAME}" if self.prefix else _MANIFEST_FILENAME

    @property
    def workspace_remote_prefix(self) -> str:
        base = f"{self.prefix}/{self.workspace_folder}" if self.prefix else self.workspace_folder
        return f"{base}/"

    def status_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "provider": "supabase",
            "bucket": self.client.bucket if self.client else None,
            "db_key": self.db_remote_key,
            "workspace_prefix": self.workspace_remote_prefix,
            "last_restore_at": self._last_restore_at,
            "last_sync_at": self._last_sync_at,
            "synced_files": self._synced_files_count,
            "last_error": self._last_error,
        }

    def _iter_local_workspace_files(self) -> dict[str, Path]:
        """Return `{remote_key: local_path}` for all workspace files (excluding SQLite DB files)."""
        files: dict[str, Path] = {}
        if not self.workspaces_dir.is_dir():
            return files

        db_resolved = self.db_path.resolve()
        ws_root = self.workspaces_dir.resolve()
        ws_prefix = self.workspace_remote_prefix

        for path in sorted(ws_root.rglob("*")):
            if not path.is_file():
                continue
            name = path.name
            if name in _IGNORED_FILENAMES:
                continue
            if name.endswith((".db", ".db-wal", ".db-shm", ".sqlite", ".sqlite3")):
                continue
            try:
                if path.resolve() == db_resolved:
                    continue
            except OSError:
                continue
            rel_posix = path.relative_to(ws_root).as_posix()
            # Skip transient Typst SVG preview cache (auto-recompiled from final_essay.typ on demand)
            if "/output/preview/" in f"/{rel_posix}":
                continue
            files[f"{ws_prefix}{rel_posix}"] = path
        return files

    def _snapshot_sqlite_bytes(self) -> bytes | None:
        """Create an atomic, WAL-consistent SQLite snapshot via `sqlite3.Connection.backup()`."""
        if not self.db_path.is_file():
            return None
        tmp_dir = Path(tempfile.mkdtemp(prefix="fineco_supa_db_"))
        snap_path = tmp_dir / "snapshot.db"
        try:
            src = sqlite3.connect(str(self.db_path), timeout=30.0)
            dst = sqlite3.connect(str(snap_path))
            try:
                src.backup(dst)
                dst.commit()
            finally:
                dst.close()
                src.close()
            return snap_path.read_bytes()
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def _load_remote_manifest(self) -> dict[str, str]:
        if not self.client:
            return {}
        raw = self.client.download_object(self.manifest_remote_key)
        if not raw:
            return {}
        try:
            parsed = json.loads(raw.decode("utf-8"))
            if isinstance(parsed, dict):
                return {str(k): str(v) for k, v in parsed.items()}
        except Exception:
            pass
        return {}

    def restore_all_sync(self) -> dict[str, Any]:
        """Download `fineco_agent.db` and `workspace/**` from Supabase Storage into local disk."""
        if not self.client:
            return {"restored": False, "reason": "supabase_disabled"}

        with self._lock:
            restored_db = False
            restored_files = 0
            try:
                self.client.ensure_bucket()
                manifest = self._load_remote_manifest()

                # 1. Restore SQLite database (`fineco_agent.db`)
                db_bytes = self.client.download_object(self.db_remote_key)
                if db_bytes:
                    self.db_path.parent.mkdir(parents=True, exist_ok=True)
                    for suffix in ("-wal", "-shm"):
                        sidecar = Path(f"{self.db_path}{suffix}")
                        if sidecar.exists():
                            sidecar.unlink(missing_ok=True)
                    tmp_db = self.db_path.with_suffix(".db.supatmp")
                    tmp_db.write_bytes(db_bytes)
                    tmp_db.replace(self.db_path)
                    self._last_db_md5 = hashlib.md5(db_bytes).hexdigest()
                    self._remote_md5s[self.db_remote_key] = self._last_db_md5
                    restored_db = True

                # 2. Restore `workspace/**` files in parallel (8 concurrent workers for fast Render boot)
                ws_prefix = self.workspace_remote_prefix
                remote_keys = self.client.list_objects_recursive(prefix=ws_prefix.rstrip("/"))
                self.workspaces_dir.mkdir(parents=True, exist_ok=True)
                ws_resolved = self.workspaces_dir.resolve()

                to_download: list[tuple[str, Path]] = []
                for key in remote_keys:
                    if not key.startswith(ws_prefix) or key.endswith("/"):
                        continue
                    rel = key[len(ws_prefix) :].lstrip("/")
                    if not rel or ".." in Path(rel).parts:
                        continue
                    target = (self.workspaces_dir / rel).resolve()
                    try:
                        target.relative_to(ws_resolved)
                    except ValueError:
                        continue

                    expected_md5 = manifest.get(key, "")
                    if target.is_file() and expected_md5 and _md5_file(target) == expected_md5:
                        self._remote_md5s[key] = expected_md5
                        continue
                    to_download.append((key, target))

                def _download_one(item: tuple[str, Path]) -> tuple[str, str | None]:
                    key, target = item
                    assert self.client is not None
                    blob = self.client.download_object(key)
                    if blob is None:
                        return key, None
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(blob)
                    return key, hashlib.md5(blob).hexdigest()

                if to_download:
                    workers = min(8, len(to_download))
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        for key, md5_val in pool.map(_download_one, to_download):
                            if md5_val is not None:
                                self._remote_md5s[key] = md5_val
                                restored_files += 1

                self._synced_files_count = len(self._iter_local_workspace_files())
                self._last_restore_at = _utc_now_iso()
                self._last_error = None
                logger.info(
                    "Restored from Supabase bucket '%s': db=%s (%s), workspace_files=%d",
                    self.client.bucket,
                    restored_db,
                    self.db_remote_key,
                    restored_files,
                )
                return {
                    "restored": True,
                    "db_restored": restored_db,
                    "workspace_files_restored": restored_files,
                }
            except Exception as exc:
                self._last_error = str(exc)
                logger.warning("Failed to restore state from Supabase Storage: %s", exc)
                return {"restored": False, "error": str(exc)}

    def sync_all_sync(self, *, prune_deleted: bool = True, force_check_remote: bool = False) -> dict[str, Any]:
        """Incrementally upload `fineco_agent.db` + modified `workspace/**` files to Supabase Storage."""
        if not self.client:
            return {"synced": False, "reason": "supabase_disabled"}

        with self._lock:
            uploaded_db = False
            uploaded_files = 0
            deleted_files = 0
            try:
                self.client.ensure_bucket()
                if force_check_remote and not self._remote_md5s:
                    self._remote_md5s.update(self._load_remote_manifest())
                    self._last_db_md5 = self._remote_md5s.get(self.db_remote_key, "")

                # 1. Atomic SQLite snapshot -> `fineco_agent.db`
                db_bytes = self._snapshot_sqlite_bytes()
                if db_bytes is not None:
                    db_md5 = hashlib.md5(db_bytes).hexdigest()
                    if db_md5 != self._last_db_md5:
                        self.client.upload_object(
                            self.db_remote_key,
                            db_bytes,
                            content_type="application/octet-stream",
                        )
                        self._last_db_md5 = db_md5
                        self._remote_md5s[self.db_remote_key] = db_md5
                        uploaded_db = True

                # 2. Incremental upload of `workspace/**` (checkpoint manifest every 25 files)
                local_files = self._iter_local_workspace_files()
                for key, local_path in local_files.items():
                    if not local_path.is_file():
                        continue
                    local_md5 = _md5_file(local_path)
                    if self._remote_md5s.get(key) == local_md5:
                        continue
                    blob = local_path.read_bytes()
                    self.client.upload_object(key, blob)
                    self._remote_md5s[key] = local_md5
                    uploaded_files += 1
                    if uploaded_files % 25 == 0:
                        self.client.upload_object(
                            self.manifest_remote_key,
                            json.dumps(
                                self._remote_md5s, ensure_ascii=False, sort_keys=True
                            ).encode("utf-8"),
                            content_type="application/json",
                        )

                # 3. Prune deleted workspace files from Supabase Storage
                if prune_deleted:
                    ws_prefix = self.workspace_remote_prefix
                    stale_keys = [
                        k
                        for k in list(self._remote_md5s.keys())
                        if k.startswith(ws_prefix) and k not in local_files
                    ]
                    if stale_keys:
                        self.client.delete_objects(stale_keys)
                        for stale_key in stale_keys:
                            self._remote_md5s.pop(stale_key, None)
                        deleted_files = len(stale_keys)

                # 4. Persist compact MD5 manifest when anything changed
                if uploaded_db or uploaded_files or deleted_files:
                    manifest_bytes = json.dumps(
                        self._remote_md5s, ensure_ascii=False, sort_keys=True
                    ).encode("utf-8")
                    self.client.upload_object(
                        self.manifest_remote_key,
                        manifest_bytes,
                        content_type="application/json",
                    )

                self._synced_files_count = len(local_files)
                self._last_sync_at = _utc_now_iso()
                self._last_error = None

                if uploaded_db or uploaded_files or deleted_files:
                    logger.info(
                        "Synced to Supabase bucket '%s': db=%s, uploaded=%d, deleted=%d",
                        self.client.bucket,
                        uploaded_db,
                        uploaded_files,
                        deleted_files,
                    )
                return {
                    "synced": True,
                    "db_uploaded": uploaded_db,
                    "files_uploaded": uploaded_files,
                    "files_deleted": deleted_files,
                }
            except Exception as exc:
                self._last_error = str(exc)
                logger.warning("Failed to sync state to Supabase Storage: %s", exc)
                return {"synced": False, "error": str(exc)}

    def schedule_sync(self, delay_sec: float = 2.0) -> None:
        """Schedule a debounced async background sync onto the running event loop."""
        if not self.enabled:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        if self._debounced_task is not None and not self._debounced_task.done():
            return

        async def _debounced() -> None:
            try:
                await asyncio.sleep(max(0.2, delay_sec))
                await asyncio.to_thread(self.sync_all_sync)
            except asyncio.CancelledError:
                return

        self._debounced_task = loop.create_task(_debounced(), name="supabase-debounced-sync")

    def start_periodic_sync(self) -> None:
        """Start periodic incremental sync (captures long-running pipeline writes automatically)."""
        if not self.enabled:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._periodic_task is not None and not self._periodic_task.done():
            return

        async def _loop() -> None:
            while True:
                try:
                    await asyncio.sleep(self.sync_interval_sec)
                    await asyncio.to_thread(self.sync_all_sync)
                except asyncio.CancelledError:
                    break
                except Exception as exc:
                    logger.warning("Periodic Supabase sync error: %s", exc)

        self._periodic_task = loop.create_task(_loop(), name="supabase-periodic-sync")

    async def stop_and_flush(self) -> dict[str, Any]:
        """Cancel background sync timers and perform a final flush on graceful shutdown."""
        for task in (self._debounced_task, self._periodic_task):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._debounced_task = None
        self._periodic_task = None
        if not self.enabled:
            return {"synced": False, "reason": "supabase_disabled"}
        return await asyncio.to_thread(self.sync_all_sync)
