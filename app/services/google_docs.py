"""Google Docs / Google Drive API v3 local OAuth 2.0 integration for Stage 6 export."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from google.auth.transport.requests import Request as GoogleAuthRequest
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from pydantic import BaseModel

from app.config import Settings, WorkspacePaths, get_settings
from app.database import Database
from app.schemas.profile import ProfessorProfile
from app.schemas.project import Project
from app.services.exporters import export_docx

logger = logging.getLogger(__name__)

GOOGLE_DRIVE_FILE_SCOPE = "https://www.googleapis.com/auth/drive.file"
GOOGLE_SCOPES = [GOOGLE_DRIVE_FILE_SCOPE]
GOOGLE_DOC_MIME_TYPE = "application/vnd.google-apps.document"
DOCX_MIME_TYPE = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)

GOOGLE_SETUP_INSTRUCTIONS = (
    "Google OAuth credentials not found at `.secrets/google_credentials.json`. "
    "Create an OAuth 2.0 Client ID (Desktop or Web application) in Google Cloud Console, "
    "enable the Google Drive API, add `http://localhost:8000/api/auth/google/callback` as an "
    "Authorized redirect URI, and save the downloaded JSON file to `.secrets/google_credentials.json`."
)


class GoogleAuthError(RuntimeError):
    """Base error for Google OAuth and Drive synchronization failures."""


class GoogleCredentialsMissingError(GoogleAuthError):
    """Raised when `.secrets/google_credentials.json` is not configured."""


class GoogleNotConnectedError(GoogleAuthError):
    """Raised when no valid local Google OAuth token exists."""


class GoogleAuthStatus(BaseModel):
    """Status payload returned by `GET /api/auth/google/status`."""

    configured: bool
    connected: bool
    email: str | None = None
    credentials_path: str = ".secrets/google_credentials.json"
    redirect_uri: str = "http://localhost:8000/api/auth/google/callback"
    setup_instructions: str | None = None


class GoogleDocsSyncResult(BaseModel):
    """Result payload returned by `POST /api/projects/{id}/export/google-docs`."""

    doc_id: str
    doc_url: str
    updated: bool
    project_id: str
    title: str


def _enable_local_insecure_transport(redirect_uri: str) -> None:
    """Allow `http://localhost` / `http://127.0.0.1` OAuth callbacks in local dev."""
    lowered = redirect_uri.lower()
    if lowered.startswith(("http://localhost:", "http://127.0.0.1:")):
        os.environ["OAUTHLIB_INSECURE_TRANSPORT"] = "1"


def _default_redirect_uri(settings: Settings) -> str:
    return f"http://localhost:{settings.port}/api/auth/google/callback"


class GoogleDocsService:
    """Manages local OAuth 2.0 credentials and Google Docs sync via Drive API v3."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        drive_service_factory: Callable[[Any], Any] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._drive_service_factory = drive_service_factory
        self._pending_flows: dict[str, dict[str, str | None]] = {}

    @property
    def credentials_path(self) -> Path:
        return self.settings.google_credentials_path

    @property
    def token_path(self) -> Path:
        return self.settings.google_token_path

    @property
    def default_redirect_uri(self) -> str:
        return _default_redirect_uri(self.settings)

    def is_configured(self) -> bool:
        """Return True if `.secrets/google_credentials.json` exists and has valid OAuth client keys."""
        if not self.credentials_path.is_file():
            return False
        try:
            payload = json.loads(self.credentials_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        return isinstance(payload, dict) and (
            "installed" in payload or "web" in payload
        )

    def load_credentials(self) -> Credentials | None:
        """Load local OAuth token, refreshing silently if expired and refreshable."""
        if not self.token_path.is_file():
            return None
        try:
            creds = Credentials.from_authorized_user_file(
                str(self.token_path),
                scopes=GOOGLE_SCOPES,
            )
        except Exception as exc:
            logger.warning("Failed to parse Google OAuth token file: %s", exc)
            return None

        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(GoogleAuthRequest())
                self._save_credentials(creds)
            except Exception as exc:
                logger.warning("Failed to refresh expired Google OAuth token: %s", exc)
                return None

        if creds and creds.valid:
            return creds
        return None

    def _save_credentials(self, creds: Credentials) -> None:
        self.token_path.parent.mkdir(parents=True, exist_ok=True)
        self.token_path.write_text(creds.to_json(), encoding="utf-8")
        try:
            os.chmod(self.token_path, 0o600)
        except OSError:
            pass

    def _build_drive_service(self, creds: Any) -> Any:
        if self._drive_service_factory is not None:
            return self._drive_service_factory(creds)
        return build("drive", "v3", credentials=creds, cache_discovery=False)

    def _fetch_connected_email(self, creds: Any) -> str | None:
        try:
            service = self._build_drive_service(creds)
            about = service.about().get(fields="user(emailAddress)").execute()
            user = about.get("user") if isinstance(about, dict) else None
            if isinstance(user, dict) and user.get("emailAddress"):
                return str(user["emailAddress"])
        except Exception as exc:
            logger.debug("Could not query Google Drive user email: %s", exc)
        return None

    def get_status(self) -> GoogleAuthStatus:
        """Return non-crashing Google Docs OAuth configuration & connection status."""
        configured = self.is_configured()
        if not configured:
            return GoogleAuthStatus(
                configured=False,
                connected=False,
                email=None,
                credentials_path=str(self.credentials_path),
                redirect_uri=self.default_redirect_uri,
                setup_instructions=GOOGLE_SETUP_INSTRUCTIONS,
            )

        creds = self.load_credentials()
        if creds is None:
            return GoogleAuthStatus(
                configured=True,
                connected=False,
                email=None,
                credentials_path=str(self.credentials_path),
                redirect_uri=self.default_redirect_uri,
                setup_instructions=None,
            )

        email = self._fetch_connected_email(creds)
        return GoogleAuthStatus(
            configured=True,
            connected=True,
            email=email,
            credentials_path=str(self.credentials_path),
            redirect_uri=self.default_redirect_uri,
            setup_instructions=None,
        )

    def create_authorization_url(
        self,
        *,
        redirect_uri: str | None = None,
    ) -> tuple[str, str]:
        """Initialize OAuth 2.0 flow with minimal `drive.file` scope and return `(auth_url, state)`."""
        if not self.is_configured():
            raise GoogleCredentialsMissingError(GOOGLE_SETUP_INSTRUCTIONS)

        uri = redirect_uri or self.default_redirect_uri
        _enable_local_insecure_transport(uri)
        flow = Flow.from_client_secrets_file(
            str(self.credentials_path),
            scopes=GOOGLE_SCOPES,
            redirect_uri=uri,
        )
        auth_url, state = flow.authorization_url(
            access_type="offline",
            include_granted_scopes="true",
            prompt="consent",
        )
        self._pending_flows[state] = {
            "redirect_uri": uri,
            "code_verifier": getattr(flow, "code_verifier", None),
        }
        return str(auth_url), str(state)

    def handle_oauth_callback(
        self,
        *,
        code: str,
        state: str | None = None,
        redirect_uri: str | None = None,
    ) -> GoogleAuthStatus:
        """Exchange the OAuth callback authorization code for tokens and save locally."""
        if not self.is_configured():
            raise GoogleCredentialsMissingError(GOOGLE_SETUP_INSTRUCTIONS)

        pending = self._pending_flows.pop(state, None) if state else None
        uri = (
            redirect_uri
            or (pending.get("redirect_uri") if pending else None)
            or self.default_redirect_uri
        )
        _enable_local_insecure_transport(uri)

        flow = Flow.from_client_secrets_file(
            str(self.credentials_path),
            scopes=GOOGLE_SCOPES,
            state=state,
            redirect_uri=uri,
        )
        if pending and pending.get("code_verifier"):
            flow.code_verifier = pending["code_verifier"]

        flow.fetch_token(code=code)
        self._save_credentials(flow.credentials)
        return self.get_status()

    def disconnect(self) -> bool:
        """Delete local OAuth token `.secrets/google_token.json`."""
        self._pending_flows.clear()
        if self.token_path.is_file():
            self.token_path.unlink()
            return True
        return False

    def sync_project_to_google_docs(
        self,
        *,
        project: Project,
        workspace: WorkspacePaths,
        db: Database,
        profile: ProfessorProfile | None = None,
        create_new: bool = False,
        drive_service: Any | None = None,
    ) -> GoogleDocsSyncResult:
        """Export latest `.docx` and create or update the project's Google Doc via Drive API v3."""
        # Always pull fresh project state from SQLite to ensure `google_doc_id` is current.
        persisted_project = db.get_project(project.id) or project

        # 1. Ensure fresh `output/final_essay.docx` from Single Source of Truth
        docx_result = export_docx(
            project=persisted_project,
            workspace=workspace,
            profile=profile,
            settings=self.settings,
        )
        docx_path = Path(docx_result.docx_path)

        # 2. Obtain Drive API v3 service client
        if drive_service is not None:
            service = drive_service
        elif self._drive_service_factory is not None:
            service = self._drive_service_factory(self.load_credentials())
        else:
            if not self.is_configured():
                raise GoogleCredentialsMissingError(GOOGLE_SETUP_INSTRUCTIONS)
            creds = self.load_credentials()
            if creds is None:
                raise GoogleNotConnectedError(
                    "Google Docs is not connected. Authorize via `/api/auth/google/connect` first."
                )
            service = self._build_drive_service(creds)

        media_body = MediaFileUpload(
            str(docx_path),
            mimetype=DOCX_MIME_TYPE,
            resumable=True,
        )

        # 3. Update existing Google Doc or create a new one
        existing_doc_id = persisted_project.google_doc_id
        if existing_doc_id and not create_new:
            response = (
                service.files()
                .update(
                    fileId=existing_doc_id,
                    body={"name": persisted_project.title},
                    media_body=media_body,
                    fields="id, webViewLink",
                )
                .execute()
            )
            doc_id = str(response.get("id") or existing_doc_id)
            doc_url = str(
                response.get("webViewLink")
                or persisted_project.google_doc_url
                or f"https://docs.google.com/document/d/{doc_id}/edit"
            )
            db.update_project_google_doc(persisted_project.id, doc_id, doc_url)
            return GoogleDocsSyncResult(
                doc_id=doc_id,
                doc_url=doc_url,
                updated=True,
                project_id=persisted_project.id,
                title=persisted_project.title,
            )

        response = (
            service.files()
            .create(
                body={
                    "name": persisted_project.title,
                    "mimeType": GOOGLE_DOC_MIME_TYPE,
                },
                media_body=media_body,
                fields="id, webViewLink",
            )
            .execute()
        )
        doc_id = str(response["id"])
        doc_url = str(
            response.get("webViewLink")
            or f"https://docs.google.com/document/d/{doc_id}/edit"
        )
        db.update_project_google_doc(persisted_project.id, doc_id, doc_url)
        return GoogleDocsSyncResult(
            doc_id=doc_id,
            doc_url=doc_url,
            updated=False,
            project_id=persisted_project.id,
            title=persisted_project.title,
        )
