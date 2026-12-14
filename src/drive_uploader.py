"""Google Drive uploader for daily MP3 podcasts and NotebookLM Markdown source files."""

from __future__ import annotations

import base64
import json
import logging
import mimetypes
import os
from dataclasses import dataclass
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2 import service_account
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive.file"]


@dataclass
class UploadedFileInfo:
    file_id: str
    name: str
    web_view_link: str


class GoogleDriveUploader:
    """Uploads episode .mp3 and .md files into a structured YYYY-MM-DD folder in Google Drive."""

    def __init__(self, root_folder_id: str | None = None) -> None:
        self.root_folder_id = root_folder_id or os.getenv("GDRIVE_FOLDER_ID")
        if not self.root_folder_id:
            raise ValueError("GDRIVE_FOLDER_ID is required for Google Drive upload.")
        self.creds = self._build_credentials()
        self.service = build("drive", "v3", credentials=self.creds, cache_discovery=False)

    @staticmethod
    def _build_credentials() -> Credentials:
        """Build Google Drive credentials from OAuth2 Refresh Token (personal Gmail) or Service Account."""
        client_id = os.getenv("GDRIVE_CLIENT_ID")
        client_secret = os.getenv("GDRIVE_CLIENT_SECRET")
        refresh_token = os.getenv("GDRIVE_REFRESH_TOKEN")

        if client_id and client_secret and refresh_token:
            creds = Credentials(
                token=None,
                refresh_token=refresh_token,
                token_uri="https://oauth2.googleapis.com/token",
                client_id=client_id,
                client_secret=client_secret,
                scopes=DRIVE_SCOPES,
            )
            creds.refresh(Request())
            return creds

        sa_b64 = os.getenv("GDRIVE_SERVICE_ACCOUNT_B64")
        if sa_b64:
            sa_info = json.loads(base64.b64decode(sa_b64).decode("utf-8"))
            return service_account.Credentials.from_service_account_info(
                sa_info, scopes=["https://www.googleapis.com/auth/drive"]
            )

        raise ValueError(
            "Missing Google Drive credentials. Set GDRIVE_CLIENT_ID + GDRIVE_CLIENT_SECRET + "
            "GDRIVE_REFRESH_TOKEN (recommended for personal Gmail) or GDRIVE_SERVICE_ACCOUNT_B64."
        )

    @retry(
        reraise=True,
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1.5, min=2, max=20),
    )
    def get_or_create_folder(self, folder_name: str, parent_id: str | None = None) -> tuple[str, str]:
        """Find an existing subfolder by name under parent_id, or create it. Returns (id, webViewLink)."""
        parent = parent_id or self.root_folder_id
        escaped_name = folder_name.replace("'", "\\'")
        query = (
            f"name = '{escaped_name}' and "
            f"mimeType = 'application/vnd.google-apps.folder' and "
            f"'{parent}' in parents and trashed = false"
        )
        res = (
            self.service.files()
            .list(
                q=query,
                spaces="drive",
                fields="files(id, name, webViewLink)",
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            )
            .execute()
        )
        files = res.get("files", [])
        if files:
            return files[0]["id"], files[0].get("webViewLink", "")

        metadata = {
            "name": folder_name,
            "mimeType": "application/vnd.google-apps.folder",
            "parents": [parent],
        }
        created = (
            self.service.files()
            .create(
                body=metadata,
                fields="id, webViewLink",
                supportsAllDrives=True,
            )
            .execute()
        )
        logger.info("Created Google Drive folder '%s' (id=%s)", folder_name, created["id"])
        return created["id"], created.get("webViewLink", "")

    @retry(
        reraise=True,
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=2, min=2, max=30),
    )
    def upload_or_update_file(
        self,
        local_path: Path,
        folder_id: str,
        remote_name: str | None = None,
    ) -> UploadedFileInfo:
        """Upload a local file to Google Drive; replaces existing file with the same name in folder_id."""
        if not local_path.exists():
            raise FileNotFoundError(f"Local file not found: {local_path}")

        target_name = remote_name or local_path.name
        mime_type, _ = mimetypes.guess_type(str(local_path))
        if local_path.suffix.lower() == ".md":
            mime_type = "text/markdown"
        elif local_path.suffix.lower() == ".mp3":
            mime_type = "audio/mpeg"
        mime_type = mime_type or "application/octet-stream"

        escaped_name = target_name.replace("'", "\\'")
        query = f"name = '{escaped_name}' and '{folder_id}' in parents and trashed = false"
        existing = (
            self.service.files()
            .list(
                q=query,
                spaces="drive",
                fields="files(id, name)",
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            )
            .execute()
            .get("files", [])
        )

        media = MediaFileUpload(str(local_path), mimetype=mime_type, resumable=True)

        if existing:
            file_id = existing[0]["id"]
            updated = (
                self.service.files()
                .update(
                    fileId=file_id,
                    media_body=media,
                    fields="id, name, webViewLink",
                    supportsAllDrives=True,
                )
                .execute()
            )
            logger.info("Updated existing Drive file: %s (id=%s)", target_name, updated["id"])
            return UploadedFileInfo(
                file_id=updated["id"],
                name=updated["name"],
                web_view_link=updated.get("webViewLink", ""),
            )

        body = {"name": target_name, "parents": [folder_id]}
        created = (
            self.service.files()
            .create(
                body=body,
                media_body=media,
                fields="id, name, webViewLink",
                supportsAllDrives=True,
            )
            .execute()
        )
        logger.info("Uploaded new Drive file: %s (id=%s)", target_name, created["id"])
        return UploadedFileInfo(
            file_id=created["id"],
            name=created["name"],
            web_view_link=created.get("webViewLink", ""),
        )

    def upload_daily_bundle(
        self,
        date_str: str,
        files_to_upload: list[Path],
    ) -> tuple[str, list[UploadedFileInfo]]:
        """Create/reuse YYYY-MM-DD folder in Drive and upload all episode MP3 + MD files."""
        daily_folder_id, folder_link = self.get_or_create_folder(date_str)
        uploaded: list[UploadedFileInfo] = []
        for fpath in sorted(files_to_upload):
            info = self.upload_or_update_file(fpath, folder_id=daily_folder_id)
            uploaded.append(info)
        return folder_link, uploaded
