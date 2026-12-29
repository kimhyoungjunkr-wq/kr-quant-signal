"""Upload or overwrite daily_briefing.md in Google Drive for Gemini app Scheduled Actions."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


def upload_briefing_to_gdrive(
    local_path: str | Path,
    folder_id: str,
    filename: str = "daily_briefing.md",
) -> dict:
    """Upload or overwrite `filename` inside `folder_id` on Google Drive.

    Priority:
    1. Google Drive API using `GOOGLE_DRIVE_SERVICE_ACCOUNT_JSON` (GitHub Actions recommended)
    2. Local `gdrive` CLI fallback (for devbox / authenticated local workstation)
    """
    file_path = Path(local_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Briefing file not found: {file_path}")

    sa_json = os.environ.get("GOOGLE_DRIVE_SERVICE_ACCOUNT_JSON", "").strip()
    if sa_json:
        return _upload_via_service_account(file_path, folder_id, filename, sa_json)

    if shutil.which("gdrive"):
        return _upload_via_gdrive_cli(file_path, folder_id, filename)

    logger.warning(
        "Neither GOOGLE_DRIVE_SERVICE_ACCOUNT_JSON nor gdrive CLI is available; skipping Drive upload."
    )
    return {"uploaded": False, "reason": "no_credentials"}


def _upload_via_service_account(
    file_path: Path, folder_id: str, filename: str, sa_json: str
) -> dict:
    from google.oauth2 import service_account
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    info = json.loads(sa_json)
    creds = service_account.Credentials.from_service_account_info(
        info, scopes=["https://www.googleapis.com/auth/drive.file"]
    )
    service = build("drive", "v3", credentials=creds, cache_discovery=False)

    query = f"name = '{filename}' and '{folder_id}' in parents and trashed = false"
    existing = (
        service.files()
        .list(q=query, fields="files(id, name)", pageSize=1)
        .execute()
        .get("files", [])
    )
    media = MediaFileUpload(str(file_path), mimetype="text/markdown", resumable=False)

    if existing:
        file_id = existing[0]["id"]
        updated = (
            service.files()
            .update(fileId=file_id, media_body=media, fields="id, name")
            .execute()
        )
        return {"uploaded": True, "mode": "update", "file_id": updated["id"]}

    created = (
        service.files()
        .create(
            body={"name": filename, "parents": [folder_id]},
            media_body=media,
            fields="id, name",
        )
        .execute()
    )
    return {"uploaded": True, "mode": "create", "file_id": created["id"]}


def _upload_via_gdrive_cli(file_path: Path, folder_id: str, filename: str) -> dict:
    ls_proc = subprocess.run(
        ["gdrive", "readonly", "ls", folder_id, "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    existing_id = None
    if ls_proc.returncode == 0 and ls_proc.stdout.strip():
        try:
            items = json.loads(ls_proc.stdout)
            for it in items:
                if it.get("name") == filename:
                    existing_id = it.get("id")
                    break
        except json.JSONDecodeError:
            pass

    if existing_id:
        cmd = ["gdrive", "mutate", "update", existing_id, str(file_path), "--mime-type", "text/markdown"]
    else:
        cmd = [
            "gdrive", "mutate", "upload", str(file_path),
            "--parent", folder_id, "--mime-type", "text/markdown",
        ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"gdrive CLI upload failed: {proc.stderr or proc.stdout}")
    return {"uploaded": True, "mode": "cli_update" if existing_id else "cli_create"}
