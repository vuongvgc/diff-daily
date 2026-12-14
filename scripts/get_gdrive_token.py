"""One-time helper to generate a Google Drive OAuth2 Refresh Token for GitHub Actions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = ["https://www.googleapis.com/auth/drive.file"]


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python scripts/get_gdrive_token.py path/to/client_secret.json")
        sys.exit(1)

    secret_path = Path(sys.argv[1])
    if not secret_path.exists():
        print(f"File not found: {secret_path}")
        sys.exit(1)

    flow = InstalledAppFlow.from_client_secrets_file(str(secret_path), SCOPES)
    creds = flow.run_local_server(port=0, access_type="offline", prompt="consent")

    raw = json.loads(secret_path.read_text(encoding="utf-8"))
    cfg = raw.get("installed") or raw.get("web") or {}

    print("\n=== Copy these 3 secrets into GitHub Actions Secrets ===")
    print(f"GDRIVE_CLIENT_ID={cfg.get('client_id', '')}")
    print(f"GDRIVE_CLIENT_SECRET={cfg.get('client_secret', '')}")
    print(f"GDRIVE_REFRESH_TOKEN={creds.refresh_token}")
    print("========================================================\n")


if __name__ == "__main__":
    main()
