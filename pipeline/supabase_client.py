"""Tiny Supabase REST client (PostgREST) using only the standard library.

Reads SUPABASE_URL and SUPABASE_SECRET_KEY from the environment or a .env file in the project root.
Writes need the secret (service-role) key; the publishable key is read-only under row-level security.
"""

import json
import math
import os
import urllib.request
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]


def load_env() -> None:
    env = PROJECT_DIR / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"'))


def _clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()[:10] if hasattr(value, "hour") and value.hour == 0 and value.minute == 0 else value.isoformat()
    if hasattr(value, "item"):  # numpy scalar
        return _clean(value.item())
    return value


class Supabase:
    def __init__(self, url: str | None = None, key: str | None = None):
        load_env()
        self.url = (url or os.environ["SUPABASE_URL"]).rstrip("/")
        self.key = key or os.environ["SUPABASE_SECRET_KEY"]

    def _request(self, method: str, path: str, body=None, prefer: str = "") -> list:
        headers = {"apikey": self.key, "Authorization": f"Bearer {self.key}",
                   "Content-Type": "application/json"}
        if prefer:
            headers["Prefer"] = prefer
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(f"{self.url}/rest/v1/{path}", data=data, method=method, headers=headers)
        with urllib.request.urlopen(request, timeout=60) as response:
            text = response.read()
            return json.loads(text) if text else []

    def upsert(self, table: str, rows: list[dict], on_conflict: str, chunk: int = 1000) -> int:
        rows = [{k: _clean(v) for k, v in row.items()} for row in rows]
        for i in range(0, len(rows), chunk):
            self._request("POST", f"{table}?on_conflict={on_conflict}", rows[i:i + chunk],
                          prefer="resolution=merge-duplicates,return=minimal")
        return len(rows)

    def select_all(self, path: str, page: int = 1000) -> list[dict]:
        """Every row of a PostgREST query (it returns at most 1,000 rows per request)."""
        rows, start = [], 0
        while True:
            headers = {"apikey": self.key, "Authorization": f"Bearer {self.key}", "Range": f"{start}-{start + page - 1}"}
            request = urllib.request.Request(f"{self.url}/rest/v1/{path}", headers=headers)
            with urllib.request.urlopen(request, timeout=60) as response:
                batch = json.loads(response.read())
            rows += batch
            if len(batch) < page:
                return rows
            start += page

    def insert(self, table: str, row: dict) -> dict:
        result = self._request("POST", table, {k: _clean(v) for k, v in row.items()}, prefer="return=representation")
        return result[0] if result else {}

    def update(self, table: str, match: str, values: dict) -> None:
        self._request("PATCH", f"{table}?{match}", {k: _clean(v) for k, v in values.items()}, prefer="return=minimal")

    def delete(self, table: str, match: str) -> None:
        self._request("DELETE", f"{table}?{match}", prefer="return=minimal")
