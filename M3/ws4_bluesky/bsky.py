"""Minimal Bluesky (AT Protocol) client: app-password login + post search.

Credentials come from the repo's .env (BSKY_HANDLE, BSKY_APP_PASSWORD); they are never
printed or written anywhere else.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
PDS = "https://bsky.social/xrpc"
UA = {"User-Agent": "ece473-coursework", "Accept": "application/json"}


def _env():
    vals = {}
    for line in (ROOT / ".env").read_text().splitlines():
        line = line.strip().removeprefix("export ").strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


def _ctx():
    return ssl.create_default_context(cafile="/etc/ssl/cert.pem") if Path("/etc/ssl/cert.pem").exists() else None


class Client:
    def __init__(self, min_gap=0.5):
        self.ctx, self.min_gap, self.last = _ctx(), min_gap, 0.0
        env = _env()
        body = json.dumps({"identifier": env["BSKY_HANDLE"], "password": env["BSKY_APP_PASSWORD"]}).encode()
        req = urllib.request.Request(PDS + "/com.atproto.server.createSession", data=body,
                                     headers={**UA, "Content-Type": "application/json"})
        with urllib.request.urlopen(req, context=self.ctx, timeout=30) as r:
            self.jwt = json.load(r)["accessJwt"]

    def get(self, method, **params):
        url = f"{PDS}/{method}?" + urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
        for attempt in range(5):
            wait = self.min_gap - (time.monotonic() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.monotonic()
            req = urllib.request.Request(url, headers={**UA, "Authorization": f"Bearer {self.jwt}"})
            try:
                with urllib.request.urlopen(req, context=self.ctx, timeout=30) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                if e.code == 429 or e.code >= 500:
                    time.sleep(2 ** attempt * 2)
                    continue
                raise RuntimeError(f"{method} -> HTTP {e.code}: {e.read()[:300]!r}") from None
        raise RuntimeError(f"{method}: gave up after retries")

    def search(self, q, since=None, until=None, limit=100, max_pages=5, sort="latest"):
        out, cursor = [], None
        for _ in range(max_pages):
            r = self.get("app.bsky.feed.searchPosts", q=q, since=since, until=until,
                         limit=limit, cursor=cursor, sort=sort)
            out += r.get("posts", [])
            cursor = r.get("cursor")
            if not cursor:
                break
        return out
