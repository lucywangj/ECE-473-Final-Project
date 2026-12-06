"""Download timestamped tennis news articles (2025-05 .. 2026-11) from WordPress sites
whose robots.txt allows it, via the public WP REST API (/wp-json/wp/v2/posts).

Sources (robots.txt checked 2026-12-06: no Disallow covering /wp-json/ or /):
  * ubitennis.net (English edition of Ubitennis)   ~100 posts / month
  * tennisnow.com                                   ~180 posts / month
Not used: Google News RSS (/rss is disallowed by robots.txt), GDELT DOC API (rate-limited
us on every request), tennishead/tennis365 (REST API 401/403), sites whose robots.txt
disallows crawling.

Each record keeps the WordPress `date_gmt` (publish time, UTC) and `modified_gmt`.
Raw JSON pages are stored under data/news/raw/<site>/ (git-ignored); a flat table goes to
data/news/articles.pkl. Polite: one request every 3 s, generic User-Agent.

Run from the repo root:  .venv/bin/python M3/ws1_news/fetch_news.py
"""
from __future__ import annotations

import html
import json
import re
import subprocess
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
NEWS = ROOT / "data/news"
SITES = {"ubitennis": "https://www.ubitennis.net", "tennisnow": "https://www.tennisnow.com"}
UA = "ece473-coursework"
FIELDS = "id,date_gmt,modified_gmt,link,title,excerpt,content"


def get(url: str) -> tuple[int, str, str]:
    hdr = NEWS / "_last_headers.txt"
    r = subprocess.run(["curl", "-s", "-m", "60", "-A", UA, "-D", str(hdr), "-o", "-", url],
                       capture_output=True)
    head = hdr.read_text(errors="replace") if hdr.exists() else ""
    blocks = [b for b in re.split(r"\r?\n\r?\n", head) if b.startswith("HTTP/")]
    head = blocks[-1] if blocks else ""
    code = int(head.split()[1]) if head else 0
    return code, head, r.stdout.decode("utf-8", errors="replace")


def strip_html(s: str) -> str:
    s = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", s, flags=re.S | re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def fetch_site(name: str, base: str, months: list[pd.Period]):
    out = NEWS / "raw" / name
    out.mkdir(parents=True, exist_ok=True)
    for m in months:
        page = 1
        while True:
            f = out / f"{m}_p{page}.json"
            if not f.exists():
                a = m.start_time.strftime("%Y-%m-%dT00:00:00")
                b = (m + 1).start_time.strftime("%Y-%m-%dT00:00:00")
                url = (f"{base}/wp-json/wp/v2/posts?after={a}&before={b}&per_page=100&page={page}"
                       f"&orderby=date&order=asc&_fields={FIELDS}")
                code, head, body = get(url)
                time.sleep(3)
                if code == 400:  # past the last page
                    break
                if code != 200 or not body.lstrip().startswith("["):
                    print(name, m, page, "HTTP", code, body[:100])
                    break
                f.write_text(body)
                tp = re.search(r"x-wp-totalpages:\s*(\d+)", head, re.I)
                (out / f"{m}_pages.txt").write_text(tp.group(1) if tp else "1")
            npages = int((out / f"{m}_pages.txt").read_text()) if (out / f"{m}_pages.txt").exists() else 1
            if page >= npages:
                break
            page += 1
        print(name, m, "done", flush=True)


def build_table() -> pd.DataFrame:
    rows = []
    for name in SITES:
        for f in sorted((NEWS / "raw" / name).glob("*_p*.json")):
            for p in json.loads(f.read_text()):
                rows.append(dict(site=name, id=p["id"], link=p["link"],
                                 published=pd.Timestamp(p["date_gmt"]), modified=pd.Timestamp(p["modified_gmt"]),
                                 title=strip_html(p["title"]["rendered"]),
                                 text=strip_html(p["content"]["rendered"])))
    a = pd.DataFrame(rows).drop_duplicates(["site", "id"]).sort_values("published").reset_index(drop=True)
    a.to_pickle(NEWS / "articles.pkl")
    return a


if __name__ == "__main__":
    months = list(pd.period_range("2025-05", "2026-11", freq="M"))
    for name, base in SITES.items():
        fetch_site(name, base, months)
    a = build_table()
    print(a.groupby("site").size(), a.published.min(), a.published.max())
