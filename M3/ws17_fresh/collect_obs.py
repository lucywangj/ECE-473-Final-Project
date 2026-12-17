"""Station-level guidance and observations from the Iowa Environmental Mesonet (IEM).

* MOS archive: NWS station guidance with issue times. NBS (National Blend, hourly runs),
  GFS MOS (MAV) and NAM MOS (MET), 2024 onward -> data/kalshi_ws6/mos/<STATION>_<MODEL>.csv.gz
* ASOS: hourly METAR observations (temp, dew point, wind, sky) -> data/kalshi_ws6/asos/<STATION>.csv.gz

IEM rate-limits aggressively, so requests are sequential with pauses (resumable).

    python M3/ws17_fresh/collect_obs.py
"""
import io
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ws14_agent"))
from common import DATA, STATIONS, TEST_END  # noqa: E402

UA = {"User-Agent": "ece473-coursework"}
MODELS = ["NBS", "GFS", "NAM"]
YEARS = [("2024-01-01", "2024-12-31"), ("2025-01-01", "2025-12-31"), ("2026-01-01", TEST_END)]


def get(url, tries=8):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
                txt = r.read().decode()
            if "Too many requests" in txt[:200]:
                raise RuntimeError("rate limited")
            return txt
        except Exception as e:
            print("retry", i, url[:100], e, flush=True)
            time.sleep(20 * (i + 1))
    raise RuntimeError(url)


def mos(st, model):
    out = DATA / "mos" / f"{st}_{model}.csv.gz"
    if out.exists():
        return
    icao = STATIONS[st][0]
    parts = []
    for a, b in YEARS:
        txt = get(f"https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py?station={icao}&model={model}"
                  f"&sts={a}T00:00Z&ets={b}T23:59Z&format=csv")
        parts.append(pd.read_csv(io.StringIO(txt), low_memory=False))
        time.sleep(6)
    df = pd.concat(parts)
    keep = [c for c in ("runtime", "ftime", "model", "station", "tmp", "dpt", "n_x", "txn", "xnd", "sky", "cld", "wsp") if c in df]
    out.parent.mkdir(parents=True, exist_ok=True)
    df[keep].to_csv(out, index=False, compression="gzip")
    print("mos", st, model, len(df), flush=True)


def asos(st):
    out = DATA / "asos" / f"{st}.csv.gz"
    if out.exists():
        return
    icao = STATIONS[st][0][1:]
    parts = []
    for a, b in YEARS:
        y1, m1, d1 = a.split("-")
        y2, m2, d2 = b.split("-")
        txt = get("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?"
                  f"station={icao}&data=tmpf&data=dwpf&data=sknt&data=skyc1&data=skyc2"
                  f"&year1={y1}&month1={int(m1)}&day1={int(d1)}&year2={y2}&month2={int(m2)}&day2={int(d2)}"
                  "&tz=Etc/UTC&format=onlycomma&missing=empty&trace=empty&report_type=3&report_type=4")
        parts.append(pd.read_csv(io.StringIO(txt), low_memory=False))
        time.sleep(6)
    df = pd.concat(parts)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, compression="gzip")
    print("asos", st, len(df), flush=True)


if __name__ == "__main__":
    # "mos-reverse" lets a second process work through the MOS files from the other end
    if "mos-reverse" not in sys.argv:
        for st in STATIONS:
            asos(st)
    jobs = [(st, model) for model in MODELS for st in STATIONS]
    for st, model in (reversed(jobs) if "mos-reverse" in sys.argv else jobs):
        if not (DATA / "mos" / f"{st}_{model}.csv.gz").exists():
            mos(st, model)
    print("done", flush=True)
