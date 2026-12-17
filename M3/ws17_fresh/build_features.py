"""WS17 features: WS14's features plus station guidance (MOS) and ASOS observations public at T.

Writes data/kalshi_ws6/built_ws17/features.csv (one row per station, kind, date) and copies
WS14's buckets.csv. Every new column is an as-of join on publication time <= T.

    python M3/ws17_fresh/build_features.py
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ws14_agent"))
from build_dataset import std_offset  # noqa: E402
from common import DATA, STATIONS  # noqa: E402

BUILT6 = DATA / "built"
BUILT = DATA / "built_ws17"
LATENCY_H = {"NBS": 2, "NAM": 4, "GFS": 5}   # cycle time -> public, conservative
OBS_LAG = pd.Timedelta(minutes=10)
SKY = {"CLR": 0, "SKC": 0, "NSC": 0, "FEW": 1, "SCT": 2, "BKN": 3, "OVC": 4, "VV": 4}


def mos_targets(st, model):
    """One row per (run, kind, target date): the station max/min forecast for that date."""
    df = pd.read_csv(DATA / "mos" / f"{st}_{model}.csv.gz", low_memory=False)
    col = "txn" if model == "NBS" else "n_x"
    df["runtime"] = pd.to_datetime(df.runtime, utc=True)
    df["ftime"] = pd.to_datetime(df.ftime, utc=True)
    df[col] = pd.to_numeric(df[col], errors="coerce")
    x = df[df[col].notna()].copy()
    h = x.ftime.dt.hour
    # MOS max verifies at 00Z (daytime max of the previous UTC date), min at 12Z (overnight min)
    x["kind"] = np.where((h >= 21) | (h <= 3), "high", np.where((h >= 9) & (h <= 15), "low", None))
    x = x[x.kind.notna()]
    x["date"] = np.where(x.kind == "high", (x.ftime - pd.Timedelta(hours=6)).dt.date.astype(str), x.ftime.dt.date.astype(str))
    out = pd.DataFrame({"kind": x.kind, "date": x.date, "avail": x.runtime + pd.Timedelta(hours=LATENCY_H[model]),
                        "runtime": x.runtime, f"mos_{model.lower()}": x[col]})
    if model == "NBS":
        out["mos_nbs_sd"] = pd.to_numeric(x.xnd, errors="coerce")
    # the earliest forecast of each target per run (a run lists each target once)
    return out.sort_values("avail").drop_duplicates(["runtime", "kind", "date"])


def nbs_calendar_extreme(st, tz):
    """Max/min of NBS hourly-ish `tmp` over the CLI day (midnight-midnight LST), per run."""
    df = pd.read_csv(DATA / "mos" / f"{st}_NBS.csv.gz", usecols=["runtime", "ftime", "tmp"], low_memory=False)
    df["runtime"] = pd.to_datetime(df.runtime, utc=True)
    df["ftime"] = pd.to_datetime(df.ftime, utc=True)
    df["tmp"] = pd.to_numeric(df.tmp, errors="coerce")
    df["date"] = (df.ftime + std_offset(tz)).dt.date.astype(str)
    g = df.groupby(["runtime", "date"]).tmp.agg(["max", "min", "size"]).reset_index()
    g = g[g["size"] >= 6]  # whole day covered (3-hourly steps)
    g["avail"] = g.runtime + pd.Timedelta(hours=LATENCY_H["NBS"])
    return g


def asos(st):
    df = pd.read_csv(DATA / "asos" / f"{st}.csv.gz", low_memory=False)
    df["valid"] = pd.to_datetime(df.valid, utc=True)
    for c in ("tmpf", "dwpf", "sknt"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["sky"] = df.skyc1.map(SKY)
    df = df[df.tmpf.notna()].sort_values("valid")
    df["pub"] = df.valid + OBS_LAG
    return df


def asof(left, right, on_left, on_right, by=None):
    left = left.sort_values(on_left)
    right = right.sort_values(on_right)
    return pd.merge_asof(left, right, left_on=on_left, right_on=on_right, by=by, direction="backward")


def main():
    f6 = pd.read_csv(BUILT6 / "features.csv")
    f6["T"] = pd.to_datetime(f6.T_utc, utc=True)
    out = []
    for st, (_, _, _, tz) in STATIONS.items():
        f = f6[f6.station == st].copy()
        for model in ("NBS", "GFS", "NAM"):
            m = mos_targets(st, model)
            cols = [c for c in m if c.startswith("mos_")]
            j = asof(f[["kind", "date", "T"]].reset_index(), m[["kind", "date", "avail", "runtime"] + cols],
                     "T", "avail", by=["kind", "date"]).set_index("index")
            for c in cols:
                f[c] = j[c]
            f[f"mos_{model.lower()}_age_h"] = (j["T"] - j.runtime).dt.total_seconds() / 3600
        ce = nbs_calendar_extreme(st, tz)
        j = asof(f[["date", "T"]].reset_index(), ce[["date", "avail", "max", "min"]], "T", "avail", by="date").set_index("index")
        f["nbs_cday_max"], f["nbs_cday_min"] = j["max"], j["min"]

        ob = asos(st)
        j = asof(f[["T"]].reset_index(), ob[["pub", "valid", "tmpf", "dwpf", "sknt", "sky"]], "T", "pub").set_index("index")
        f["obs_tmpf"], f["obs_dwpf"], f["obs_sknt"], f["obs_sky"] = j.tmpf, j.dwpf, j.sknt, j.sky
        f["obs_age_min"] = (j["T"] - j.valid).dt.total_seconds() / 60
        j3 = asof((f[["T"]] - pd.Timedelta(hours=3)).reset_index(), ob[["pub", "tmpf"]], "T", "pub").set_index("index")
        f["obs_tmpf_3h_change"] = f.obs_tmpf - j3.tmpf
        # running max since the CLI day began (highs only: T is after local midnight)
        off = std_offset(tz)
        start = pd.to_datetime(f.date).dt.tz_localize("UTC") - off
        ob_t, ob_v = ob.pub.values, ob.tmpf.values
        rmax = []
        for s, t, k in zip(start.values, f["T"].values, f.kind):
            if k != "high":
                rmax.append(np.nan)
                continue
            a, b = np.searchsorted(ob_t, s), np.searchsorted(ob_t, t, side="right")
            rmax.append(ob_v[a:b].max() if b > a else np.nan)
        f["obs_max_since_midnight"] = rmax
        out.append(f.drop(columns="T"))
        print("ws17 features", st, flush=True)
    res = pd.concat(out).sort_index()
    BUILT.mkdir(parents=True, exist_ok=True)
    res.to_csv(BUILT / "features.csv", index=False)
    shutil.copy(BUILT6 / "buckets.csv", BUILT / "buckets.csv")
    print(res.shape)
    print(res.filter(regex="^(mos|nbs|obs)").isna().mean().round(3).to_string())


if __name__ == "__main__":
    main()
