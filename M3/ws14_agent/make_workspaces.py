"""Create train-only sandbox folders for the model-building agents.

    python M3/ws14_agent/make_workspaces.py [--test-inputs-only]

data/kalshi_ws6/agents/<agent>/ gets agent_brief.md, train/ (outcomes up to TRAIN_END for its
series only), and sample_inputs/ (the last 14 train days in the exact test-input format, no
outcomes) for self-checks. data/kalshi_ws6/built/test_inputs/ holds the outcome-free test
inputs that only the harness reads.
"""
import json
import shutil
import sys

import pandas as pd

from common import DATA, HERE, STATIONS, TEST_END, TEST_START, TRAIN_END, read_jsonl, RAW

BUILT = DATA / "built"
AGENTS = DATA / "agents"
HIDE_F = ["y"]
HIDE_B = ["result", "expiration_value", "volume"]
N_PRIMARY = 6


def assignment():
    scan = pd.read_csv(HERE / "results/series_scan.csv").set_index("series").median_contracts_per_event
    feats = pd.read_csv(BUILT / "buckets.csv", usecols=["series"]).series.unique()
    order = scan.reindex(sorted(feats)).sort_values()
    groups = {f"agent_{i + 1}": [] for i in range(N_PRIMARY)}
    # snake order over volume rank -> each agent gets a spread of thin and liquid series
    for r, s in enumerate(order.index):
        k = r % (2 * N_PRIMARY)
        groups[f"agent_{(k if k < N_PRIMARY else 2 * N_PRIMARY - 1 - k) + 1}"].append(s)
    thinnest = list(order.index[:8])
    groups["replicate_1"] = thinnest
    groups["replicate_2"] = thinnest
    thin = {s: bool(v < 10_000) for s, v in order.items()}
    return groups, thin, order


def series_table(series):
    rows = []
    for s in series:
        m = read_jsonl(RAW / s / "markets.jsonl")[-1]
        b = pd.read_csv(BUILT / "buckets.csv", usecols=["series", "station"]).query("series == @s").station.iloc[0]
        rows.append({"series": s, "station": b, "kind": "high" if s.startswith("KXHIGH") else "low",
                     "timezone": STATIONS[b][3], "rules_example": m["rules_primary"]})
    return pd.DataFrame(rows)


def sample_buckets(st, fs, bs):
    """Real buckets where the series has them; otherwise synthetic 6-bucket ladders (no quotes)."""
    parts = [bs.drop(columns=HIDE_B)]
    have = set(bs.series)
    for r in st.itertuples():
        if r.series in have:
            continue
        for f in fs[(fs.station == r.station) & (fs.kind == r.kind)].itertuples():
            c = int(round(pd.Series([getattr(f, x) for x in fs.columns if x.startswith("fc_")]).mean()))
            ev = f"{r.series}-SAMPLE{f.date}"
            edges = [(-float("inf"), c - 5), (c - 4, c - 3), (c - 2, c - 1), (c, c + 1), (c + 2, c + 3), (c + 4, float("inf"))]
            for lo, hi in edges:
                parts.append(pd.DataFrame([{"series": r.series, "station": r.station, "kind": r.kind, "event_ticker": ev,
                                            "ticker": f"{ev}-{lo}-{hi}", "date": f.date, "T_utc": f.T_utc,
                                            "lo": lo, "hi": hi, "bid": float("nan"), "ask": float("nan"),
                                            "quote_age_min": float("nan")}]))
    return pd.concat(parts, ignore_index=True)


def main():
    f = pd.read_csv(BUILT / "features.csv")
    b = pd.read_csv(BUILT / "buckets.csv")
    groups, thin, order = assignment()
    (HERE / "results").mkdir(exist_ok=True)
    json.dump({"groups": groups, "thin": thin, "median_contracts": order.to_dict()},
              open(HERE / "results/assignment.json", "w"), indent=2)

    ti = BUILT / "test_inputs"
    ti.mkdir(exist_ok=True)
    f[(f.date >= TEST_START) & (f.date <= TEST_END)].drop(columns=HIDE_F).to_csv(ti / "features.csv", index=False)
    b[(b.date >= TEST_START) & (b.date <= TEST_END)].drop(columns=HIDE_B).to_csv(ti / "buckets.csv", index=False)

    if "--test-inputs-only" in sys.argv:  # refresh test inputs after more prices arrive; keeps workspaces
        return
    brief = (HERE / "agent_brief.md").read_text(encoding="utf-8")
    for name, series in groups.items():
        w = AGENTS / name
        if w.exists():
            shutil.rmtree(w)
        (w / "train").mkdir(parents=True)
        (w / "sample_inputs").mkdir()
        st = series_table(series)
        st.to_csv(w / "train/series.csv", index=False)
        keys = set(zip(st.station, st.kind))
        fs = f[[k in keys for k in zip(f.station, f.kind)]]
        bs = b[b.series.isin(series)]
        fs[fs.date <= TRAIN_END].to_csv(w / "train/features.csv", index=False)
        bs[bs.date <= TRAIN_END].to_csv(w / "train/buckets.csv", index=False)
        last = sorted(fs[fs.date <= TRAIN_END].date.unique())[-14:]
        fs[fs.date.isin(last)].drop(columns=HIDE_F).to_csv(w / "sample_inputs/features.csv", index=False)
        sample_buckets(st, fs[fs.date.isin(last)], bs[bs.date.isin(last)]).to_csv(w / "sample_inputs/buckets.csv", index=False)
        (w / "agent_brief.md").write_text(brief.replace("{SERIES}", ", ".join(series)), encoding="utf-8")
        print(name, len(series), "series", len(fs[fs.date <= TRAIN_END]), "feature rows",
              len(bs[bs.date <= TRAIN_END]), "train buckets", flush=True)


if __name__ == "__main__":
    main()
