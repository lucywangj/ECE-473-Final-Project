"""Re-run the Kalshi test ONCE with the 2024-tuned settings (M3/results/tuning/tuned_params.json).

Same walk-forward protocol and same events as run_models.py / run_eval.py; only the rating and
model hyperparameters differ. Writes M3/cache/preds_tuned.pkl and M3/results/tuning/test_*.csv.
"""
from pathlib import Path
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "M3"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from kalshi_bench import evaluate as ev, kalshi  # noqa: E402
from kalshi_bench.features import add_model_columns, build_features, load_tml  # noqa: E402
from kalshi_bench.models import make_models, walk_forward  # noqa: E402

OUT = ROOT / "M3/results/tuning"
tp = json.load(open(OUT / "tuned_params.json"))
t0 = time.time()
log = lambda s: print(f"[{time.time()-t0:5.0f}s] {s}", flush=True)

f = add_model_columns(build_features(load_tml(), params=tp["rating_params"]))
f.to_pickle(ROOT / "M3/cache/features_tuned.pkl")
log("features rebuilt with tuned rating parameters")
mm = kalshi.match_to_features(kalshi.load_markets(), f)
quotes = pd.read_pickle(ROOT / "M3/cache/matched.pkl")[
    ["event_ticker", "T", "bid", "ask", "mid", "spread", "quote_age_min", "vol_24h_pre"]]
test = mm.merge(quotes, on="event_ticker", how="inner")
blocks = [(s, s + pd.offsets.MonthBegin(1)) for s in pd.date_range("2025-06-01", "2026-12-01", freq="MS")]
models = make_models(hp={k: (tuple(v) if isinstance(v, list) else v) for k, v in tp["model_params"].items()})
p = walk_forward(f, test.assign(date=test.settle.dt.normalize()), blocks, models=models, log=log)
for c in p.columns:
    test[f"p_{c}"] = np.where(test.yes_is_p1, p[c], 1 - p[c])
test.to_pickle(ROOT / "M3/cache/preds_tuned.pkl")

# ---- compare on the identical evaluation set
orig = pd.read_pickle(ROOT / "M3/cache/preds.pkl")
ok = lambda d: (d.bid >= 0.01) & (d.ask <= 0.99) & (d.spread > 0) & (d.spread <= 0.10) & (d.quote_age_min <= 120)
a = orig[ok(orig)].set_index("event_ticker")
b = test[ok(test)].set_index("event_ticker")
common = a.index.intersection(b.index)
df = pd.DataFrame({"y": a.loc[common, "y"], "p_market": a.loc[common, "mid"],
                   "settle": a.loc[common, "settle"]})
for c in ["elo", "logistic_full", "gbm", "mlp", "ensemble"]:
    df[f"p_{c}_orig"] = a.loc[common, f"p_{c}"]
    df[f"p_{c}_tuned"] = b.loc[common, f"p_{c}"]
df = df.reset_index()
df["month"] = df.settle.dt.to_period("M").astype(str)
cols = [c for c in df.columns if c.startswith("p_") and c != "p_market"]
s = ev.score_table(df, ["p_market"] + cols)
d = ev.logloss(df.p_ensemble_tuned, df.y) - ev.logloss(df.p_ensemble_orig, df.y)
m, lo, hi = ev.boot_ci(d.values)
s.to_csv(OUT / "test_scores.csv", index=False)
print(f"\n== Kalshi test, n={len(df)} (same events as M3) ==\n", s.round(4).to_string(index=False))
print(f"\ntuned ensemble minus original ensemble: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
for tag in ("orig", "tuned"):
    df[f"p_stack_{tag}"] = ev.rolling_stack(df, f"p_ensemble_{tag}")
h = df.p_stack_orig.notna() & df.p_stack_tuned.notna()
st = ev.score_table(df[h], ["p_market", "p_stack_orig", "p_stack_tuned"])
st.to_csv(OUT / "test_stack_scores.csv", index=False)
print(f"\n== Kalshi + model (rolling stack), n={int(h.sum())} ==\n", st.round(4).to_string(index=False))
enc = pd.DataFrame([dict(model=c, **ev.encompassing(df, c)) for c in ["p_ensemble_orig", "p_ensemble_tuned"]])
enc.to_csv(OUT / "test_encompassing.csv", index=False)
print("\n== Encompassing (in-sample) ==\n", enc.round(4).to_string(index=False))
