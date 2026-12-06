"""Build M3/cache/matched.pkl: Kalshi events joined to TML features + pre-match book."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "M3"))
import pandas as pd  # noqa: E402
from kalshi_bench import kalshi  # noqa: E402

f = pd.read_pickle(ROOT / "M3/cache/features.pkl")
m = kalshi.load_markets()
mm = kalshi.match_to_features(m, f)
print("events", len(m), "matched", len(mm), "result agreement", (mm.y == mm.y_tml).mean(), flush=True)
c = kalshi.load_candles(mm.ticker)
pd.to_pickle(c, ROOT / "M3/cache/candles_by_ticker.pkl")
print("candles loaded", len(c), flush=True)
q = kalshi.prematch_quotes(mm, c)
q.to_pickle(ROOT / "M3/cache/matched.pkl")
print(q[["bid", "ask", "spread", "quote_age_min", "vol_24h_pre", "path_pre30", "path_inplay30"]].describe().T)
