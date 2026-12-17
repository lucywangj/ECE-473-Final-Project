#!/usr/bin/env bash
# WS21 data refresh + forward run. Run from the repo root after new events have settled:
#     bash M3/ws21_forward/refresh.sh
# Every step is cached/resumable; rerunning only fetches what is new.
set -euo pipefail
cd "$(dirname "$0")/../.."
SINCE=2026-12-01

echo "== 1/8 Kalshi ATP markets + candles"
python M2/scripts/collect_kalshi.py --since "$SINCE"
echo "== 2/8 Kalshi WTA markets (+ candles)"
python M2/scripts/collect_kalshi.py --series KXWTAMATCH --raw data/kalshi_wta/raw --out data/kalshi_wta/processed --since "$SINCE"
echo "== 3/8 TennisMyLife 2026-2027 files"
python - <<'EOF'
import datetime, sys
from pathlib import Path
sys.path.insert(0, "M1")
from paris_forecast.tml import LEVEL_FILES, download
for y in range(2026, datetime.date.today().year + 1):
    try:
        download(Path("data/tennismylife/raw"), [y], list(LEVEL_FILES))
    except Exception as e:  # e.g. the new year's file isn't published yet
        print(f"TML {y}: {e}")
EOF
echo "== 4/8 features"
python M3/kalshi_bench/features.py
echo "== 5/8 Kalshi-TML join + pre-match book"
python M3/scripts/build_matched.py
echo "== 6/8 walk-forward model predictions"
python M3/scripts/run_models.py
echo "== 7/8 Polymarket events (WTA start times) + Kalshi WTA pre-match quotes"
python M3/ws12_odds/collect_polymarket.py events
python M3/ws16_edges/wta.py
echo "== 8/8 forward test"
python M3/ws21_forward/forward.py
