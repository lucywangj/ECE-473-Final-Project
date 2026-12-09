"""Project-wide settings: paths, dates and data sources.

Every date split in the plan lives here, so changing the holdout is a one-line edit.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"            # downloaded files, never edited by hand
INTERIM = DATA / "interim"    # parsed tables (parquet)
PROCESSED = DATA / "processed"
OUTPUTS = ROOT / "outputs"    # results tables and figures

# ---- the case-study player -------------------------------------------------
TARGET_PLAYER = "Iga Swiatek"

# ---- time splits (see "Forecast evaluation" in the plan) -------------------
TRAIN_END = pd.Timestamp("2025-06-17", tz="UTC")      # weights frozen here
CALIB_START = pd.Timestamp("2025-06-18", tz="UTC")    # blend weight first fit
CALIB_END = pd.Timestamp("2025-12-31 23:59:59", tz="UTC")
TEST_START = pd.Timestamp("2026-01-01", tz="UTC")     # opened once
TEST_END = pd.Timestamp("2026-11-30 23:59:59", tz="UTC")
PRETRAIN_START_YEAR = 2010
POWER_SAMPLE_RANK_DATE = pd.Timestamp("2025-06-16")   # top 20 on this ranking date

# ---- data sources -----------------------------------------------------------
KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"
KALSHI_MATCH_SERIES = "KXWTAMATCH"
KALSHI_SET_SERIES = "KXWTASETWINNER"

# Jeff Sackmann's tennis_wta (CC BY-NC-SA 4.0). The original repository is no
# longer public; this fork carries his commits through 6 May 2026.
SACKMANN_WTA_REPO = "VictorSquidWei/tennis_wta"
SACKMANN_YEARS = range(PRETRAIN_START_YEAR, 2027)
# Match Charting Project (CC BY-NC-SA 4.0), women's files.
MCP_REPO = "JeffSackmann/tennis_MatchChartingProject"
MCP_FILES = ["charting-w-matches.csv", "charting-w-points-2010s.csv", "charting-w-points-2020s.csv"]

HTTP_USER_AGENT = "tennis-kalshi-research/0.1"

for _d in (RAW, INTERIM, PROCESSED, OUTPUTS):
    _d.mkdir(parents=True, exist_ok=True)
