"""Project-wide settings: paths, dates and data sources (ATP port of Josh's Swiatek pipeline).

Changes from origin/josh-attempts: ATP series and files, our repo's data folders, and a list of
target players instead of one. The date splits that matter for the pretrained network are unchanged.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]            # M3/ws10_player_nets
REPO = ROOT.parents[1]                                # the ECE-473 repository
CACHE = ROOT / "cache"
INTERIM = CACHE / "interim"                           # parsed tables (parquet)
PROCESSED = CACHE / "processed"                       # networks, pressure models
OUTPUTS = ROOT / "results"
RAW = REPO / "data"
KALSHI_DIR = RAW / "kalshi_atp_events"                # markets_KXATPMATCH.jsonl, events/
TML_DIR = RAW / "tennismylife" / "raw"
MCP_DIR = RAW / "mcp_refresh"                         # refreshed Match Charting Project (men's files)

# ---- the target players (one fine-tuned network each) ----------------------------------------
PLAYERS = ["Jannik Sinner", "Carlos Alcaraz", "Daniil Medvedev", "Alex de Minaur", "Lorenzo Musetti",
           "Novak Djokovic", "Alexander Zverev", "Taylor Fritz"]
TARGET_PLAYER = PLAYERS[0]                            # kept for modules that still read one name

# ---- time splits (unchanged from Josh's) ------------------------------------------------------
TRAIN_END = pd.Timestamp("2025-06-17", tz="UTC")      # pretrained weights frozen here
CALIB_START = pd.Timestamp("2025-06-18", tz="UTC")
CALIB_END = pd.Timestamp("2025-12-31 23:59:59", tz="UTC")
TEST_START = pd.Timestamp("2026-01-01", tz="UTC")
TEST_END = pd.Timestamp("2026-11-30 23:59:59", tz="UTC")
PRETRAIN_START_YEAR = 2015                            # Josh: 2010 (WTA); our TennisMyLife files start in 2015
POWER_SAMPLE_RANK_DATE = pd.Timestamp("2025-06-16")

# ---- this experiment's split (fixed in README before scoring) ----------------------------------
TUNE_START = pd.Timestamp("2025-06-18", tz="UTC")
TEST_SPLIT = pd.Timestamp("2026-03-01", tz="UTC")     # tune before, test from here

# ---- data sources -----------------------------------------------------------------------------
KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"
KALSHI_MATCH_SERIES = "KXATPMATCH"
KALSHI_SET_SERIES = "KXATPSETWINNER"
TML_YEARS = range(PRETRAIN_START_YEAR, 2027)
MCP_REPO = "JeffSackmann/tennis_MatchChartingProject"
MCP_FILES = ["charting-m-matches.csv", "charting-m-points-2010s.csv", "charting-m-points-2020s.csv"]

HTTP_USER_AGENT = "tennis-kalshi-research/0.1"

for _d in (INTERIM, PROCESSED, OUTPUTS, KALSHI_DIR):
    _d.mkdir(parents=True, exist_ok=True)
