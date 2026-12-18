"""Tests for the ws5 corpus builder's parsing and split helpers."""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ws5_pretrain"))
from build_corpus import parse_sets, pts_token, rank_bin, split_of  # noqa: E402


def test_splits_keep_kalshi_window_out_of_training():
    assert split_of(pd.Timestamp("2023-12-24")) == "train"
    assert split_of(pd.Timestamp("2023-12-28")) is None  # guard week
    assert split_of(pd.Timestamp("2024-06-01")) == "val"
    assert split_of(pd.Timestamp("2025-06-01")) == "holdout"
    assert split_of(pd.NaT) is None


def test_parse_sets_winner_perspective():
    assert parse_sets("6-4 7-6(5)") == [(6, 4), (7, 6)]
    assert parse_sets("6-3 2-1 RET") == [(6, 3), (2, 1)]


def test_point_score_tokens():
    assert pts_token("AD-40") == "pt:AD-40"
    assert pts_token("3-2") == "tb:3-2"
    assert pts_token("9-8") == "tb:+"
    assert pts_token("7-7") == "tb:="
    assert pts_token("garbage") == "pt:unk"


def test_rank_bins():
    assert rank_bin(1) == "rk:5"
    assert rank_bin(150) == "rk:200"
    assert rank_bin(float("nan")) == "rk:unk"
