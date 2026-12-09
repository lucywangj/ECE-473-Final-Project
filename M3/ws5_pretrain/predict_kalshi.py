"""Predictions from a trained ws5 model for the Kalshi events, in the layout of M3/cache/preds.pkl.

Run once, after the final retrain (PLAN.md): this is the single scoring of the holdout.

* ``p_ws5``: career-sequence prediction (the ``w:`` token of the TML holdout sequence), both player orders averaged.
* ``p_ws5_markov``: the model's pre-match serve-point probabilities for each player, probed from a match header
  built from TML for every event (the match need not be charted), fed through the M1 Markov chain.

Both are P(YES). Output: ``M3/cache/preds_ws5_<run>.pkl`` = M3's preds.pkl plus these columns, so the
M3 evaluation scripts can score them next to ``p_ensemble`` and ``p_market``.

``--split val`` predicts the 2024 validation matches instead; it is a consistency check against the
judge's own ``val_tml_preds.csv`` and touches no Kalshi data.

    python M3/ws5_pretrain/predict_kalshi.py --run final_s --corpus M3/cache/ws5_corpus_final
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "M1"))
import judge  # noqa: E402
from build_corpus import rank_bin  # noqa: E402
from model import Config, TennisLM  # noqa: E402
from paris_forecast.markov import MatchFormat, match_win_prob  # noqa: E402
from paris_forecast.tml import name_key  # noqa: E402


def load(run, device):
    ck = torch.load(judge.RUNS / run / "model.pt", map_location=device)
    m = TennisLM(Config(**ck["config"])).to(device)
    m.load_state_dict(ck["state"])
    return m.eval()


def career_probs(model, V, split, device):
    sp = judge.Split("tml", split)
    pos = [np.where(sp.seq(i)[1] == judge.TARGET)[0] for i in range(len(sp.len))]
    seqs = [sp.seq(i)[0][:p[0] + 1] for i, p in enumerate(pos)]
    pA = np.array([p[0] for p in judge.two_way(model, seqs, pos, V.index("w:A"), V.index("w:B"), device, bs=256)])
    m = sp.meta.assign(p1=lambda d: np.where(d.orient == 0, pA, 1 - pA))
    return m.groupby("key").p1.mean()


def markov_probs(model, V, f: pd.DataFrame, device):
    """P(p1 wins) from header probes, for each row of the TML feature table f."""
    players = {t[2:] for t in V if t.startswith("P:")}
    tok = lambda t: V.index(t) if t in V else V.index("<pad>")  # noqa: E731
    a_id, b_id = V.index("pw:A"), V.index("pw:B")
    out = []
    for r in f.itertuples(index=False):
        srv = {}
        for orient in (0, 1):
            P = [(r.p1, r.rank_1, r.lefty_1), (r.p2, r.rank_2, r.lefty_2)]
            A, B = P if orient == 0 else P[::-1]
            hdr = ["<bos>", "<mcp>", f"s:{r.surface}", f"l:{r.level}", f"r:{r.round}", f"bo:{int(r.best_of)}"]
            for tag, (name, rk, lefty) in (("PA", A), ("PB", B)):
                k = name_key(name)
                hdr += [tag, f"P:{k}" if k in players else "P:unk", "h:L" if lefty == 1 else "h:R", rank_bin(rk)]
            hdr.append("PTS")
            for o in "AB":
                q = [tok(t) for t in hdr + ["ss:0-0", "gs:0-0", f"sv:{o}", "pt:0-0", "pw:A"]]
                pa = judge.two_way(model, [np.array(q)], [np.array([len(q) - 1])], a_id, b_id, device)[0][0]
                srv[(orient, o)] = pa if o == "A" else 1 - pa
        s1 = 0.5 * (srv[(0, "A")] + srv[(1, "B")])  # player 1 serving
        s2 = 0.5 * (srv[(0, "B")] + srv[(1, "A")])
        fmt = MatchFormat(best_of=int(r.best_of), set_rule="tb7", final_set_rule="tb10" if r.level == "G" else "tb7")
        out.append(match_win_prob(s1, s2, fmt))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--corpus", type=Path, default=judge.CORPUS)
    ap.add_argument("--split", default="holdout", choices=["holdout", "val"])
    args = ap.parse_args()
    judge.CORPUS = args.corpus
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    V = json.loads((args.corpus / "vocab.json").read_text())
    model = load(args.run, device)
    p1 = career_probs(model, V, args.split, device)

    if args.split == "val":
        ref = pd.read_csv(judge.RUNS / args.run / "val_tml_preds.csv").set_index("key").p_tf
        diff = (p1.reindex(ref.index) - ref).abs().max()
        print(f"val consistency: {len(p1)} matches, max |diff| vs judge = {diff:.2e}")
        return

    preds = pd.read_pickle(ROOT / "M3/cache/preds.pkl")
    feats = pd.read_pickle(ROOT / "M3/cache/features_tuned.pkl").set_index("match_key")
    have = preds.match_key.isin(p1.index)
    print(f"{have.sum()} of {len(preds)} Kalshi events have a holdout career sequence")
    preds["p_ws5"] = np.where(preds.yes_is_p1, preds.match_key.map(p1), 1 - preds.match_key.map(p1))
    f = feats.loc[preds.match_key[preds.match_key.isin(feats.index)].unique()].reset_index()
    pm = pd.Series(markov_probs(model, V, f, device), index=f.match_key)
    preds["p_ws5_markov"] = np.where(preds.yes_is_p1, preds.match_key.map(pm), 1 - preds.match_key.map(pm))
    out = ROOT / f"M3/cache/preds_ws5_{args.run}.pkl"
    preds.to_pickle(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
