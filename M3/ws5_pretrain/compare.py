"""Paired comparison of a ws5 run against M3 baselines on the same 2024 validation matches.

* TML (Kalshi-like levels): transformer match log-loss vs the M3 tuned ensemble and Elo.
* Charted 2024 matches joined to TML: point log-loss vs M3's serve/return ratings, and pre-match match
  log-loss via the Markov chain vs M3's own serve-rating Markov and the M3 ensemble.
Differences are (transformer - baseline); 95% CIs bootstrap over matches. Negative = transformer better.

    python M3/ws5_pretrain/compare.py s_default
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from judge import CORPUS, RUNS, TARGET, VAL_LEVELS, Split, ll, mcp_point_probs  # noqa: E402
from model import Config, TennisLM  # noqa: E402


def boot(d, n=2000, seed=0):
    d = np.asarray(d)
    rng = np.random.default_rng(seed)
    b = rng.choice(d, (n, len(d))).mean(1)
    return float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def fmt(x):
    m, lo, hi = x
    return f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def mcp_points(run, device):
    """Per-point symmetrised P(player 1 wins point) from the run's checkpoint, with the server of each point."""
    V = json.loads((CORPUS / "vocab.json").read_text())
    ck = torch.load(RUNS / run / "model.pt", map_location=device)
    model = TennisLM(Config(**ck["config"])).to(device)
    model.load_state_dict(ck["state"])
    model.eval()
    sp = Split("mcp", "val")
    a_id, b_id, pts = V.index("pw:A"), V.index("pw:B"), V.index("PTS")
    sv = {V.index("sv:A"): "A", V.index("sv:B"): "B"}
    rows = []
    for key, g in sp.meta.groupby("key"):
        if len(g) != 2:
            continue
        per = {}
        for i in g.index:
            t, r = sp.seq(i)
            hdr = int(np.argmax(t == pts)) + 1
            pos, p = mcp_point_probs(model, t, r, hdr, a_id, b_id, device)
            per[int(sp.meta.orient[i])] = (pos, p, t)
        pos, p0, t = per[0]
        p1 = per[1][1]
        is_sv = np.isin(t, list(sv))
        last_sv = np.maximum.accumulate(np.where(is_sv, np.arange(len(t)), -1))
        server = np.array([sv[t[last_sv[q]]] for q in pos])
        rows.append(pd.DataFrame({"key": key, "p_tf": 0.5 * (p0 + 1 - p1), "y": (t[pos] == a_id).astype(float),
                                  "server": server}))
    return pd.concat(rows, ignore_index=True)


def main():
    run = sys.argv[1]
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    m3 = pd.read_csv(CORPUS / "m3_val_preds.csv").set_index("match_key")
    out, lines = {}, [f"## {run}", ""]

    # --- TML match winner, Kalshi-like levels
    t = pd.read_csv(RUNS / run / "val_tml_preds.csv").set_index("key").join(m3)
    t = t[t.level.isin(VAL_LEVELS)]
    l_tf, l_m3, l_elo = ll(t.p_tf, t.y), ll(t.p_m3, t.y), ll(t.p_elo, t.y)
    out["tml"] = {"n": len(t), "tf": float(l_tf.mean()), "m3": float(l_m3.mean()), "elo": float(l_elo.mean()),
                  "tf_minus_m3": boot(l_tf - l_m3), "tf_minus_elo": boot(l_tf - l_elo)}
    lines += [f"**TML 2024, Kalshi-like levels** (n = {len(t)}): transformer {l_tf.mean():.4f}, "
              f"M3 ensemble {l_m3.mean():.4f}, Elo {l_elo.mean():.4f}",
              f"- transformer − M3: {fmt(out['tml']['tf_minus_m3'])}",
              f"- transformer − Elo: {fmt(out['tml']['tf_minus_elo'])}", ""]
    for lv, g in t.groupby("level"):
        out["tml"][f"by_level_{lv}"] = {"n": len(g), "tf_minus_m3": float((ll(g.p_tf, g.y) - ll(g.p_m3, g.y)).mean())}

    # --- charted matches joined to TML (only for runs trained on point-by-point data)
    if not (RUNS / run / "val_mcp_preds.csv").exists():
        (RUNS / run / "compare.json").write_text(json.dumps(out, indent=2))
        print("\n".join(lines + ["(no point-by-point data in this run)"]))
        return
    mm = pd.read_csv(RUNS / run / "val_mcp_preds.csv")
    mm = mm[mm.tml_key.isin(m3.index)].copy()
    j = m3.loc[mm.tml_key]
    flip = ~mm.A_is_tml_p1.astype(bool).values
    mm["p_m3"] = np.where(flip, 1 - j.p_m3.values, j.p_m3.values)
    mm["p_markov_m3"] = np.where(flip, 1 - j.p_markov.values, j.p_markov.values)
    mm["s1_m3"] = np.where(flip, j.pB_serve.values, j.pA_serve.values)
    mm["s2_m3"] = np.where(flip, j.pA_serve.values, j.pB_serve.values)
    # retirements: the last-point winner can differ from the TML winner; use TML's result
    mm["y"] = np.where(flip, 1 - j.y.values, j.y.values)
    lt, lm, lk = ll(mm.p_markov_tf, mm.y), ll(mm.p_m3, mm.y), ll(mm.p_markov_m3, mm.y)
    out["mcp_match"] = {"n": len(mm), "tf_markov": float(lt.mean()), "m3_markov": float(lk.mean()),
                        "m3_ensemble": float(lm.mean()),
                        "tf_markov_minus_m3_markov": boot(lt.values - lk.values),
                        "tf_markov_minus_m3_ensemble": boot(lt.values - lm.values)}
    lines += [f"**Charted 2024 matches, pre-match via Markov** (n = {len(mm)}): transformer→Markov {lt.mean():.4f}, "
              f"M3 serve ratings→Markov {lk.mean():.4f}, M3 ensemble {lm.mean():.4f}",
              f"- transformer→Markov − M3 Markov: {fmt(out['mcp_match']['tf_markov_minus_m3_markov'])}",
              f"- transformer→Markov − M3 ensemble: {fmt(out['mcp_match']['tf_markov_minus_m3_ensemble'])}", ""]

    pts = mcp_points(run, device).merge(mm[["key", "s1_m3", "s2_m3"]], on="key")
    pts["p_m3"] = np.where(pts.server == "A", pts.s1_m3, 1 - pts.s2_m3)
    d = pts.assign(dl=ll(pts.p_tf, pts.y) - ll(pts.p_m3, pts.y)).groupby("key").dl.agg(["sum", "size"])
    rng = np.random.default_rng(0)
    b = [d.iloc[rng.integers(0, len(d), len(d))].pipe(lambda x: x["sum"].sum() / x["size"].sum()) for _ in range(2000)]
    diff = (float(d["sum"].sum() / d["size"].sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))
    out["points"] = {"n_points": len(pts), "n_matches": len(d), "tf": float(ll(pts.p_tf, pts.y).mean()),
                     "m3_serve": float(ll(pts.p_m3, pts.y).mean()), "tf_minus_m3": diff}
    lines += [f"**Point winners, charted 2024 matches** ({len(pts):,} points, {len(d)} matches): transformer "
              f"{out['points']['tf']:.4f}, M3 serve ratings (static, pre-match) {out['points']['m3_serve']:.4f}",
              f"- transformer − M3: {fmt(diff)}", ""]
    (RUNS / run / "compare.json").write_text(json.dumps(out, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
