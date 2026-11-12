"""Offline tests for the Tennis Abstract page converter (no network)."""
import random

import pandas as pd
import pytest

from paris_forecast.mcp_pipeline import build_dataset
from paris_forecast.score_validation import advance
from paris_forecast.tennisabstract import POINT_LABEL, match_ids, parse_page, to_raw_frames

P1, P2 = "Alpha Player", "Beta Player"
MID = "20261107-M-Paris_Masters-SF-Alpha_Player-Beta_Player"


def simulate(seed, best_of=3, rule="tb7", p_serve=0.62):
    """Pre-point states and winners of a random match, via the production rules."""
    rng = random.Random(seed)
    state, winner, out = (0, 0, 0, 0, 0, 0, True, False), None, []
    while winner is None:
        server_wins = rng.random() < p_serve
        p1_won = server_wins == state[6]
        out.append((state, p1_won))
        state, winner = advance(state, p1_won, best_of, rule)
    return out


def render(points, unknown=(), serve_totals=((10, 6), (10, 4))):
    """A page in the website's layout: server-first scores and spacer rows between games."""
    cell = lambda xs: "".join(f'<td valign="top">{x}</td>' for x in xs)
    rows = ['<tr><th align="left">Server</th><th>Sets</th><th>Games</th><th>Points</th><th></th></tr>']
    for i, ((s1, s2, g1, g2, a, b, server1, tb), _) in enumerate(points):
        if i and (a, b) == (0, 0):
            rows.append("<tr>" + cell(["&nbsp;", "", "", "", ""]) + "</tr>")
        label = (lambda x: str(x)) if tb else POINT_LABEL.get
        s, g, p = ((s1, s2), (g1, g2), (label(a), label(b))) if server1 else ((s2, s1), (g2, g1), (label(b), label(a)))
        desc = "Unknown." if i in unknown else "1st serve wide,&nbsp; ace."
        rows.append("<tr>" + cell([(P1 if server1 else P2).replace(" ", "&nbsp;"),
                                   *(f"{x}&#8209;{y}" for x, y in (s, g, p)), desc]) + "</tr>")
    head = "".join(f"<th>{h}</th>" for h in ["SERVE BASICS", "Pts", "Won---%", "Aces---%", "Unret---%",
                                              "FcdE---%", "&lt;=3W---%", "Wide---%", "Body---%", "T---%"])
    serve = [f"<tr>{head}</tr>"]
    for init, (n, won) in zip(("AP", "BP"), serve_totals):
        serve.append("<tr>" + cell([f"{init} Total", n, f"{won}  (50%)"] + ["0   (0%)"] * 7) + "</tr>")
        serve.append("<tr>" + cell([f"{init} 1st", n, f"{won}  (50%)"] + ["0   (0%)"] * 7) + "</tr>")
    serve.append("<tr>" + cell(["DIRECTION"] + ["x"] * 9) + "</tr>")
    serve.append("<tr>" + cell(["AP Total"] + ["1 (1%)"] * 9) + "</tr>")
    link = '<a href="https://www.tennisabstract.com/cgi-bin/player.cgi?p={}">{}</a>'
    return (f"<h2>2026 Paris Masters SF: {link.format('AlphaPlayer', P1)} vs {link.format('BetaPlayer', P2)}</h2>\n"
            f"<span title=\"Tour Average: 64%\\nHard Average: 64%\">\n"
            f"var serve = '{''.join(serve)}';\nvar pointlog = '<table>{''.join(rows)}</table>';\n")


@pytest.mark.parametrize("seed", range(5))
def test_winners_inferred_through_deuce_tiebreaks_and_sets(seed):
    points = simulate(seed)
    match, rows, serve = parse_page(MID, render(points))
    assert match["Surface"] == "Hard" and match["Player 1"] == P1
    assert [r["PtWinner"] for r in rows] == [1 if w else 2 for _, w in points]
    first = rows[0]
    assert (first["Set1"], first["Gm1"], first["Pts"], first["Svr"]) == (0, 0, "0-0", 1)
    assert [s["pts"] for s in serve] == [10, 10] and [s["player"] for s in serve] == [P1, P2]


def test_unknown_points_become_outcome_only_codes():
    points = simulate(1)
    _, rows, _ = parse_page(MID, render(points, unknown={3, 4}))
    for i in (3, 4):
        server_won = rows[i]["Svr"] == rows[i]["PtWinner"]
        assert rows[i]["1st"] == ("S" if server_won else "R")
    assert rows[5]["1st"] == "web"


def test_missing_point_leaves_winner_blank_and_pipeline_rejects_match(tmp_path):
    points = simulate(2)
    _, rows, _ = parse_page(MID, render(points[:10] + points[11:]))
    assert rows[9]["PtWinner"] == ""
    data = build_dataset(write(tmp_path, [parse_page(MID, render(points[:10] + points[11:]))]))
    assert MID not in set(data.points.match_id)


def test_pipeline_cleans_converted_pages_like_mcp_rows(tmp_path):
    points = simulate(3)
    srv = {True: [0, 0], False: [0, 0]}
    for (state, p1_won) in points:
        srv[state[6]][0] += 1
        srv[state[6]][1] += int(p1_won == state[6])
    page = render(points, serve_totals=(tuple(srv[True]), tuple(srv[False])))
    data = build_dataset(write(tmp_path, [parse_page(MID, page)]))
    m = data.matches.iloc[0]
    assert m.point_status == "complete" and m.evaluation_eligible and m.indoor
    assert m.p1_wins == int(advance(points[-1][0], points[-1][1], 3, "tb7")[1] == 1)
    assert data.points.p1_won.tolist() == [w for _, w in points]
    assert data.serve.n.tolist() == [srv[True][0], srv[False][0]]  # reconciled with page totals


def test_player_names_must_match_match_id():
    with pytest.raises(ValueError, match="do not match"):
        parse_page("20261107-M-Paris_Masters-SF-Someone_Else-Beta_Player", render(simulate(0)))


def test_index_filtering():
    index = '<a href="20261104-M-Paris_Masters-R32-A_B-C_D.html">R32</a>' \
            '<a href="20251104-M-Paris_Masters-R32-A_B-C_D.html">R32</a>' \
            '<a href="20261104-M-Paris_Masters-R32-A_B-C_D.html">R32</a>'
    assert match_ids(index, r"^2026\d{4}-M-Paris_Masters-") == ["20261104-M-Paris_Masters-R32-A_B-C_D"]


def write(root, parsed):
    names = ["charting-m-matches.csv", "charting-m-points-ta.csv", "charting-m-stats-ServeBasics.csv"]
    for name, frame in zip(names, to_raw_frames(parsed)):
        frame.to_csv(root / name, index=False)
    return root


def test_load_all_appends_directories_and_keeps_first_copy(tmp_path):
    from paris_forecast.data import load_all
    from paris_forecast.mcp_pipeline import save_dataset
    other = "20261108-M-Paris_Masters-F-Alpha_Player-Beta_Player"
    dirs = []
    for name, mids in [("a", [MID]), ("b", [MID, other])]:
        raw = tmp_path / f"raw_{name}"
        raw.mkdir()
        save_dataset(build_dataset(write(raw, [parse_page(m, render(simulate(i))) for i, m in enumerate(mids)])),
                     tmp_path / name)
        dirs.append(tmp_path / name)
    m, p, s = load_all(*dirs)
    assert m.match_id.tolist() == [MID, other]
    assert not p.duplicated(["match_id", "pt"]).any() and not s.duplicated(["match_id", "server"]).any()
    assert len(p[p.match_id == MID]) == len(load_all(dirs[0])[1])
