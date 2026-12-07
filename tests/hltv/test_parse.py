from pathlib import Path

import pytest

from cs2pred.hltv.parse import parse_event_bracket, parse_match, parse_results

FX = Path(__file__).parent / "fixtures"


def rd(n):
    # HLTV HTML fixtures are not redistributed in the repo (gitignored); fetch pages locally to run these.
    if not (FX / n).exists():
        pytest.skip(f"HLTV fixture {n} not present (not redistributed)")
    return (FX / n).read_text(encoding="utf-8")


def test_results_listing():
    r = parse_results(rd("results.html"))
    assert r["total"] == 17880 and r["offset"] == 0
    rows = r["results"]
    assert len(rows) == 6  # featured block ignored
    first = rows[0]
    assert first["match_id"] == 2400788 and first["team1"] == "MOUZ" and first["team2"] == "Spirit"
    assert (first["score1"], first["score2"]) == (1, 2)
    assert first["stars"] == 5 and first["format"] == "bo3"
    assert first["event_name"] == "PGL Major Singapore 2026"
    assert first["date_utc"].tzinfo is not None


def test_match_bo3():
    m = parse_match(rd("match_bo3_major.html"))
    assert m["ok"] and (m["team1_id"], m["team2_id"]) == (4494, 7020)
    assert m["event_id"] == 8302 and m["best_of"] == 3
    assert (m["team1_maps_won"], m["team2_maps_won"]) == (1, 2)
    assert m["demo_url"].endswith("/download/demo/114520")
    assert m["stage"].startswith("Swiss round 5")
    v = [(x["step"], x["team_id"], x["action"], x["map_name"]) for x in m["vetoes"]]
    assert v[0] == (1, 7020, "ban", "inferno") and v[2] == (3, 7020, "pick", "ancient")
    assert v[-1] == (7, None, "decider", "dust2")
    assert [(x["map_id"], x["map_name"], x["team1_score"], x["team2_score"], x["team1_start_side"]) for x in m["maps"]] == [
        (245934, "ancient", 13, 9, "ct"), (245941, "mirage", 2, 13, "t"), (245950, "dust2", 9, 13, "ct")]
    # winner consistency maps vs series
    wins1 = sum(x["team1_score"] > x["team2_score"] for x in m["maps"])
    assert wins1 == m["team1_maps_won"]
    for mid, rows in m["players"].items():
        assert len(rows) == 10
        assert {r["team_id"] for r in rows} == {4494, 7020}
        for r in rows:
            assert 0 <= r["kast"] <= 1 and r["rating_version"] == "3.0"


def test_match_overtime_map():
    m = parse_match(rd("match_bo3_ot.html"))
    ot = [x for x in m["maps"] if x["team1_score"] + x["team2_score"] > 24]
    assert ot and ot[0]["map_name"] == "nuke" and (ot[0]["team1_score"], ot[0]["team2_score"]) == (17, 19)
    assert m["event_id"] == 9304


def test_match_tbd_is_not_ok():
    assert parse_match(rd("match_bo3_tbd.html"))["ok"] is False


def test_bracket():
    b = parse_event_bracket(rd("event_bracket.html"))
    qf, sf, fin = b["rounds"]
    assert [s["team1"]["name"] for s in qf["slots"]] == ["G2", "FUT", "Vitality", "FURIA"]
    assert sf["slots"][0]["from"] == ["Quarterfinals1", "Quarterfinals2"]
    assert fin["slots"][0]["best_of"] == 5
    assert qf["slots"][0]["start_utc"].isoformat() == "2026-12-10T09:00:00+00:00"


def _half_sums(mp):
    return (mp["team1_ct_rounds"] + mp["team1_t_rounds"] + mp["team1_ot_rounds"],
            mp["team2_ct_rounds"] + mp["team2_t_rounds"] + mp["team2_ot_rounds"])


@pytest.mark.parametrize("fx", ["match_bo3_major.html", "match_bo3_ot.html"])
def test_half_scores_sum_to_map_score(fx):
    for mp in parse_match(rd(fx))["maps"]:
        assert _half_sums(mp) == (mp["team1_score"], mp["team2_score"])


def test_half_scores_values_and_ot():
    maps = parse_match(rd("match_bo3_ot.html"))["maps"]
    nuke = maps[1]
    assert nuke["team1_start_side"] == "t"
    assert (nuke["team1_ct_rounds"], nuke["team1_t_rounds"], nuke["team2_ct_rounds"], nuke["team2_t_rounds"]) == (6, 6, 6, 6)
    assert (nuke["team1_ot_rounds"], nuke["team2_ot_rounds"]) == (5, 7)
    first = maps[0]  # t-side first half: team1 7 T, team2 5 CT; second half team1 6 CT, team2 1 T
    assert (first["team1_t_rounds"], first["team1_ct_rounds"], first["team2_ct_rounds"], first["team2_t_rounds"]) == (7, 6, 5, 1)
    assert first["team1_ot_rounds"] == 0


def test_parse_half_scores_garbage():
    from cs2pred.hltv.parse import parse_half_scores
    assert parse_half_scores([]) is None
    assert parse_half_scores([("", "(" ), ("t", "3"), ("", ":"), ("t", "4"), ("", ")")]) is None
