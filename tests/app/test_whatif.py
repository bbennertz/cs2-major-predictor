"""Pairwise mock invariants, what-if recompute and interactive page behaviour."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import bracket_tools as bt
import data

APP_DIR = Path(__file__).resolve().parents[2] / "app"
PAGE = str(APP_DIR / "pages" / "1_Chaveamento.py")


@pytest.fixture(autouse=True)
def _mock(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "PREDICTIONS_DIR", tmp_path)
    monkeypatch.setattr(data, "BRACKET_CONFIG", tmp_path / "none.yaml")
    for f in (data.bracket_history, data.team_names, data.latest_series):
        f.clear()
    yield


def _ids():
    return data.bracket_team_ids()


def test_pairwise_mock_invariants():
    df = data.mock_pairwise()
    assert df.height == 8 * 7 * 2
    idx = data.pairwise_index()
    ids = _ids()
    for a in ids:
        for b in ids:
            if a == b:
                continue
            for bo in (3, 5):
                r, rr = idx[(a, b, bo)], idx[(b, a, bo)]
                assert r["p_a"] + rr["p_a"] == pytest.approx(1.0, abs=1e-9)
                assert sum(r["scores"].values()) == pytest.approx(1.0, abs=1e-9)
                wins = sum(v for k, v in r["scores"].items() if int(k[0]) > int(k[2]))
                assert wins == pytest.approx(r["p_a"], abs=1e-9)
                # p_played sums to the expected number of maps; maps use the 7-map pool.
                assert sum(m["p_played"] for m in r["maps"]) == pytest.approx(
                    data.expected_maps(r["scores"]), abs=1e-3)
                assert {m["map"] for m in r["maps"]} == set(data.MOCK_MAP_POOL)
                assert r["maps"][0]["p_a_map"] + rr["maps"][0]["p_a_map"] == pytest.approx(1.0, abs=1e-5)


def test_mock_bracket_matches_dp_recompute():
    cfg = data.bracket_config()
    sc = bt.scenario(cfg, data.series_prob_fn(data.pairwise_index()))
    latest = data.latest_bracket()
    for t, c in zip(latest["team"], latest["p_champion"]):
        assert sc.probs[t]["p_champion"] == pytest.approx(c, abs=1e-9)


def test_forward_matches_bracket_probs():
    cfg = data.bracket_config()
    sc = bt.scenario(cfg, data.series_prob_fn(data.pairwise_index()), {"SF1": _ids()[0]})
    for t, r in sc.probs.items():
        assert sc.dists["FINAL"].win.get(t, 0.0) == pytest.approx(r["p_champion"], abs=1e-9)


def test_forcing_qf_winner():
    ids = _ids()
    cfg = data.bracket_config()
    ps = data.series_prob_fn(data.pairwise_index())
    sc = bt.scenario(cfg, ps, {"QF1": ids[1]})
    assert sc.probs[ids[1]]["p_sf"] == pytest.approx(1.0)
    assert sc.probs[ids[0]]["p_sf"] == pytest.approx(0.0)
    for k, total in (("p_sf", 4), ("p_final", 2), ("p_champion", 1), ("p_third", 1)):
        assert sum(r[k] for r in sc.probs.values()) == pytest.approx(total, abs=1e-9)
    base = bt.scenario(cfg, ps)
    d = bt.delta_champion(sc, base)
    assert d[ids[0]] < 0 < d[ids[1]]
    assert sum(d.values()) == pytest.approx(0.0, abs=1e-9)


def test_invalid_forced_choice_is_dropped_and_locked_wins():
    ids = _ids()
    cfg = data.bracket_config()
    # SF1 winner from QF3/QF4 side is impossible; QF1 locked to ids[0] beats a forced ids[1].
    clean, sup = bt.analyse(cfg, {"SF1": ids[4], "QF1": ids[1]}, {"QF1": ids[0]})
    assert "SF1" not in clean and "QF1" not in clean
    assert sup["SF1"].sa == [ids[0]]


def test_page_interaction_forces_winner():
    ids = _ids()
    at = AppTest.from_file(PAGE, default_timeout=90)
    at.run()
    assert not at.exception
    base_top = [m.value for m in at.metric[:3]]
    at.session_state["wi_QF1"] = ids[1]
    at.session_state["wi_QF2"] = ids[2]
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    # SF1 options are exactly the two forced winners (+ model).
    sf1 = next(w for w in at.segmented_control if w.key == "wi_SF1")
    assert len(sf1.options) == 3
    at.session_state["wi_SF1"] = ids[1]
    at.run()
    assert not at.exception
    # Changing an upstream choice invalidates the SF1 choice instead of crashing.
    at.session_state["wi_QF1"] = ids[0]
    at.run()
    assert not at.exception
    assert at.session_state["wi_SF1"] == "modelo"
    at.button(key="wi_reset").click().run()
    assert not at.exception
    assert [m.value for m in at.metric[:3]] == base_top


def test_page_timeline_team_matrix_and_match_widgets():
    at = AppTest.from_file(PAGE, default_timeout=90)
    at.run()
    first = at.select_slider(key="tl_ts").options[0]
    at.select_slider(key="tl_ts").set_value(first)
    at.run()
    assert not at.exception
    at.selectbox(key="match_sel").set_value("FINAL")
    at.run()
    assert not at.exception
    at.selectbox(key="team_sel").set_value(at.selectbox(key="team_sel").options[3])
    at.run()
    assert not at.exception
    at.segmented_control(key="matrix_bo").set_value("Bo5")
    at.run()
    assert not at.exception
    assert len(at.dataframe) == 1
