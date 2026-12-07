import numpy as np
import pytest

from cs2pred.dp import bracket_probs, simulate_bracket, standard_bracket
from cs2pred.dp.bracket_dp import bracket_config_from_dict, load_bracket_yaml

TEAMS = list("ABCDEFGH")
PAIRS = [("A", "B"), ("C", "D"), ("E", "F"), ("G", "H")]
STRENGTH = dict(zip(TEAMS, [2.0, 1.2, 1.7, 0.9, 1.4, 1.0, 1.1, 0.6]))


def p_series(a, b, bo):
    d = STRENGTH[a] - STRENGTH[b]
    pm = 1 / (1 + np.exp(-d))
    need = bo // 2 + 1  # series from per-map p
    from math import comb
    return sum(comb(need - 1 + k, k) * pm**need * (1 - pm) ** k for k in range(need))


def check_sums(df):
    assert df.p_champion.sum() == pytest.approx(1)
    assert df.p_final.sum() == pytest.approx(2)
    assert df.p_sf.sum() == pytest.approx(4)
    assert df.p_third.sum() == pytest.approx(1)


def test_sums_and_mc():
    df = bracket_probs(TEAMS, PAIRS, p_series)
    check_sums(df)
    cfg = standard_bracket(PAIRS)
    mc = simulate_bracket(cfg, p_series, n=200_000, seed=1, teams=TEAMS)
    for col in ("p_sf", "p_final", "p_champion", "p_third"):
        assert np.abs(df[col].values - mc[col].values).max() < 0.006, col


def test_fixed_results():
    res = {"QF1": "B", "QF2": "C"}
    df = bracket_probs(TEAMS, PAIRS, p_series, results=res).set_index("team")
    assert df.loc["A", ["p_sf", "p_final", "p_champion", "p_third"]].sum() == 0
    assert df.loc["D", "p_sf"] == 0
    assert df.loc["B", "p_sf"] == pytest.approx(1) and df.loc["C", "p_sf"] == pytest.approx(1)
    check_sums(df.reset_index())
    cfg = standard_bracket(PAIRS, results=res)
    mc = simulate_bracket(cfg, p_series, n=200_000, seed=2, teams=TEAMS).set_index("team")
    assert np.abs(df.values - mc.values).max() < 0.006
    # a fully played bracket is deterministic
    full = {"QF1": "A", "QF2": "C", "QF3": "E", "QF4": "G", "SF1": "A", "SF2": "G", "F": "G", "P3": "C"}
    d2 = bracket_probs(TEAMS, PAIRS, p_series, results=full).set_index("team")
    assert d2.loc["G", "p_champion"] == 1 and d2.loc["C", "p_third"] == 1 and d2.loc["A", "p_final"] == 1


def test_yaml_and_dict(tmp_path):
    pytest.importorskip("yaml")
    text = """
matches:
  - {id: QF1, stage: qf, a: A, b: B}
  - {id: QF2, stage: qf, a: C, b: D}
  - {id: QF3, stage: qf, a: E, b: F}
  - {id: QF4, stage: qf, a: G, b: H}
  - {id: SF1, stage: sf, a: "W:QF1", b: "W:QF3"}
  - {id: SF2, stage: sf, a: "W:QF2", b: "W:QF4"}
  - {id: F, stage: final, a: "W:SF1", b: "W:SF2", best_of: 3}
  - {id: P3, stage: third, a: "L:SF1", b: "L:SF2"}
results: {QF1: A}
"""
    f = tmp_path / "b.yaml"
    f.write_text(text)
    cfg = load_bracket_yaml(f)
    assert cfg.matches[-2].best_of == 3 and cfg.matches[4].best_of == 3
    df = bracket_probs(None, None, p_series, config=cfg)
    check_sums(df)
    assert df.set_index("team").loc["B", "p_sf"] == 0
    cfg2 = bracket_config_from_dict({"qf_pairs": PAIRS})
    check_sums(bracket_probs(TEAMS, None, p_series, config=cfg2))
