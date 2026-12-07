import pytest

from cs2pred.dp import series_score_distribution, series_win_prob

ONE = [(1.0, ["a", "b", "c", "d", "e"])]


def test_bo3():
    pm = {m: 0.6 for m in "abcde"}
    assert series_win_prob(pm, ONE, 3) == pytest.approx(0.648)
    assert series_win_prob(pm, ONE, 1) == pytest.approx(0.6)
    assert series_win_prob(pm, ONE, 5) == pytest.approx(0.6**3 * (1 + 3 * 0.4 + 6 * 0.16))


def test_in_progress():
    pm = {m: 0.6 for m in "abcde"}
    assert series_win_prob(pm, ONE, 3, 1, 0) == pytest.approx(1 - 0.4**2)
    assert series_win_prob(pm, ONE, 3, 0, 1) == pytest.approx(0.36)
    assert series_win_prob(pm, ONE, 3, 1, 1) == pytest.approx(0.6)
    # live probability overrides the current map (position 1 here)
    assert series_win_prob(pm, ONE, 3, 1, 0, current_map=0.9) == pytest.approx(0.9 + 0.1 * 0.6)
    assert series_win_prob(pm, ONE, 3, 2, 0) == 1.0 and series_win_prob(pm, ONE, 3, 0, 2) == 0.0


def test_veto_mix_and_score_dist():
    pm = {"x": 0.8, "y": 0.3, "z": 0.5}
    vd = [(0.25, ["x", "y", "z"]), (0.75, ["y", "x", "z"])]
    d = series_score_distribution(pm, vd, 3)
    assert sum(d.values()) == pytest.approx(1)
    assert set(d) == {(2, 0), (2, 1), (1, 2), (0, 2)}
    assert series_win_prob(pm, vd, 3) == pytest.approx(d[(2, 0)] + d[(2, 1)])
    # (2,0) with maps x,y: 0.8*0.3 ; with y,x: 0.3*0.8 -> same
    assert d[(2, 0)] == pytest.approx(0.24)


def test_bad_inputs():
    with pytest.raises(ValueError):
        series_win_prob({"a": 0.5}, [(0.5, ["a"])], 1)


def test_momentum_zero_identical():
    pm = {"x": 0.8, "y": 0.3, "z": 0.5}
    vd = [(0.25, ["x", "y", "z"]), (0.75, ["y", "x", "z"])]
    assert series_score_distribution(pm, vd, 3, momentum_logit=0.0) == series_score_distribution(pm, vd, 3)
    pm5 = {m: 0.55 for m in 'abcde'}
    v5 = [(1.0, list('abcde'))]
    assert series_win_prob(pm5, v5, 5, momentum_logit=0.0) == series_win_prob(pm5, v5, 5)


def test_momentum_effects():
    pm = {"x": 0.6, "y": 0.6, "z": 0.6}
    vd = [(1.0, ["x", "y", "z"])]
    d0 = series_score_distribution(pm, vd, 3)
    d1 = series_score_distribution(pm, vd, 3, momentum_logit=0.3)
    assert sum(d1.values()) == pytest.approx(1)
    assert d1[(2, 0)] > d0[(2, 0)] and d1[(0, 2)] > d0[(0, 2)]
    assert d1[(2, 1)] < d0[(2, 1)]
    # winner of map 1 is favoured: P(A wins series | A won map 1) rises, P(A | B won map 1) falls
    assert series_win_prob(pm, vd, 3, 1, 0, last_winner="a", momentum_logit=0.3) > series_win_prob(pm, vd, 3, 1, 0)
    assert series_win_prob(pm, vd, 3, 0, 1, last_winner="b", momentum_logit=0.3) < series_win_prob(pm, vd, 3, 0, 1)
    # Bo5 sums to one with a veto mix
    d5 = series_score_distribution({m: 0.55 for m in "abcde"}, [(0.5, list("abcde")), (0.5, list("edcba"))], 5,
                                   momentum_logit=0.2)
    assert sum(d5.values()) == pytest.approx(1)
