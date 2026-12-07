import numpy as np
import pandas as pd
import pytest

from cs2pred.dp.map_dp import RoundCtx
from cs2pred.model import features as F
from cs2pred.model import round_model as R

pytestmark = pytest.mark.skipif(not (F.PROC / "maps.parquet").exists(), reason="processed data missing")

COLS = ["elo_overall", "elo_map", "elo_map_n", "rating_form", "kast_form", "ct_rate", "t_rate", "gbar_ct",
        "resid_share", "resid_map", "lag_winrate", "lag_rd", "n_lag", "ct_n", "t_n", "n_player_maps"]


@pytest.fixture(scope="module")
def inputs():
    return F.load_inputs()


def _table(inputs, **kw):
    maps, players, matches, warm = inputs
    h = F.History(maps, players, matches, warm, F.FeatureParams())
    return h, F.feature_table(h)


def test_features_no_leakage(inputs):
    """Perturbing a later (or same-day) match must not change features of earlier matches."""
    maps, players, matches, warm = inputs
    _, base = _table(inputs)
    tail = maps.sort_values("date").iloc[-30:]
    cut = tail.date.iloc[10]
    # 1) perturb everything on/after a cut date: scores, half scores, player stats, map names
    m2 = maps.copy()
    late = m2.date >= cut
    m2.loc[late, "team1_score"], m2.loc[late, "team2_score"] = m2.loc[late, "team2_score"] + 3, m2.loc[late, "team1_score"]
    for c in ["team1_ct_rounds", "team1_t_rounds"]:
        m2.loc[late, c] = m2.loc[late, c] + 2
    p2 = players.copy()
    late_ids = set(m2.loc[late, "map_id"])
    sel = p2.map_id.isin(late_ids)
    p2.loc[sel, "rating"] = p2.loc[sel, "rating"] * 0 + 0.2
    p2.loc[sel, "kast"] = 0.1
    h2 = F.History(m2, p2, matches, warm, F.FeatureParams())
    t2 = F.feature_table(h2)
    # same-day rows share the cut's calendar day: the first rows of that day see only strictly earlier days
    cutday = F.day_of(cut)
    a = base[base.date.map(F.day_of) <= cutday].sort_values(["map_id", "team_id"]).reset_index(drop=True)
    b = t2[t2.date.map(F.day_of) <= cutday].sort_values(["map_id", "team_id"]).reset_index(drop=True)
    cols = [c for c in COLS if c in a.columns]
    pd.testing.assert_frame_equal(a[cols], b[cols])
    # sanity: perturbation does change later rows
    a2 = base[base.date.map(F.day_of) > cutday].sort_values(["map_id", "team_id"])
    b2 = t2[t2.date.map(F.day_of) > cutday].sort_values(["map_id", "team_id"])
    assert not np.allclose(a2[COLS].to_numpy(float), b2[COLS].to_numpy(float))


def test_same_day_not_used(inputs):
    maps, players, matches, warm = inputs
    h = F.History(maps, players, matches, warm, F.FeatureParams())
    r = h.maps.iloc[300]
    d = F.day_of(r.date)
    f_now = h.features(r.team1_id, r.map_name, d)
    f_next = h.features(r.team1_id, r.map_name, d + 1)
    assert f_now["elo_map_n"] <= f_next["elo_map_n"]
    # the series' own maps appear only from the next day on
    assert f_now["n_lag"] <= f_next["n_lag"]


def test_lagged_features_walk_forward(inputs):
    """Lagged residuals of a match depend only on earlier days: removing all maps from a match's day on leaves them unchanged."""
    maps, players, matches, warm = inputs
    h = F.History(maps, players, matches, warm, F.FeatureParams())
    r = h.maps.iloc[600]
    d = F.day_of(r.date)
    early = maps[maps.date.map(F.day_of) < d]
    h2 = F.History(early, players, matches, warm, F.FeatureParams())
    for t in (r.team1_id, r.team2_id):
        a, b = h.features(t, r.map_name, d), h2.features(t, r.map_name, d)
        for k in COLS:
            if k in a:
                assert a[k] == pytest.approx(b[k], abs=1e-9), k


@pytest.fixture(scope="module")
def econ_T():
    econ = R.fit_econ(R.load_econ_pairs(), K=4)
    from cs2pred.economy.transitions import load_transitions
    T, _ = load_transitions(R.ECON_DIR / "transitions_pooled.npz")
    return econ, T


def test_econ_sane(econ_T):
    econ, _ = econ_T
    p = R.sigmoid(econ.ct_logit)
    assert p[3, 0] > 0.8 and p[3, 1] > 0.6      # CT full vs T eco/force
    assert p[0, 3] < 0.2                          # CT eco vs T full
    assert 0.3 < R.sigmoid(econ.pistol_ct) < 0.7
    # antisymmetry: A on CT with (x, y) vs B on T with (y, x)
    for x in range(4):
        for y in range(4):
            assert econ.logit("ct", x, y) == pytest.approx(-econ.logit("t", y, x))
    assert econ.logit("ct", "ot", "ot") == econ.logit("ct", 3, 3)


def test_g_monotone_and_centred(econ_T):
    econ, T = econ_T
    g = R.g_grid(econ, T, np.linspace(-2, 2, 21))
    for s in g:
        assert np.all(np.diff(g[s]) > 0)
        assert 0 < g[s].min() and g[s].max() < 1


def _mini_model(econ_T, beta_elo=0.3):
    econ, T = econ_T
    cols = ["elo_ov", "ct_sign"]
    m = R.RoundModel(econ, T, R.g_grid(econ, T, R.GRID[::8]) if False else {"ct": np.zeros(1), "t": np.zeros(1)}, np.array([beta_elo, 0.1]), cols)
    return m


def test_p_map_symmetry(econ_T):
    econ, T = econ_T
    m = _mini_model(econ_T)
    fa = dict(elo_overall=1560.0, elo_map=1560.0, rating_form=1.1, kast_form=.72, ct_rate=.55, t_rate=.5, gbar_ct=.527,
              resid_share=0, resid_map=0, lag_winrate=0, lag_rd=0)
    fb = dict(fa, elo_overall=1500.0, elo_map=1500.0)
    pa = m.p_map_from_feats(fa, fb, "mirage")
    pb = m.p_map_from_feats(fb, fa, "mirage")
    assert 0 < pa < 1 and pa > 0.5
    assert pa + pb == pytest.approx(1.0, abs=1e-6)
    p_ct = m.p_map_from_feats(fa, fb, "mirage", "ct")
    p_t = m.p_map_from_feats(fa, fb, "mirage", "t")
    assert pa == pytest.approx(0.5 * (p_ct + p_t))
    # equal teams -> 0.5
    assert m.p_map_from_feats(fa, fa, "mirage") == pytest.approx(0.5, abs=1e-6)


def test_saved_model_loads_and_predicts():
    if not (R.MODEL_DIR / "round_model.npz").exists():
        pytest.skip("model not fitted yet")
    m = R.load_model()
    maps = pd.read_parquet(F.PROC / "maps.parquet")
    r = maps.iloc[-1]
    a, b = int(r.team1_id), int(r.team2_id)
    p = m.p_map(a, b, "mirage", "2026-12-10")
    q = m.p_map(b, a, "mirage", "2026-12-10")
    assert 0 < p < 1 and p + q == pytest.approx(1.0, abs=1e-6)
    f = m.p_round_fn(a, b, "mirage", "2026-12-10")
    assert 0 < f(RoundCtx("ct", "pistol", "pistol", 0, 0, 1)) < 1
    assert 0 < f(RoundCtx("t", 3, 0, 5, 5, 11)) < 1


def test_momentum_and_prev_map_helpers():
    from cs2pred.model.autoreg import logit_fit, prev_map_test
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(4000), rng.normal(size=4000)])
    y = (rng.random(4000) < 1 / (1 + np.exp(-(0.3 + 0.8 * X[:, 1])))).astype(float)
    f = logit_fit(X, y)
    assert abs(f["beta"][1] - 0.8) < 0.15 and abs(f["beta"][0] - 0.3) < 0.15
