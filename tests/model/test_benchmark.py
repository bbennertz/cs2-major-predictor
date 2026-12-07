import numpy as np
import pandas as pd
import pytest

from cs2pred.model import benchmark as B

MAPS = ["mirage", "nuke", "ancient"]


def synth(n=240, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({
        "d_elo_ov": rng.normal(0, 80, n), "d_elo_map": rng.normal(0, 90, n), "d_rating": rng.normal(0, 0.08, n),
        "d_kast": rng.normal(0, 0.03, n), "d_ct": rng.normal(0, 0.03, n), "d_t": rng.normal(0, 0.03, n),
        "map_name": rng.choice(MAPS, n),
    })
    d["y"] = (rng.random(n) < 1 / (1 + np.exp(-d.d_elo_map / 150 - d.d_rating * 5))).astype(float)
    d["match_id"] = np.arange(n) // 2
    d["mdate"] = pd.Timestamp("2026-10-01", tz="UTC") + pd.to_timedelta(np.arange(n) // 2, unit="D")
    return d


def swapped(d):
    s = d.copy()
    for c in B.DIFF:
        s[c] = -s[c]
    return s


@pytest.mark.parametrize("kind", ["xgb", "lgbm", "lr"])
def test_symmetry(kind):
    d = synth()
    tr, te = d.iloc[:180], d.iloc[180:]
    cut = te.mdate.min()
    p, _ = B.fit_predict(d, cut, te, kind, MAPS, do_tune=False,
                         hp={"xgb": dict(lr=0.1, depth=2, mcw=5, lam=5), "lgbm": dict(lr=0.1, depth=2, leaves=4, mcs=10, lam=5),
                             "lr": dict(C=0.3)}[kind], n_est=30)
    q, _ = B.fit_predict(d, cut, swapped(te), kind, MAPS, do_tune=False,
                         hp={"xgb": dict(lr=0.1, depth=2, mcw=5, lam=5), "lgbm": dict(lr=0.1, depth=2, leaves=4, mcs=10, lam=5),
                             "lr": dict(C=0.3)}[kind], n_est=30)
    np.testing.assert_allclose(p + q, 1.0, atol=1e-9)
    assert ((p > 0) & (p < 1)).all()


def test_no_leakage_labels_after_cutoff_ignored():
    d = synth()
    te = d.iloc[180:]
    cut = te.mdate.min()
    d2 = d.copy()
    d2.loc[d2.mdate >= cut, "y"] = 1.0 - d2.loc[d2.mdate >= cut, "y"]  # corrupt every label at/after the cutoff
    hp = dict(lr=0.1, depth=2, mcw=5, lam=5)
    p1, i1 = B.fit_predict(d, cut, te, "xgb", MAPS, do_tune=False, hp=hp, n_est=30)
    p2, i2 = B.fit_predict(d2, cut, te, "xgb", MAPS, do_tune=False, hp=hp, n_est=30)
    np.testing.assert_allclose(p1, p2)
    assert i1["n_train"] == (d.mdate < cut).sum()


def test_tuning_uses_only_training_window():
    d = synth()
    cut = d.mdate.iloc[120]
    tr = d[d.mdate < cut]
    for itr, iva in B.time_folds(tr):
        assert tr.iloc[itr].mdate.max() < tr.iloc[iva].mdate.min()
    d2 = d.copy()
    d2.loc[d2.mdate >= cut, "y"] = 1 - d2.loc[d2.mdate >= cut, "y"]
    te = d[d.mdate >= cut]
    p1, i1 = B.fit_predict(d, cut, te, "lr", MAPS)
    p2, i2 = B.fit_predict(d2, cut, te, "lr", MAPS)
    np.testing.assert_allclose(p1, p2)
    assert i1["hp"] == i2["hp"]


def test_ensemble_in_unit_interval():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({f"p_{k}": rng.uniform(0.001, 0.999, 50) for k in ("dp", "lr", "xgb")})
    e = B.add_ensembles(df)
    for c in ("p_ens_dp_xgb", "p_ens_dp_lr_xgb"):
        assert ((e[c] >= 0) & (e[c] <= 1)).all()


def test_bootstrap_paired_diff_zero_for_same_model():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.3, 0.7, 120)
    df = pd.DataFrame({"match_id": np.arange(120) // 2, "y": (rng.random(120) < p).astype(float), "p_dp": p, "p_xgb": p})
    r = B.bootstrap(df, ["dp", "xgb"], n_boot=200)
    assert r["xgb"]["d_ll_vs_ref"][0] == pytest.approx(0.0)
