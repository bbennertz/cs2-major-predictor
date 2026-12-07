"""Model-comparison benchmark on the walk-forward backtests of ``backtest.py``.

    PYTHONPATH=src python -m cs2pred.model.benchmark [--tag _v2] [--no-rolling] [--n-boot 2000]

Predicts P(team1 wins map) with: Elo-only, the decomposed round->map DP model, logistic regression on feature
differences, XGBoost, LightGBM, and two ensembles.  Features come from ``data/processed/features_team_map.parquet``
(strictly pre-match, see ``features.py``); nothing is re-implemented here.  Tree/linear models are trained on
symmetrically augmented data (each map twice, teams swapped, label flipped) and predict
``0.5 * (f(x) + 1 - f(swap(x)))`` so that p(a,b) + p(b,a) = 1.  Hyper-parameters are picked by time-ordered CV
inside the training window only.  A secondary round-level comparison (categorical vs continuous economy) uses the
sneakyzero table.  Outputs: ``data/reports/model/benchmark{tag}.md|png`` and ``data/interim/model/benchmark/{tag}/``.
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
import time
import warnings

import numpy as np
import pandas as pd

from . import features as F
from .backtest import REPORT, elo_scale_fit, series_probs
from .features import MAJOR_EVENT_IDS, PROC

log = logging.getLogger("model.benchmark")
OUT_DIR = F.INTERIM / "model" / "benchmark"
MODELS = ["elo", "dp", "lr", "xgb", "lgbm", "ens_dp_xgb", "ens_dp_lr_xgb"]
LABEL = {"elo": "Elo-only", "dp": "Decomposed DP (base)", "lr": "Logistic (diffs + map)", "xgb": "XGBoost", "lgbm": "LightGBM",
         "ens_dp_xgb": "Ensemble DP+XGB", "ens_dp_lr_xgb": "Ensemble DP+LR+XGB"}
# antisymmetric features (change sign when the two teams are swapped); the first three are constrained monotone (+)
DIFF = ["d_elo_ov", "d_elo_map", "d_rating", "d_kast", "d_ct", "d_t"]
MONO = {"d_elo_ov", "d_elo_map", "d_rating"}
SCALE = {"d_elo_ov": 100.0, "d_elo_map": 100.0, "d_rating": 0.1, "d_kast": 0.05, "d_ct": 0.05, "d_t": 0.05}


# ============================================================================ data
def build_map_frame(ft: pd.DataFrame, maps: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """One row per map, team1 minus team2 feature differences.  ``mdate`` = first map date of the series."""
    a = ft[ft.is_team1].set_index("map_id")
    b = ft[~ft.is_team1].set_index("map_id")
    m = maps.set_index("map_id").join(matches.set_index("match_id")[["event_id", "best_of"]], on="match_id")
    d = pd.DataFrame(index=m.index)
    d["d_elo_ov"] = a.elo_overall - b.elo_overall
    d["d_elo_map"] = a.elo_map - b.elo_map
    d["d_rating"] = a.rating_form - b.rating_form
    d["d_kast"] = a.kast_form - b.kast_form
    d["d_ct"] = a.ct_rate - b.ct_rate
    d["d_t"] = a.t_rate - b.t_rate
    out = pd.concat([m, d], axis=1).reset_index()
    out["y"] = (out.team1_score > out.team2_score).astype(float)
    out["mdate"] = out.groupby("match_id")["date"].transform("min")
    return out.sort_values(["date", "match_id", "map_number"]).reset_index(drop=True)


def split_windows(fr: pd.DataFrame, rolling: bool = True, min_train: int = 300) -> dict:
    """{name: (train_mask, test_mask)} using the match start date for both sides (no series is split)."""
    maj = fr.event_id.isin(MAJOR_EVENT_IDS)
    major_start = fr.loc[maj, "mdate"].min()
    pre = ~maj & (fr.mdate < major_start)
    nov = pd.Timestamp("2026-11-01", tz="UTC")
    out = {"major": (pre, maj), "pre_nov": (pre & (fr.mdate < nov), pre & (fr.mdate >= nov))}
    if rolling:
        first, last = fr.mdate.min(), fr.mdate.max()
        cuts = [c for c in pd.date_range(first.normalize().replace(day=1), last, freq="MS")
                if (fr.mdate < c).sum() >= min_train and (fr.mdate >= c).sum() > 0]
        out["rolling"] = (None, cuts)
    return out


# ============================================================================ symmetric models
def _design(fr: pd.DataFrame, maplist: list[str], kind: str, sign: float = 1.0) -> np.ndarray:
    X = fr[DIFF].to_numpy(float) * sign
    if kind == "lr":
        X = X / np.array([SCALE[c] for c in DIFF])
        oh = np.stack([(fr.map_name == m).to_numpy(float) for m in maplist], 1)
        inter = oh * (fr.d_elo_map.to_numpy(float) * sign / SCALE["d_elo_map"])[:, None]
        return np.hstack([X, inter])
    oh = np.stack([(fr.map_name == m).to_numpy(float) for m in maplist], 1)
    return np.hstack([X, oh])


def _augment(fr, maplist, kind):
    X = np.vstack([_design(fr, maplist, kind, 1.0), _design(fr, maplist, kind, -1.0)])
    y = np.r_[fr.y.to_numpy(float), 1 - fr.y.to_numpy(float)]
    return X, y


def _mono_vec(kind: str, maplist) -> list[int]:
    return [1 if c in MONO else 0 for c in DIFF] + [0] * len(maplist)


def _ll(y, p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _make(kind: str, hp: dict, n_est: int, maplist, es=None):
    mono = _mono_vec(kind, maplist)
    if kind == "xgb":
        import xgboost as xgb
        return xgb.XGBClassifier(n_estimators=n_est, learning_rate=hp["lr"], max_depth=hp["depth"], min_child_weight=hp["mcw"],
                                 reg_lambda=hp["lam"], subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=2,
                                 monotone_constraints=tuple(mono), random_state=0, verbosity=0, early_stopping_rounds=es)
    if kind == "lgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(n_estimators=n_est, learning_rate=hp["lr"], num_leaves=hp["leaves"], max_depth=hp["depth"],
                                  min_child_samples=hp["mcs"], reg_lambda=hp["lam"], subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.8, monotone_constraints=mono, random_state=0, verbose=-1, n_jobs=2)
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=hp["C"], fit_intercept=False, max_iter=2000)


GRIDS = {
    "xgb": [dict(lr=0.03, depth=d, mcw=m, lam=l) for d, m, l in itertools.product((1, 2, 3), (5, 15), (5, 30))],
    "lgbm": [dict(lr=0.03, depth=d, leaves=2 ** d, mcs=m, lam=l) for d, m, l in itertools.product((1, 2), (10, 30), (5, 30))],
    "lr": [dict(C=c) for c in (0.01, 0.03, 0.1, 0.3, 1.0)],
}


def time_folds(fr: pd.DataFrame, n_chunks: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window folds ordered by series start; chunk i+1 validates a model fitted on chunks <= i."""
    mids = fr.drop_duplicates("match_id").sort_values("mdate").match_id.to_numpy()
    chunks = np.array_split(mids, n_chunks)
    folds = []
    for i in range(1, n_chunks):
        tr = fr.match_id.isin(np.concatenate(chunks[:i])).to_numpy()
        va = fr.match_id.isin(chunks[i]).to_numpy()
        folds.append((np.flatnonzero(tr), np.flatnonzero(va)))
    return folds


def _fit_one(kind, hp, n_est, tr, maplist, va=None):
    X, y = _augment(tr, maplist, kind)
    if kind == "lr":
        return _make(kind, hp, n_est, maplist).fit(X, y), None
    if va is None:
        return _make(kind, hp, n_est, maplist).fit(X, y), None
    Xv, yv = _augment(va, maplist, kind)
    if kind == "xgb":
        m = _make(kind, hp, 600, maplist, es=30).fit(X, y, eval_set=[(Xv, yv)], verbose=False)
        return m, int(m.best_iteration) + 1
    import lightgbm as lgb
    m = _make(kind, hp, 600, maplist).fit(X, y, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(30, verbose=False)])
    return m, int(m.best_iteration_ or 1)


def predict_sym(model, fr: pd.DataFrame, maplist, kind: str) -> np.ndarray:
    """0.5*(p(a,b) + 1 - p(b,a)): exactly antisymmetric around 0.5 under a team swap."""
    p1 = model.predict_proba(_design(fr, maplist, kind, 1.0))[:, 1]
    p2 = model.predict_proba(_design(fr, maplist, kind, -1.0))[:, 1]
    return 0.5 * (p1 + 1.0 - p2)


def tune(kind: str, tr: pd.DataFrame, maplist) -> tuple[dict, int, float]:
    """Time-ordered CV on the training window only; returns (best hp, n_estimators, mean CV log-loss)."""
    folds = time_folds(tr)
    best = (9.0, None, 0)
    for hp in GRIDS[kind]:
        lls, its = [], []
        for itr, iva in folds:
            a, v = tr.iloc[itr], tr.iloc[iva]
            m, it = _fit_one(kind, hp, 0, a, maplist, v)
            lls.append(_ll(v.y.to_numpy(), predict_sym(m, v, maplist, kind)))
            its.append(it)
        r = (float(np.mean(lls)), hp, int(np.mean([i for i in its if i] or [0])))
        if r[0] < best[0]:
            best = r
    return best[1], best[2], best[0]


def fit_predict(fr: pd.DataFrame, cutoff, test: pd.DataFrame, kind: str, maplist, train_mask=None, do_tune: bool = True,
                hp: dict | None = None, n_est: int | None = None) -> tuple[np.ndarray, dict]:
    """Fit on rows of ``fr`` with ``mdate < cutoff`` (and ``train_mask`` if given) and predict ``test`` symmetrically."""
    tr = fr[fr.mdate < cutoff] if train_mask is None else fr[train_mask & (fr.mdate < cutoff)]
    assert (tr.mdate < cutoff).all()
    info = {}
    if do_tune:
        hp, n_est, cv = tune(kind, tr, maplist)
        info["cv_logloss"] = cv
    if kind == "lr":
        n_est = 0
    else:
        n_est = max(20, int(round((n_est or 100) * 1.2)))
    m, _ = _fit_one(kind, hp, n_est, tr, maplist)
    info.update(hp=hp, n_estimators=n_est, n_train=len(tr))
    return predict_sym(m, test, maplist, kind), info


# ============================================================================ DP model
class DPRunner:
    def __init__(self, ft, maps, h_unused=None):
        from cs2pred.economy.transitions import load_transitions
        from .round_model import ECON_DIR, g_grid, fit_econ, load_econ_pairs
        self.feats = {(r["map_id"], r["team_id"]): r for r in ft.to_dict("records")}
        self.econ = fit_econ(load_econ_pairs(), K=4)
        self.T, _ = load_transitions(ECON_DIR / "transitions_pooled.npz")
        self.g = g_grid(self.econ, self.T)
        self.maps = maps.set_index("map_id")

    def predict(self, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        from .backtest import predict_maps
        from .round_model import fit_round_model
        tr = self.maps.loc[train.map_id].reset_index()
        te = self.maps.loc[test.map_id].reset_index()
        m = fit_round_model(tr, self.feats, [], hist=None, ref=tr.date.max(), econ=self.econ, T=self.T, g=self.g)
        return predict_maps(m, te, self.feats)


# ============================================================================ evaluation
def _metric_arrays(y, p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)), (p - y) ** 2, ((p > 0.5) == (y > 0.5)).astype(float)


def bootstrap(df: pd.DataFrame, models: list[str], cluster: str = "match_id", n_boot: int = 2000, seed: int = 0, ref: str = "dp") -> dict:
    """Cluster bootstrap (resample series).  Returns per-model metrics with 95% CI and paired log-loss difference vs ``ref``."""
    rng = np.random.default_rng(seed)
    ids, inv = np.unique(df[cluster].to_numpy(), return_inverse=True)
    k = len(ids)
    cnt = np.bincount(inv, minlength=k).astype(float)
    idx = rng.integers(0, k, size=(n_boot, k))
    res, ll_c = {}, {}
    for mname in models:
        l, b, a = _metric_arrays(df.y, df[f"p_{mname}"])
        s = [np.bincount(inv, weights=v, minlength=k) for v in (l, b, a)]
        ll_c[mname] = s[0]
        boot = [np.sum(x[idx], 1) / np.sum(cnt[idx], 1) for x in s]
        pt = [x.sum() / cnt.sum() for x in s]
        res[mname] = {n: (float(pt[i]), float(np.percentile(boot[i], 2.5)), float(np.percentile(boot[i], 97.5)))
                      for i, n in enumerate(("logloss", "brier", "acc"))}
        res[mname]["n"] = len(df)
    for mname in models:
        if mname == ref:
            continue
        d = ll_c[mname] - ll_c[ref]
        bd = np.sum(d[idx], 1) / np.sum(cnt[idx], 1)
        pt = d.sum() / cnt.sum()
        p2 = float(min(1.0, 2 * min(np.mean(bd <= 0), np.mean(bd >= 0))))
        res[mname]["d_ll_vs_ref"] = (float(pt), float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5)), p2)
    return res


def add_ensembles(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["p_ens_dp_xgb"] = (df.p_dp + df.p_xgb) / 2
    df["p_ens_dp_lr_xgb"] = (df.p_dp + df.p_lr + df.p_xgb) / 3
    return df


def series_from_maps(preds: pd.DataFrame, matches: pd.DataFrame, vetoes: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    base = None
    for mname in models:
        pm = {(r.match_id, r.map_name): getattr(r, f"p_{mname}") for r in preds.itertuples()}
        s = series_probs(preds, matches[matches.match_id.isin(preds.match_id)], vetoes, pm).set_index("match_id")
        if base is None:
            base = s[["best_of", "y"]].copy()
        base[f"p_{mname}"] = s["p_team1"]
    return base.dropna().reset_index()


# ============================================================================ round-level (sneakyzero)
def round_level(n_splits: int = 5, seed: int = 0) -> dict:
    """Grouped-by-match CV log-loss: categorical K=4 cell logistic vs XGBoost on continuous equipment values."""
    import xgboost as xgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from cs2pred.economy.categories import load_categorizer
    from cs2pred.economy.transitions import add_loss_bonus
    from .round_model import ECON_DIR

    cat = load_categorizer(ECON_DIR / "chosen_categorizer.json")
    d = add_loss_bonus(pd.read_parquet(ECON_DIR / "team_rounds.parquet"))
    d["cat"] = cat.assign_many(d["equip_value"].to_numpy(float))
    ct = d[d.side == "ct"][["map_uid", "round_num", "cat", "equip_value", "lb", "won", "is_pistol", "match_id"]].rename(
        columns={"cat": "cat_ct", "equip_value": "eq_ct", "lb": "lb_ct", "won": "ct_won"})
    t = d[d.side == "t"][["map_uid", "round_num", "cat", "equip_value", "lb"]].rename(columns={"cat": "cat_t", "equip_value": "eq_t", "lb": "lb_t"})
    w = ct.merge(t, on=["map_uid", "round_num"])
    w = w[(~w.is_pistol) & (w.round_num <= 24)].dropna(subset=["eq_ct", "eq_t"]).reset_index(drop=True)
    y = w.ct_won.to_numpy(int)
    K = len(cat.categories)
    cell = w.cat_ct.to_numpy() * K + w.cat_t.to_numpy()
    Xc = np.zeros((len(w), K * K + 1))
    Xc[np.arange(len(w)), cell] = 1.0
    Xc[:, -1] = 100.0
    lbo = np.stack([(w.lb_ct == i).to_numpy(float) for i in range(5)] + [(w.lb_t == i).to_numpy(float) for i in range(5)], 1)
    Xcl = np.hstack([Xc, lbo])
    eq = w[["eq_ct", "eq_t"]].to_numpy(float)
    Xe = np.column_stack([eq, eq[:, 0] - eq[:, 1]])
    Xel = np.column_stack([Xe, w.lb_ct, w.lb_t])
    specs = {"categorical K=4 (cell logistic)": ("lr", Xc), "categorical K=4 + loss bonus": ("lr", Xcl),
             "XGBoost continuous equip (both teams)": ("xgb", Xe), "XGBoost continuous equip + loss bonus (both teams)": ("xgb", Xel)}
    oof = {k: np.zeros(len(w)) for k in specs}
    rng = np.random.default_rng(seed)
    for tr, te in GroupKFold(n_splits).split(Xc, y, w.match_id):
        mids = w.match_id.to_numpy()[tr]
        um = np.unique(mids)
        val_m = set(rng.choice(um, size=max(1, int(0.15 * len(um))), replace=False))
        isv = np.array([m in val_m for m in mids])
        for k, (kind, X) in specs.items():
            if kind == "lr":
                m = LogisticRegression(C=1.0, fit_intercept=False, max_iter=2000).fit(X[tr], y[tr])
            else:
                m = xgb.XGBClassifier(n_estimators=800, learning_rate=0.05, max_depth=3, min_child_weight=50, reg_lambda=10,
                                      subsample=0.8, colsample_bytree=0.9, tree_method="hist", n_jobs=2, random_state=0,
                                      verbosity=0, early_stopping_rounds=30)
                m.fit(X[tr][~isv], y[tr][~isv], eval_set=[(X[tr][isv], y[tr][isv])], verbose=False)
            oof[k][te] = m.predict_proba(X[te])[:, 1]
    res = {k: _ll(y, p) for k, p in oof.items()}
    # grouped bootstrap of the difference (xgb continuous vs categorical)
    ids, inv = np.unique(w.match_id.to_numpy(), return_inverse=True)
    out = dict(n_rounds=len(w), n_matches=len(ids), logloss=res, diff={})
    ref = "categorical K=4 (cell logistic)"
    lref = np.bincount(inv, weights=_metric_arrays(y, oof[ref])[0], minlength=len(ids))
    cnt = np.bincount(inv, minlength=len(ids)).astype(float)
    bi = rng.integers(0, len(ids), size=(1000, len(ids)))
    for k in specs:
        if k == ref:
            continue
        dl = np.bincount(inv, weights=_metric_arrays(y, oof[k])[0], minlength=len(ids)) - lref
        bd = dl[bi].sum(1) / cnt[bi].sum(1)
        out["diff"][k] = (float(dl.sum() / cnt.sum()), float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5)))
    return out


# ============================================================================ main
def run_benchmark(tag: str = "", rolling: bool = True, n_boot: int = 2000, write: bool = True, proc=None) -> dict:
    t0 = time.time()
    warnings.filterwarnings("ignore")
    proc = proc or PROC
    ft = pd.read_parquet(proc / "features_team_map.parquet")
    import polars as pl
    maps = pl.read_parquet(proc / "maps.parquet").to_pandas()
    matches = pl.read_parquet(proc / "matches.parquet").to_pandas()
    vetoes = pl.read_parquet(proc / "vetoes.parquet").to_pandas()
    fr = build_map_frame(ft, maps, matches)
    maplist = sorted(fr.map_name.unique())
    log.info("%d maps, %s .. %s", len(fr), fr.date.min(), fr.date.max())
    dp = DPRunner(ft, maps)
    wins = split_windows(fr, rolling=rolling)
    results, preds_all, info_all = {}, {}, {}

    def predict_window(train_mask, cutoff, te):
        tr = fr[train_mask & (fr.mdate < cutoff)]
        assert tr.mdate.max() < te.mdate.min(), "leakage: training maps overlap the test window"
        P, inf = {}, {}
        s = elo_scale_fit(tr.d_elo_map.to_numpy(), tr.y.to_numpy())
        P["elo"] = 1 / (1 + 10 ** (-s * te.d_elo_map.to_numpy() / 400))
        inf["elo"] = dict(scale=s, n_train=len(tr))
        P["dp"] = dp.predict(tr, te)
        for kind in ("lr", "xgb", "lgbm"):
            P[kind], inf[kind] = fit_predict(fr, cutoff, te, kind, maplist, train_mask=train_mask)
        return P, inf

    for name, (trm, tem) in wins.items():
        if name == "rolling":
            parts, infos = [], {}
            cuts = list(tem) + [fr.mdate.max() + pd.Timedelta(days=1)]
            for c0, c1 in zip(cuts[:-1], cuts[1:]):
                te = fr[(fr.mdate >= c0) & (fr.mdate < c1)]
                P, inf = predict_window(pd.Series(True, index=fr.index), c0, te)
                parts.append(te.assign(**{f"p_{k}": v for k, v in P.items()}))
                infos[str(c0.date())] = inf
                log.info("rolling origin %s: train %d test %d", c0.date(), inf["elo"]["n_train"], len(te))
            pr = pd.concat(parts)
            info_all[name] = infos
        else:
            te = fr[tem].sort_values(["date", "match_id", "map_number"])
            cutoff = te.mdate.min()
            P, inf = predict_window(trm, cutoff, te)
            pr = te.assign(**{f"p_{k}": v for k, v in P.items()})
            info_all[name] = inf
        pr = add_ensembles(pr)
        ser = series_from_maps(pr, matches, vetoes, MODELS)
        results[name] = dict(maps=bootstrap(pr, MODELS, n_boot=n_boot), series=bootstrap(ser, MODELS, n_boot=n_boot),
                             n_maps=len(pr), n_series=len(ser))
        preds_all[name] = (pr, ser)
        log.info("%s done (%.0fs)", name, time.time() - t0)

    consistency = None
    bp = F.INTERIM / "model" / "backtest_maps.parquet"
    if bp.exists() and "major" in preds_all:
        b = pd.read_parquet(bp).set_index("map_id")
        pr = preds_all["major"][0].set_index("map_id")
        j = pr.join(b[["p_base"]], how="inner")
        consistency = dict(n=len(j), max_abs_diff=float((j.p_dp - j.p_base).abs().max()) if len(j) else None)

    rl = round_level()
    log.info("round-level %s", rl["logloss"])
    out = dict(results=results, info=info_all, round_level=rl, consistency=consistency,
               n_maps_total=len(fr), data_start=str(fr.date.min()), data_end=str(fr.date.max()))
    if write:
        write_outputs(out, preds_all, tag)
    log.info("benchmark done in %.0fs", time.time() - t0)
    return out


def _calib(y, p, bins=5):
    d = pd.DataFrame({"y": y, "p": p})
    d["b"] = pd.qcut(d.p.rank(method="first"), bins, labels=False)
    g = d.groupby("b").agg(p=("p", "mean"), y=("y", "mean"))
    return g.p.to_numpy(), g.y.to_numpy()


def _fmt(t, pct=False):
    return f"{t[0]:.4f} [{t[1]:.4f}, {t[2]:.4f}]"


def write_outputs(out: dict, preds_all: dict, tag: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    od = OUT_DIR / tag.strip("_") if tag else OUT_DIR
    od.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    for name, (pr, ser) in preds_all.items():
        pr.to_parquet(od / f"maps_{name}.parquet", index=False)
        ser.to_parquet(od / f"series_{name}.parquet", index=False)
    (od / "hyperparameters.json").write_text(json.dumps(out["info"], indent=1, default=str), encoding="utf-8")

    titles = {"major": "PGL Major Singapore (fit antes do Major, 188 mapas)", "pre_nov": "Pre-Major: fit < 2026-11-01, teste 2026-11-01..Major",
              "rolling": "Rolling-origin mensal (refit no inicio de cada mes)"}
    L = [f"# Benchmark de modelos (mapa e serie){tag}", "",
         f"Gerado por `python -m cs2pred.model.benchmark{(' --tag ' + tag) if tag else ''}`. Dados: {out['n_maps_total']} mapas, "
         f"{out['data_start'][:10]} a {out['data_end'][:10]}. Features estritamente pre-partida (dia < dia do jogo), as mesmas de `features_team_map.parquet`.", "",
         "* Modelos: Elo-only (escala ajustada no treino), DP decomposto (variante `base`, refit por janela), regressao logistica "
         "(diferencas das features + interacao mapa x diff Elo-mapa), XGBoost e LightGBM (diferencas + one-hot do mapa; monotonia + em Elo e rating), ensembles por media simples.",
         "* Trees/LR: aumento simetrico (cada mapa duas vezes, times trocados, rotulo invertido) e previsao `0.5*(p(a,b)+1-p(b,a))`, logo p(a,b)+p(b,a)=1. "
         "Hiperparametros por CV temporal expansivo (5 blocos de series) apenas dentro da janela de treino, early stopping, arvores rasas e regularizacao forte.",
         "* IC 95% por bootstrap (reamostragem de series, 2000 repeticoes). `dLL vs DP` = log-loss do modelo menos o do DP (negativo = melhor), bootstrap pareado; p bilateral.",
         "* Serie: probabilidades por mapa -> `series_win_prob` com os mapas realmente jogados (ordem real).", ""]
    if out["consistency"]:
        c = out["consistency"]
        L += [f"* Checagem: DP recomputado vs `backtest_maps.parquet` (p_base), {c['n']} mapas, diferenca maxima {c['max_abs_diff']:.2e}.", ""]
    for name, r in out["results"].items():
        L += [f"## {titles[name]}", "", f"{r['n_maps']} mapas, {r['n_series']} series.", ""]
        for lvl, lab in (("maps", "Mapas"), ("series", "Series")):
            L += [f"### {lab}", "", "| modelo | n | log-loss [IC95] | Brier [IC95] | acuracia [IC95] | dLL vs DP [IC95] | p |", "|---|---|---|---|---|---|---|"]
            for m in MODELS:
                x = r[lvl][m]
                dd = x.get("d_ll_vs_ref")
                L.append(f"| {LABEL[m]} | {x['n']} | {_fmt(x['logloss'])} | {_fmt(x['brier'])} | {_fmt(x['acc'])} | "
                         + (f"{dd[0]:+.4f} [{dd[1]:+.4f}, {dd[2]:+.4f}] | {dd[3]:.3f} |" if dd else "- | - |"))
            L.append("")
        L += ["Hiperparametros escolhidos:", ""]
        inf = out["info"][name]
        flat = inf if name != "rolling" else {f"origem {k}": v for k, v in inf.items()}
        L.append("```")
        L.append(json.dumps(flat, default=str)[:3000])
        L += ["```", ""]
    rl = out["round_level"]
    L += ["## Nivel de rodada (sneakyzero, secundario)", "",
          f"{rl['n_rounds']} rodadas nao-pistola (<=24), {rl['n_matches']} partidas, CV agrupada por partida (5 folds). Referencia anterior: categorias 0.5931, logit poli continuo 0.5903.", "",
          "| modelo | log-loss CV | dLL vs categorico K=4 [IC95 bootstrap por partida] |", "|---|---|---|"]
    for k, v in rl["logloss"].items():
        dd = rl["diff"].get(k)
        L.append(f"| {k} | {v:.4f} | " + (f"{dd[0]:+.4f} [{dd[1]:+.4f}, {dd[2]:+.4f}] |" if dd else "- |"))
    L += ["", "Diferenca negativa = a variavel continua perde menos informacao que a categorizacao K=4.", "",
          "![calibracao](benchmark_calibration" + tag + ".png)", ""]
    fig, axs = plt.subplots(1, len(out["results"]), figsize=(5.2 * len(out["results"]), 4.6), sharey=True)
    axs = np.atleast_1d(axs)
    cols = dict(zip(MODELS, ["#888888", "#1f77b4", "#2ca02c", "#d62728", "#ff7f0e", "#9467bd", "#8c564b"]))
    for ax, (name, (pr, _)) in zip(axs, preds_all.items()):
        ax.plot([0.3, 0.7], [0.3, 0.7], "k--", lw=1)
        for m in MODELS:
            px, py = _calib(pr.y.to_numpy(), pr[f"p_{m}"].to_numpy())
            ax.plot(px, py, "o-", ms=4, lw=1.2, color=cols[m], label=LABEL[m])
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("P(time1 vence o mapa) prevista (quintis)")
    axs[0].set_ylabel("frequencia observada")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(REPORT / f"benchmark_calibration{tag}.png", dpi=110)
    plt.close(fig)
    (REPORT / f"benchmark{tag}.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-rolling", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    run_benchmark(tag=a.tag, rolling=not a.no_rolling, n_boot=a.n_boot)
