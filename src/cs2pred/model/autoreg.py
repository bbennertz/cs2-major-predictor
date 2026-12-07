"""Tests of the autoregressive / momentum hypotheses (not model components of the DP).

* momentum_test       : does winning the previous round predict the next round beyond economy (sneakyzero)?
* prev_map_test       : do map k>=2 results depend on who won the previous map, beyond P(map)?
Both use a small IRLS logistic regression with cluster-robust (by match) standard errors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit_fit(X: np.ndarray, y: np.ndarray, groups=None, ridge: float = 1e-6, iters: int = 50) -> dict:
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = sigmoid(X @ b)
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + ridge * np.eye(len(b))
        step = np.linalg.solve(H, X.T @ (y - p) - ridge * b)
        b += step
        if np.max(np.abs(step)) < 1e-9:
            break
    p = np.clip(sigmoid(X @ b), 1e-12, 1 - 1e-12)
    ll = float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))
    Hinv = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]) + ridge * np.eye(len(b)))
    se = np.sqrt(np.diag(Hinv))
    se_c = se
    if groups is not None:
        S = X * (y - p)[:, None]
        df = pd.DataFrame(S).groupby(np.asarray(groups)).sum().to_numpy()
        meat = df.T @ df
        G = len(df)
        se_c = np.sqrt(np.diag(Hinv @ meat @ Hinv) * G / max(G - 1, 1))
    return dict(beta=b, se=se, se_cluster=se_c, ll=ll, n=len(y))


# ------------------------------------------------------------------ 2. within-map momentum
def momentum_test(pairs: pd.DataFrame, K: int = 4, n_folds: int = 5, seed: int = 0) -> dict:
    """Logit(CT team wins round) ~ econ cell(cat_ct, cat_t) + loss-bonus levels (+ prev_won)."""
    d = pairs[(~pairs.is_pistol) & (pairs.round_num <= 24)].dropna(subset=["prev_ct_won"]).reset_index(drop=True)
    n = len(d)
    cell = (d.cat_ct * K + d.cat_t).to_numpy()
    base = np.zeros((n, K * K + 8))
    base[np.arange(n), cell] = 1.0
    for j in range(1, 5):  # lb levels 1..4 for the CT team (0 = reference), then for the T team
        base[:, K * K + j - 1] = (d.lb_ct.to_numpy() == j)
        base[:, K * K + 4 + j - 1] = (d.lb_t.to_numpy() == j)
    prev = np.where(d.prev_ct_won.to_numpy() > 0.5, 1.0, -1.0)
    X1 = np.column_stack([base, prev])
    y = d.ct_won.to_numpy().astype(float)
    g = d.match_id.to_numpy()
    f0, f1 = logit_fit(base, y, g, ridge=1e-3), logit_fit(X1, y, g, ridge=1e-3)
    lr = 2 * (f1["ll"] - f0["ll"])
    c, se = f1["beta"][-1], f1["se_cluster"][-1]
    p_plus = sigmoid(np.column_stack([base, np.ones(n)]) @ f1["beta"])
    p_minus = sigmoid(np.column_stack([base, -np.ones(n)]) @ f1["beta"])
    # grouped CV log-loss
    rng = np.random.default_rng(seed)
    ug = np.unique(g)
    fold = dict(zip(ug, rng.integers(0, n_folds, len(ug))))
    fi = np.array([fold[x] for x in g])
    ll0 = ll1 = 0.0
    for k in range(n_folds):
        tr, te = fi != k, fi == k
        for X, which in ((base, 0), (X1, 1)):
            f = logit_fit(X[tr], y[tr], ridge=1e-3)
            p = np.clip(sigmoid(X[te] @ f["beta"]), 1e-12, 1 - 1e-12)
            v = -np.sum(y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p))
            if which == 0:
                ll0 += v
            else:
                ll1 += v
    return dict(n_rounds=n, coef_prev_ct_won=float(c), se_cluster=float(se), ci95=(float(c - 1.96 * se), float(c + 1.96 * se)),
                lr_stat=float(lr), lr_p=float(stats.chi2.sf(lr, 1)), ame_pp=float(np.mean(p_plus - p_minus) * 100),
                cv_logloss_without=float(ll0 / n), cv_logloss_with=float(ll1 / n))


# ------------------------------------------------------------------ 3. previous-map effect
def prev_map_test(maps: pd.DataFrame, p_col: pd.Series | np.ndarray, label: str = "") -> dict:
    """maps: oriented team1/team2 (has match_id, map_number, team1_score, team2_score, date); p_col aligned with maps rows =
    P(team1 wins that map). Regress y (team1 won map k) on logit(p) and s_prev (+1 if team1 won the previous map, -1 else)."""
    m = maps.reset_index(drop=True).copy()
    m["p"] = np.clip(np.asarray(p_col, float), 1e-3, 1 - 1e-3)
    m["y"] = (m.team1_score > m.team2_score).astype(float)
    m = m.sort_values(["match_id", "map_number"])
    m["prev_y"] = m.groupby("match_id")["y"].shift(1)
    m["prev_n"] = m.groupby("match_id")["map_number"].shift(1)
    d = m[(m.map_number >= 2) & (m.prev_n == m.map_number - 1) & m.prev_y.notna()]
    X = np.column_stack([np.log(d.p / (1 - d.p)), np.where(d.prev_y > 0.5, 1.0, -1.0)])
    f = logit_fit(X, d.y.to_numpy(), d.match_id.to_numpy())
    c, se = f["beta"][1], f["se_cluster"][1]
    f0 = logit_fit(X[:, :1], d.y.to_numpy(), d.match_id.to_numpy())
    lr = 2 * (f["ll"] - f0["ll"])
    return dict(label=label, n_maps=int(len(d)), n_series=int(d.match_id.nunique()), coef_logit_p=float(f["beta"][0]),
                coef_prev_won=float(c), se_cluster=float(se), ci95=(float(c - 1.96 * se), float(c + 1.96 * se)),
                lr_p=float(stats.chi2.sf(lr, 1)), raw_rate_after_win=float(d.y[d.prev_y > 0.5].mean()),
                raw_p_after_win=float(d.p[d.prev_y > 0.5].mean()))
