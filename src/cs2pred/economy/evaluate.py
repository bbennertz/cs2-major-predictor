"""Compare categorisers by predictive value (not elbow/silhouette).

For each candidate (method, K), with grouped CV by ``match_id``:
  1. fit the categoriser on the training matches only (unsupervised; outcomes are not used);
  2. fit an L2-regularised logistic regression P(CT wins round) on one-hot(cat_ct x cat_t) (+ additive one-hots;
     the CT-vs-T perspective already encodes side) using NON-pistol rounds, economy + side only - no team strength,
     no map winner (no leakage);
  3. score held-out matches with log-loss and Brier;
  4. fit the transition model on the training matches and score next-round-category log-loss on held-out matches
     (also reported as "skill" vs. the unconditional next-category distribution, which makes K comparable).
Reference rows: constant CT win rate, and a continuous (uncategorised) equipment model - the ceiling for any
categorisation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline

from .categories import GMMCategories, HLTVBands, KDEValleys, QuantileBins
from .io import to_round_pairs
from .transitions import (DEFAULT_RULES, RoundRules, counts_from_events, smooth_counts, transition_events,
                          transition_logloss)


@dataclass
class Candidate:
    name: str
    k_label: str
    factory: Callable[[pd.DataFrame], object]  # fitted categoriser from TRAIN non-pistol team rows
    uses_money: bool = False


def default_candidates(ks=(3, 4, 5)) -> list[Candidate]:
    c = [Candidate("HLTV bands", "4", lambda tr: HLTVBands())]
    for k in ks:
        c.append(Candidate("Quantile", str(k), lambda tr, k=k: QuantileBins(k).fit(tr["equip_value"])))
        c.append(Candidate("KDE valleys", str(k), lambda tr, k=k: KDEValleys(n_categories=k).fit(tr["equip_value"])))
        c.append(Candidate("KDE valleys per side", str(k), lambda tr, k=k: KDEValleys(n_categories=k, per_side=True)
                           .fit(tr["equip_value"], tr["side"].to_numpy())))
        c.append(Candidate("GMM 1D", str(k), lambda tr, k=k: GMMCategories(k, dim=1).fit(tr["equip_value"])))
        c.append(Candidate("GMM 2D (needs balance)", str(k),
                           lambda tr, k=k: GMMCategories(k, dim=2).fit(tr["equip_value"], tr["money_start"]), True))
    c.append(Candidate("GMM 2D, equip only at inference", "4",
                       lambda tr: GMMCategories(4, dim=2).fit(tr["equip_value"], tr["money_start"]), False))
    return c


def _design(ct: np.ndarray, t: np.ndarray, K: int) -> np.ndarray:
    n = len(ct)
    X = np.zeros((n, K * K + 2 * K))
    X[np.arange(n), ct * K + t] = 1
    X[np.arange(n), K * K + ct] = 1
    X[np.arange(n), K * K + K + t] = 1
    return X


def _scores(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()), float(((p - y) ** 2).mean())


def _assign_pairs(cat, pairs: pd.DataFrame, use_money: bool):
    mc = pairs["ct_money"].to_numpy() if use_money else None
    mt = pairs["t_money"].to_numpy() if use_money else None
    n = len(pairs)
    a = cat.assign_many(pairs["ct_equip"].to_numpy(float), mc, np.full(n, "ct"))
    b = cat.assign_many(pairs["t_equip"].to_numpy(float), mt, np.full(n, "t"))
    return a.astype(int), b.astype(int)


def cv_evaluate(d: pd.DataFrame, candidates: list[Candidate] | None = None, n_splits: int = 5, C: float = 1.0,
                prior: float = 1.0, rules: RoundRules = DEFAULT_RULES, seed: int = 0) -> pd.DataFrame:
    """Grouped-CV comparison table. ``d`` is the long team-round table (needs match_id, money_start for 2D)."""
    candidates = candidates or default_candidates()
    pairs_all = to_round_pairs(d)
    pairs_all = pairs_all[~rules.is_pistol(pairs_all["round_num"].to_numpy())].reset_index(drop=True)
    y_all = pairs_all["ct_won"].to_numpy(float)
    d_np = d[~d["is_pistol"]] if "is_pistol" in d else d[~rules.is_pistol(d["round_num"].to_numpy())]
    matches = d["match_id"].astype(str).unique()
    rng = np.random.default_rng(seed)
    perm = {m: i for i, m in enumerate(rng.permutation(matches))}  # shuffle groups before GroupKFold
    gkf = GroupKFold(n_splits=n_splits)
    pair_groups = pairs_all["match_id"].astype(str).map(perm).to_numpy()
    folds = list(gkf.split(pairs_all, y_all, pair_groups))
    fold_of_match = {}
    for f, (_, te) in enumerate(folds):
        for m in pairs_all["match_id"].astype(str).iloc[te].unique():
            fold_of_match[m] = f

    rows = []

    def add(name, k, uses_money, per_fold, extra):
        ll = np.array([p[0] for p in per_fold])
        br = np.array([p[1] for p in per_fold])
        rows.append(dict(method=name, K=k, uses_balance=uses_money, logloss=ll.mean(),
                         logloss_se=ll.std(ddof=1) / np.sqrt(len(ll)), brier=br.mean(), **extra))

    # reference: constant, continuous
    base_f, cont_f = [], []
    for tr, te in folds:
        ytr, yte = y_all[tr], y_all[te]
        base_f.append(_scores(yte, np.full(len(te), ytr.mean())))
        feats = pairs_all[["ct_equip", "t_equip"]].to_numpy(float) / 1000.0
        mdl = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(),
                            LogisticRegression(C=C, max_iter=500)).fit(feats[tr], ytr)
        cont_f.append(_scores(yte, mdl.predict_proba(feats[te])[:, 1]))
    nan = dict(trans_logloss=np.nan, trans_skill=np.nan, cuts="")
    add("Constant (no economy)", "-", False, base_f, nan)
    add("Continuous equip (poly-2 logit)", "-", False, cont_f, nan)

    for cand in candidates:
        per_fold, tl, tskill = [], [], []
        cuts_full = None
        for f, (tr, te) in enumerate(folds):
            tr_matches = {m for m, ff in fold_of_match.items() if ff != f}
            train_rows = d_np[d_np["match_id"].astype(str).isin(tr_matches)]
            cat = cand.factory(train_rows)
            K = len(cat.categories)
            a, b = _assign_pairs(cat, pairs_all, cand.uses_money)
            X = _design(a, b, K)
            mdl = LogisticRegression(C=C, max_iter=1000).fit(X[tr], y_all[tr])
            per_fold.append(_scores(y_all[te], mdl.predict_proba(X[te])[:, 1]))
            # transitions
            ev = transition_events(d, cat, rules, use_money=cand.uses_money)
            evm = ev["match_id"].astype(str).map(fold_of_match)
            ev_tr, ev_te = ev[evm != f], ev[evm == f]
            T = smooth_counts(counts_from_events(ev_tr, K), prior)
            ll = transition_logloss(T, ev_te)
            marg = np.bincount(ev_tr["nxt"], minlength=K) + prior / K
            marg = marg / marg.sum()
            ll0 = float(-np.log(marg[ev_te["nxt"].to_numpy()]).mean())
            tl.append(ll)
            tskill.append(1 - ll / ll0)
        cat_full = cand.factory(d_np)
        cuts = getattr(cat_full, "cuts", [])
        add(cand.name, cand.k_label if cand.name != "KDE valleys" else str(len(cat_full.categories)), cand.uses_money, per_fold,
            dict(trans_logloss=float(np.mean(tl)), trans_skill=float(np.mean(tskill)),
                 cuts="/".join(str(int(round(c))) for c in cuts)))
        rows[-1]["K_actual"] = len(cat_full.categories)
    df = pd.DataFrame(rows)
    df["K_actual"] = df["K_actual"].fillna(0).astype(int)
    df["delta_vs_const"] = df["logloss"] - df.loc[0, "logloss"]
    return df


def pick_winner(table: pd.DataFrame, allow_balance: bool = False) -> tuple[pd.Series, pd.Series]:
    """Best (min log-loss) among 1D-deployable categorisers, and the 1-SE parsimonious pick (smallest K within
    one SE of the best). Only rows that work from equipment alone (``uses_balance`` False) are eligible by default."""
    t = table[table["K_actual"] > 0]
    if not allow_balance:
        t = t[~t["uses_balance"]]
    best = t.loc[t["logloss"].idxmin()]
    ok = t[t["logloss"] <= best["logloss"] + best["logloss_se"]]
    return best, ok.sort_values(["K_actual", "logloss"]).iloc[0]


def to_markdown(table: pd.DataFrame) -> str:
    cols = ["method", "K_actual", "uses_balance", "logloss", "logloss_se", "brier", "delta_vs_const",
            "trans_logloss", "trans_skill", "cuts"]
    t = table[cols].copy()
    for c in ("logloss", "logloss_se", "brier", "delta_vs_const", "trans_logloss", "trans_skill"):
        t[c] = t[c].map(lambda v: "" if pd.isna(v) else f"{v:.4f}")
    head = "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    return head + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in t.to_numpy())
