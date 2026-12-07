"""Decomposed round-win model: logit P(A wins round) = econ(side_a, buy_a, buy_b) + delta(A, B, map, side).

* econ   : regularised logistic on one-hot (CT-team category x T-team category) cells + a pistol-round term,
           fitted on the sneakyzero team-round table (Mar-Apr 2026) with the chosen K=4 categorizer.
* delta  : beta . x(features of A minus features of B), fitted on HLTV *half-score* counts by maximum likelihood:
           rounds won by A in a 12-round half on side s ~ Binomial(n, g_s(delta)), where g_s(delta) is the expected
           round-win share when every round has logit econ + delta and the economy evolves with the pooled
           transition tensor (forward DP, tabulated on a delta grid).
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from cs2pred.dp.map_dp import RoundCtx, map_win_prob
from cs2pred.economy.categories import load_categorizer
from cs2pred.economy.transitions import add_loss_bonus, load_transitions

from .features import INTERIM, ROOT, History, day_of, recency_weight

ECON_DIR = INTERIM / "economy"
MODEL_DIR = INTERIM / "model"
GRID = np.linspace(-3.0, 3.0, 241)

BASE_COLS = ["elo_ov", "elo_dev", "rating", "kast", "side", "ct_sign"]
AR_RES = ["resid_share", "resid_map"]
AR_LAG = ["lag_wr", "lag_rd"]
MAPS = ["ancient", "anubis", "dust2", "inferno", "mirage", "nuke", "overpass", "train", "cache", "vertigo", "cobblestone"]
LAM_MAIN, LAM_MAP = 2.0, 30.0


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


# ============================================================================ econ
def load_econ_pairs(cat_path=ECON_DIR / "chosen_categorizer.json") -> pd.DataFrame:
    """Per-round wide table (CT team vs T team) from sneakyzero with categories, loss bonus and previous-round result.

    Columns: map_uid, round_num, cat_ct, cat_t, ct_won, is_pistol, lb_ct, lb_t, prev_ct_won (did the team now on CT win the
    previous round; NaN for round 1 / non-consecutive), match_id.
    """
    cat = load_categorizer(cat_path)
    d = pd.read_parquet(ECON_DIR / "team_rounds.parquet")
    d = add_loss_bonus(d)
    d["cat"] = cat.assign_many(d["equip_value"].to_numpy(float))
    d = d.sort_values(["map_uid", "team", "round_num"]).reset_index(drop=True)
    g = d.groupby(["map_uid", "team"], sort=False)
    prev_r = g["round_num"].shift(1)
    d["prev_won"] = np.where(prev_r == d["round_num"] - 1, g["won"].shift(1).astype(float), np.nan)
    keep = ["map_uid", "round_num", "cat", "won", "lb", "prev_won"]
    ct = d[d.side == "ct"][keep + ["is_pistol", "match_id"]].rename(
        columns={"cat": "cat_ct", "won": "ct_won", "lb": "lb_ct", "prev_won": "prev_ct_won"})
    t = d[d.side == "t"][["map_uid", "round_num", "cat", "lb"]].rename(columns={"cat": "cat_t", "lb": "lb_t"})
    return ct.merge(t, on=["map_uid", "round_num"]).reset_index(drop=True)


@dataclass
class Econ:
    K: int
    ct_logit: np.ndarray      # (K, K): logit P(CT team wins | cat_ct, cat_t)
    pistol_ct: float          # logit P(CT wins a pistol round, both teams pistol)

    def matrix(self, side: str) -> np.ndarray:
        """(K+1, K+1) logit for A on ``side`` indexed by A's / B's category (index K = pistol)."""
        K = self.K
        M = np.zeros((K + 1, K + 1))
        if side == "ct":
            M[:K, :K] = self.ct_logit
            M[K, K] = self.pistol_ct
        else:
            M[:K, :K] = -self.ct_logit.T
            M[K, K] = -self.pistol_ct
        return M

    def logit(self, side: str, buy_a, buy_b) -> float:
        K = self.K

        def idx(b):
            return K - 1 if b == "ot" else (K if b == "pistol" else int(b))

        return float(self.matrix(side)[idx(buy_a), idx(buy_b)])


def fit_econ(pairs: pd.DataFrame, K: int = 4, C: float = 1.0, extra: list[str] | None = None) -> Econ:
    from sklearn.linear_model import LogisticRegression

    d = pairs[(~pairs.is_pistol) & (pairs.round_num <= 24)]
    cell = d.cat_ct.to_numpy() * K + d.cat_t.to_numpy()
    X = np.zeros((len(d), K * K + 1))
    X[np.arange(len(d)), cell] = 1.0
    X[:, -1] = 100.0  # (nearly) unpenalised intercept: cells shrink toward the global CT advantage
    m = LogisticRegression(C=C, fit_intercept=False, max_iter=2000).fit(X, d.ct_won.astype(int))
    w = m.coef_[0]
    ct = (w[:K * K] + 100.0 * w[-1]).reshape(K, K)
    pis = pairs[pairs.is_pistol & (pairs.round_num <= 24)]
    pm = float(np.clip(pis.ct_won.mean(), 0.02, 0.98))
    return Econ(K, ct, float(np.log(pm / (1 - pm))))


# ============================================================================ g(delta)
def half_share(econ: Econ, T: np.ndarray, side: str, delta: float, n_rounds: int = 12, lb_start: int = 1) -> float:
    """Expected round-win share of A over a 12-round half on ``side`` when every round has logit econ+delta."""
    K = econ.K
    lv = np.arange(5)
    lose, win = np.minimum(lv + 1, 4), np.maximum(lv - 1, 0)
    M = econ.matrix(side)
    P = sigmoid(M + delta)
    D = np.zeros((K + 1, K + 1, 5, 5))
    D[K, K, lb_start, lb_start] = 1.0
    wins = 0.0
    for r in range(n_rounds):
        wins += float((D * P[:, :, None, None]).sum())
        if r == n_rounds - 1:
            break
        newD = np.zeros_like(D)
        for a_wins in (True, False):
            Dw = D * (P if a_wins else 1 - P)[:, :, None, None]
            fa, fb = (win, lose) if a_wins else (lose, win)
            E = np.zeros_like(Dw)
            for la in range(5):
                for lb in range(5):
                    E[:, :, fa[la], fb[lb]] += Dw[:, :, la, lb]
            Ta, Tb = T[:, 1 if a_wins else 0], T[:, 0 if a_wins else 1]
            N = np.einsum("xyLM,xLI,yMJ->IJLM", E, Ta, Tb)
            newD[:K, :K] += N
        D = newD
    return wins / n_rounds


def g_grid(econ: Econ, T: np.ndarray, grid: np.ndarray = GRID) -> dict[str, np.ndarray]:
    return {s: np.array([half_share(econ, T, s, d) for d in grid]) for s in ("ct", "t")}


# ============================================================================ design matrix
def _lg(p):
    return logit(np.asarray(p, float))


def design_row(fa: dict, fb: dict, map_name: str, side: str, cols: list[str]) -> np.ndarray:
    """x for A (features fa) vs B (fb), A on ``side``."""
    so = "t" if side == "ct" else "ct"
    sign = 1.0 if side == "ct" else -1.0
    g = {"ct": fa["gbar_ct"], "t": 1 - fa["gbar_ct"]}
    vals = {
        "elo_ov": (fa["elo_overall"] - fb["elo_overall"]) / 100.0,
        "elo_dev": ((fa["elo_map"] - fa["elo_overall"]) - (fb["elo_map"] - fb["elo_overall"])) / 100.0,
        "rating": (fa["rating_form"] - fb["rating_form"]) / 0.1,
        "kast": (fa["kast_form"] - fb["kast_form"]) / 0.05,
        "side": float(_lg(fa[f"{side}_rate"]) - _lg(g[side]) - (_lg(fb[f"{so}_rate"]) - _lg(g[so]))),
        "ct_sign": sign,
        "resid_share": (fa["resid_share"] - fb["resid_share"]) / 0.05,
        "resid_map": (fa["resid_map"] - fb["resid_map"]) / 0.2,
        "lag_wr": (fa["lag_winrate"] - fb["lag_winrate"]) / 0.1,
        "lag_rd": (fa["lag_rd"] - fb["lag_rd"]) / 0.15,
    }
    out = []
    for c in cols:
        if c.startswith("m_"):
            out.append(sign if c[2:] == map_name else 0.0)
        else:
            out.append(vals[c])
    return np.array(out)


def make_cols(extra: list[str] | None = None, drop: list[str] | None = None) -> list[str]:
    """Design columns: BASE_COLS (minus ``drop``) + ``extra`` + one map indicator per map."""
    return [c for c in BASE_COLS if c not in (drop or [])] + (extra or []) + ["m_" + m for m in MAPS]


@dataclass
class Obs:
    X: np.ndarray; k: np.ndarray; n: np.ndarray; side: np.ndarray; w: np.ndarray       # halves
    Xo_ct: np.ndarray; Xo_t: np.ndarray; ko: np.ndarray; no: np.ndarray; wo: np.ndarray  # overtime
    map_id: np.ndarray; kind: np.ndarray


def build_obs(maps: pd.DataFrame, feats: dict, cols: list[str], ref=None, hl: float = 45.0) -> Obs:
    """Half-score observations for team1 (A) vs team2 (B). feats[(map_id, team_id)] -> feature dict."""
    X, k, n, side, w, mid, kind = [], [], [], [], [], [], []
    Xc, Xt, ko, no, wo = [], [], [], [], []
    ref = ref if ref is not None else maps["date"].max()
    wt = recency_weight(maps["date"], ref, hl).to_numpy()
    for r, wi in zip(maps.itertuples(), wt):
        if r.team1_start_side not in ("ct", "t") or pd.isna(r.team1_ct_rounds):
            continue
        fa, fb = feats[(r.map_id, r.team1_id)], feats[(r.map_id, r.team2_id)]
        s1 = r.team1_start_side
        s2 = "t" if s1 == "ct" else "ct"
        a1, b1 = getattr(r, f"team1_{s1}_rounds"), getattr(r, f"team2_{s2}_rounds")
        a2, b2 = getattr(r, f"team1_{s2}_rounds"), getattr(r, f"team2_{s1}_rounds")
        for s, kk, nn, kd in ((s1, a1, a1 + b1, 1), (s2, a2, a2 + b2, 2)):
            X.append(design_row(fa, fb, r.map_name, s, cols)); k.append(kk); n.append(nn)
            side.append(0 if s == "ct" else 1); w.append(wi); mid.append(r.map_id); kind.append(kd)
        if r.team1_ot_rounds + r.team2_ot_rounds > 0:
            Xc.append(design_row(fa, fb, r.map_name, "ct", cols)); Xt.append(design_row(fa, fb, r.map_name, "t", cols))
            ko.append(r.team1_ot_rounds); no.append(r.team1_ot_rounds + r.team2_ot_rounds); wo.append(wi)
    d = len(cols)
    A = lambda v, dt=float: np.array(v, dtype=dt)
    return Obs(A(X).reshape(-1, d), A(k), A(n), A(side, int), A(w), A(Xc).reshape(-1, d), A(Xt).reshape(-1, d),
               A(ko), A(no), A(wo), A(mid, int), A(kind, int))


# ============================================================================ fit
class Gfun:
    """Monotone interpolation of g_s(delta) and the OT share."""

    def __init__(self, g: dict[str, np.ndarray], econ: Econ):
        self.g = g
        self.ot = (econ.logit("ct", "ot", "ot"), econ.logit("t", "ot", "ot"))

    def half(self, delta: np.ndarray, side: np.ndarray) -> np.ndarray:
        out = np.empty_like(delta)
        for s, name in ((0, "ct"), (1, "t")):
            m = side == s
            out[m] = np.interp(delta[m], GRID, self.g[name])
        return np.clip(out, 1e-4, 1 - 1e-4)

    def overtime(self, d_ct, d_t):
        return np.clip(0.5 * (sigmoid(self.ot[0] + d_ct) + sigmoid(self.ot[1] + d_t)), 1e-4, 1 - 1e-4)


def _lam(cols):
    return np.array([LAM_MAP if c.startswith("m_") else LAM_MAIN for c in cols])


def fit_beta(obs: Obs, gf: Gfun, cols: list[str]) -> np.ndarray:
    w, wo = obs.w / obs.w.mean(), (obs.wo / obs.w.mean() if len(obs.wo) else obs.wo)
    lam = _lam(cols)

    def nll(b):
        g = gf.half(obs.X @ b, obs.side)
        v = -np.sum(w * (obs.k * np.log(g) + (obs.n - obs.k) * np.log1p(-g)))
        if len(obs.ko):
            go = gf.overtime(obs.Xo_ct @ b, obs.Xo_t @ b)
            v += -np.sum(wo * (obs.ko * np.log(go) + (obs.no - obs.ko) * np.log1p(-go)))
        return v + 0.5 * np.sum(lam * b * b)

    res = minimize(nll, np.zeros(len(cols)), method="L-BFGS-B")
    return res.x


def half_loglik(obs: Obs, gf: Gfun, beta: np.ndarray, per_round: bool = True) -> float:
    g = gf.half(obs.X @ beta, obs.side)
    ll = np.sum(obs.k * np.log(g) + (obs.n - obs.k) * np.log1p(-g))
    return float(ll / obs.n.sum()) if per_round else float(ll)


# ============================================================================ model
@dataclass
class RoundModel:
    econ: Econ
    T: np.ndarray
    g: dict
    beta: np.ndarray
    cols: list
    hist: History | None = None
    meta: dict = field(default_factory=dict)
    cal_slope: float = 1.0   # map-level calibration: p' = sigmoid(cal_slope * logit(p)); 1.0 = off

    @property
    def gf(self) -> Gfun:
        return Gfun(self.g, self.econ)

    # ---- deltas
    def deltas_from_feats(self, fa: dict, fb: dict, map_name: str) -> dict[str, float]:
        return {s: float(design_row(fa, fb, map_name, s, self.cols) @ self.beta) for s in ("ct", "t")}

    def deltas(self, team_a: int, team_b: int, map_name: str, asof) -> dict[str, float]:
        d = day_of(asof)
        return self.deltas_from_feats(self.hist.features(team_a, map_name, d), self.hist.features(team_b, map_name, d), map_name)

    # ---- p_round
    def p_round_from_deltas(self, dl: dict[str, float]):
        econ = self.econ

        def f(ctx: RoundCtx) -> float:
            return float(sigmoid(econ.logit(ctx.side_a, ctx.buy_a, ctx.buy_b) + dl[ctx.side_a]))

        def fb(ctxs) -> np.ndarray:
            return np.array([f(c) for c in ctxs])

        return f, fb

    def p_round_fn(self, team_a, team_b, map_name, asof):
        """Callable RoundCtx -> P(A wins round). Use ``p_round_batch_fn`` for the batch version."""
        return self.p_round_from_deltas(self.deltas(team_a, team_b, map_name, asof))[0]

    def p_round_batch_fn(self, team_a, team_b, map_name, asof):
        return self.p_round_from_deltas(self.deltas(team_a, team_b, map_name, asof))[1]

    # ---- p_map
    def p_map_from_deltas(self, dl, a_start_side=None) -> float:
        _, fb = self.p_round_from_deltas(dl)
        sides = [a_start_side] if a_start_side else ["ct", "t"]
        p = float(np.mean([map_win_prob(None, self.T, self.T, s, p_round_batch=fb) for s in sides]))
        if a_start_side is None and self.cal_slope != 1.0:  # symmetric: p(a,b)+p(b,a)=1 is preserved
            p = float(sigmoid(self.cal_slope * logit(p)))
        return p

    def p_map(self, team_a, team_b, map_name, asof, a_start_side=None) -> float:
        return self.p_map_from_deltas(self.deltas(team_a, team_b, map_name, asof), a_start_side)

    def p_map_from_feats(self, fa, fb, map_name, a_start_side=None) -> float:
        return self.p_map_from_deltas(self.deltas_from_feats(fa, fb, map_name), a_start_side)

    def expected_round_share(self, dl) -> float:
        """Model-expected round-win share over a regulation map (average of both halves, both start sides)."""
        gf = self.gf
        return float(0.5 * (np.interp(dl["ct"], GRID, self.g["ct"]) + np.interp(dl["t"], GRID, self.g["t"])))


def fit_round_model(maps: pd.DataFrame, feats: dict, extra: list[str] | None = None, hist: History | None = None,
                    ref=None, econ: Econ | None = None, T=None, g=None, meta=None, hl: float = 45.0,
                    drop: list[str] | None = None) -> RoundModel:
    """Fit econ (once) and beta on ``maps`` (team1/team2 oriented with half scores)."""
    cols = make_cols(extra, drop)
    if econ is None:
        econ = fit_econ(load_econ_pairs(), K=4)
    if T is None:
        T, _ = load_transitions(ECON_DIR / "transitions_pooled.npz")
    if g is None:
        g = g_grid(econ, T)
    obs = build_obs(maps, feats, cols, ref=ref, hl=hl)
    beta = fit_beta(obs, Gfun(g, econ), cols)
    return RoundModel(econ, T, g, beta, cols, hist, meta or {})


# ============================================================================ artefacts
def save_model(m: RoundModel, d: Path = MODEL_DIR, name: str = "round_model") -> None:
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / f"{name}.npz", ct_logit=m.econ.ct_logit, pistol_ct=m.econ.pistol_ct, T=m.T, g_ct=m.g["ct"],
             g_t=m.g["t"], beta=m.beta, grid=GRID)
    (d / f"{name}.json").write_text(json.dumps({"cols": m.cols, "beta": dict(zip(m.cols, map(float, m.beta))),
                                                 "map_calibration_slope": float(m.cal_slope),
                                                 "meta": m.meta}, indent=1), encoding="utf-8")
    with open(d / f"{name}_history.pkl", "wb") as f:  # Elo / form / side-rate state (point-in-time store)
        pickle.dump(m.hist, f)


def load_model(d: Path = MODEL_DIR, name: str = "round_model") -> RoundModel:
    z = np.load(d / f"{name}.npz")
    meta = json.loads((d / f"{name}.json").read_text(encoding="utf-8"))
    with open(d / f"{name}_history.pkl", "rb") as f:
        hist = pickle.load(f)
    econ = Econ(z["ct_logit"].shape[0], z["ct_logit"], float(z["pistol_ct"]))
    return RoundModel(econ, z["T"], {"ct": z["g_ct"], "t": z["g_t"]}, z["beta"], meta["cols"], hist, meta["meta"],
                      float(meta.get("map_calibration_slope", 1.0)))
