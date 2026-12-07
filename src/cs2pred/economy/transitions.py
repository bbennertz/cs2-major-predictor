"""Loss-bonus tracking and the empirical buy-category transition model.

Long-format "team-round" table expected by this module (pandas DataFrame, one row per team per round):
    map_uid (or map_id), round_num (1-based), team (any hashable key unique within a map), side ('ct'|'t'),
    won (bool), equip_value, and optionally money_start / match_id.

Transition array
----------------
``T[cur, won, lb, next]`` with shape (K+1, 2, 5, K):
  * ``cur``  : category of the current round, index K = PISTOL (rounds 1, 13 and OT block starts);
  * ``won``  : did the team win the current round (0/1);
  * ``lb``   : loss-bonus level the team had ENTERING the current round (0..4) - the post-round level is a
               deterministic function (:func:`next_lb`) so nothing is lost, and the DP can carry it as state;
  * ``next`` : category of the next round (never pistol: next-round pistols are fixed, not predicted).
Rows sum to 1. Per-side variant: ``T_side[side, cur, won, lb, next]`` with side 0=ct, 1=t (side of the
current round).

Smoothing is hierarchical Dirichlet: a row with counts n and total N is
``(n + prior * b) / (N + prior)`` where ``b`` is the row's back-off distribution - the (cur, won) marginal over lb
(itself smoothed towards the uniform with the same prior) - so empty/rare cells inherit sensible shapes.
For the per-side tensor the back-off is the pooled (both sides) smoothed row.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

SIDES = ("ct", "t")
N_LB = 5


@dataclass(frozen=True)
class RoundRules:
    """CS2 round-structure and loss-bonus rules (all overridable).

    half_starts      : first rounds of each regulation half (money + loss bonus reset), default (1, 13).
    ot_start         : first round of overtime (MR12 => 25).
    ot_block         : rounds per OT block (MR3 first-to-4 => 6); money and loss bonus reset at each block start.
    lb_reset         : loss-bonus level at each reset (user spec: 1).
    lb_max / lb_min  : cap/floor of the level (0..4).
    lb_loss_step     : added to the level after a loss (+1).
    lb_win_step      : added to the level after a win (-1).
    """
    half_starts: tuple = (1, 13)
    ot_start: int = 25
    ot_block: int = 6
    lb_reset: int = 1
    lb_max: int = 4
    lb_min: int = 0
    lb_loss_step: int = 1
    lb_win_step: int = -1

    def is_pistol(self, round_num):
        """True for rounds 1, 13 and every OT block start (vectorised)."""
        r = np.asarray(round_num)
        ot = (r >= self.ot_start) & ((r - self.ot_start) % self.ot_block == 0)
        return np.isin(r, self.half_starts) | ot

    def is_overtime(self, round_num):
        return np.asarray(round_num) >= self.ot_start


DEFAULT_RULES = RoundRules()


def next_lb(lb: int, won: bool, rules: RoundRules = DEFAULT_RULES) -> int:
    """Loss-bonus level after a round (+1 on loss capped at lb_max; -1 on win floored at lb_min)."""
    step = rules.lb_win_step if won else rules.lb_loss_step
    return int(min(rules.lb_max, max(rules.lb_min, lb + step)))


def loss_bonus_sequence(round_nums, won, rules: RoundRules = DEFAULT_RULES) -> np.ndarray:
    """Loss-bonus level ENTERING each round for one team in one map (rounds sorted ascending).

    The level is reset to ``rules.lb_reset`` at every pistol round (half start / OT block start), then
    updated with :func:`next_lb` after each round.
    """
    rn = np.asarray(round_nums)
    w = np.asarray(won, dtype=bool)
    reset = rules.is_pistol(rn)
    out = np.empty(len(rn), dtype=np.int64)
    lb = rules.lb_reset
    for i in range(len(rn)):
        if reset[i]:
            lb = rules.lb_reset
        out[i] = lb
        lb = next_lb(lb, bool(w[i]), rules)
    return out


def _map_col(df: pd.DataFrame) -> str:
    for c in ("map_uid", "map_id"):
        if c in df.columns:
            return c
    raise KeyError("need a 'map_uid' or 'map_id' column")


def add_loss_bonus(df: pd.DataFrame, rules: RoundRules = DEFAULT_RULES) -> pd.DataFrame:
    """Return a sorted copy of ``df`` with columns ``lb`` (entering level) and ``is_pistol``."""
    mc = _map_col(df)
    d = df.sort_values([mc, "team", "round_num"]).reset_index(drop=True)
    lb = np.empty(len(d), dtype=np.int64)
    keys = d[mc].astype(str) + "|" + d["team"].astype(str)
    start = np.r_[0, np.flatnonzero(keys.values[1:] != keys.values[:-1]) + 1, len(d)]
    rn, won = d["round_num"].to_numpy(), d["won"].to_numpy(bool)
    for a, b in zip(start[:-1], start[1:]):
        lb[a:b] = loss_bonus_sequence(rn[a:b], won[a:b], rules)
    d["lb"] = lb
    d["is_pistol"] = rules.is_pistol(rn)
    return d


def transition_events(df: pd.DataFrame, categorizer, rules: RoundRules = DEFAULT_RULES,
                      use_money: bool = True) -> pd.DataFrame:
    """One row per (team, round) that is followed by a non-pistol round of the same map.

    Columns: cur (0..K-1 or K=pistol), won (0/1), lb, nxt (0..K-1), side (0 ct / 1 t), plus match_id if present.
    """
    K = len(categorizer.categories)
    d = add_loss_bonus(df, rules)
    mc = _map_col(d)
    side = d["side"].to_numpy() if "side" in d else None
    money = d["money_start"].to_numpy() if (use_money and "money_start" in d) else None
    cat = categorizer.assign_many(d["equip_value"].to_numpy(float), money, side).astype(np.int64)
    d["cat"] = np.where(d["is_pistol"].to_numpy(), K, cat)
    grp = [mc, "team"]
    g = d.groupby(grp, sort=False)
    d["nxt"] = g["cat"].shift(-1)
    d["nxt_round"] = g["round_num"].shift(-1)
    ok = d["nxt"].notna() & (d["nxt_round"] == d["round_num"] + 1) & (d["nxt"] < K)
    e = d.loc[ok].copy()
    out = pd.DataFrame({
        "cur": e["cat"].astype(int), "won": e["won"].astype(int), "lb": e["lb"].astype(int),
        "nxt": e["nxt"].astype(int), "side": (e["side"] == "t").astype(int) if side is not None else 0,
    })
    if "match_id" in e:
        out["match_id"] = e["match_id"].to_numpy()
    return out


def _smooth_rows(counts: np.ndarray, prior: float, backoff: np.ndarray) -> np.ndarray:
    """(counts + prior*backoff) / (N + prior); counts [..., K], backoff broadcastable to counts."""
    n = counts.sum(-1, keepdims=True)
    return (counts + prior * backoff) / (n + prior)


def counts_from_events(ev: pd.DataFrame, K: int, per_side: bool = False) -> np.ndarray:
    if per_side:
        c = np.zeros((2, K + 1, 2, N_LB, K))
        np.add.at(c, (ev["side"].to_numpy(), ev["cur"].to_numpy(), ev["won"].to_numpy(),
                      ev["lb"].to_numpy(), ev["nxt"].to_numpy()), 1.0)
    else:
        c = np.zeros((K + 1, 2, N_LB, K))
        np.add.at(c, (ev["cur"].to_numpy(), ev["won"].to_numpy(), ev["lb"].to_numpy(), ev["nxt"].to_numpy()), 1.0)
    return c


def smooth_counts(counts: np.ndarray, prior: float = 1.0) -> np.ndarray:
    """Hierarchical Dirichlet smoothing of a count tensor (shape (K+1,2,5,K) or (2,K+1,2,5,K))."""
    K = counts.shape[-1]
    uniform = np.full(K, 1.0 / K)
    if counts.ndim == 5:
        pooled = smooth_counts(counts.sum(0), prior)  # (K+1,2,5,K)
        return _smooth_rows(counts, prior, pooled[None])
    marg = counts.sum(2, keepdims=True)  # over lb
    marg_s = _smooth_rows(marg, prior, uniform)  # (K+1,2,1,K)
    return _smooth_rows(counts, prior, marg_s)


def estimate_transitions(rounds_df: pd.DataFrame, categorizer, prior: float = 1.0,
                         per_side: bool = False, rules: RoundRules = DEFAULT_RULES) -> np.ndarray:
    """Estimate ``T[cur, won, lb, next]`` (shape (K+1, 2, 5, K)), or ``T[side, ...]`` if ``per_side``."""
    K = len(categorizer.categories)
    ev = transition_events(rounds_df, categorizer, rules)
    return smooth_counts(counts_from_events(ev, K, per_side), prior)


def estimate_transitions_by_side(rounds_df, categorizer, prior: float = 1.0, rules: RoundRules = DEFAULT_RULES):
    return estimate_transitions(rounds_df, categorizer, prior, per_side=True, rules=rules)


def transition_logloss(T: np.ndarray, ev: pd.DataFrame) -> float:
    """Mean negative log-likelihood of observed next categories under T (pooled or per-side)."""
    if T.ndim == 5:
        p = T[ev["side"].to_numpy(), ev["cur"].to_numpy(), ev["won"].to_numpy(), ev["lb"].to_numpy(), ev["nxt"].to_numpy()]
    else:
        p = T[ev["cur"].to_numpy(), ev["won"].to_numpy(), ev["lb"].to_numpy(), ev["nxt"].to_numpy()]
    return float(-np.log(np.clip(p, 1e-12, 1)).mean())


def save_transitions(path, T: np.ndarray, categorizer=None, rules: RoundRules = DEFAULT_RULES, meta: dict | None = None):
    """Save ``T`` (.npz) with the rules, and the categoriser next to it as ``<stem>.categorizer.json``."""
    import json
    from .categories import save_categorizer

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, T=T, rules=json.dumps(asdict(rules)), meta=json.dumps(meta or {}))
    if categorizer is not None:
        save_categorizer(categorizer, p.with_suffix(".categorizer.json"))


def load_transitions(path) -> tuple[np.ndarray, RoundRules]:
    import json
    z = np.load(path, allow_pickle=False)
    r = json.loads(str(z["rules"]))
    r["half_starts"] = tuple(r["half_starts"])
    return z["T"], RoundRules(**r)
