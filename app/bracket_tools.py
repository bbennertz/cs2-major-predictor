"""Pure helpers for the interactive bracket (what-if, team path, match detail).

Everything here works on a ``BracketConfig`` from ``cs2pred.dp.bracket_dp`` and a
``p_series(a, b, best_of)`` callable (see ``data.series_prob_fn``). Probabilities come from
``bracket_probs``; ``forward`` re-implements the same forward pass only to expose the per-slot
distributions that the DP does not return (who can be in each slot, opponents, P(win match)).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from cs2pred.dp.bracket_dp import BracketConfig, MatchSpec, bracket_probs

PSeries = Callable[[Any, Any, int], float]

STAGE_LABEL = {"qf": "quartas", "sf": "semifinal", "final": "final", "third": "disputa de 3º lugar"}


def _ref(src: Any, ids: set[str]) -> tuple[str, str] | None:
    if isinstance(src, str) and len(src) > 2 and src[1] == ":" and src[0] in "WL" and src[2:] in ids:
        return src[0], src[2:]
    return None


@dataclass
class Support:
    """Teams that can occupy each side of a match / win / lose it, given the fixed results."""

    sa: list[int]
    sb: list[int]
    win: list[int]
    lose: list[int]


def analyse(
    cfg: BracketConfig, forced: dict[str, int], locked: dict[str, int]
) -> tuple[dict[str, int], dict[str, Support]]:
    """Sanitise user-forced winners and compute who can be where.

    Locked results (from ``bracket.yaml``) always win over ``forced``. A forced winner that can no
    longer reach its match (because an earlier choice changed) is dropped. Returns
    ``(clean_forced, support per match id)``.
    """
    ids = {m.id for m in cfg.matches}
    sup: dict[str, Support] = {}
    clean: dict[str, int] = {}

    def side(src: Any) -> list[int]:
        r = _ref(src, ids)
        if r is None:
            return [src]
        return sup[r[1]].win if r[0] == "W" else sup[r[1]].lose

    for m in cfg.matches:
        sa, sb = list(side(m.a)), list(side(m.b))
        w = locked.get(m.id)
        if w is None and m.id in forced and forced[m.id] in sa + sb:
            w = forced[m.id]
            clean[m.id] = w
        if w is not None:
            win = [w]
            lose = sb if w in sa else sa
        else:
            win = lose = sa + sb
        sup[m.id] = Support(sa, sb, list(win), list(lose))
    return clean, sup


@dataclass
class MatchDist:
    da: dict[int, float]
    db: dict[int, float]
    win: dict[int, float]
    lose: dict[int, float]


def forward(cfg: BracketConfig, p_series: PSeries, results: dict[str, int]) -> dict[str, MatchDist]:
    """Slot occupancy and winner/loser distributions per match (same maths as ``bracket_probs``)."""
    ids = {m.id for m in cfg.matches}
    out: dict[str, MatchDist] = {}

    def slot(src: Any) -> dict[int, float]:
        r = _ref(src, ids)
        if r is None:
            return {src: 1.0}
        return out[r[1]].win if r[0] == "W" else out[r[1]].lose

    for m in cfg.matches:
        da, db = dict(slot(m.a)), dict(slot(m.b))
        res = {**cfg.results, **results}
        if m.id in res:
            w = res[m.id]
            if w in da and da[w] > 0:
                other = db
                tot = sum(other.values())
                other = {t: v / tot for t, v in other.items()}
                da, db = {w: 1.0}, other
            elif w in db and db[w] > 0:
                other = da
                tot = sum(other.values())
                other = {t: v / tot for t, v in other.items()}
                da, db = other, {w: 1.0}
            else:
                raise ValueError(f"fixed winner {w!r} of {m.id} cannot be in the match")
            out[m.id] = MatchDist(da, db, {w: 1.0}, dict(other))
            continue
        win: dict[int, float] = {}
        lose: dict[int, float] = {}
        for t, pt in da.items():
            s = sum(pu * p_series(t, u, m.best_of) for u, pu in db.items())
            win[t] = win.get(t, 0.0) + pt * s
            lose[t] = lose.get(t, 0.0) + pt * (sum(db.values()) - s)
        for u, pu in db.items():
            s = sum(pt * p_series(u, t, m.best_of) for t, pt in da.items())
            win[u] = win.get(u, 0.0) + pu * s
            lose[u] = lose.get(u, 0.0) + pu * (sum(da.values()) - s)
        out[m.id] = MatchDist(da, db, win, lose)
    return out


@dataclass
class Scenario:
    probs: dict[int, dict[str, float]]  # team -> p_sf, p_final, p_champion, p_third
    dists: dict[str, MatchDist]
    results: dict[str, int]  # forced + locked results used


def scenario(
    cfg: BracketConfig, p_series: PSeries, forced: dict[str, int] | None = None,
    locked: dict[str, int] | None = None,
) -> Scenario:
    """Recompute the whole bracket with ``bracket_probs`` under forced + locked results."""
    locked = dict(locked or {})
    clean, _ = analyse(cfg, dict(forced or {}), locked)
    results = {**clean, **locked}
    base = BracketConfig(cfg.matches, {})  # all results passed explicitly
    df = bracket_probs(base.teams(), None, p_series, config=base, results=results)
    probs = {
        int(r.team): {
            "p_sf": float(r.p_sf), "p_final": float(r.p_final),
            "p_champion": float(r.p_champion), "p_third": float(r.p_third),
        }
        for r in df.itertuples()
    }
    return Scenario(probs, forward(base, p_series, results), results)


def delta_champion(sc: Scenario, base: Scenario) -> dict[int, float]:
    """Change in P(title) vs the baseline, in percentage points."""
    return {t: 100.0 * (sc.probs[t]["p_champion"] - base.probs[t]["p_champion"]) for t in sc.probs}


def match_pairs(dist: MatchDist, limit: int = 6) -> list[tuple[int, int, float]]:
    """Possible pairings ``(team on side a, team on side b, joint probability)``, most likely first."""
    pairs = [(a, b, pa * pb) for a, pa in dist.da.items() for b, pb in dist.db.items() if pa * pb > 0]
    pairs.sort(key=lambda x: -x[2])
    return pairs[:limit]


def team_path(cfg: BracketConfig, sc: Scenario, p_series: PSeries, team: int) -> list[dict[str, Any]]:
    """For each match the team can play: P(in match), opponent distribution, P(win | in match)."""
    out = []
    for m in cfg.matches:
        d = sc.dists[m.id]
        if team in d.da and d.da[team] > 0:
            p_in, others = d.da[team], d.db
        elif team in d.db and d.db[team] > 0:
            p_in, others = d.db[team], d.da
        else:
            continue
        opp = sorted(others.items(), key=lambda kv: -kv[1])
        p_win = sum(pu * p_series(team, u, m.best_of) for u, pu in others.items())
        out.append(
            {
                "slot": m.id, "stage": m.stage, "best_of": m.best_of, "p_in": p_in,
                "opponents": opp, "p_win": p_win, "decided": m.id in sc.results,
            }
        )
    return out


def conditional_title(
    cfg: BracketConfig, p_series: PSeries, sc: Scenario, team: int
) -> list[dict[str, Any]]:
    """P(title | team wins match m) for each still-open non-third match the team can play."""
    base = BracketConfig(cfg.matches, {})
    out = []
    for m in cfg.matches:
        if m.stage == "third" or m.id in sc.results:
            continue
        d = sc.dists[m.id]
        if not (d.da.get(team, 0) > 0 or d.db.get(team, 0) > 0):
            continue
        df = bracket_probs(base.teams(), None, p_series, config=base, results={**sc.results, m.id: team})
        p = float(df.loc[df["team"] == team, "p_champion"].iloc[0])
        out.append({"slot": m.id, "stage": m.stage, "p_title": p})
    return out
