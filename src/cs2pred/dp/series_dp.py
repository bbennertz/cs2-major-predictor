"""Best-of-N series win probability from per-map win probabilities and a veto distribution.

A veto outcome is an *ordered* list of the maps that would be played, e.g.
``["mirage", "nuke", "ancient"]``.  ``veto_dist`` is a list of ``(probability, maps)``.
Given the sequence, maps are independent and the series is a tiny DP over
``(maps_won_a, maps_won_b)``; the final answer mixes over the veto distribution.

In-progress series: pass ``maps_won_a/b``; the map currently being played is position
``maps_won_a + maps_won_b`` of the sequence, and ``current_map`` (optional, a float) replaces
its ``p_map`` with a live P(A wins this map) (e.g. from ``map_dp``).
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

__all__ = ["series_win_prob", "series_score_distribution"]

VetoDist = Sequence[tuple[float, Sequence[str]]]


def _validate(veto_dist: VetoDist, best_of: int, wa: int, wb: int) -> int:
    if best_of not in (1, 3, 5):
        raise ValueError("best_of must be 1, 3 or 5")
    need = best_of // 2 + 1
    if wa >= need and wb >= need or max(wa, wb) > need or min(wa, wb) < 0:
        raise ValueError("inconsistent maps won")
    total = sum(p for p, _ in veto_dist)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"veto_dist probabilities sum to {total}, expected 1")
    return need


def _map_probs(maps: Sequence[str], p_map: Mapping[str, float], idx_now: int, live: float | None) -> list[float]:
    probs = [p_map[m] for m in maps]
    if live is not None and idx_now < len(probs):
        probs[idx_now] = live
    return probs


def _dist_for_sequence(probs: list[float], need: int, wa: int, wb: int, m: float = 0.0,
                       last: int = 0) -> dict[tuple[int, int], float]:
    """Distribution over final map scores for one fixed map order.

    ``m`` is the previous-map momentum in logit units: for a map that follows a played map, P(A) is
    sigmoid(logit(p) + m) if A won the previous map, sigmoid(logit(p) - m) if B did.  ``last`` (+1 A / -1 B / 0 none)
    is the winner of the map before the first one simulated (in-progress series).  m == 0 is the independent case.
    """
    cur = {(wa, wb, last if m else 0): 1.0}
    final: dict[tuple[int, int], float] = {}
    while cur:
        nxt: dict[tuple[int, int, int], float] = {}
        for (a, b, l), pr in cur.items():
            if a == need or b == need:
                final[(a, b)] = final.get((a, b), 0.0) + pr
                continue
            k = a + b
            if k >= len(probs):
                raise ValueError("veto sequence shorter than the series can last")
            p = probs[k]
            if m and l:
                p = _shift(p, m * l)
            la, lb = (1 if m else 0), (-1 if m else 0)
            nxt[(a + 1, b, la)] = nxt.get((a + 1, b, la), 0.0) + pr * p
            nxt[(a, b + 1, lb)] = nxt.get((a, b + 1, lb), 0.0) + pr * (1 - p)
        cur = nxt
    return final


def _shift(p: float, d: float) -> float:
    p = min(max(p, 1e-9), 1 - 1e-9)
    return 1.0 / (1.0 + math.exp(-(math.log(p / (1 - p)) + d)))


def series_score_distribution(
    p_map: Mapping[str, float],
    veto_dist: VetoDist,
    best_of: int,
    maps_won_a: int = 0,
    maps_won_b: int = 0,
    current_map: float | None = None,
    momentum_logit: float = 0.0,
    last_winner: str | None = None,
) -> dict[tuple[int, int], float]:
    """P(final map score) as ``{(maps_a, maps_b): prob}``, e.g. ``(2, 1)`` for a 2-1 win.

    ``momentum_logit`` m: previous-map momentum (see ``_dist_for_sequence``); map order then matters, so pass the
    ordered veto distribution.  ``last_winner`` ('a'/'b') = winner of the last finished map of an in-progress series.
    """
    need = _validate(veto_dist, best_of, maps_won_a, maps_won_b)
    out: dict[tuple[int, int], float] = {}
    for pv, maps in veto_dist:
        probs = _map_probs(maps, p_map, maps_won_a + maps_won_b, current_map)
        for score, pr in _dist_for_sequence(probs, need, maps_won_a, maps_won_b, momentum_logit,
                                                {"a": 1, "b": -1}.get(last_winner, 0)).items():
            out[score] = out.get(score, 0.0) + pv * pr
    return dict(sorted(out.items()))


def series_win_prob(
    p_map: Mapping[str, float],
    veto_dist: VetoDist,
    best_of: int,
    maps_won_a: int = 0,
    maps_won_b: int = 0,
    current_map: float | None = None,
    momentum_logit: float = 0.0,
    last_winner: str | None = None,
) -> float:
    """P(team A wins the series)."""
    dist = series_score_distribution(p_map, veto_dist, best_of, maps_won_a, maps_won_b, current_map,
                                     momentum_logit, last_winner)
    need = best_of // 2 + 1
    return float(sum(p for (a, _), p in dist.items() if a == need))
