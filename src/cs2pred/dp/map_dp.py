"""Exact map-win probability for CS2 (MR12) with an explicit economy state.

State space
-----------
A map is a Markov decision-free chain over the state

    (score_a, score_b, buy_a, buy_b, lb_a, lb_b)

* ``score_a, score_b`` - rounds won so far (regulation: 0..12 each, first to 13 wins).
  The round number is ``score_a + score_b + 1`` and fixes who is on which side
  (sides swap after round 12).
* ``buy_x`` - buy category of team x in the *current* round: ``0..K-1`` (poor -> rich,
  supplied by the economy module) or ``K`` which stands for the special **pistol**
  state (rounds 1 and 13).
* ``lb_x`` - loss-bonus level 0..4.  After a loss ``lb = min(lb + 1, 4)``; after a win
  ``lb = max(lb - 1, 0)`` (``lb_on_win="decrement"``, CS2 default) or ``0``
  (``"reset"``).  At the start of each half the level is ``lb_half_start`` (default 1).

Transition model
----------------
Each team has ``T[cur, won, lb, next]`` with shape ``(K+1, 2, 5, K)``: given the buy
category ``cur`` of the round just played (index ``K`` = pistol), whether the team won it,
and its loss-bonus level *after* that round, the distribution of its next buy category.
The two teams' next buys are drawn independently given the round outcome.

Backward induction
------------------
``V[sa, sb][ba, bb, la, lb]`` is P(A wins the map) from that state.  For a non-terminal
cell with round probability ``p = p_round(ctx)``::

    V[sa, sb] = p       * E_next[ V[sa+1, sb] ]   (A wins the round)
              + (1 - p) * E_next[ V[sa, sb+1] ]   (B wins the round)

where ``E_next`` updates both loss-bonus levels deterministically and averages over
both teams' next buy categories through ``T``.  Cells are processed from 23 rounds played
down to 0; each cell is a handful of tiny ``einsum`` contractions over the
``(K+1)x(K+1)x5x5`` economy block, so the whole DP is a few milliseconds.
Round 12 -> 13 and the start of OT reset economies: the next state is the pistol state
``(K, K, lb_half_start, lb_half_start)`` irrespective of ``T``.

Overtime (closed form)
----------------------
At 12-12 the map enters MR3 overtime: blocks of 6 rounds (3 per side, sides swap after 3),
first to 4 round wins within a block takes the map, a 3-3 block is drawn and an identical
block starts (money resets at the start of every block).  Both teams are modelled in the
fixed buy state ``'ot'`` (full-buy), so every block is identical.  Within one block let
``q`` = P(A wins the block outright) and ``t`` = P(3-3).  Then
``P(A wins OT) = q + t * P(A wins OT)``  =>  ``q / (1 - t)`` (geometric series).  ``q``
and ``t`` come from a 4x4 mini-DP over block-local scores ``(i, j)``.

Overtime side convention: in CS2 the first OT half is played on the sides the teams had in
the first regulation half, so team A starts OT on ``a_start_side`` unless
``ot_first_side_a`` overrides it.  Contexts passed to ``p_round`` during OT carry
``score_a = 12 + i``, ``score_b = 12 + j`` (block-local counts, first block) and
``round_num = 25 + i + j``; later blocks reuse these probabilities.

``p_round`` may be an ML model: all contexts are collected first and evaluated through
``p_round_batch`` when supplied (one call), otherwise through ``p_round`` one by one,
always with a cache.
"""

from __future__ import annotations

from typing import Callable, NamedTuple, Sequence, Union

import numpy as np
import pandas as pd

__all__ = [
    "PISTOL",
    "OT",
    "RoundCtx",
    "MapState",
    "MapSolver",
    "map_win_prob",
    "map_win_prob_from",
    "map_state_table",
    "map_score_table",
    "score_distribution",
    "static_transition",
]

PISTOL = "pistol"
OT = "ot"
LB_LEVELS = 5

Buy = Union[int, str]


class RoundCtx(NamedTuple):
    """Everything ``p_round`` may condition on (all from team A's perspective)."""

    side_a: str  # 'ct' | 't'
    buy_a: Buy  # int category | 'pistol' | 'ot'
    buy_b: Buy
    score_a: int
    score_b: int
    round_num: int


class MapState(NamedTuple):
    """An in-progress map state (for live updating).

    ``buy_*`` are the buy categories of the round about to be played (int or 'pistol').
    ``round_num`` is optional and, when given, must equal ``score_a + score_b + 1``
    in regulation.
    """

    score_a: int
    score_b: int
    buy_a: Buy
    buy_b: Buy
    lb_a: int
    lb_b: int
    round_num: int | None = None


PRound = Callable[[RoundCtx], float]
PRoundBatch = Callable[[Sequence[RoundCtx]], np.ndarray]


def _other(side: str) -> str:
    return "t" if side == "ct" else "ct"


def static_transition(k: int, probs: Sequence[float] | None = None) -> np.ndarray:
    """Transition tensor ignoring outcome, previous buy and loss bonus (mostly for tests)."""
    p = np.full(k, 1.0 / k) if probs is None else np.asarray(probs, dtype=float)
    return np.broadcast_to(p, (k + 1, 2, LB_LEVELS, k)).copy()


class _Evaluator:
    """Caches ``p_round`` and evaluates uncached contexts in one batch if possible."""

    def __init__(self, p_round: PRound | None, p_round_batch: PRoundBatch | None):
        if p_round is None and p_round_batch is None:
            raise ValueError("need p_round or p_round_batch")
        self.p_round, self.batch = p_round, p_round_batch
        self.cache: dict[RoundCtx, float] = {}

    def __call__(self, ctxs: Sequence[RoundCtx]) -> np.ndarray:
        missing = [c for c in dict.fromkeys(ctxs) if c not in self.cache]
        if missing:
            if self.batch is not None:
                vals = np.asarray(self.batch(missing), dtype=float).reshape(-1)
                if len(vals) != len(missing):
                    raise ValueError("p_round_batch returned wrong length")
            else:
                vals = np.array([float(self.p_round(c)) for c in missing])  # type: ignore[misc]
            for c, v in zip(missing, np.clip(vals, 0.0, 1.0)):
                self.cache[c] = float(v)
        return np.array([self.cache[c] for c in ctxs], dtype=float)


class MapSolver:
    """Solves the map DP once; exposes value function and forward distribution."""

    def __init__(
        self,
        p_round: PRound | None,
        T_a: np.ndarray,
        T_b: np.ndarray,
        a_start_side: str,
        *,
        lb_on_win: str = "decrement",
        lb_half_start: int = 1,
        p_round_batch: PRoundBatch | None = None,
        ot_first_side_a: str | None = None,
    ):
        if a_start_side not in ("ct", "t"):
            raise ValueError("a_start_side must be 'ct' or 't'")
        if lb_on_win not in ("decrement", "reset"):
            raise ValueError("lb_on_win must be 'decrement' or 'reset'")
        T_a, T_b = np.asarray(T_a, float), np.asarray(T_b, float)
        k = T_a.shape[-1]
        for T in (T_a, T_b):
            if T.shape != (k + 1, 2, LB_LEVELS, k):
                raise ValueError(f"transition must have shape (K+1,2,5,K); got {T.shape}")
        if not 0 <= lb_half_start < LB_LEVELS:
            raise ValueError("lb_half_start out of range")
        self.K = k
        self.T_a, self.T_b = T_a, T_b
        self.a_start_side = a_start_side
        self.ot_side = ot_first_side_a or a_start_side
        self.h = lb_half_start
        lv = np.arange(LB_LEVELS)
        self.lb_lose = np.minimum(lv + 1, LB_LEVELS - 1)
        self.lb_win = np.maximum(lv - 1, 0) if lb_on_win == "decrement" else np.zeros(LB_LEVELS, int)
        self._eval = _Evaluator(p_round, p_round_batch)
        self._build_round_probs()
        self._solve_ot()
        self._solve_regulation()
        self._fwd: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    # ------------------------------------------------------------------ helpers
    def side_a(self, round_num: int) -> str:
        """Side of team A in regulation round ``round_num`` (1-based)."""
        return self.a_start_side if round_num <= 12 else _other(self.a_start_side)

    def _buy_label(self, idx: int) -> Buy:
        return PISTOL if idx == self.K else idx

    def _build_round_probs(self) -> None:
        K = self.K
        ctxs: list[RoundCtx] = []
        slots: list[tuple[int, int, int, int]] = []
        for sa in range(13):
            for sb in range(13):
                if sa == 12 and sb == 12:
                    continue
                n = sa + sb
                side = self.side_a(n + 1)
                if n in (0, 12):
                    combos = [(K, K)]
                else:
                    combos = [(x, y) for x in range(K) for y in range(K)]
                for x, y in combos:
                    ctxs.append(RoundCtx(side, self._buy_label(x), self._buy_label(y), sa, sb, n + 1))
                    slots.append((sa, sb, x, y))
        vals = self._eval(ctxs)
        P = np.full((13, 13, K + 1, K + 1), 0.5)
        for (sa, sb, x, y), v in zip(slots, vals):
            P[sa, sb, x, y] = v
        self.P = P

    def _solve_ot(self) -> None:
        first, second = self.ot_side, _other(self.ot_side)
        ctxs, idx = [], []
        for i in range(4):
            for j in range(4):
                if (i, j) == (3, 3):
                    continue
                side = first if i + j < 3 else second
                ctxs.append(RoundCtx(side, OT, OT, 12 + i, 12 + j, 25 + i + j))
                idx.append((i, j))
        pv = dict(zip(idx, self._eval(ctxs)))
        q = np.zeros((5, 5))
        t = np.zeros((5, 5))
        q[4, :4] = 1.0  # A reached 4 first
        t[3, 3] = 1.0  # 3-3 -> new identical block
        for i in range(3, -1, -1):
            for j in range(3, -1, -1):
                if (i, j) == (3, 3):
                    continue
                p = pv[(i, j)]
                q[i, j] = p * q[i + 1, j] + (1 - p) * q[i, j + 1]
                t[i, j] = p * t[i + 1, j] + (1 - p) * t[i, j + 1]
        self.ot_q, self.ot_t = q, t
        self.ot_full = float(q[0, 0] / (1.0 - t[0, 0]))

    def ot_value(self, i: int = 0, j: int = 0) -> float:
        """P(A wins) from block-local OT score ``(i, j)`` (geometric restart on 3-3)."""
        return float(self.ot_q[i, j] + self.ot_t[i, j] * self.ot_full)

    def _maps(self, a_wins: bool) -> tuple[np.ndarray, np.ndarray]:
        return (self.lb_win, self.lb_lose) if a_wins else (self.lb_lose, self.lb_win)

    def _const(self, sa: int, sb: int) -> float | None:
        """Constant value of a cell that is terminal or overtime, else None."""
        if sa == 13:
            return 1.0
        if sb == 13:
            return 0.0
        if sa == 12 and sb == 12:
            return self.ot_full
        return None

    def _expect_next(self, N: np.ndarray, a_wins: bool) -> np.ndarray:
        """E over next buys of N, as a function of the current (ba, bb, la, lb)."""
        K = self.K
        fa, fb = self._maps(a_wins)
        Ta = self.T_a[:, 1 if a_wins else 0]  # (K+1, 5, K)
        Tb = self.T_b[:, 0 if a_wins else 1]
        R = np.einsum("yMJ,IJLM->IyLM", Tb, N[:K, :K])
        U = np.einsum("xLI,IyLM->xyLM", Ta, R)
        return U[:, :, fa[:, None], fb[None, :]]

    def _solve_regulation(self) -> None:
        K, h = self.K, self.h
        shape = (K + 1, K + 1, LB_LEVELS, LB_LEVELS)
        V = np.zeros((13, 13) + shape)
        V[12, 12] = self.ot_full
        for n in range(23, -1, -1):
            for sa in range(max(0, n - 12), min(12, n) + 1):
                sb = n - sa
                p = self.P[sa, sb][:, :, None, None]
                nxt = []
                for a_wins, (na, nb) in ((True, (sa + 1, sb)), (False, (sa, sb + 1))):
                    c = self._const(na, nb)
                    if c is not None:
                        nxt.append(c)
                    elif n == 11:  # round 12 just ended: pistol reset
                        nxt.append(V[na, nb, K, K, h, h])
                    else:
                        nxt.append(self._expect_next(V[na, nb], a_wins))
                V[sa, sb] = p * nxt[0] + (1 - p) * nxt[1]
        self.V = V

    # ------------------------------------------------------------------ queries
    def win_prob(self) -> float:
        """P(A wins) from the start of the map (pistol round, both at ``lb_half_start``)."""
        return float(self.V[0, 0, self.K, self.K, self.h, self.h])

    def _buy_idx(self, b: Buy) -> int:
        if b == PISTOL:
            return self.K
        if isinstance(b, (int, np.integer)) and 0 <= b < self.K:
            return int(b)
        raise ValueError(f"invalid buy category {b!r}")

    def win_prob_from(self, state: MapState) -> float:
        """P(A wins) from an arbitrary in-progress state (regulation or overtime)."""
        sa, sb = state.score_a, state.score_b
        if sa >= 13 and sb <= 11:
            return 1.0
        if sb >= 13 and sa <= 11:
            return 0.0
        if sa >= 12 and sb >= 12:  # overtime, scores are 12 + 3k + block-local
            k = (sa + sb - 24) // 6
            i, j = sa - 12 - 3 * k, sb - 12 - 3 * k
            if not (0 <= i <= 3 and 0 <= j <= 3) or (i, j) == (3, 3):
                raise ValueError(f"inconsistent overtime score {sa}-{sb}")
            return self.ot_value(i, j)
        if state.round_num is not None and state.round_num != sa + sb + 1:
            raise ValueError("round_num inconsistent with score")
        if not (0 <= state.lb_a < LB_LEVELS and 0 <= state.lb_b < LB_LEVELS):
            raise ValueError("loss-bonus level out of range")
        return float(
            self.V[sa, sb, self._buy_idx(state.buy_a), self._buy_idx(state.buy_b), state.lb_a, state.lb_b]
        )

    def _advance(self, G: np.ndarray, a_wins: bool) -> np.ndarray:
        """Push mass ``G`` (already weighted by the round outcome) to the next round."""
        K = self.K
        fa, fb = self._maps(a_wins)
        Ma = np.eye(LB_LEVELS)[fa]  # Ma[l, L] = 1 if fa[l] == L
        Mb = np.eye(LB_LEVELS)[fb]
        Ta = self.T_a[:, 1 if a_wins else 0]
        Tb = self.T_b[:, 0 if a_wins else 1]
        G1 = np.einsum("xylm,lL,mM->xyLM", G, Ma, Mb)
        out = np.zeros_like(G)
        out[:K, :K] = np.einsum("xyLM,xLI,yMJ->IJLM", G1, Ta, Tb)
        return out

    def forward(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Forward distribution ``F[sa, sb, ba, bb, la, lb]`` (regulation cells only).

        Returns ``(F, final_a, final_b)`` where ``final_a[x]`` = P(final 13-x) and
        ``final_b[x]`` = P(final x-13); ``F[12, 12].sum()`` = P(overtime).
        """
        if self._fwd is not None:
            return self._fwd
        K, h = self.K, self.h
        F = np.zeros_like(self.V)
        F[0, 0, K, K, h, h] = 1.0
        fin_a, fin_b = np.zeros(13), np.zeros(13)
        for n in range(24):
            for sa in range(max(0, n - 12), min(12, n) + 1):
                sb = n - sa
                mass = F[sa, sb]
                if not mass.any():
                    continue
                p = self.P[sa, sb][:, :, None, None]
                for a_wins, w, (na, nb) in ((True, p, (sa + 1, sb)), (False, 1 - p, (sa, sb + 1))):
                    G = mass * w
                    if na == 13:
                        fin_a[sb] += G.sum()
                    elif nb == 13:
                        fin_b[sa] += G.sum()
                    elif n == 11:
                        F[na, nb, K, K, h, h] += G.sum()
                    else:
                        F[na, nb] += self._advance(G, a_wins)
        self._fwd = (F, fin_a, fin_b)
        return self._fwd


# ---------------------------------------------------------------------------- API
def map_win_prob(
    p_round: PRound | None,
    T_a: np.ndarray,
    T_b: np.ndarray,
    a_start_side: str,
    *,
    lb_on_win: str = "decrement",
    lb_half_start: int = 1,
    p_round_batch: PRoundBatch | None = None,
    ot_first_side_a: str | None = None,
) -> float:
    """Exact P(team A wins the map) from the opening pistol round."""
    return MapSolver(
        p_round, T_a, T_b, a_start_side, lb_on_win=lb_on_win, lb_half_start=lb_half_start,
        p_round_batch=p_round_batch, ot_first_side_a=ot_first_side_a,
    ).win_prob()


def map_win_prob_from(
    state: MapState,
    p_round: PRound | None,
    T_a: np.ndarray,
    T_b: np.ndarray,
    a_start_side: str,
    *,
    lb_on_win: str = "decrement",
    lb_half_start: int = 1,
    p_round_batch: PRoundBatch | None = None,
    ot_first_side_a: str | None = None,
) -> float:
    """P(A wins the map) from an in-progress state (live updating).

    ``a_start_side`` is still the side A had in round 1 (it determines current sides).
    """
    return MapSolver(
        p_round, T_a, T_b, a_start_side, lb_on_win=lb_on_win, lb_half_start=lb_half_start,
        p_round_batch=p_round_batch, ot_first_side_a=ot_first_side_a,
    ).win_prob_from(state)


def map_state_table(
    p_round: PRound | None,
    T_a: np.ndarray,
    T_b: np.ndarray,
    a_start_side: str,
    *,
    lb_on_win: str = "decrement",
    lb_half_start: int = 1,
    p_round_batch: PRoundBatch | None = None,
    ot_first_side_a: str | None = None,
) -> pd.DataFrame:
    """P(A wins map) for every reachable regulation ``(score_a, score_b, buy_a, buy_b)``.

    Loss-bonus levels are marginalised with the forward state distribution (conditional on
    reaching the cell).  Columns: ``score_a, score_b, round_num, buy_a, buy_b`` (int
    category or ``'pistol'``), ``p_reach`` (probability the map passes through this exact
    state) and ``p_win_a``.
    """
    s = MapSolver(
        p_round, T_a, T_b, a_start_side, lb_on_win=lb_on_win, lb_half_start=lb_half_start,
        p_round_batch=p_round_batch, ot_first_side_a=ot_first_side_a,
    )
    F, _, _ = s.forward()
    rows = []
    for sa in range(13):
        for sb in range(13):
            W = F[sa, sb]  # (K+1, K+1, 5, 5)
            m = W.sum(axis=(2, 3))
            if not m.any():
                continue
            num = (W * s.V[sa, sb]).sum(axis=(2, 3))
            for x, y in zip(*np.nonzero(m > 1e-15)):
                rows.append((sa, sb, sa + sb + 1, s._buy_label(int(x)), s._buy_label(int(y)),
                             float(m[x, y]), float(num[x, y] / m[x, y])))
    return pd.DataFrame(rows, columns=["score_a", "score_b", "round_num", "buy_a", "buy_b", "p_reach", "p_win_a"])


def map_score_table(
    p_round: PRound | None,
    T_a: np.ndarray,
    T_b: np.ndarray,
    a_start_side: str,
    *,
    lb_on_win: str = "decrement",
    lb_half_start: int = 1,
    p_round_batch: PRoundBatch | None = None,
    ot_first_side_a: str | None = None,
) -> pd.DataFrame:
    """P(A wins map | score_a, score_b) marginalised over all economy states (heatmap)."""
    s = MapSolver(
        p_round, T_a, T_b, a_start_side, lb_on_win=lb_on_win, lb_half_start=lb_half_start,
        p_round_batch=p_round_batch, ot_first_side_a=ot_first_side_a,
    )
    F, _, _ = s.forward()
    rows = []
    for sa in range(13):
        for sb in range(13):
            m = F[sa, sb].sum()
            if m > 1e-15:
                rows.append((sa, sb, float(m), float((F[sa, sb] * s.V[sa, sb]).sum() / m)))
    return pd.DataFrame(rows, columns=["score_a", "score_b", "p_reach", "p_win_a"])


def score_distribution(
    p_round: PRound | None,
    T_a: np.ndarray,
    T_b: np.ndarray,
    a_start_side: str,
    *,
    lb_on_win: str = "decrement",
    lb_half_start: int = 1,
    p_round_batch: PRoundBatch | None = None,
    ot_first_side_a: str | None = None,
) -> pd.DataFrame:
    """Probability of every final scoreline.

    Rows ``13-x`` / ``x-13`` for x = 0..11 (regulation) plus two aggregated overtime rows
    (``OT`` won by A, ``OT`` won by B).  Columns: ``outcome, winner ('A'|'B'),
    score_a, score_b`` (NaN for OT rows), ``prob``.  Probabilities sum to 1.
    """
    s = MapSolver(
        p_round, T_a, T_b, a_start_side, lb_on_win=lb_on_win, lb_half_start=lb_half_start,
        p_round_batch=p_round_batch, ot_first_side_a=ot_first_side_a,
    )
    F, fin_a, fin_b = s.forward()
    rows: list[tuple] = []
    for x in range(12):
        rows.append((f"13-{x}", "A", 13, x, float(fin_a[x])))
    for x in range(12):
        rows.append((f"{x}-13", "B", x, 13, float(fin_b[x])))
    p_ot = float(F[12, 12].sum())
    rows.append(("OT", "A", np.nan, np.nan, p_ot * s.ot_full))
    rows.append(("OT", "B", np.nan, np.nan, p_ot * (1 - s.ot_full)))
    return pd.DataFrame(rows, columns=["outcome", "winner", "score_a", "score_b", "prob"])
