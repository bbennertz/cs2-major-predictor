import math
import time

import numpy as np
import pytest

from cs2pred.dp import (
    MapState, map_score_table, map_state_table, map_win_prob, map_win_prob_from,
    score_distribution, static_transition,
)


def const_p(p):
    return lambda ctx: p


def ot_closed(p):
    q = 1 - p
    blk = sum(math.comb(3 + x, x) * p**4 * q**x for x in range(3))
    return blk / (1 - math.comb(6, 3) * p**3 * q**3)


def closed_form(p):
    q = 1 - p
    reg = sum(math.comb(12 + x, x) * p**13 * q**x for x in range(12))
    tie = math.comb(24, 12) * p**12 * q**12
    blk = sum(math.comb(3 + x, x) * p**4 * q**x for x in range(3))
    draw = math.comb(6, 3) * p**3 * q**3
    return reg + tie * blk / (1 - draw)


def test_half_is_half():
    T = static_transition(1)
    assert map_win_prob(const_p(0.5), T, T, "ct") == pytest.approx(0.5, abs=1e-9)


@pytest.mark.parametrize("p", [0.3, 0.55, 0.7])
@pytest.mark.parametrize("side", ["ct", "t"])
def test_closed_form(p, side):
    T = static_transition(1)
    assert map_win_prob(const_p(p), T, T, side) == pytest.approx(closed_form(p), abs=1e-9)


def side_p(ctx):
    return 0.6 if ctx.side_a == "ct" else 0.45


def test_side_symmetry():
    T = static_transition(1)
    a = map_win_prob(side_p, T, T, "ct")

    def flipped(ctx):  # team B's view of the same world
        side_b = "t" if ctx.side_a == "ct" else "ct"
        return 1 - (0.6 if side_b == "ct" else 0.45)

    # B starts on the opposite side of A; B's win prob = 1 - a
    b = map_win_prob(flipped, T, T, "t")
    assert a + b == pytest.approx(1.0, abs=1e-9)


def test_monotone():
    T = static_transition(1)
    vals = [map_win_prob(const_p(p), T, T, "ct") for p in np.linspace(0.3, 0.7, 9)]
    assert all(x < y for x, y in zip(vals, vals[1:]))


def test_from_state_extremes_and_ot():
    T = static_transition(1)
    kw = dict(p_round=const_p(0.5), T_a=T, T_b=T, a_start_side="ct")
    assert map_win_prob_from(MapState(12, 0, 0, 0, 1, 1), **kw) > 0.99
    assert map_win_prob_from(MapState(0, 12, 0, 0, 1, 1), **kw) < 0.01
    assert map_win_prob_from(MapState(12, 12, 0, 0, 1, 1), **kw) == pytest.approx(0.5)
    assert map_win_prob_from(MapState(13, 4, 0, 0, 1, 1), **kw) == 1.0
    p = 0.6
    assert map_win_prob_from(MapState(12, 11, 0, 0, 1, 1), const_p(p), T, T, "ct") == pytest.approx(
        p + (1 - p) * ot_closed(p), abs=1e-9)
    # start of map equals from-state at start
    s0 = MapState(0, 0, "pistol", "pistol", 1, 1, 1)
    assert map_win_prob_from(s0, const_p(0.6), T, T, "ct") == pytest.approx(closed_form(0.6), abs=1e-9)


K = 2
RICH, POOR, PIST = 1, 0, 2


def toy_T(rich_after_win=0.7):
    T = np.zeros((K + 1, 2, 5, K))
    for cur in range(K + 1):
        for lb in range(5):
            T[cur, 1, lb] = [1 - rich_after_win, rich_after_win]
            r = min(0.2 + 0.15 * lb, 0.9)
            T[cur, 0, lb] = [1 - r, r]
    return T


def toy_p_int(ct, ba, bb):
    base = 0.5 + 0.03 * ct
    return np.where((np.asarray(ba) == PIST) | (np.asarray(bb) == PIST), base, base + 0.12 * (np.asarray(ba) - bb))


def toy_p_round(ctx):
    ct = ctx.side_a == "ct"
    if ctx.buy_a == "ot":
        return 0.5 + 0.03 * ct
    ba = PIST if ctx.buy_a == "pistol" else ctx.buy_a
    bb = PIST if ctx.buy_b == "pistol" else ctx.buy_b
    return float(toy_p_int(ct, ba, bb))


def simulate_toy(T_a, T_b, start_side, n, seed, lb_on_win="decrement", h=1):
    rng = np.random.default_rng(seed)
    other = "t" if start_side == "ct" else "ct"
    sa = np.zeros(n, int); sb = np.zeros(n, int)
    ba = np.full(n, PIST); bb = np.full(n, PIST)
    la = np.full(n, h); lb = np.full(n, h)

    def nxt(T, cur, won, lb_after):
        pr = T[cur, won.astype(int), lb_after]  # (n, K)
        return (rng.random(len(cur))[:, None] > pr.cumsum(axis=1)).sum(axis=1).clip(0, K - 1)

    for r in range(1, 25):
        side = start_side if r <= 12 else other
        active = (sa < 13) & (sb < 13)
        p = toy_p_int(side == "ct", ba, bb)
        win = rng.random(n) < p
        sa = sa + (active & win); sb = sb + (active & ~win)
        la2 = np.where(win, np.maximum(la - 1, 0) if lb_on_win == "decrement" else 0, np.minimum(la + 1, 4))
        lb2 = np.where(win, np.minimum(lb + 1, 4), np.maximum(lb - 1, 0) if lb_on_win == "decrement" else 0)
        na, nb = nxt(T_a, ba, win, la2), nxt(T_b, bb, ~win, lb2)
        if r == 12:
            ba = bb = np.full(n, PIST); la = lb = np.full(n, h)
        else:
            ba, bb, la, lb = np.where(active, na, ba), np.where(active, nb, bb), np.where(active, la2, la), np.where(active, lb2, lb)
    a_win = sa == 13
    unres = (sa == 12) & (sb == 12)
    while unres.any():
        oi = np.zeros(n, int); oj = np.zeros(n, int)
        for k in range(6):
            side = start_side if k < 3 else other
            act = unres & (oi < 4) & (oj < 4)
            w = rng.random(n) < (0.5 + 0.03 * (side == "ct"))
            oi += act & w; oj += act & ~w
        a_win |= unres & (oi == 4)
        unres &= (oi < 4) & (oj < 4)
    return a_win


def test_economy_matches_monte_carlo():
    T_a, T_b = toy_T(0.7), toy_T(0.55)
    n = 200_000
    for lbw in ("decrement", "reset"):
        dp = map_win_prob(toy_p_round, T_a, T_b, "ct", lb_on_win=lbw)
        mc = simulate_toy(T_a, T_b, "ct", n, seed=7, lb_on_win=lbw).mean()
        se = math.sqrt(dp * (1 - dp) / n)
        assert abs(dp - mc) < 3 * se, (lbw, dp, mc, se)


def test_batch_equals_scalar_and_cache():
    T_a, T_b = toy_T(), toy_T()
    calls = []

    def batch(ctxs):
        calls.append(len(ctxs))
        return np.array([toy_p_round(c) for c in ctxs])

    a = map_win_prob(None, T_a, T_b, "t", p_round_batch=batch)
    assert a == pytest.approx(map_win_prob(toy_p_round, T_a, T_b, "t"), abs=1e-12)
    assert len(calls) == 2  # one batch for regulation+? ot is a second call


def test_tables_and_score_distribution():
    T_a, T_b = toy_T(), toy_T()
    sd = score_distribution(toy_p_round, T_a, T_b, "ct")
    assert sd.prob.sum() == pytest.approx(1.0, abs=1e-9)
    pa = sd[sd.winner == "A"].prob.sum()
    assert pa == pytest.approx(map_win_prob(toy_p_round, T_a, T_b, "ct"), abs=1e-9)
    st = map_state_table(toy_p_round, T_a, T_b, "ct")
    row = st[(st.score_a == 0) & (st.score_b == 0)].iloc[0]
    assert row.p_win_a == pytest.approx(pa, abs=1e-9) and row.buy_a == "pistol"
    sc = map_score_table(toy_p_round, T_a, T_b, "ct")
    assert sc.p_win_a.between(0, 1).all()
    assert sc[(sc.score_a == 12) & (sc.score_b == 0)].p_win_a.iloc[0] > 0.9
    # P(reach) of 12-12 equals OT probability
    assert sc[(sc.score_a == 12) & (sc.score_b == 12)].p_reach.iloc[0] == pytest.approx(
        1 - sd[sd.outcome != "OT"].prob.sum(), abs=1e-9)


def test_performance_k5():
    K5 = 5
    T = np.random.default_rng(0).dirichlet(np.ones(K5), size=(K5 + 1, 2, 5))

    def p(ctx):
        if isinstance(ctx.buy_a, str):
            return 0.5
        return 0.5 + 0.04 * (ctx.buy_a - ctx.buy_b)

    map_win_prob(p, T, T, "ct")  # warm-up
    t0 = time.perf_counter()
    v = map_win_prob(p, T, T, "ct")
    dt = time.perf_counter() - t0
    assert 0 < v < 1
    assert dt < 0.2, dt
