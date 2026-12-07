import numpy as np
import pandas as pd
import pytest

from cs2pred.economy.categories import (GMMCategories, HLTVBands, KDEValleys, QuantileBins, load_categorizer,
                                        save_categorizer)
from cs2pred.economy.transitions import (RoundRules, estimate_transitions, loss_bonus_sequence, next_lb)


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(0)
    eco = rng.normal(3500, 1200, 1500).clip(500)
    semi = rng.normal(10500, 2500, 1500).clip(2000)
    full = rng.normal(26000, 2500, 4000)
    x = np.concatenate([eco, semi, full])
    money = np.clip(x * 0.3 + rng.normal(0, 4000, len(x)), 0, None)
    return x, money


def _cats(sample):
    x, m = sample
    return [HLTVBands(), QuantileBins(4).fit(x), KDEValleys().fit(x), KDEValleys(n_categories=3).fit(x),
            GMMCategories(3).fit(x), GMMCategories(4).fit(x), GMMCategories(4, dim=2).fit(x, m)]


def test_monotone_and_arrays(sample):
    grid = np.arange(0, 40001, 50.0)
    for c in _cats(sample):
        out = c.assign_many(grid)
        assert out.dtype.kind == "i" and out.min() >= 0 and out.max() < len(c.categories) <= 5
        assert (np.diff(out) >= 0).all(), c
        assert isinstance(c.assign(12345.0), int)
        assert (c.assign(grid) == out).all()
        assert c.assign(grid.reshape(-1, 1)).shape == (len(grid), 1)


def test_hltv_bands_edges():
    c = HLTVBands()
    assert c.categories == ["eco", "semi_eco", "semi_buy", "full"]
    assert list(c.assign_many([0, 4999, 5000, 9999, 10000, 19999, 20000, 35000])) == [0, 0, 1, 1, 2, 2, 3, 3]


def test_persistence_roundtrip(sample, tmp_path):
    x, m = sample
    for i, c in enumerate(_cats(sample)):
        p = tmp_path / f"c{i}.json"
        save_categorizer(c, p)
        c2 = load_categorizer(p)
        assert c2.categories == c.categories
        assert (c2.assign_many(x[:500]) == c.assign_many(x[:500])).all()
    g = GMMCategories(4, dim=2).fit(x, m)
    save_categorizer(g, tmp_path / "g.json")
    g2 = load_categorizer(tmp_path / "g.json")
    assert (g2.assign_many(x[:300], m[:300]) == g.assign_many(x[:300], m[:300])).all()


def test_gmm_ordered_poor_to_rich(sample):
    g = GMMCategories(4).fit(sample[0])
    assert (np.diff(g.means[:, 0]) > 0).all()


def test_kde_per_side_and_cap(sample):
    x, _ = sample
    side = np.where(np.arange(len(x)) % 2, "ct", "t")
    k = KDEValleys(max_k=5, per_side=True).fit(x, side)
    assert len(k.categories) <= 5
    out = k.assign_many(x[:100], side=side[:100])
    assert out.max() < len(k.categories)


def test_loss_bonus_hand_sequence():
    rules = RoundRules()  # reset 1, +1 per loss, -1 per win, floor 0 cap 4, reset at rounds 1 and 13
    won = [False] * 5 + [True, True, False, True, True, True, True, False, False]  # rounds 1..14
    # entering level by hand: r1 1, L->2, r2 2, r3 3, r4 4, r5 4 (cap), r6 4, W->3, r7 3, W->2, r8 2, L->3,
    # r9 3, W->2, r10 2, W->1, r11 1, W->0, r12 0, W->0 (floor), r13 reset 1, L->2, r14 2
    exp = [1, 2, 3, 4, 4, 4, 3, 2, 3, 2, 1, 0, 1, 2]
    assert list(loss_bonus_sequence(range(1, 15), won, rules)) == exp
    assert next_lb(4, False) == 4 and next_lb(0, True) == 0 and next_lb(2, False) == 3 and next_lb(2, True) == 1


def test_loss_bonus_ot_reset():
    lb = loss_bonus_sequence(np.arange(23, 33), [False] * 10, RoundRules())  # OT blocks start at 25 and 31
    assert list(lb) == [1, 2, 1, 2, 3, 4, 4, 4, 1, 2]


def test_custom_rules():
    r = RoundRules(lb_reset=0, lb_max=2)
    assert list(loss_bonus_sequence([1, 2, 3, 4], [False] * 4, r)) == [0, 1, 2, 2]


def _fake_rounds(n_maps=60, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_maps):
        for team, side0 in ((0, "ct"), (1, "t")):
            for r in range(1, 31):
                side = side0 if r <= 12 or r > 24 else ("t" if side0 == "ct" else "ct")
                rows.append(dict(map_uid=f"m{m}", match_id=str(m // 2), round_num=r, team=team, side=side,
                                 equip_value=float(rng.choice([3000, 12000, 26000])), won=bool(rng.random() < 0.5),
                                 money_start=float(rng.integers(0, 40000))))
    return pd.DataFrame(rows)


@pytest.mark.parametrize("per_side", [False, True])
def test_transition_rows_sum_to_one(per_side):
    d = _fake_rounds()
    cat = HLTVBands()
    T = estimate_transitions(d, cat, prior=1.0, per_side=per_side)
    K = len(cat.categories)
    assert T.shape == ((2, K + 1, 2, 5, K) if per_side else (K + 1, 2, 5, K))
    assert np.allclose(T.sum(-1), 1.0) and (T > 0).all()


def test_transition_pistol_state_and_counts():
    d = _fake_rounds(n_maps=40)
    cat = HLTVBands()
    T = estimate_transitions(d, cat, prior=1.0)
    K = len(cat.categories)
    # pistol rounds always have lb == 1 entering: only that slice has data; other lb rows fall back to the marginal
    assert np.allclose(T[K, :, 0, :], T[K, :, 2, :])
    # with huge prior everything is uniform
    Tu = estimate_transitions(d, cat, prior=1e9)
    assert np.allclose(Tu, 1.0 / K, atol=1e-3)
