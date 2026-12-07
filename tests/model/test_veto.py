import numpy as np
import polars as pl
import pytest
from datetime import datetime, timedelta, timezone

from cs2pred.model.veto import VetoModel, VetoParams

MAPS = ["ancient", "anubis", "cache", "dust2", "inferno", "mirage", "nuke"]
T0 = datetime(2026, 10, 1, tzinfo=timezone.utc)


def _series(mid, day, a, b, bans_a, bans_b, picks_a, picks_b, bo=3):
    """Bo3, PGL order: A ban, B ban, A pick, B pick, B ban, A ban, decider."""
    rem = list(MAPS)
    seq = [(a, "ban", bans_a[0]), (b, "ban", bans_b[0]), (a, "pick", picks_a), (b, "pick", picks_b),
           (b, "ban", bans_b[1]), (a, "ban", bans_a[1])]
    used = {x[2] for x in seq}
    dec = [m for m in MAPS if m not in used][0]
    rows = [dict(match_id=mid, step=i + 1, team_id=t, action=ac, map_name=m) for i, (t, ac, m) in enumerate(seq)]
    rows.append(dict(match_id=mid, step=7, team_id=None, action="decider", map_name=dec))
    m = dict(match_id=mid, date=T0 + timedelta(days=day), best_of=bo)
    return rows, m


def _build(extra=()):
    rows, ms = [], []
    rng = np.random.default_rng(0)
    for i in range(30):
        a, b = (1, 2) if i % 2 == 0 else (2, 1)
        # team 1 always bans nuke (both of its bans include nuke when possible), team 2 random-ish
        other = [m for m in MAPS if m != "nuke"]
        pa = rng.permutation(other)
        if a == 1:
            r, m = _series(i, i, a, b, ["nuke", pa[0]], [pa[1], pa[2]], pa[3], pa[4])
        else:
            r, m = _series(i, i, a, b, [pa[1], pa[2]], ["nuke", pa[0]], pa[3], pa[4])
        rows += r; ms.append(m)
    for j, (day, picks) in enumerate(extra):
        r, m = _series(1000 + j, day, 1, 2, ["nuke", "mirage"], ["dust2", "cache"], picks[0], picks[1])
        rows += r; ms.append(m)
    return pl.DataFrame(rows), pl.DataFrame(ms)


PARAMS = VetoParams(hl=45, k=2, tau_ban=0.3, tau_pick=0.7, lam=0.0, mu=0.0)
ASOF = T0 + timedelta(days=40)


def model(extra=()):
    v, m = _build(extra)
    return VetoModel(v, m, PARAMS)


@pytest.mark.parametrize("bo", [3, 5])
@pytest.mark.parametrize("first", ["a", "b", None])
def test_sums_to_one_and_valid(bo, first):
    d = model().veto_distribution(1, 2, bo, ASOF, first=first)
    assert sum(p for p, _ in d) == pytest.approx(1.0)
    for p, seq in d:
        assert len(seq) == bo
        assert len(set(seq)) == bo and set(seq) <= set(MAPS)
        assert p > 0


def test_unique_sequences():
    d = model().veto_distribution(1, 2, 3, ASOF)
    keys = [tuple(s) for _, s in d]
    assert len(keys) == len(set(keys))


def test_top_n_renormalises():
    d = model().veto_distribution(1, 2, 3, ASOF, top_n=5)
    assert len(d) == 5 and sum(p for p, _ in d) == pytest.approx(1.0)


def test_team_that_always_bans_x_never_plays_x():
    pm = model().map_play_probabilities(1, 2, 3, ASOF, first="a")
    assert pm["nuke"] < 0.02  # team 1 bans nuke ~always; softmax keeps tiny mass
    assert pm["nuke"] < min(v for k, v in pm.items() if k != "nuke")
    assert sum(pm.values()) == pytest.approx(3.0)


def test_anti_leakage_future_veto_ignored():
    base = model().veto_distribution(1, 2, 3, ASOF)
    fut = model(extra=[(60, ("nuke", "nuke"))] if False else [(60, ("ancient", "anubis")), (61, ("ancient", "anubis"))])
    after = fut.veto_distribution(1, 2, 3, ASOF)
    assert [s for _, s in base] == [s for _, s in after]
    assert np.allclose([p for p, _ in base], [p for p, _ in after])
    # ...but a veto strictly before asof does change it
    past = model(extra=[(35, ("ancient", "anubis"))]).veto_distribution(1, 2, 3, ASOF)
    assert not np.allclose([p for p, _ in base], [p for p, _ in past])


def test_profile_counts():
    prof = model().team_veto_profile(1, ASOF)
    assert prof.filter(pl.col("map") == "nuke")["ban_rate"][0] == pytest.approx(1.0)
    assert prof["n_series"][0] == 30


def test_map_set_distribution_merges_orders_and_sums_to_one():
    from cs2pred.model.veto import map_set_distribution, veto_distribution
    a, b = 5995, 4411  # QF1 teams in config/bracket.yaml; needs data/processed + veto params
    try:
        seqs = veto_distribution(a, b, 3, "2026-12-07")
    except Exception:
        import pytest
        pytest.skip("veto model artefacts not available")
    sets = map_set_distribution(a, b, 3, "2026-12-07")
    assert abs(sum(p for p, _ in sets) - 1) < 1e-9
    assert len({tuple(m) for _, m in sets}) == len(sets)
    assert len(sets) <= len(seqs)


def test_series_win_prob_is_order_invariant():
    from itertools import permutations
    from cs2pred.dp.series_dp import series_win_prob
    p = {"mirage": 0.62, "nuke": 0.41, "dust2": 0.55}
    vals = {round(series_win_prob(p, [(1.0, list(o))], 3), 12) for o in permutations(p)}
    assert len(vals) == 1
