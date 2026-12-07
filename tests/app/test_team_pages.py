"""Times and Confronto: loaders, pure helpers, and AppTest smoke runs (real data and empty dir)."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import pytest
from streamlit.testing.v1 import AppTest

import team_data as td

APP_DIR = Path(__file__).resolve().parents[2] / "app"
TEAM_PAGES = ["pages/2_Times.py", "pages/5_Confronto.py"]
REAL_DATA = td.data_available()
needs_real = pytest.mark.skipif(not REAL_DATA, reason="data/processed not present")

NOW = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def _clear_caches():
    td._read_parquet.clear()
    yield
    td._read_parquet.clear()


@pytest.fixture
def empty_processed(tmp_path, monkeypatch):
    monkeypatch.setattr(td, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(td, "BRACKET_CONFIG", tmp_path / "no-bracket.yaml")
    return tmp_path


def _run(rel: str) -> AppTest:
    at = AppTest.from_file(str(APP_DIR / rel), default_timeout=120)
    at.run()
    return at


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


@needs_real
def test_real_loaders_return_expected_columns():
    for df, schema in [
        (td.load_matches(), td.MATCH_SCHEMA),
        (td.load_maps(), td.MAP_SCHEMA),
        (td.load_player_stats(), td.PLAYER_SCHEMA),
        (td.load_vetoes(), td.VETO_SCHEMA),
    ]:
        assert not df.is_empty()
        assert set(schema) <= set(df.columns)


def test_loaders_return_empty_frames_with_schema_when_missing(empty_processed):
    assert not td.data_available()
    for df, schema in [
        (td.load_matches(), td.MATCH_SCHEMA),
        (td.load_maps(), td.MAP_SCHEMA),
        (td.load_player_stats(), td.PLAYER_SCHEMA),
        (td.load_vetoes(), td.VETO_SCHEMA),
    ]:
        assert df.is_empty()
        assert list(df.columns) == list(schema)
    assert td.playoff_teams() == []


def test_loader_cache_follows_processed_dir(tmp_path, monkeypatch):
    """Swapping PROCESSED_DIR must not serve a frame cached from the old directory."""
    matches = pl.DataFrame(
        {c: [] for c in td.MATCH_SCHEMA}, schema=td.MATCH_SCHEMA
    )
    matches.write_parquet(tmp_path / "matches.parquet")
    monkeypatch.setattr(td, "PROCESSED_DIR", tmp_path)
    assert td.load_matches().is_empty()
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.setattr(td, "PROCESSED_DIR", other)
    assert list(td.load_matches().columns) == list(td.MATCH_SCHEMA)


# ---------------------------------------------------------------------------
# Pure helpers (synthetic frames)
# ---------------------------------------------------------------------------


def _matches(rows):
    """rows: (match_id, days_ago, t1, t2, maps1, maps2, winner, event_id)."""
    recs = []
    for mid, days_ago, t1, t2, m1, m2, win, ev in rows:
        recs.append({
            "match_id": mid, "date": NOW - timedelta(days=days_ago), "event_id": ev,
            "event_name": f"ev{ev}", "stage": "Swiss", "team1_id": t1, "team2_id": t2,
            "team1_name": f"T{t1}", "team2_name": f"T{t2}", "best_of": 3,
            "team1_maps_won": m1, "team2_maps_won": m2, "winner_id": win,
        })
    return pl.DataFrame(recs, schema=td.MATCH_SCHEMA)


def _maps(rows, with_sides=False):
    """rows: (map_id, match_id, days_ago, map, t1, t2, s1, s2, winner[, ct/t quadruple])."""
    recs = []
    for r in rows:
        map_id, mid, days_ago, name, t1, t2, s1, s2, win = r[:9]
        rec = {
            "map_id": map_id, "match_id": mid, "map_number": 1, "map_name": name,
            "team1_id": t1, "team2_id": t2, "team1_score": s1, "team2_score": s2,
            "team1_start_side": "ct", "winner_id": win, "date": NOW - timedelta(days=days_ago),
        }
        if with_sides:
            rec.update(dict(zip(td.SIDE_ROUND_COLS, r[9])))
        recs.append(rec)
    schema = dict(td.MAP_SCHEMA)
    if with_sides:
        schema.update({c: pl.Int16 for c in td.SIDE_ROUND_COLS})
    return pl.DataFrame(recs, schema=schema)


def test_record_and_series_orientation():
    m = _matches([
        (1, 10, 1, 2, 2, 1, 1, 8302),  # team 1 wins 2-1
        (2, 20, 3, 1, 0, 2, 3, 9303),  # team 1 is team2 and loses 0-2
        (3, 200, 1, 4, 2, 0, 1, 1),    # outside the window
    ])
    s = td.team_series(m, 1)
    assert s.height == 3
    assert s["won"].to_list() == [True, False, True]  # oldest first
    rec = td.record(s, td.window_start(NOW))
    assert rec == {"series_w": 1, "series_l": 1, "maps_w": 4, "maps_l": 1}
    assert len(td.campaign(s)) == 2  # events 8302 and 9303 are Major stages; event 1 is not


def test_ct_t_rounds_use_opponent_losses():
    # team 1 won 7 rounds on CT, 5 on T; team 2 won 4 on CT and 6 on T.
    # Team 1 played CT rounds = its CT wins (7) + rounds lost on CT = team 2's T wins (6).
    m = _maps([(10, 1, 1, "mirage", 1, 2, 13, 11, 1, (7, 5, 4, 6))], with_sides=True)
    tm = td.team_maps(m, 1).row(0, named=True)
    assert (tm["ct_won"], tm["ct_played"], tm["t_won"], tm["t_played"]) == (7, 13, 5, 9)
    tm2 = td.team_maps(m, 2).row(0, named=True)
    assert (tm2["ct_won"], tm2["ct_played"], tm2["t_won"], tm2["t_played"]) == (4, 9, 6, 13)


def test_map_pool_flags_rare_and_missing_maps():
    m = _maps([
        (1, 1, 5, "mirage", 1, 2, 13, 5, 1),
        (2, 2, 6, "mirage", 1, 2, 3, 13, 2),
        (3, 3, 7, "nuke", 1, 2, 13, 9, 1),
    ])
    pool = ["mirage", "nuke", "train"]
    out = td.map_pool(m, 1, pool).sort("map_name")
    rows = {r["map_name"]: r for r in out.to_dicts()}
    assert rows["mirage"]["played"] == 2 and rows["mirage"]["win_rate"] == 0.5
    assert rows["mirage"]["rare"] is True  # 2 maps <= RARE_MAP_MAX
    assert rows["train"]["played"] == 0 and rows["train"]["win_rate"] is None
    assert rows["nuke"]["ct_win_rate"] is None  # no side columns in this frame


def test_veto_profile_weights_recent_series_more():
    m = _matches([
        (1, 5, 1, 2, 0, 0, 1, 1),
        (2, 300, 1, 3, 0, 0, 1, 1),
    ])
    v = pl.DataFrame({
        "match_id": [1, 1, 2, 2],
        "step": [1, 2, 1, 2],
        "team_id": [1, 3, 1, 3],
        "action": ["ban", "ban", "ban", "pick"],
        "map_name": ["nuke", "dust2", "mirage", "nuke"],
    }, schema=td.VETO_SCHEMA)
    pool = ["nuke", "mirage", "dust2"]
    prof = td.veto_profile(v, m, 1, NOW, pool)
    assert prof["n_series"] == 2
    # Recent series (weight ~1) bans nuke, old series (weight ~0) bans mirage.
    assert prof["ban"]["nuke"] > prof["ban"]["mirage"] > 0
    assert prof["first_ban"]["nuke"] > prof["first_ban"]["mirage"]
    assert prof["pick"]["nuke"] == 0.0  # the pick in series 2 belongs to team 3
    assert td.veto_summary(prof).startswith("Costuma banir Nuke primeiro")


def test_veto_profile_without_history():
    m = _matches([(1, 5, 1, 2, 0, 0, 1, 1)])
    v = pl.DataFrame({"match_id": [], "step": [], "team_id": [], "action": [], "map_name": []},
                     schema=td.VETO_SCHEMA)
    prof = td.veto_profile(v, m, 1, NOW, ["nuke"])
    assert prof["n_series"] == 0
    assert td.veto_summary(prof) is None


def test_likely_maps_and_normalisation():
    pa = {"ban": {"a": 0.9, "b": 0.0, "c": 0.5}}
    pb = {"ban": {"a": 0.9, "b": 0.5, "c": 0.5}}
    best = td.likely_maps(pa, pb, ["a", "b", "c"], k=2)
    assert [m for m, _ in best] == ["b", "c"]
    norm = td.normalize_profiles({
        1: {"rating": 1.0, "kast": 0.7, "adr": 70.0, "map_win_rate": 0.5, "form": None},
        2: {"rating": 1.2, "kast": 0.7, "adr": 60.0, "map_win_rate": 0.5, "form": 0.6},
    })
    assert norm[2]["rating"] == 1.0 and norm[1]["rating"] == 0.0
    assert norm[1]["form"] == 0.0  # missing value becomes 0
    assert norm[1]["kast"] == 0.5  # equal values -> middle of the axis


# ---------------------------------------------------------------------------
# AppTest smoke runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rel", TEAM_PAGES)
@needs_real
def test_team_page_runs_with_real_data(rel):
    at = _run(rel)
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("rel", TEAM_PAGES)
def test_team_page_runs_with_empty_processed_dir(rel, empty_processed):
    at = _run(rel)
    assert not at.exception, [e.value for e in at.exception]
    assert any("Dados processados não encontrados" in str(i.value) for i in at.info)


@pytest.mark.parametrize("rel", TEAM_PAGES)
def test_team_page_shows_mock_badge_without_predictions(rel, tmp_path, monkeypatch):
    import data

    monkeypatch.setattr(data, "PREDICTIONS_DIR", tmp_path)
    monkeypatch.setattr(data, "BRACKET_CONFIG", tmp_path / "no-bracket.yaml")
    data.bracket_history.clear()
    data.team_names.clear()
    data.latest_series.clear()
    at = _run(rel)
    assert any("Dados de exemplo" in str(w.value) for w in at.warning)


@needs_real
def test_times_page_default_team_and_sections():
    at = _run("pages/2_Times.py")
    assert not at.exception
    assert len(at.selectbox) == 1
    assert len(at.dataframe) >= 1


@needs_real
def test_confronto_page_compares_quarterfinal_pair_by_default():
    at = _run("pages/5_Confronto.py")
    assert not at.exception
    assert len(at.selectbox) == 2
    teams = td.playoff_teams()
    assert at.selectbox[0].value == teams[0][0]
    assert at.selectbox[1].value == teams[1][0]
    assert len(at.dataframe) >= 1


@needs_real
def test_confronto_same_team_shows_warning():
    at = _run("pages/5_Confronto.py")
    at.selectbox(key="conf_b").set_value(at.selectbox(key="conf_a").value).run()
    assert not at.exception
    assert any("dois times diferentes" in str(w.value) for w in at.warning)
