"""Mock data obeys CONTRACTS.md, and the real-file reader works on snapshot files."""

import json
import data
import polars as pl
import pytest


def _clear_caches() -> None:
    data.bracket_history.clear()
    data.team_names.clear()
    data.latest_series.clear()


@pytest.fixture(autouse=True)
def _fresh_caches(tmp_path_factory, monkeypatch):
    monkeypatch.setattr(data, "BRACKET_CONFIG", tmp_path_factory.mktemp("cfg") / "none.yaml")
    _clear_caches()
    yield
    _clear_caches()


def test_mock_bracket_schema_matches_contract():
    hist = data.mock_bracket_history()
    for col, dtype in data.BRACKET_SCHEMA.items():
        assert col in hist.columns, col
        assert hist.schema[col] == dtype, (col, hist.schema[col])
    assert hist.schema["generated_at"].time_zone == "UTC"


def test_mock_bracket_probabilities_in_unit_interval():
    hist = data.mock_bracket_history()
    for col in ("p_sf", "p_final", "p_champion", "p_third"):
        values = hist[col]
        assert values.min() >= 0.0, col
        assert values.max() <= 1.0, col


@pytest.mark.parametrize(
    "col, expected",
    [("p_champion", 1.0), ("p_final", 2.0), ("p_sf", 4.0), ("p_third", 1.0)],
)
def test_mock_bracket_sums_per_snapshot(col, expected):
    hist = data.mock_bracket_history()
    for snap in hist.partition_by("generated_at"):
        assert len(snap) == 8
        assert snap[col].sum() == pytest.approx(expected, abs=1e-9), col


def test_mock_bracket_stage_monotonicity():
    """A team cannot win the title without reaching the final, nor the final without the SF."""
    hist = data.mock_bracket_history()
    assert (hist["p_champion"] <= hist["p_final"] + 1e-12).all()
    assert (hist["p_final"] <= hist["p_sf"] + 1e-12).all()


def test_mock_snapshots_are_distinct_and_have_triggers():
    hist = data.mock_bracket_history()
    assert hist["generated_at"].n_unique() == 3
    assert (hist["trigger"].str.len_chars() > 0).all()


def test_mock_series_contract():
    s = data.mock_series()
    for col, dtype in data.SERIES_SCHEMA.items():
        assert col in s.columns, col
        assert s.schema[col] == dtype, (col, s.schema[col])
    assert set(s["best_of"].to_list()) <= {1, 3, 5}
    assert ((s["p_a"] >= 0) & (s["p_a"] <= 1)).all()
    for maps in s["maps_json"].to_list():
        probs = json.loads(maps)
        assert probs and all(0.0 <= p <= 1.0 for p in probs.values())


def test_empty_predictions_dir_falls_back_to_mock(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "PREDICTIONS_DIR", tmp_path)
    _clear_caches()
    assert data.bracket_source() == "mock"
    assert data.series_source() == "mock"
    hist = data.bracket_history()
    assert hist["team_name"].n_unique() == 8
    assert set(hist["team_name"].to_list()) == set(data.MOCK_TEAM_NAMES.values())


def test_real_snapshot_files_are_concatenated_and_latest_selected(tmp_path, monkeypatch):
    hist = data.mock_bracket_history()
    stamps = sorted(hist["generated_at"].unique().to_list())
    # Two append-only files; the newer one is written first to prove sorting is by name/ts.
    for ts in stamps:
        snap = hist.filter(pl.col("generated_at") == ts)
        name = f"bracket_{ts.strftime('%Y%m%dT%H%M%S')}.parquet"
        snap.write_parquet(tmp_path / name)
    monkeypatch.setattr(data, "PREDICTIONS_DIR", tmp_path)
    monkeypatch.setattr(data, "PROCESSED_DIR", tmp_path / "no-processed")
    _clear_caches()

    assert data.bracket_source() == "real"
    full = data.bracket_history()
    assert full.height == 24
    assert full["generated_at"].n_unique() == 3
    assert full["generated_at"].to_list() == sorted(full["generated_at"].to_list())

    latest = data.latest_bracket()
    assert latest.height == 8
    assert latest["generated_at"].n_unique() == 1
    assert latest["generated_at"][0] == stamps[-1]
    champ = latest["p_champion"].to_list()
    assert champ == sorted(champ, reverse=True)


def test_quarterfinal_pairs_from_config(tmp_path, monkeypatch):
    cfg = tmp_path / "bracket.yaml"
    cfg.write_text(
        "quarterfinals:\n"
        "  - [9008, 9007]\n"
        "  - [9001, 'Team C']\n"
        "  - [9002, 9003]\n"
        "  - [9004, 9005]\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(data, "BRACKET_CONFIG", cfg)
    pairs, note = data.quarterfinal_pairs()
    assert note == "config/bracket.yaml"
    assert pairs[0] == ("Team H", "Team G")
    assert pairs[1] == ("Team A", "Team C")


def test_latest_series_reads_real_file(tmp_path, monkeypatch):
    s = data.mock_series()
    s.write_parquet(tmp_path / "series_20261210T180000.parquet")
    monkeypatch.setattr(data, "PREDICTIONS_DIR", tmp_path)
    _clear_caches()
    assert data.series_source() == "real"
    out = data.latest_series()
    assert out.height == s.height
    assert out.schema == s.schema
