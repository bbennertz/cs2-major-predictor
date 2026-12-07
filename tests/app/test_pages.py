"""Smoke-test every hub page with streamlit.testing AppTest (no exceptions, expected widgets)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import data

APP_DIR = Path(__file__).resolve().parents[2] / "app"

ALL_PAGES = [
    "Home.py",
    "pages/1_Chaveamento.py",
    "pages/2_Times.py",
    "pages/3_Simulador_de_veto.py",
    "pages/4_Ao_vivo.py",
    "pages/5_Confronto.py",
    "pages/6_Modelo.py",
]


@pytest.fixture(autouse=True)
def _mock_data(tmp_path, monkeypatch):
    """Point the hub at an empty predictions dir so every run uses the deterministic mock."""
    monkeypatch.setattr(data, "PREDICTIONS_DIR", tmp_path)
    monkeypatch.setattr(data, "BRACKET_CONFIG", tmp_path / "no-bracket.yaml")
    data.bracket_history.clear()
    data.team_names.clear()
    data.latest_series.clear()
    yield
    data.bracket_history.clear()
    data.team_names.clear()
    data.latest_series.clear()


def _run(rel: str) -> AppTest:
    at = AppTest.from_file(str(APP_DIR / rel), default_timeout=90)
    at.run()
    return at


@pytest.mark.parametrize("rel", ALL_PAGES)
def test_page_runs_without_exception(rel):
    at = _run(rel)
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("rel", ALL_PAGES)
def test_mock_badge_shown_without_real_snapshots(rel):
    at = _run(rel)
    texts = [str(w.value) for w in at.warning]
    assert any("Dados de exemplo" in t for t in texts), texts


def test_chaveamento_has_table_and_charts():
    at = _run("pages/1_Chaveamento.py")
    assert len(at.dataframe) == 1
    assert [m.label.startswith("Favorito") for m in at.metric[:3]] == [True] * 3
