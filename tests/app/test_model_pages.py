"""AppTest for the model pages (Simulador de veto, Ao vivo, Modelo), with and without artefacts."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import data
import model_data as md

APP_DIR = Path(__file__).resolve().parents[2] / "app"
SIM, LIVE, MODELO = "pages/3_Simulador_de_veto.py", "pages/4_Ao_vivo.py", "pages/6_Modelo.py"

needs_artefacts = pytest.mark.skipif(
    not (md.model_available() and md.veto_available()), reason="model artefacts not present"
)


@pytest.fixture(autouse=True)
def _mock_data(tmp_path, monkeypatch):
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
    at = AppTest.from_file(str(APP_DIR / rel), default_timeout=120)
    at.run()
    return at


def _no_exc(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]


@pytest.fixture
def no_artefacts(tmp_path, monkeypatch):
    for name in ("MODEL_DIR", "ECON_DIR", "REPORT_MODEL_DIR", "REPORT_ECON_DIR", "PREDICTIONS_DIR"):
        monkeypatch.setattr(md, name, tmp_path / "missing" / name)
    monkeypatch.setattr(md, "VETOES_PATH", tmp_path / "missing" / "vetoes.parquet")
    monkeypatch.setattr(md, "BRACKET_CONFIG", tmp_path / "missing" / "bracket.yaml")


# ---------------------------------------------------------------------------------------- missing
@pytest.mark.parametrize("rel", [SIM, LIVE, MODELO])
def test_missing_artefacts_friendly(rel, no_artefacts):
    at = _run(rel)
    _no_exc(at)
    if rel != MODELO:
        assert any("não encontrad" in str(i.value) for i in at.info)


# ------------------------------------------------------------------------------------------ real
@needs_artefacts
def test_simulador_default_and_interaction():
    at = _run(SIM)
    _no_exc(at)
    assert len(at.dataframe) >= 1 and len(at.metric) >= 3
    # change team B and format, rerun
    at.selectbox(key="vs_b").select_index(3).run()
    _no_exc(at)
    at.radio(key="vs_bo").set_value(5).run()
    _no_exc(at)
    assert at.multiselect(key="vs_maps_5").value.__len__() == 5
    # wrong number of maps -> hint, no crash
    at.multiselect(key="vs_maps_5").set_value(["Mirage", "Nuke"]).run()
    _no_exc(at)
    assert any("exatamente" in str(i.value) for i in at.info)


@needs_artefacts
def test_simulador_decider_and_side():
    at = _run(SIM)
    maps = list(at.multiselect(key="vs_maps_3").value)
    at.selectbox(key="vs_decider").select(maps[0]).run()
    _no_exc(at)
    at.selectbox(key=f"vs_side_{maps[1].lower()}").select("CT").run()
    _no_exc(at)


@needs_artefacts
def test_ao_vivo_default_and_interaction():
    at = _run(LIVE)
    _no_exc(at)
    assert any("p.p" not in m.label and "vence o mapa" not in m.label for m in at.metric) or at.metric
    at.number_input(key="lv_sa").set_value(11).run()
    _no_exc(at)
    at.number_input(key="lv_sb").set_value(12).run()  # 11-12 -> pistol-free, valid
    _no_exc(at)
    at.selectbox(key="lv_map").select("Nuke").run()
    _no_exc(at)
    at.radio(key="lv_side").set_value("TR").run()
    _no_exc(at)
    at.number_input(key="lv_sa").set_value(12).run()  # overtime
    _no_exc(at)


@needs_artefacts
def test_ao_vivo_pistol_and_series():
    at = _run(LIVE)
    at.number_input(key="lv_sa").set_value(0).run()
    at.number_input(key="lv_sb").set_value(0).run()
    _no_exc(at)
    at.radio(key="lv_bo").set_value(5).run()
    _no_exc(at)
    at.number_input(key="lv_wa_5").set_value(2).run()
    _no_exc(at)


def test_modelo_page_runs_and_sections():
    at = _run(MODELO)
    _no_exc(at)
    heads = [h.value for h in at.header]
    assert len(heads) == 6


def test_modelo_live_scorecard_empty_state():
    at = _run(MODELO)
    _no_exc(at)
    assert any("Ainda não há séries decididas" in str(i.value) for i in at.info)


# -------------------------------------------------------------------------------- scorecard logic
def test_scorecard_with_result(tmp_path, monkeypatch):
    cfg = tmp_path / "bracket.yaml"
    cfg.write_text(
        "stages:\n  quarterfinals:\n    best_of: 3\n    matches:\n"
        "      - {slot: QF1, team1: {id: 1, name: A}, team2: {id: 2, name: B}, start_utc: '2026-12-10T09:00Z'}\n"
        "results: {QF1: 2}\n", encoding="utf-8")
    pred = tmp_path / "pred"
    pred.mkdir()
    ts = pd.Timestamp("2026-12-09T10:00Z")
    pd.DataFrame({"team_a": [2, 1], "team_b": [1, 2], "best_of": [3, 3], "p_a": [0.7, 0.3],
                  "generated_at": [ts, ts]}).to_parquet(pred / "series_20261209T100000.parquet")
    late = pd.Timestamp("2026-12-10T10:00Z")  # after the match start: must be ignored
    pd.DataFrame({"team_a": [1], "team_b": [2], "best_of": [3], "p_a": [0.99],
                  "generated_at": [late]}).to_parquet(pred / "series_20261210T100000.parquet")
    monkeypatch.setattr(md, "BRACKET_CONFIG", cfg)
    monkeypatch.setattr(md, "PREDICTIONS_DIR", pred)
    sc = md.scorecard()
    assert len(sc) == 1
    row = sc.iloc[0]
    assert row.team_a == 1 and abs(row.p_a - 0.3) < 1e-9 and row.y == 0.0


def test_metrics_helpers():
    df = pd.DataFrame({"y": [1.0, 0.0, 1.0, 0.0] * 10, "p_elo": [0.5] * 40, "p_base": [0.6, 0.4, 0.6, 0.6] * 10})
    mt = md.metrics_table(df)
    assert mt is not None and abs(mt["log-loss"].iloc[0] - 0.6931) < 1e-3
    assert md.paired_ll_diff(df)["lo"] <= md.paired_ll_diff(df)["hi"]
    assert md.reliability(df, "p_base", bins=2) is not None
    assert md.metrics_table(None) is None
