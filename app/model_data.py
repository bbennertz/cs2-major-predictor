"""Backend access for the model pages (Simulador de veto, Ao vivo, Modelo).

Every call into ``cs2pred`` goes through here, cached and guarded: when the model artefacts or the
report files are missing the helpers return ``None`` / empty values and the pages show a friendly
message instead of crashing. Paths are module globals so tests can monkeypatch them.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

MODEL_DIR = REPO_ROOT / "data" / "interim" / "model"
ECON_DIR = REPO_ROOT / "data" / "interim" / "economy"
REPORT_MODEL_DIR = REPO_ROOT / "data" / "reports" / "model"
REPORT_ECON_DIR = REPO_ROOT / "data" / "reports" / "economy"
PREDICTIONS_DIR = REPO_ROOT / "data" / "predictions"
BRACKET_CONFIG = REPO_ROOT / "config" / "bracket.yaml"
VETOES_PATH = REPO_ROOT / "data" / "processed" / "vetoes.parquet"

MAP_POOL = ["ancient", "anubis", "cache", "dust2", "inferno", "mirage", "nuke"]
BUY_LABELS = ["eco", "force", "buy", "full"]
MODEL_FILES = ("round_model.npz", "round_model.json", "round_model_history.pkl")


def asof_today() -> str:
    """Point-in-time date for the model (UTC day; features use matches strictly before it)."""
    return datetime.now(timezone.utc).date().isoformat()


# ---------------------------------------------------------------------------------------------
# Availability
# ---------------------------------------------------------------------------------------------


def model_available() -> bool:
    return all((MODEL_DIR / f).is_file() for f in MODEL_FILES)


def veto_available() -> bool:
    return VETOES_PATH.is_file()


# ---------------------------------------------------------------------------------------------
# Model + cached tables
# ---------------------------------------------------------------------------------------------


@st.cache_resource(show_spinner="Carregando modelo...")
def _load_model(model_dir: str):
    from cs2pred.model.round_model import load_model

    return load_model(Path(model_dir))


def get_model():
    """The RoundModel, or None when artefacts are missing / unreadable."""
    if not model_available():
        return None
    try:
        return _load_model(str(MODEL_DIR))
    except Exception:  # noqa: BLE001 - a broken artefact must not crash the page
        return None


@st.cache_data(show_spinner=False)
def _p_map_table(model_dir: str, a: int, b: int, asof: str) -> dict[str, dict[str, float]]:
    """{map: {'avg': p, 'ct': p, 't': p}} P(A wins the map) by A's start side."""
    m = _load_model(model_dir)
    out = {}
    for mp in MAP_POOL:
        dl = m.deltas(a, b, mp, asof)
        out[mp] = {
            "avg": float(m.p_map_from_deltas(dl)),
            "ct": float(m.p_map_from_deltas(dl, "ct")),
            "t": float(m.p_map_from_deltas(dl, "t")),
        }
    return out


def p_map_table(a: int, b: int, asof: str) -> dict[str, dict[str, float]] | None:
    if get_model() is None:
        return None
    try:
        return _p_map_table(str(MODEL_DIR), int(a), int(b), asof)
    except Exception:  # noqa: BLE001
        return None


@st.cache_data(show_spinner=False)
def _veto_sets(a: int, b: int, best_of: int, asof: str) -> list[tuple[float, tuple[str, ...]]]:
    from cs2pred.model.veto import map_set_distribution

    return [(float(p), tuple(ms)) for p, ms in map_set_distribution(a, b, best_of, asof)]


def veto_sets(a: int, b: int, best_of: int, asof: str) -> list[tuple[float, tuple[str, ...]]] | None:
    if not veto_available():
        return None
    try:
        return _veto_sets(int(a), int(b), int(best_of), asof)
    except Exception:  # noqa: BLE001
        return None


@st.cache_data(show_spinner=False)
def _veto_sequences(a: int, b: int, best_of: int, asof: str) -> list[tuple[float, tuple[str, ...]]]:
    from cs2pred.model.veto import veto_distribution

    return [(float(p), tuple(ms)) for p, ms in veto_distribution(a, b, best_of, asof)]


def veto_sequences(a: int, b: int, best_of: int, asof: str) -> list[tuple[float, tuple[str, ...]]] | None:
    if not veto_available():
        return None
    try:
        return _veto_sequences(int(a), int(b), int(best_of), asof)
    except Exception:  # noqa: BLE001
        return None


@st.cache_data(show_spinner=False)
def _play_probs(a: int, b: int, best_of: int, asof: str) -> dict[str, float]:
    from cs2pred.model.veto import map_play_probabilities

    return {k: float(v) for k, v in map_play_probabilities(a, b, best_of, asof).items()}


def play_probs(a: int, b: int, best_of: int, asof: str) -> dict[str, float] | None:
    if not veto_available():
        return None
    try:
        return _play_probs(int(a), int(b), int(best_of), asof)
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------------------------
# Series maths on sets of maps
# ---------------------------------------------------------------------------------------------


def series_prob_for_maps(p_map: dict[str, float], maps: tuple[str, ...] | list[str], best_of: int) -> float:
    from cs2pred.dp.series_dp import series_win_prob

    return float(series_win_prob(p_map, [(1.0, list(maps))], best_of))


def series_scores_for_set(
    p_map: dict[str, float],
    maps: tuple[str, ...],
    best_of: int,
    decider: str | None = None,
    sequences: list[tuple[float, tuple[str, ...]]] | None = None,
) -> dict[tuple[int, int], float]:
    """Series score distribution for an unordered set of maps.

    ``decider`` given: that map is played last (the others in the order listed, which does not
    change the score distribution beyond which map is last... averaged over their orders).
    Otherwise: average over the model's orderings of this set (from ``sequences``), falling back
    to the uniform mix of all orderings.
    """
    from cs2pred.dp.series_dp import series_score_distribution

    key = sorted(maps)
    if decider:
        rest = [m for m in maps if m != decider]
        orders = [(1.0, list(p) + [decider]) for p in itertools.permutations(rest)]
    else:
        orders = [(p, list(ms)) for p, ms in (sequences or []) if sorted(ms) == key]
        if not orders:
            orders = [(1.0, list(p)) for p in itertools.permutations(maps)]
    total = sum(w for w, _ in orders)
    out: dict[tuple[int, int], float] = {}
    for w, seq in orders:
        d = series_score_distribution(p_map, [(1.0, seq)], best_of)
        for k, v in d.items():
            out[k] = out.get(k, 0.0) + w / total * v
    return dict(sorted(out.items()))


# ---------------------------------------------------------------------------------------------
# Live map page
# ---------------------------------------------------------------------------------------------


@st.cache_resource(show_spinner=False, max_entries=16)
def _solver_inputs(model_dir: str, a: int, b: int, map_name: str, asof: str):
    m = _load_model(model_dir)
    _, fb = m.p_round_from_deltas(m.deltas(a, b, map_name, asof))
    return m.T, fb


@st.cache_data(show_spinner=False)
def _live_tables(model_dir: str, a: int, b: int, map_name: str, a_start: str, asof: str):
    from cs2pred.dp.map_dp import map_score_table, score_distribution

    T, fb = _solver_inputs(model_dir, a, b, map_name, asof)
    return (
        map_score_table(None, T, T, a_start, p_round_batch=fb),
        score_distribution(None, T, T, a_start, p_round_batch=fb),
    )


def live_tables(a: int, b: int, map_name: str, a_start: str, asof: str):
    """(score table, final score distribution) DataFrames, or None."""
    if get_model() is None:
        return None
    try:
        return _live_tables(str(MODEL_DIR), int(a), int(b), map_name, a_start, asof)
    except Exception:  # noqa: BLE001
        return None


def live_map_prob(a: int, b: int, map_name: str, a_start: str, asof: str, state: tuple) -> float | None:
    """P(A wins map) from (score_a, score_b, buy_a, buy_b, lb_a, lb_b)."""
    if get_model() is None:
        return None
    try:
        from cs2pred.dp.map_dp import MapState, map_win_prob_from

        T, fb = _solver_inputs(str(MODEL_DIR), int(a), int(b), map_name, asof)
        sa, sb, ba, bb, la, lb = state
        return float(map_win_prob_from(MapState(sa, sb, ba, bb, la, lb), None, T, T, a_start, p_round_batch=fb))
    except Exception:  # noqa: BLE001
        return None


def live_series_prob(
    p_future: float, live: float, best_of: int, wa: int, wb: int
) -> float | None:
    """P(A wins the series) with the current map at ``live`` and every later map at ``p_future``."""
    from cs2pred.dp.series_dp import series_win_prob

    try:
        seq = [f"m{i}" for i in range(best_of)]
        pm = {k: p_future for k in seq}
        return float(series_win_prob(pm, [(1.0, seq)], best_of, wa, wb, current_map=live))
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------------------------


def read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def md_section(text: str | None, heading_prefix: str) -> str | None:
    """Body of the '## <heading_prefix>...' section of a markdown report (without the heading)."""
    if not text:
        return None
    lines = text.splitlines()
    out: list[str] = []
    on = False
    for ln in lines:
        if ln.startswith("## "):
            if on:
                break
            on = ln[3:].startswith(heading_prefix)
            continue
        if on:
            out.append(ln)
    body = "\n".join(out).strip()
    return body or None


@st.cache_data(show_spinner=False)
def _read_parquet(path: str, mtime_ns: int) -> pd.DataFrame:  # noqa: ARG001 - mtime is the cache key
    return pd.read_parquet(path)


def read_parquet(path: Path) -> pd.DataFrame | None:
    try:
        return _read_parquet(str(path), path.stat().st_mtime_ns)
    except Exception:  # noqa: BLE001
        return None


def read_csv(path: Path) -> pd.DataFrame | None:
    try:
        return pd.read_csv(path)
    except Exception:  # noqa: BLE001
        return None


def chosen_categorizer() -> dict | None:
    try:
        return json.loads((ECON_DIR / "chosen_categorizer.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------------------------
# Backtest metrics
# ---------------------------------------------------------------------------------------------

BACKTEST_COLS = [
    ("p_elo", "Elo apenas"),
    ("p_base", "Decomposto (produção)"),
    ("p_res", "Decomposto + resíduos AR"),
    ("p_lag", "Decomposto + lags AR"),
    ("p_res_lag", "Decomposto + resíduos + lags"),
]


def _ll(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def metrics_table(df: pd.DataFrame | None) -> pd.DataFrame | None:
    """Log-loss, Brier and accuracy per model (plus the coin-flip reference)."""
    if df is None or df.empty or "y" not in df:
        return None
    y = df["y"].to_numpy(float)
    rows = [{"modelo": "Moeda (p = 0,5)", "n": len(y), "log-loss": math.log(2), "Brier": 0.25, "acurácia": np.nan}]
    for col, label in BACKTEST_COLS:
        if col not in df:
            continue
        p = df[col].to_numpy(float)
        rows.append({
            "modelo": label, "n": len(y), "log-loss": float(_ll(y, p).mean()),
            "Brier": float(((p - y) ** 2).mean()), "acurácia": float(((p > 0.5) == (y > 0.5)).mean()),
        })
    return pd.DataFrame(rows)


def paired_ll_diff(df: pd.DataFrame | None, a: str = "p_base", b: str = "p_elo",
                   n_boot: int = 2000, seed: int = 0) -> dict[str, float] | None:
    """Bootstrap of mean log-loss(a) - mean log-loss(b) (negative = a better)."""
    if df is None or df.empty or a not in df or b not in df:
        return None
    y = df["y"].to_numpy(float)
    d = _ll(y, df[a].to_numpy(float)) - _ll(y, df[b].to_numpy(float))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": float(d.mean()), "lo": float(lo), "hi": float(hi)}


def reliability(df: pd.DataFrame | None, col: str, bins: int = 6) -> pd.DataFrame | None:
    """Quantile-binned reliability table: mean predicted, observed frequency, n."""
    if df is None or df.empty or col not in df:
        return None
    d = pd.DataFrame({"p": df[col].to_numpy(float), "y": df["y"].to_numpy(float)})
    d["bin"] = pd.qcut(d["p"], bins, duplicates="drop")
    g = d.groupby("bin", observed=True).agg(p=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
    return g.reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# Live scorecard: prediction snapshots x playoff results
# ---------------------------------------------------------------------------------------------


def _read_bracket_cfg() -> dict:
    try:
        import yaml

        return yaml.safe_load(BRACKET_CONFIG.read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001
        return {}


def _slot_teams(cfg: dict) -> dict[str, dict[str, Any]]:
    """slot -> {'a','b' (team ids or None), 'best_of', 'start'} resolved with the results so far."""
    results = {str(k): int(v) for k, v in (cfg.get("results") or {}).items()}
    stages = cfg.get("stages") or {}
    slots: dict[str, dict[str, Any]] = {}
    for m in (stages.get("quarterfinals") or {}).get("matches", []):
        slots[m["slot"]] = {"a": int(m["team1"]["id"]), "b": int(m["team2"]["id"]),
                            "best_of": int(stages["quarterfinals"].get("best_of", 3)),
                            "start": m.get("start_utc")}
    names: dict[int, str] = {}
    for m in (stages.get("quarterfinals") or {}).get("matches", []):
        for s in ("team1", "team2"):
            names[int(m[s]["id"])] = str(m[s]["name"])

    def outcome(slot: str, loser: bool) -> int | None:
        s = slots.get(slot)
        if not s or slot not in results or s["a"] is None or s["b"] is None:
            return None
        w = results[slot]
        return (s["b"] if w == s["a"] else s["a"]) if loser else w

    nxt: list[tuple[str, dict]] = [(m["slot"], {**m, "best_of": stages["semifinals"].get("best_of", 3)})
                                   for m in (stages.get("semifinals") or {}).get("matches", [])]
    if stages.get("final"):
        nxt.append(("FINAL", {**stages["final"], "from": stages["final"]["from"],
                              "best_of": stages["final"].get("best_of", 5)}))
    if stages.get("third_place"):
        nxt.append(("THIRD", {**stages["third_place"], "best_of": stages["third_place"].get("best_of", 3)}))
    for slot, m in nxt:
        src = m.get("from") or []
        loser = bool(m.get("losers"))
        a = outcome(src[0], loser) if len(src) > 0 else None
        b = outcome(src[1], loser) if len(src) > 1 else None
        slots[slot] = {"a": a, "b": b, "best_of": int(m["best_of"]), "start": m.get("start_utc")}
        # SF/final/third results may be keyed by slot, "FINAL" / "THIRD" or the yaml key
    return {"slots": slots, "results": results, "names": names}  # type: ignore[return-value]


def _snapshot_frames() -> pd.DataFrame:
    frames = []
    for pat in ("series_*.parquet", "pairwise_*.parquet"):
        for f in sorted(PREDICTIONS_DIR.glob(pat)):
            try:
                d = pd.read_parquet(f, columns=["team_a", "team_b", "best_of", "p_a", "generated_at"])
            except Exception:  # noqa: BLE001
                continue
            d["generated_at"] = pd.to_datetime(d["generated_at"], utc=True)
            frames.append(d)
    if not frames:
        return pd.DataFrame(columns=["team_a", "team_b", "best_of", "p_a", "generated_at"])
    return pd.concat(frames, ignore_index=True)


def scorecard() -> pd.DataFrame:
    """One row per decided playoff series with the last pre-match P(winner = team A) snapshot.

    Columns: slot, team_a, team_b, best_of, p_a, y (1 if team A won), generated_at. Empty frame until
    the first playoff result exists in ``config/bracket.yaml``.
    """
    cols = ["slot", "team_a", "team_b", "best_of", "p_a", "y", "generated_at"]
    cfg = _read_bracket_cfg()
    if not cfg:
        return pd.DataFrame(columns=cols)
    try:
        info = _slot_teams(cfg)
    except Exception:  # noqa: BLE001
        return pd.DataFrame(columns=cols)
    snaps = _snapshot_frames()
    rows = []
    for slot, w in info["results"].items():
        s = info["slots"].get(slot)
        if not s or s["a"] is None or s["b"] is None or snaps.empty:
            continue
        a, b = s["a"], s["b"]
        start = pd.to_datetime(s["start"], utc=True, errors="coerce") if s.get("start") else pd.NaT
        sel = snaps[((snaps.team_a == a) & (snaps.team_b == b)) | ((snaps.team_a == b) & (snaps.team_b == a))]
        if pd.notna(start):
            sel = sel[sel.generated_at < start]
        if sel.empty:
            continue
        last = sel.sort_values("generated_at").iloc[-1]
        p_a = float(last.p_a) if int(last.team_a) == a else 1.0 - float(last.p_a)
        rows.append({"slot": slot, "team_a": a, "team_b": b, "best_of": int(s["best_of"]), "p_a": p_a,
                     "y": 1.0 if int(w) == a else 0.0, "generated_at": last.generated_at})
    return pd.DataFrame(rows, columns=cols)


def scorecard_names() -> dict[int, str]:
    try:
        return _slot_teams(_read_bracket_cfg())["names"]  # type: ignore[index]
    except Exception:  # noqa: BLE001
        return {}
