"""Data access layer for the hub.

Reads the append-only prediction snapshots in ``data/predictions/`` (see CONTRACTS.md):

* ``bracket_<UTC yyyymmddTHHMMSS>.parquet`` -> ``bracket_history()`` / ``latest_bracket()``
* ``series_<ts>.parquet``                   -> ``latest_series()``
* ``pairwise_<ts>.parquet``                 -> ``pairwise_at(ts)`` / ``latest_pairwise()`` /
  ``pairwise_index(ts)`` (every ordered pair x Bo3/Bo5, used to re-run ``bracket_dp`` live)

When no real snapshot exists, deterministic MOCK data (teams "Team A".."Team H", or the real
teams of ``config/bracket.yaml`` when it exists) is returned instead and ``bracket_source()`` reports ``"mock"`` so the UI can show a warning badge.

Team identity is the HLTV ``team_id`` (int64). Names are display-only and come from
``data/processed/matches.parquet`` when available, otherwise from the mock table.
"""

from __future__ import annotations

import json
import math
import re
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Literal

import polars as pl
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from cs2pred.dp.bracket_dp import BracketConfig, bracket_config_from_dict, bracket_probs  # noqa: E402
PREDICTIONS_DIR = REPO_ROOT / "data" / "predictions"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
BRACKET_CONFIG = REPO_ROOT / "config" / "bracket.yaml"

TS_DTYPE = pl.Datetime("us", "UTC")

BRACKET_SCHEMA: dict[str, pl.DataType] = {
    "team": pl.Int64,
    "p_sf": pl.Float64,
    "p_final": pl.Float64,
    "p_champion": pl.Float64,
    "p_third": pl.Float64,
    "generated_at": TS_DTYPE,
    "model_version": pl.Utf8,
    "trigger": pl.Utf8,
}

SERIES_SCHEMA: dict[str, pl.DataType] = {
    "match_id": pl.Int64,
    "team_a": pl.Int64,
    "team_b": pl.Int64,
    "best_of": pl.Int8,
    "p_a": pl.Float64,
    "maps_json": pl.Utf8,
    "generated_at": TS_DTYPE,
    "model_version": pl.Utf8,
}

Source = Literal["real", "mock"]

# ---------------------------------------------------------------------------
# Mock data (deterministic, no randomness)
# ---------------------------------------------------------------------------

MOCK_TEAM_IDS: dict[str, int] = {
    f"Team {letter}": 9001 + i for i, letter in enumerate("ABCDEFGH")
}
MOCK_TEAM_NAMES: dict[int, str] = {v: k for k, v in MOCK_TEAM_IDS.items()}
MOCK_MODEL_VERSION = "mock-0.1"

# Relative strength of each placeholder team (sums to 1).
_MOCK_BASE_STRENGTH = [0.20, 0.18, 0.15, 0.13, 0.11, 0.09, 0.08, 0.06]

# (generated_at, trigger, per-team strength multiplier) -- one row per snapshot.
_MOCK_SNAPSHOTS: list[tuple[datetime, str, list[float]]] = [
    (datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc), "pre-QF",
     [1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00]),
    (datetime(2026, 12, 10, 19, 0, tzinfo=timezone.utc), "after map 2 Team A-Team B",
     [1.08, 0.90, 1.02, 1.00, 0.96, 1.04, 1.00, 0.98]),
    (datetime(2026, 12, 11, 18, 0, tzinfo=timezone.utc), "after map 1 Team E-Team F",
     [1.10, 0.86, 1.04, 0.98, 0.94, 1.10, 1.02, 0.96]),
]

MOCK_MAP_POOL = ["ancient", "anubis", "dust2", "inferno", "mirage", "nuke", "train"]
_MOCK_MAPS = MOCK_MAP_POOL
_MOCK_K = 1.3  # logit points per unit of log-strength difference

PAIRWISE_SCHEMA: dict[str, pl.DataType] = {
    "team_a": pl.Int64,
    "team_b": pl.Int64,
    "best_of": pl.Int8,
    "p_a": pl.Float64,
    "p_2_0": pl.Float64,
    "p_2_1": pl.Float64,
    "p_1_2": pl.Float64,
    "p_0_2": pl.Float64,
    "score_json": pl.Utf8,
    "maps_json": pl.Utf8,
    "generated_at": TS_DTYPE,
    "model_version": pl.Utf8,
}


def _cap_scale(values: list[float], total: float, cap: float = 1.0) -> list[float]:
    """Scale non-negative ``values`` so they sum to ``total`` with each entry <= ``cap``."""
    n = len(values)
    fixed: list[float | None] = [None] * n
    while True:
        free = [i for i in range(n) if fixed[i] is None]
        remaining = total - sum(v for v in fixed if v is not None)
        denom = sum(values[i] for i in free)
        out = [
            fixed[i] if fixed[i] is not None else remaining * values[i] / denom
            for i in range(n)
        ]
        over = [i for i in free if out[i] > cap]
        if not over:
            return out
        for i in over:
            fixed[i] = cap


# ---------------------------------------------------------------------------
# Bracket configuration (config/bracket.yaml, canonical format of CONTRACTS.md)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=8)
def _read_yaml_cached(path: str, mtime_ns: int) -> dict | None:
    try:
        import yaml

        cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001 - malformed config must not break the hub
        return None
    return cfg if isinstance(cfg, dict) else None


def _read_yaml_cfg() -> dict | None:
    try:
        mtime = BRACKET_CONFIG.stat().st_mtime_ns
    except OSError:
        return None
    return _read_yaml_cached(str(BRACKET_CONFIG), mtime)


def _canonical_cfg(ids: list[int], results: dict | None = None, event_name: str = "Playoffs (exemplo)") -> dict:
    """Canonical ``stages`` dict (CONTRACTS.md) for 8 team ids in QF order."""
    names = {**MOCK_TEAM_NAMES}
    qf = [
        {"slot": f"QF{i + 1}", "team1": {"id": ids[2 * i], "name": names.get(ids[2 * i], f"Time {ids[2 * i]}")},
         "team2": {"id": ids[2 * i + 1], "name": names.get(ids[2 * i + 1], f"Time {ids[2 * i + 1]}")}}
        for i in range(4)
    ]
    return {
        "event_name": event_name,
        "stages": {
            "quarterfinals": {"best_of": 3, "matches": qf},
            "semifinals": {"best_of": 3, "matches": [{"slot": "SF1", "from": ["QF1", "QF2"]},
                                                    {"slot": "SF2", "from": ["QF3", "QF4"]}]},
            "final": {"best_of": 5, "from": ["SF1", "SF2"]},
            "third_place": {"best_of": 3, "from": ["SF1", "SF2"], "losers": True},
        },
        "results": dict(results or {}),
    }


def _valid_canonical(cfg: dict) -> bool:
    try:
        bc = bracket_config_from_dict(cfg)
        return len([m for m in bc.matches if m.stage == "qf"]) == 4 and len(bc.teams()) == 8
    except Exception:  # noqa: BLE001
        return False


def _yaml_names(cfg: dict | None) -> dict[int, str]:
    out: dict[int, str] = {}
    try:
        for m in (cfg or {})["stages"]["quarterfinals"]["matches"]:
            for t in (m["team1"], m["team2"]):
                if t.get("id") is not None and t.get("name"):
                    out[int(t["id"])] = str(t["name"])
    except Exception:  # noqa: BLE001
        pass
    return out


def _canonical_from_file() -> dict | None:
    cfg = _read_yaml_cfg()
    if not cfg:
        return None
    if "stages" in cfg:
        cfg = {**cfg, "results": {str(k): int(v) for k, v in (cfg.get("results") or {}).items()}}
        return cfg if _valid_canonical(cfg) else None
    if "quarterfinals" in cfg:  # legacy simple format: quarterfinals: [[a, b], ...]
        by_name = {n: i for i, n in team_names().items()}
        ids: list[int] = []
        try:
            for pair in cfg["quarterfinals"]:
                for x in pair:
                    ids.append(int(x) if isinstance(x, int) else by_name[str(x)])
        except Exception:  # noqa: BLE001
            return None
        if len(ids) == 8 and len(set(ids)) == 8:
            return _canonical_cfg(ids, {str(k): int(v) for k, v in (cfg.get("results") or {}).items()})
    return None


def _real_latest_team_ids() -> list[int]:
    files = _bracket_files()
    if not files:
        return []
    return [int(t) for t in pl.read_parquet(files[-1], columns=["team"])["team"].to_list()]


def bracket_config_dict() -> dict:
    """Canonical bracket dict: ``config/bracket.yaml`` when valid, else built from the snapshots/mock."""
    d = _canonical_from_file()
    if d is not None:
        return d
    ids = list(MOCK_TEAM_IDS.values())
    if bracket_source() == "real":
        real = _real_latest_team_ids()
        if len(real) == 8:
            names = team_names()
            ids = sorted(real, key=lambda t: names.get(t, str(t)))
    return _canonical_cfg(ids)


def bracket_config() -> BracketConfig:
    return bracket_config_from_dict(bracket_config_dict())


def bracket_team_ids() -> list[int]:
    """The 8 playoff team ids in bracket order (QF1 team1, QF1 team2, QF2 team1, ...)."""
    cfg = bracket_config()
    return [int(t) for m in cfg.matches if m.stage == "qf" for t in (m.a, m.b)]


def locked_results() -> dict[str, int]:
    """Results already decided in ``config/bracket.yaml`` (slot id -> winner team id)."""
    return {str(k): int(v) for k, v in bracket_config_dict().get("results", {}).items()}


# ---------------------------------------------------------------------------
# Mock data (deterministic, no randomness)
# ---------------------------------------------------------------------------


def _series_scores(p: float, best_of: int) -> dict[str, float]:
    """P(final series score) from a constant per-map win probability ``p``."""
    q = 1.0 - p
    if best_of == 5:
        return {"3-0": p**3, "3-1": 3 * p**3 * q, "3-2": 6 * p**3 * q**2,
                "2-3": 6 * p**2 * q**3, "1-3": 3 * p * q**3, "0-3": q**3}
    return {"2-0": p * p, "2-1": 2 * p * p * q, "1-2": 2 * p * q * q, "0-2": q * q}


def expected_maps(scores: dict[str, float]) -> float:
    return sum((int(k[0]) + int(k[2])) * v for k, v in scores.items())


def _mock_offset(team_idx: int, map_idx: int) -> float:
    return 0.35 * math.sin(1.7 * team_idx + 2.3 * map_idx + 0.5)


@lru_cache(maxsize=32)
def _mock_pairwise_frame(ids: tuple[int, ...], snap_idx: int) -> pl.DataFrame:
    """Mock ``pairwise`` table for snapshot ``snap_idx``.

    Each team has a latent strength; the per-map win probability is the logistic of the strength
    difference plus a deterministic team x map offset (MOCK). ``p_played`` per map sums to the
    expected number of maps of the series; ``p_a`` is built from the p_played-weighted map
    probability, so p_a(a,b) + p_a(b,a) = 1 exactly.
    """
    generated_at, _, mult = _MOCK_SNAPSHOTS[snap_idx]
    strength = [math.log(b * m * 8) for b, m in zip(_MOCK_BASE_STRENGTH, mult)]
    rows = []
    for i, a in enumerate(ids):
        for j, b in enumerate(ids):
            if i == j:
                continue
            base = _MOCK_K * (strength[i] - strength[j])
            pm = [
                1.0 / (1.0 + math.exp(-(base + _mock_offset(i, m) - _mock_offset(j, m))))
                for m in range(len(MOCK_MAP_POOL))
            ]
            w = [1.0 + 0.5 * math.sin(0.9 * (i + j) + 1.3 * m) + 0.2 * math.cos(i * j + m)
                 for m in range(len(MOCK_MAP_POOL))]
            share = [x / sum(w) for x in w]
            p_map = sum(s * p for s, p in zip(share, pm))
            for bo in (3, 5):
                scores = _series_scores(p_map, bo)
                played = _cap_scale(share, expected_maps(scores), 1.0)
                maps = [
                    {"map": mp, "p_played": round(pl_, 6), "p_a_map": round(p, 6)}
                    for mp, pl_, p in zip(MOCK_MAP_POOL, played, pm)
                ]
                p_a = sum(v for k, v in scores.items() if int(k[0]) > int(k[2]))
                rows.append(
                    {
                        "team_a": a,
                        "team_b": b,
                        "best_of": bo,
                        "p_a": p_a,
                        "p_2_0": scores.get("2-0"),
                        "p_2_1": scores.get("2-1"),
                        "p_1_2": scores.get("1-2"),
                        "p_0_2": scores.get("0-2"),
                        "score_json": json.dumps(scores),
                        "maps_json": json.dumps(maps),
                        "generated_at": generated_at,
                        "model_version": MOCK_MODEL_VERSION,
                    }
                )
    return pl.DataFrame(rows, schema=PAIRWISE_SCHEMA)


def mock_pairwise(snap_idx: int = -1) -> pl.DataFrame:
    """Mock pairwise table (same schema as ``pairwise_*.parquet``) for one mock snapshot."""
    return _mock_pairwise_frame(tuple(bracket_team_ids()), snap_idx % len(_MOCK_SNAPSHOTS))


def _mock_names() -> dict[int, str]:
    return {**MOCK_TEAM_NAMES, **_yaml_names(_read_yaml_cfg())}


def mock_bracket_history() -> pl.DataFrame:
    """Mock bracket snapshots (same schema as ``bracket_*.parquet``), computed with ``bracket_dp``
    over the mock pairwise table of each snapshot, so they are self-consistent."""
    ids = bracket_team_ids()
    names = _mock_names()
    cfg = bracket_config()
    short = lambda t: names.get(t, f"Time {t}")  # noqa: E731
    triggers = {
        1: f"after map 2 {short(ids[0])}-{short(ids[1])}",
        2: f"after map 1 {short(ids[4])}-{short(ids[5])}",
    }
    frames: list[pl.DataFrame] = []
    for k, (generated_at, trigger, _) in enumerate(_MOCK_SNAPSHOTS):
        index = _index_from_df(_mock_pairwise_frame(tuple(ids), k))
        probs = bracket_probs(ids, None, series_prob_fn(index), config=cfg)
        frames.append(
            pl.DataFrame(
                {
                    "team": ids,
                    "p_sf": probs["p_sf"].tolist(),
                    "p_final": probs["p_final"].tolist(),
                    "p_champion": probs["p_champion"].tolist(),
                    "p_third": probs["p_third"].tolist(),
                    "generated_at": [generated_at] * len(ids),
                    "model_version": [MOCK_MODEL_VERSION] * len(ids),
                    "trigger": [triggers.get(k, trigger)] * len(ids),
                },
                schema=BRACKET_SCHEMA,
            )
        )
    return pl.concat(frames).sort("generated_at", "team")


def mock_series() -> pl.DataFrame:
    """Mock quarterfinal series (Bo3) from the latest mock pairwise table."""
    index = _index_from_df(mock_pairwise(-1))
    generated_at = _MOCK_SNAPSHOTS[-1][0]
    rows = []
    for a, b in mock_quarterfinal_pairs_ids():
        r = index[(a, b, 3)]
        maps = {m["map"]: round(m["p_a_map"], 3) for m in r["maps"]}
        rows.append(
            {
                "match_id": None,
                "team_a": a,
                "team_b": b,
                "best_of": 3,
                "p_a": round(r["p_a"], 4),
                "maps_json": json.dumps(maps),
                "generated_at": generated_at,
                "model_version": MOCK_MODEL_VERSION,
            }
        )
    return pl.DataFrame(rows, schema=SERIES_SCHEMA)


def mock_quarterfinal_pairs_ids() -> list[tuple[int, int]]:
    ids = bracket_team_ids()
    return [(ids[0], ids[1]), (ids[2], ids[3]), (ids[4], ids[5]), (ids[6], ids[7])]


# ---------------------------------------------------------------------------
# Pairwise table (real files or mock) -> lookup index
# ---------------------------------------------------------------------------


def _scores_from_row(r: dict[str, Any], best_of: int) -> dict[str, float] | None:
    if best_of == 3 and all(r.get(k) is not None for k in ("p_2_0", "p_2_1", "p_1_2", "p_0_2")):
        return {"2-0": r["p_2_0"], "2-1": r["p_2_1"], "1-2": r["p_1_2"], "0-2": r["p_0_2"]}
    if r.get("score_json"):
        try:
            return {str(k): float(v) for k, v in json.loads(r["score_json"]).items()}
        except Exception:  # noqa: BLE001
            return None
    return None


def _index_from_df(df: pl.DataFrame) -> dict[tuple[int, int, int], dict[str, Any]]:
    """``(team_a, team_b, best_of) -> {"p_a", "scores", "maps"}`` (maps: list of dicts)."""
    out: dict[tuple[int, int, int], dict[str, Any]] = {}
    cols = set(df.columns)
    for r in df.iter_rows(named=True):
        maps: Any = []
        if "maps_json" in cols and r["maps_json"]:
            try:
                maps = json.loads(r["maps_json"])
            except Exception:  # noqa: BLE001
                maps = []
        if isinstance(maps, dict):  # legacy {map: p_a_map}
            maps = [{"map": k, "p_played": None, "p_a_map": v} for k, v in maps.items()]
        bo = int(r["best_of"])
        out[(int(r["team_a"]), int(r["team_b"]), bo)] = {
            "p_a": float(r["p_a"]),
            "scores": _scores_from_row(r, bo),
            "maps": maps,
        }
    return out


def series_prob_fn(index: dict) -> Callable[[int, int, int], float]:
    """``p_series(a, b, best_of)`` for ``bracket_probs``, backed by a pairwise index.

    Falls back to ``1 - p(b, a)``, then to the other best_of, then to 0.5.
    """

    def p_series(a: int, b: int, best_of: int) -> float:
        for bo in (best_of, 8 - best_of if best_of in (3, 5) else best_of):
            r = index.get((a, b, bo))
            if r is not None:
                return r["p_a"]
            r = index.get((b, a, bo))
            if r is not None:
                return 1.0 - r["p_a"]
        return 0.5

    return p_series


# ---------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------


def _bracket_files() -> list[Path]:
    return sorted(PREDICTIONS_DIR.glob("bracket_*.parquet"))


def _series_files() -> list[Path]:
    return sorted(PREDICTIONS_DIR.glob("series_*.parquet"))


def bracket_source() -> Source:
    """``"real"`` if any bracket snapshot exists, else ``"mock"``."""
    return "real" if _bracket_files() else "mock"


def series_source() -> Source:
    return "real" if _series_files() else "mock"


@st.cache_data(ttl=15, show_spinner=False)
def team_names() -> dict[int, str]:
    """team_id -> display name.

    Priority: processed/matches.parquet > names in config/bracket.yaml > mock names.
    """
    names: dict[int, str] = {**MOCK_TEAM_NAMES, **_yaml_names(_read_yaml_cfg())}
    matches_path = PROCESSED_DIR / "matches.parquet"
    if matches_path.exists():
        try:
            m = pl.read_parquet(matches_path, columns=["team1_id", "team1_name", "team2_id", "team2_name"])
            pairs = pl.concat(
                [
                    m.select(pl.col("team1_id").alias("id"), pl.col("team1_name").alias("name")),
                    m.select(pl.col("team2_id").alias("id"), pl.col("team2_name").alias("name")),
                ]
            ).unique("id")
            names.update({int(i): str(n) for i, n in zip(pairs["id"], pairs["name"])})
        except Exception:  # noqa: BLE001
            pass
    return names


def _display_name(team_id: int, names: dict[int, str]) -> str:
    return names.get(int(team_id), f"Time {team_id}")


def _with_names(df: pl.DataFrame, names: dict[int, str]) -> pl.DataFrame:
    return df.with_columns(
        pl.col("team")
        .map_elements(lambda t: _display_name(t, names), return_dtype=pl.Utf8)
        .alias("team_name")
    )


def _norm_ts(df: pl.DataFrame) -> pl.DataFrame:
    """Snapshots may store ``generated_at`` as ISO text (e.g. ``2026-12-07T19:29:42Z``); parse to UTC."""
    if "generated_at" in df.columns and df.schema["generated_at"] == pl.String:
        df = df.with_columns(
            pl.col("generated_at").str.replace(r"Z$", "+00:00")
            .str.to_datetime(time_zone="UTC", time_unit="us").alias("generated_at")
        )
    return df


@st.cache_data(ttl=15, show_spinner=False)
def bracket_history() -> pl.DataFrame:
    """All bracket snapshots concatenated (append-only history), sorted by generated_at.

    Columns: BRACKET_SCHEMA + ``team_name``.
    """
    if bracket_source() == "mock":
        df = mock_bracket_history()
    else:
        frames = [_norm_ts(pl.read_parquet(f)) for f in _bracket_files()]
        df = pl.concat(frames, how="diagonal_relaxed").select(list(BRACKET_SCHEMA)).cast(BRACKET_SCHEMA)
        df = df.sort("generated_at", "team")
    return _with_names(df, team_names())


def latest_bracket() -> pl.DataFrame:
    """Rows of the most recent snapshot (one row per team)."""
    hist = bracket_history()
    last = hist["generated_at"].max()
    return hist.filter(pl.col("generated_at") == last).sort("p_champion", descending=True)


def bracket_generated_at() -> datetime:
    return bracket_history()["generated_at"].max()


@st.cache_data(ttl=60, show_spinner=False)
def latest_series() -> pl.DataFrame:
    """Series predictions from the most recent ``series_*.parquet`` (or mock)."""
    if series_source() == "mock":
        return mock_series()
    df = _norm_ts(pl.read_parquet(_series_files()[-1]))
    return df.select(list(SERIES_SCHEMA)).cast(SERIES_SCHEMA)


def quarterfinal_pairs() -> tuple[list[tuple[str, str]], str]:
    """QF matchups as display-name pairs, plus a note on where they came from.

    Reads ``config/bracket.yaml`` (key ``quarterfinals``: list of 2-item lists holding HLTV
    team ids or team names). Falls back to the placeholder order of the latest snapshot.
    """
    names = team_names()
    hist = latest_bracket()
    if BRACKET_CONFIG.exists():
        try:
            import yaml

            cfg = yaml.safe_load(BRACKET_CONFIG.read_text(encoding="utf-8")) or {}
            pairs = []
            if "stages" in cfg:  # canonical format (CONTRACTS.md, written by cs2pred.hltv)
                for m in cfg["stages"]["quarterfinals"]["matches"]:
                    a, b = (
                        _name_of(t.get("id", t.get("name")), names) if t.get("id") in names
                        else str(t.get("name", t.get("id")))
                        for t in (m["team1"], m["team2"])
                    )
                    pairs.append((a, b))
            else:  # legacy simple format: quarterfinals: [[a, b], ...]
                for pair in cfg["quarterfinals"]:
                    a, b = (_name_of(x, names) for x in pair)
                    pairs.append((a, b))
            if len(pairs) == 4:
                return pairs, "config/bracket.yaml"
        except Exception:  # noqa: BLE001 - malformed config should not break the hub
            pass
    ordered = hist.sort("team_name")["team_name"].to_list()
    pairs = [(ordered[i], ordered[i + 1]) for i in range(0, len(ordered) - 1, 2)]
    return pairs, "ordem padrão (config/bracket.yaml ausente ou inválido)"


def _name_of(x: object, names: dict[int, str]) -> str:
    if isinstance(x, int):
        return _display_name(x, names)
    return str(x)


def _pairwise_files() -> list[Path]:
    return sorted(PREDICTIONS_DIR.glob("pairwise_*.parquet"))


def pairwise_source() -> Source:
    """``"real"`` if any ``pairwise_*.parquet`` exists, else ``"mock"``."""
    return "real" if _pairwise_files() else "mock"


def _file_ts(path: Path) -> datetime | None:
    m = re.search(r"(\d{8}T\d{6})", path.stem)
    if not m:
        return None
    return datetime.strptime(m.group(1), "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)


def pairwise_snapshot_times() -> list[datetime]:
    if pairwise_source() == "mock":
        return [s[0] for s in _MOCK_SNAPSHOTS]
    return [t for t in (_file_ts(f) for f in _pairwise_files()) if t is not None]


def _nearest(times: list[datetime], ts: datetime | None) -> int:
    if ts is None or not times:
        return len(times) - 1
    return min(range(len(times)), key=lambda i: abs((times[i] - ts).total_seconds()))


@lru_cache(maxsize=16)
def _read_pairwise_file(path: str, mtime_ns: int) -> pl.DataFrame:
    df = _norm_ts(pl.read_parquet(path))
    for col, dtype in PAIRWISE_SCHEMA.items():
        if col not in df.columns:
            df = df.with_columns(pl.lit(None, dtype=dtype).alias(col))
    return df.select(list(PAIRWISE_SCHEMA)).cast(PAIRWISE_SCHEMA)


def pairwise_at(ts: datetime | None = None) -> pl.DataFrame:
    """Pairwise table of the snapshot closest in time to ``ts`` (latest when ``None``)."""
    if pairwise_source() == "mock":
        return mock_pairwise(_nearest(pairwise_snapshot_times(), ts))
    files = [f for f in _pairwise_files() if _file_ts(f) is not None]
    f = files[_nearest([_file_ts(x) for x in files], ts)]  # type: ignore[misc]
    return _read_pairwise_file(str(f), f.stat().st_mtime_ns)


def latest_pairwise() -> pl.DataFrame:
    return pairwise_at(None)


def pairwise_index(ts: datetime | None = None) -> dict[tuple[int, int, int], dict[str, Any]]:
    """Cached dict lookup ``(team_a, team_b, best_of) -> {"p_a", "scores", "maps"}``."""
    df = pairwise_at(ts)
    key = (
        pairwise_source(),
        str(PREDICTIONS_DIR),
        tuple(bracket_team_ids()) if pairwise_source() == "mock" else (),
        df["generated_at"][0] if df.height else None,
        df.height,
        float(df["p_a"].sum()) if df.height else 0.0,
    )
    if key not in _INDEX_CACHE:
        _INDEX_CACHE[key] = _index_from_df(df)
        if len(_INDEX_CACHE) > 32:
            _INDEX_CACHE.pop(next(iter(_INDEX_CACHE)))
    return _INDEX_CACHE[key]


_INDEX_CACHE: dict[tuple, dict] = {}


def snapshot_options() -> list[tuple[datetime, str]]:
    """``[(generated_at, trigger)]`` of every bracket snapshot, oldest first."""
    hist = bracket_history()
    snaps = hist.select("generated_at", "trigger").unique("generated_at").sort("generated_at")
    return [(ts, str(tr)) for ts, tr in snaps.iter_rows()]


def bracket_at(ts: datetime | None = None) -> pl.DataFrame:
    """Rows of the snapshot with ``generated_at == ts`` (latest when ``None``), by P(title)."""
    hist = bracket_history()
    ts = hist["generated_at"].max() if ts is None else ts
    return hist.filter(pl.col("generated_at") == ts).sort("p_champion", descending=True)


def format_utc(ts: datetime | None) -> str:
    """Human-readable UTC timestamp for the UI."""
    if ts is None:
        return "-"
    return ts.strftime("%Y-%m-%d %H:%M UTC")
