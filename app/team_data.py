"""Team-level data for the Times and Confronto pages.

Reads ``data/processed`` (``matches``, ``maps``, ``player_map_stats``, ``vetoes``; see CONTRACTS.md)
and the playoff bracket in ``config/bracket.yaml``. Loaders return empty frames with the expected
columns when a file is missing, so the pages can show a friendly message instead of crashing.

Pure helpers take frames as arguments (easy to test). Loader caches key on the file path and
its mtime, so changing ``PROCESSED_DIR`` (tests do this) is picked up without clearing caches.

Veto tendencies are a heuristic (recency-weighted ban/pick rates from ``vetoes``). The veto model
(``cs2pred.model.veto``) is not available yet, so nothing here imports it.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import polars as pl
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
BRACKET_CONFIG = REPO_ROOT / "config" / "bracket.yaml"

MAJOR_EVENT_IDS = (8302, 9303, 9304)  # PGL Major Singapore 2026 (stages 1-3)
RECENT_DAYS = 92  # "últimos 3 meses" window for the record and the map pool
RECENT_MAPS = 15  # maps for the lineup and team-level rating / KAST / ADR
RECENT_SERIES = 10  # series for the form timeline and the form score
RARE_MAP_MAX = 2  # maps played in the window at or below this count as "pouco jogados"
VETO_HALF_LIFE_DAYS = 60.0  # recency weight of veto history: halves every 60 days
SIDE_ROUND_COLS = ("team1_ct_rounds", "team1_t_rounds", "team2_ct_rounds", "team2_t_rounds")

_TS = pl.Datetime("us", "UTC")
MATCH_SCHEMA: dict[str, pl.DataType] = {
    "match_id": pl.Int64, "date": _TS, "event_id": pl.Int64, "event_name": pl.Utf8,
    "stage": pl.Utf8, "team1_id": pl.Int64, "team2_id": pl.Int64, "team1_name": pl.Utf8,
    "team2_name": pl.Utf8, "best_of": pl.Int8, "team1_maps_won": pl.Int8,
    "team2_maps_won": pl.Int8, "winner_id": pl.Int64,
}
MAP_SCHEMA: dict[str, pl.DataType] = {
    "map_id": pl.Int64, "match_id": pl.Int64, "map_number": pl.Int8, "map_name": pl.Utf8,
    "team1_id": pl.Int64, "team2_id": pl.Int64, "team1_score": pl.Int16,
    "team2_score": pl.Int16, "team1_start_side": pl.Utf8, "winner_id": pl.Int64, "date": _TS,
}
PLAYER_SCHEMA: dict[str, pl.DataType] = {
    "map_id": pl.Int64, "player_id": pl.Int64, "player_name": pl.Utf8, "team_id": pl.Int64,
    "kills": pl.Int16, "deaths": pl.Int16, "adr": pl.Float32, "kast": pl.Float32,
    "rating": pl.Float32,
}
VETO_SCHEMA: dict[str, pl.DataType] = {
    "match_id": pl.Int64, "step": pl.Int8, "team_id": pl.Int64, "action": pl.Utf8,
    "map_name": pl.Utf8,
}
SERIES_SCHEMA: dict[str, pl.DataType] = {
    "match_id": pl.Int64, "date": _TS, "event_id": pl.Int64, "event_name": pl.Utf8,
    "stage": pl.Utf8, "best_of": pl.Int8, "opponent_id": pl.Int64, "opponent_name": pl.Utf8,
    "team_maps": pl.Int8, "opp_maps": pl.Int8, "won": pl.Boolean,
}

PROCESSED_TABLES = ("matches", "maps", "player_map_stats", "vetoes")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def pretty_map(name: str) -> str:
    return name.capitalize()


# ---------------------------------------------------------------------------
# Loaders (cached on path + mtime)
# ---------------------------------------------------------------------------


def data_available() -> bool:
    """True when every processed table the team pages need exists."""
    return all((PROCESSED_DIR / f"{t}.parquet").is_file() for t in PROCESSED_TABLES)


@st.cache_data(ttl=300, show_spinner=False)
def _read_parquet(path: str, mtime_ns: int) -> pl.DataFrame:  # noqa: ARG001 - mtime is the cache key
    return pl.read_parquet(path)


def _load(name: str, schema: dict[str, pl.DataType]) -> pl.DataFrame:
    path = PROCESSED_DIR / f"{name}.parquet"
    if not path.is_file():
        return pl.DataFrame(schema=schema)
    df = _read_parquet(str(path), path.stat().st_mtime_ns)
    if any(c not in df.columns for c in schema):
        return pl.DataFrame(schema=schema)
    return df


def load_matches() -> pl.DataFrame:
    return _load("matches", MATCH_SCHEMA)


def load_maps() -> pl.DataFrame:
    return _load("maps", MAP_SCHEMA)


def load_player_stats() -> pl.DataFrame:
    return _load("player_map_stats", PLAYER_SCHEMA)


def load_vetoes() -> pl.DataFrame:
    return _load("vetoes", VETO_SCHEMA)


def playoff_teams() -> list[tuple[int, str]]:
    """(team_id, name) of the playoff teams in bracket order, from config/bracket.yaml."""
    try:
        import yaml

        cfg = yaml.safe_load(BRACKET_CONFIG.read_text(encoding="utf-8")) or {}
        out: list[tuple[int, str]] = []
        for m in cfg["stages"]["quarterfinals"]["matches"]:
            for side in ("team1", "team2"):
                t = m[side]
                pair = (int(t["id"]), str(t["name"]))
                if pair[0] not in [p[0] for p in out]:
                    out.append(pair)
        return out
    except Exception:  # noqa: BLE001 - a malformed bracket file must not break the pages
        return []


def team_names(matches: pl.DataFrame) -> dict[int, str]:
    """team_id -> latest display name seen in ``matches``."""
    if matches.is_empty():
        return {}
    a = matches.select(pl.col("team1_id").alias("id"), pl.col("team1_name").alias("name"), "date")
    b = matches.select(pl.col("team2_id").alias("id"), pl.col("team2_name").alias("name"), "date")
    latest = pl.concat([a, b]).sort("date").unique(subset=["id"], keep="last")
    return dict(zip(latest["id"].to_list(), latest["name"].to_list()))


def team_ids(matches: pl.DataFrame) -> list[int]:
    if matches.is_empty():
        return []
    ids = pl.concat([matches["team1_id"], matches["team2_id"]]).drop_nulls().unique()
    return sorted(int(t) for t in ids.to_list())


def map_names(maps: pl.DataFrame) -> list[str]:
    """Map pool observed in the data (sorted)."""
    if maps.is_empty():
        return []
    return sorted(maps["map_name"].drop_nulls().unique().to_list())


# ---------------------------------------------------------------------------
# Series and record
# ---------------------------------------------------------------------------


def team_series(matches: pl.DataFrame, team_id: int) -> pl.DataFrame:
    """Played series of one team, from the team's point of view, oldest first."""
    played = matches.filter(pl.col("winner_id").is_not_null())
    base = ["match_id", "date", "event_id", "event_name", "stage", "best_of"]
    as_team1 = played.filter(pl.col("team1_id") == team_id).select(
        *base,
        pl.col("team2_id").alias("opponent_id"),
        pl.col("team2_name").alias("opponent_name"),
        pl.col("team1_maps_won").alias("team_maps"),
        pl.col("team2_maps_won").alias("opp_maps"),
        (pl.col("winner_id") == team_id).alias("won"),
    )
    as_team2 = played.filter(pl.col("team2_id") == team_id).select(
        *base,
        pl.col("team1_id").alias("opponent_id"),
        pl.col("team1_name").alias("opponent_name"),
        pl.col("team2_maps_won").alias("team_maps"),
        pl.col("team1_maps_won").alias("opp_maps"),
        (pl.col("winner_id") == team_id).alias("won"),
    )
    return pl.concat([as_team1, as_team2]).sort("date")


def record(series: pl.DataFrame, since: datetime | None = None) -> dict[str, int]:
    s = series if since is None else series.filter(pl.col("date") >= since)
    n_won = int(s["won"].sum() or 0)
    return {
        "series_w": n_won,
        "series_l": s.height - n_won,
        "maps_w": int(s["team_maps"].sum() or 0),
        "maps_l": int(s["opp_maps"].sum() or 0),
    }


def campaign(series: pl.DataFrame) -> pl.DataFrame:
    """Series played at the Major (event ids in ``MAJOR_EVENT_IDS``)."""
    return series.filter(pl.col("event_id").is_in(list(MAJOR_EVENT_IDS)))


def form_results(series: pl.DataFrame, n: int = RECENT_SERIES) -> list[bool]:
    """Results (True = win) of the last ``n`` series, oldest first."""
    return series.tail(n)["won"].to_list()


def form_score(series: pl.DataFrame, n: int = RECENT_SERIES) -> float | None:
    res = form_results(series, n)
    return sum(res) / len(res) if res else None


def head_to_head(series: pl.DataFrame, opponent_id: int) -> pl.DataFrame:
    """Series of ``series``'s team against ``opponent_id``, most recent first."""
    return series.filter(pl.col("opponent_id") == opponent_id).sort("date", descending=True)


def series_map_text(maps: pl.DataFrame, team_id: int) -> dict[int, str]:
    """match_id -> "Mirage 13-7, Nuke 9-13" from the team's point of view."""
    tm = team_maps(maps, team_id).sort("date")
    out: dict[int, list[str]] = defaultdict(list)
    for mid, name, ts, os_ in tm.select("match_id", "map_name", "team_score", "opp_score").rows():
        out[mid].append(f"{pretty_map(name)} {ts}-{os_}")
    return {mid: ", ".join(v) for mid, v in out.items()}


# ---------------------------------------------------------------------------
# Maps
# ---------------------------------------------------------------------------


def team_maps(maps: pl.DataFrame, team_id: int) -> pl.DataFrame:
    """One row per map the team played, from the team's point of view.

    CT/T round columns (if present): ``team1_ct_rounds`` is read as rounds won by team1 while on
    CT. A team's rounds *played* on CT are therefore its own CT wins plus the opponent's T wins
    (rounds it lost while on CT), and symmetrically for T. Null when the columns are missing.
    """
    is1 = pl.col("team1_id") == team_id
    tm = maps.filter(is1 | (pl.col("team2_id") == team_id))
    has_sides = all(c in maps.columns for c in SIDE_ROUND_COLS)

    def pick(a: str, b: str) -> pl.Expr:  # value on the team's side
        return pl.when(is1).then(pl.col(a)).otherwise(pl.col(b))

    if has_sides:
        ct_won = pick("team1_ct_rounds", "team2_ct_rounds")
        t_won = pick("team1_t_rounds", "team2_t_rounds")
        opp_ct_won = pick("team2_ct_rounds", "team1_ct_rounds")
        opp_t_won = pick("team2_t_rounds", "team1_t_rounds")
        side_exprs = [
            ct_won.alias("ct_won"),
            (ct_won + opp_t_won).alias("ct_played"),
            t_won.alias("t_won"),
            (t_won + opp_ct_won).alias("t_played"),
        ]
    else:
        side_exprs = [pl.lit(None, dtype=pl.Int64).alias(c) for c in
                      ("ct_won", "ct_played", "t_won", "t_played")]

    return tm.select(
        "map_id", "match_id", "date", "map_name",
        pick("team1_score", "team2_score").alias("team_score"),
        pick("team2_score", "team1_score").alias("opp_score"),
        (pl.col("winner_id") == team_id).alias("won"),
        *side_exprs,
    )


def map_pool(maps: pl.DataFrame, team_id: int, pool: list[str],
             since: datetime | None = None) -> pl.DataFrame:
    """Per map of ``pool``: played, wins, win rate, CT/T round win rates (null if unknown).

    ``rare`` flags maps played at most ``RARE_MAP_MAX`` times in the window.
    """
    tm = team_maps(maps, team_id)
    if since is not None:
        tm = tm.filter(pl.col("date") >= since)
    agg = tm.group_by("map_name").agg(
        pl.len().alias("played"),
        pl.col("won").sum().alias("wins"),
        pl.col("ct_won").sum(), pl.col("ct_played").sum(),
        pl.col("t_won").sum(), pl.col("t_played").sum(),
    )
    out = pl.DataFrame({"map_name": pool, "_ord": list(range(len(pool)))}).join(
        agg, on="map_name", how="left"
    ).sort("_ord").drop("_ord")
    out = out.with_columns(
        pl.col("played").fill_null(0).cast(pl.Int64),
        pl.col("wins").fill_null(0).cast(pl.Int64),
    )
    out = out.with_columns(
        pl.when(pl.col("played") > 0).then(pl.col("wins") / pl.col("played")).alias("win_rate"),
        pl.when(pl.col("ct_played") > 0).then(pl.col("ct_won") / pl.col("ct_played")).alias("ct_win_rate"),
        pl.when(pl.col("t_played") > 0).then(pl.col("t_won") / pl.col("t_played")).alias("t_win_rate"),
        (pl.col("played") <= RARE_MAP_MAX).alias("rare"),
        pl.col("map_name").map_elements(pretty_map, return_dtype=pl.Utf8).alias("mapa"),
    )
    return out.select("map_name", "mapa", "played", "wins", "win_rate", "ct_win_rate",
                      "t_win_rate", "rare")


def map_win_rate(maps: pl.DataFrame, team_id: int, since: datetime | None = None) -> float | None:
    tm = team_maps(maps, team_id)
    if since is not None:
        tm = tm.filter(pl.col("date") >= since)
    return float(tm["won"].mean()) if tm.height else None


# ---------------------------------------------------------------------------
# Players
# ---------------------------------------------------------------------------


def recent_map_ids(maps: pl.DataFrame, team_id: int, n: int = RECENT_MAPS) -> list[int]:
    tm = team_maps(maps, team_id).sort("date", descending=True).head(n)
    return tm["map_id"].to_list()


def player_rows(maps: pl.DataFrame, player_stats: pl.DataFrame, team_id: int,
                n: int = RECENT_MAPS) -> pl.DataFrame:
    """Player-map rows of the team's last ``n`` maps, oldest first, with the map date."""
    ids = recent_map_ids(maps, team_id, n)
    return (
        player_stats.filter((pl.col("team_id") == team_id) & pl.col("map_id").is_in(ids))
        .join(maps.select("map_id", "date"), on="map_id", how="left")
        .sort("date")
    )


def lineup_table(maps: pl.DataFrame, player_stats: pl.DataFrame, team_id: int,
                 n: int = RECENT_MAPS) -> pl.DataFrame:
    """Players of the team's most recent map, with stats over its last ``n`` maps."""
    last = player_rows(maps, player_stats, team_id, n=1)
    if last.is_empty():
        return pl.DataFrame()
    lineup_ids = set(last["player_id"].to_list())
    rows = player_rows(maps, player_stats, team_id, n=n).filter(pl.col("player_id").is_in(list(lineup_ids)))
    agg = rows.group_by("player_id", "player_name").agg(
        pl.len().alias("maps"),
        pl.col("rating").mean().alias("rating"),
        pl.col("kast").mean().alias("kast"),
        pl.col("adr").mean().alias("adr"),
        pl.col("kills").sum().alias("kills"),
        pl.col("deaths").sum().alias("deaths"),
    )
    return agg.with_columns(
        pl.when(pl.col("deaths") > 0).then(pl.col("kills") / pl.col("deaths")).alias("kd"),
    ).sort("rating", descending=True)


def player_rating_history(maps: pl.DataFrame, player_stats: pl.DataFrame, team_id: int,
                          player_ids: list[int], n: int = RECENT_MAPS) -> pl.DataFrame:
    rows = player_rows(maps, player_stats, team_id, n=n)
    return rows.filter(pl.col("player_id").is_in(player_ids)).select(
        "player_name", "date", "map_id", "rating").sort("date")


def team_recent_stats(maps: pl.DataFrame, player_stats: pl.DataFrame, team_id: int,
                      n: int = RECENT_MAPS) -> dict[str, float | None]:
    """Mean Rating 3.0, KAST and ADR over the team's last ``n`` maps (all players)."""
    rows = player_rows(maps, player_stats, team_id, n=n)
    if rows.is_empty():
        return {"rating": None, "kast": None, "adr": None}

    def mean(c: str) -> float | None:
        v = rows[c].mean()
        return float(v) if v is not None else None

    return {"rating": mean("rating"), "kast": mean("kast"), "adr": mean("adr")}


# ---------------------------------------------------------------------------
# Veto tendencies (heuristic)
# ---------------------------------------------------------------------------


def _decay(date: datetime, asof: datetime, half_life: float) -> float:
    age_days = max((asof - date).total_seconds() / 86400.0, 0.0)
    return 0.5 ** (age_days / half_life)


def veto_profile(vetoes: pl.DataFrame, matches: pl.DataFrame, team_id: int, asof: datetime,
                 pool: list[str], half_life: float = VETO_HALF_LIFE_DAYS) -> dict[str, Any]:
    """Recency-weighted per-map rates for one team.

    ``ban`` / ``pick``: share of the team's series (weighted) in which the team banned / picked
    the map. ``first_ban``: share of series (weighted) whose first ban by the team was the map.
    """
    tm = matches.filter((pl.col("team1_id") == team_id) | (pl.col("team2_id") == team_id))
    with_vetoes = set(vetoes["match_id"].unique().to_list()) if not vetoes.is_empty() else set()
    weights: dict[int, float] = {}
    for mid, date in tm.select("match_id", "date").rows():
        if mid in with_vetoes and date is not None:
            weights[mid] = _decay(date, asof, half_life)

    empty: dict[str, Any] = {
        "n_series": 0, "ban": {m: 0.0 for m in pool}, "pick": {m: 0.0 for m in pool},
        "first_ban": {m: 0.0 for m in pool}, "total_weight": 0.0, "first_ban_weight": 0.0,
    }
    if not weights:
        return empty

    total = sum(weights.values())
    steps = (
        vetoes.filter((pl.col("team_id") == team_id) & pl.col("action").is_in(["ban", "pick"]))
        .sort(["match_id", "step"])
        .select("match_id", "action", "map_name")
        .rows()
    )
    ban_w: dict[str, float] = defaultdict(float)
    pick_w: dict[str, float] = defaultdict(float)
    first_w: dict[str, float] = defaultdict(float)
    seen: set[tuple[int, str, str]] = set()
    first_seen: set[int] = set()
    for mid, action, mapn in steps:
        w = weights.get(mid)
        if w is None:
            continue
        if (mid, action, mapn) not in seen:
            seen.add((mid, action, mapn))
            (ban_w if action == "ban" else pick_w)[mapn] += w
        if action == "ban" and mid not in first_seen:
            first_seen.add(mid)
            first_w[mapn] += w
    first_total = sum(weights[mid] for mid in first_seen)

    def rate(d: dict[str, float], denom: float) -> dict[str, float]:
        return {m: (d.get(m, 0.0) / denom if denom > 0 else 0.0) for m in pool}

    return {
        "n_series": len(weights),
        "ban": rate(ban_w, total),
        "pick": rate(pick_w, total),
        "first_ban": rate(first_w, first_total),
        "total_weight": total,
        "first_ban_weight": first_total,
    }


def veto_summary(profile: dict[str, Any], min_share: float = 0.0) -> str | None:
    """"Costuma banir Nuke primeiro (62%)" from the first-ban rates; None without history."""
    fb = profile.get("first_ban", {})
    if not fb or profile.get("first_ban_weight", 0) <= 0:
        return None
    best, rate = max(fb.items(), key=lambda kv: kv[1])
    if rate <= min_share:
        return None
    return f"Costuma banir {pretty_map(best)} primeiro ({rate:.0%})"


def likely_maps(profile_a: dict[str, Any], profile_b: dict[str, Any], pool: list[str],
                k: int = 3) -> list[tuple[str, float]]:
    """Heuristic for Bo3 maps: score = P(neither team bans it), assuming independence.

    Not the veto model: it only says which maps the two histories leave open.
    """
    score = {
        m: (1 - profile_a["ban"].get(m, 0.0)) * (1 - profile_b["ban"].get(m, 0.0))
        for m in pool
    }
    return sorted(score.items(), key=lambda kv: -kv[1])[:k]


# ---------------------------------------------------------------------------
# Team profile (radar)
# ---------------------------------------------------------------------------

RADAR_AXES = {
    "rating": "Rating 3.0",
    "kast": "KAST",
    "adr": "ADR",
    "map_win_rate": "Vitória em mapas (3 meses)",
    "form": "Forma (10 séries)",
}


def team_profile(matches: pl.DataFrame, maps: pl.DataFrame, player_stats: pl.DataFrame,
                 team_id: int, asof: datetime) -> dict[str, float | None]:
    series = team_series(matches, team_id)
    since = window_start(asof)
    stats = team_recent_stats(maps, player_stats, team_id)
    return {
        **stats,
        "map_win_rate": map_win_rate(maps, team_id, since),
        "form": form_score(series),
    }


def normalize_profiles(profiles: dict[int, dict[str, float | None]]) -> dict[int, dict[str, float]]:
    """Min-max each radar axis across the given teams (0..1). Missing values become 0."""
    out: dict[int, dict[str, float]] = {t: {} for t in profiles}
    for axis in RADAR_AXES:
        vals = [p[axis] for p in profiles.values() if p.get(axis) is not None]
        lo, hi = (min(vals), max(vals)) if vals else (0.0, 0.0)
        for t, p in profiles.items():
            v = p.get(axis)
            if v is None:
                out[t][axis] = 0.0
            elif hi - lo < 1e-9:
                out[t][axis] = 0.5
            else:
                out[t][axis] = (v - lo) / (hi - lo)
    return out


def window_start(asof: datetime) -> datetime:
    """Start of the "últimos 3 meses" window ending at ``asof``."""
    return asof - timedelta(days=RECENT_DAYS)
