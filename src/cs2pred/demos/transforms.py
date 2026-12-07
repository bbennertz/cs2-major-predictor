"""Pure polars transforms: awpy tables -> demo_rounds / demo_player_stats rows.

Inputs are plain polars frames, so everything here is unit-testable without a demo.

Derivation (see CONTRACTS.md, demo_rounds.parquet):
- rounds        <- ``Demo.rounds`` (round_num, start_tick, freeze_end_tick, winner_side), knife rounds dropped.
- money_start   <- sum over a team's players of ``money`` in ``Demo.snapshots`` at ``start_tick`` (before buying).
- money_freeze  <- same sum at ``freeze_end_tick`` (after buying); spend = money_start - money_freeze (>= 0).
- equip_value / buy_type_awpy <- ``Demo.round_economy`` (equipment_value at freeze end, awpy buy_type),
  falling back to the snapshot sum of ``equipment_value`` at freeze end when the row is missing.
- team_name     <- ``Demo.players.team_clan_name`` joined by steamid (sides swap at halftime, names do not).
"""

from __future__ import annotations

import polars as pl

ROUND_COLS = [
    "match_id", "map_name", "round_num", "team_name", "side",
    "money_start", "spend", "equip_value", "buy_type_awpy", "won",
]
STAT_COLS = ["match_id", "map_name", "steamid", "player_name", "team_name", "kills", "deaths", "adr", "kast"]


def norm_side(expr: pl.Expr) -> pl.Expr:
    """Map awpy side values (str 'ct'/'t'/'CT'/'T' or team_num 2/3) to 'ct'/'t' (null otherwise)."""
    s = expr.cast(pl.String).str.to_lowercase()
    return (
        pl.when(s.is_in(["ct", "3", "counterterrorist", "counter-terrorist"])).then(pl.lit("ct"))
        .when(s.is_in(["t", "2", "terrorist"])).then(pl.lit("t"))
        .otherwise(pl.lit(None, dtype=pl.String))
    )


def valid_rounds(rounds: pl.DataFrame) -> pl.DataFrame:
    """Drop knife/warmup rounds and rounds without a decided winner side."""
    df = rounds
    if "is_knife_round" in df.columns:
        df = df.filter(~pl.col("is_knife_round").fill_null(False))
    df = df.with_columns(norm_side(pl.col("winner_side")).alias("winner_side"))
    df = df.filter(pl.col("winner_side").is_not_null() & (pl.col("round_num") >= 1))
    return df.sort("round_num").unique("round_num", keep="first", maintain_order=True)


def team_sums(snap: pl.DataFrame, tick_map: pl.DataFrame, players: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    """Sum per-player ``cols`` over each (round_num, team) at the tick in ``tick_map`` (round_num, tick).

    snap: snapshots rows (tick, steamid, side, <cols>); players: (steamid, team_clan_name).
    Returns (round_num, side, team_name, <cols>, n).
    """
    teams = players.select("steamid", pl.col("team_clan_name").alias("team_name")).unique("steamid")
    df = (
        snap.join(tick_map, on="tick", how="inner")
        .join(teams, on="steamid", how="left")
        .with_columns(norm_side(pl.col("side")).alias("side"))
        .filter(pl.col("side").is_not_null() & pl.col("team_name").is_not_null())
    )
    aggs = [pl.col(c).fill_null(0).sum().alias(c) for c in cols] + [pl.len().alias("n")]
    return df.group_by("round_num", "side", "team_name").agg(aggs)


def build_demo_rounds(
    rounds: pl.DataFrame,
    economy: pl.DataFrame,
    snap_start: pl.DataFrame,
    snap_freeze: pl.DataFrame,
    players: pl.DataFrame,
    match_id: int,
    map_name: str,
) -> pl.DataFrame:
    """One row per (round, team) matching CONTRACTS.md demo_rounds.parquet."""
    r = valid_rounds(rounds)
    start_map = r.select("round_num", pl.col("start_tick").alias("tick"))
    freeze_map = r.select("round_num", pl.col("freeze_end_tick").alias("tick"))
    m0 = team_sums(snap_start, start_map, players, ["money"]).rename({"money": "money_start"})
    m1 = team_sums(snap_freeze, freeze_map, players, ["money", "equipment_value"]).rename(
        {"money": "money_freeze", "equipment_value": "equip_snap"}
    )
    eco = economy.select(
        "round_num",
        norm_side(pl.col("side")).alias("side"),
        pl.col("equipment_value").alias("equip_eco"),
        pl.col("buy_type").alias("buy_type_awpy"),
    )
    df = (
        m0.select("round_num", "side", "team_name", "money_start")
        .join(m1.select("round_num", "side", "team_name", "money_freeze", "equip_snap"),
              on=["round_num", "side", "team_name"], how="left")
        .join(eco, on=["round_num", "side"], how="left")
        .join(r.select("round_num", "winner_side"), on="round_num", how="inner")
    )
    df = df.with_columns(
        pl.col("equip_eco").fill_null(pl.col("equip_snap")).alias("equip_value"),
        (pl.col("money_start") - pl.col("money_freeze")).clip(lower_bound=0).alias("spend"),
        (pl.col("side") == pl.col("winner_side")).alias("won"),
        pl.lit(match_id, dtype=pl.Int64).alias("match_id"),
        pl.lit(map_name).alias("map_name"),
        pl.col("buy_type_awpy").fill_null("unknown"),
    )
    df = df.with_columns(
        pl.col("round_num").cast(pl.Int16),
        pl.col("money_start").fill_null(0).cast(pl.Int32),
        pl.col("spend").fill_null(0).cast(pl.Int32),
        pl.col("equip_value").fill_null(0).cast(pl.Int32),
    )
    return df.select(ROUND_COLS).sort("round_num", "side")


def build_player_stats(stats: pl.DataFrame, players: pl.DataFrame, match_id: int, map_name: str) -> pl.DataFrame:
    """Per-player row; KAST normalised to a 0-1 fraction; tolerant to awpy column naming."""
    cols = stats.columns
    pname = "name" if "name" in cols else ("player_name" if "player_name" in cols else None)
    df = stats
    if "team_clan_name" in df.columns:
        df = df.rename({"team_clan_name": "team_name"})
    elif "team_name" not in df.columns:
        df = df.join(
            players.select("steamid", pl.col("team_clan_name").alias("team_name")).unique("steamid"),
            on="steamid", how="left",
        )
    if pname is None:
        df = df.join(players.select("steamid", pl.col("name").alias("player_name")).unique("steamid"),
                     on="steamid", how="left")
    elif pname == "name":
        df = df.rename({"name": "player_name"})
    df = df.with_columns(
        pl.lit(match_id, dtype=pl.Int64).alias("match_id"),
        pl.lit(map_name).alias("map_name"),
        pl.col("kills").cast(pl.Int16), pl.col("deaths").cast(pl.Int16),
        pl.col("adr").cast(pl.Float32), pl.col("kast").cast(pl.Float64).alias("kast"),
    )
    if df["kast"].drop_nulls().len() and df["kast"].max() > 1.5:
        df = df.with_columns((pl.col("kast") / 100.0))
    df = df.with_columns(pl.col("kast").cast(pl.Float32))
    return df.select(STAT_COLS).filter(pl.col("steamid") != 0)


def validate_rounds(df: pl.DataFrame, score_sum: int | None = None) -> list[str]:
    """Return a list of problems (empty = ok)."""
    problems: list[str] = []
    n_rounds = df["round_num"].n_unique() if df.height else 0
    if score_sum is not None and n_rounds != score_sum:
        problems.append(f"round count {n_rounds} != map score sum {score_sum}")
    per = df.group_by("round_num").agg(pl.col("won").sum().alias("w"), pl.len().alias("n"))
    bad = per.filter((pl.col("w") != 1) | (pl.col("n") != 2))
    if bad.height:
        problems.append(f"{bad.height} rounds without exactly 2 teams / 1 winner")
    return problems
