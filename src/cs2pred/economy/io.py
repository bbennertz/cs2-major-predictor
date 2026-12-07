"""Loaders that turn the different sources into the long team-round table used by the economy module.

Long table columns:
    map_uid, match_id, round_num, team, side ('ct'|'t'), won (bool), equip_value, money_left, money_start, spend
(money_* / spend may be NaN: HLTV pages only carry equipment value.)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .transitions import DEFAULT_RULES, RoundRules

HF_REPO = "sneakyzero/cs2-pro-round-economy"
HF_FILES = ["README.md", "DATA_DICTIONARY.md", "data/full_team_round_economy.parquet",
            "data/full_rounds.parquet", "data/full_maps.parquet"]


def download_hf(local_dir="data/raw/hf/sneakyzero") -> Path:
    """Download the dev-testbed dataset (public, cc-by-4.0) with huggingface_hub."""
    from huggingface_hub import snapshot_download

    p = snapshot_download(repo_id=HF_REPO, repo_type="dataset", local_dir=str(local_dir),
                          allow_patterns=HF_FILES)
    return Path(p)


def load_hf_team_rounds(root="data/raw/hf/sneakyzero", rules: RoundRules = DEFAULT_RULES,
                        eligible_only: bool = True) -> pd.DataFrame:
    """Long team-round table from the sneakyzero dataset.

    equip_value = team_current_equip_value (freeze end, i.e. AFTER buying - the analogue of HLTV's value);
    money_left = team_balance (after buying); spend = team_spend; money_start = money_left + spend.
    won = (side == rounds.winner_side). Team key = roster_uid (stable within a map).
    """
    root = Path(root)
    t = pd.read_parquet(root / "data/full_team_round_economy.parquet",
                        columns=["map_uid", "match_id", "round_num", "side", "roster_uid", "player_count",
                                 "team_balance", "team_spend", "team_current_equip_value"])
    r = pd.read_parquet(root / "data/full_rounds.parquet", columns=["map_uid", "round_num", "winner_side"])
    m = pd.read_parquet(root / "data/full_maps.parquet",
                        columns=["map_uid", "analysis_eligible_v1", "match_date", "event", "map_name"])
    if eligible_only:
        t = t[t["map_uid"].isin(m.loc[m["analysis_eligible_v1"], "map_uid"])]
    d = t.merge(r, on=["map_uid", "round_num"], how="inner").merge(m[["map_uid", "match_date", "event", "map_name"]],
                                                                   on="map_uid", how="left")
    d = d[d["winner_side"].isin(["ct", "t"]) & d["side"].isin(["ct", "t"])]
    d = d.rename(columns={"roster_uid": "team", "team_current_equip_value": "equip_value",
                          "team_balance": "money_left", "team_spend": "spend"})
    d["won"] = d["side"] == d["winner_side"]
    d["money_start"] = d["money_left"] + d["spend"]
    d["match_id"] = d["match_id"].astype(str)
    d = d.dropna(subset=["equip_value"])
    d = d.sort_values(["map_uid", "team", "round_num"]).reset_index(drop=True)
    d["is_pistol"] = rules.is_pistol(d["round_num"].to_numpy())
    return d.drop(columns=["winner_side"])


def long_from_hltv_rounds(rounds: pd.DataFrame, maps: pd.DataFrame | None = None) -> pd.DataFrame:
    """Long table from ``rounds.parquet`` (contract: map_id, round_num, team1_side, winner_side, team1_equip, team2_equip).

    ``maps`` (maps.parquet) optionally adds ``match_id`` for grouped CV. Team key is 1/2 (team1/team2).
    """
    if not isinstance(rounds, pd.DataFrame):
        rounds = rounds.to_pandas()
    base = rounds[["map_id", "round_num", "team1_side", "winner_side", "team1_equip", "team2_equip"]].copy()
    other = {"ct": "t", "t": "ct"}
    rows = []
    for k in (1, 2):
        side = base["team1_side"] if k == 1 else base["team1_side"].map(other)
        rows.append(pd.DataFrame({"map_id": base["map_id"], "round_num": base["round_num"], "team": k, "side": side,
                                  "won": side == base["winner_side"], "equip_value": base[f"team{k}_equip"].astype(float),
                                  "money_start": np.nan}))
    d = pd.concat(rows, ignore_index=True).dropna(subset=["equip_value"])
    if maps is not None:
        mm = (maps if isinstance(maps, pd.DataFrame) else maps.to_pandas())[["map_id", "match_id"]]
        d = d.merge(mm, on="map_id", how="left")
    return d.sort_values(["map_id", "team", "round_num"]).reset_index(drop=True)


def long_from_demo_rounds(demo: pd.DataFrame) -> pd.DataFrame:
    """Long table from ``demo_rounds.parquet`` (match_id, map_name, round_num, team_name, side, money_start, spend, equip_value, won)."""
    if not isinstance(demo, pd.DataFrame):
        demo = demo.to_pandas()
    d = demo.copy()
    d["map_uid"] = d["match_id"].astype(str) + "-" + d["map_name"].astype(str)
    d["team"] = d["team_name"]
    d["money_left"] = d["money_start"] - d["spend"]
    d["equip_value"] = d["equip_value"].astype(float)
    return d[["map_uid", "match_id", "round_num", "team", "side", "won", "equip_value", "money_start", "money_left", "spend"]] \
        .sort_values(["map_uid", "team", "round_num"]).reset_index(drop=True)


def to_round_pairs(d: pd.DataFrame) -> pd.DataFrame:
    """Wide per-round table (CT team vs T team): columns ct_equip, t_equip, ct_money, t_money, ct_won, match_id, map_uid, round_num."""
    mc = "map_uid" if "map_uid" in d else "map_id"
    keep = [mc, "round_num", "equip_value", "money_start", "won"] + (["match_id"] if "match_id" in d else [])
    ct = d[d["side"] == "ct"][keep].rename(columns={"equip_value": "ct_equip", "money_start": "ct_money", "won": "ct_won"})
    t = d[d["side"] == "t"][[mc, "round_num", "equip_value", "money_start"]].rename(
        columns={"equip_value": "t_equip", "money_start": "t_money"})
    return ct.merge(t, on=[mc, "round_num"], how="inner").reset_index(drop=True)
