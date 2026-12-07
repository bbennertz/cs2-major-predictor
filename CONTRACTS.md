# Data & interface contracts

Every module reads/writes through these contracts so parts can be built in parallel.
All tables are **parquet** under `data/` (gitignored). Times are UTC. IDs are HLTV IDs (int64).
Team identity = `team_id` (HLTV). Names are display-only.

## Directory layout

```
data/
  raw/            # HTML cache, downloaded demo archives (temporary), HF downloads
  interim/        # per-source parsed tables before merge
  processed/      # tables below — the only thing downstream code reads
  predictions/    # timestamped prediction snapshots (append-only, never overwritten)
config/
  bracket.yaml    # playoff bracket (quarterfinal pairs, best_of per round)
```

## config/bracket.yaml (written by `cs2pred.hltv`, read by `cs2pred.dp.bracket_dp` and the app)

```yaml
event_id: 1234
event_name: PGL Major Singapore 2026
stages:
  quarterfinals:
    best_of: 3
    matches:
      - {slot: QF1, team1: {id: 9565, name: Vitality}, team2: {id: 4494, name: MOUZ}, start_utc: 2026-12-10T05:00:00Z}
      # ... QF2..QF4 in bracket order
  semifinals:
    best_of: 3
    matches: [{slot: SF1, from: [QF1, QF2]}, {slot: SF2, from: [QF3, QF4]}]
  final: {best_of: 5, from: [SF1, SF2]}
  third_place: {best_of: 3, from: [SF1, SF2], losers: true}
results: {}   # filled during playoffs: {QF1: <winner team_id>, ...}
```

In the prediction tables, `team` is the HLTV `team_id` (int64); `p_third` = P(finishes 3rd), so it sums to 1 across teams.

## processed/ tables (produced by `cs2pred.hltv`)

### matches.parquet — one row per series
| col | type | note |
|---|---|---|
| match_id | int64 | HLTV match id |
| date | datetime[UTC] | scheduled start |
| event_id | int64 | |
| event_name | str | |
| stage | str? | free text (e.g. "Stage 3", "Quarterfinal") |
| team1_id, team2_id | int64 | team1 = left side on HLTV |
| team1_name, team2_name | str | |
| best_of | int8 | 1, 3, 5 |
| team1_maps_won, team2_maps_won | int8 | |
| winner_id | int64? | null if not played |

### vetoes.parquet — one row per veto step
| col | type | note |
|---|---|---|
| match_id | int64 | |
| step | int8 | 1-based order |
| team_id | int64? | null for the leftover/decider map |
| action | str | `ban` / `pick` / `decider` |
| map_name | str | lowercase, e.g. `mirage`, `ancient` (no `de_` prefix) |

### maps.parquet — one row per map played
| col | type | note |
|---|---|---|
| map_id | int64 | HLTV mapstatsid |
| match_id | int64 | |
| map_number | int8 | 1-based within the series |
| map_name | str | lowercase, no `de_` |
| team1_id, team2_id | int64 | same orientation as matches |
| team1_score, team2_score | int16 | final, incl. OT |
| team1_start_side | str | `ct` / `t` |
| winner_id | int64 | |
| date | datetime[UTC] | |

### rounds.parquet — one row per round (from HLTV economy + round history)
| col | type | note |
|---|---|---|
| map_id | int64 | |
| round_num | int16 | 1-based |
| team1_side | str | `ct` / `t` |
| winner_id | int64 | |
| winner_side | str | `ct` / `t` |
| end_reason | str? | `elimination`/`bomb_exploded`/`defused`/`time` if available |
| team1_equip, team2_equip | int32? | HLTV equipment value at round start |
| team1_buy_hltv, team2_buy_hltv | str? | HLTV band: `eco` (<5k) `semi_eco` (5-10k) `semi_buy` (10-20k) `full` (20k+) |

### player_map_stats.parquet — one row per player per map
| col | type |
|---|---|
| map_id | int64 |
| player_id | int64 |
| player_name | str |
| team_id | int64 |
| kills, deaths, assists | int16 |
| adr | float32 |
| kast | float32 (0–1) |
| rating | float32 (HLTV Rating 3.0) |

### demo_rounds.parquet — from demos via awpy (Singapore Major only) (produced by `cs2pred.demos`)
| col | type | note |
|---|---|---|
| match_id | int64 | |
| map_name | str | |
| round_num | int16 | |
| team_name | str | as in demo (map to team_id via matches) |
| side | str | `ct` / `t` |
| money_start | int32 | sum of team balances at freeze end (before buying) or round start |
| spend | int32 | money spent this round |
| equip_value | int32 | equipment value at freeze end |
| buy_type_awpy | str | awpy's label |
| won | bool | |

## Buy categories (produced by `cs2pred.economy`)
A categorizer is an object with `.categories: list[str]` (≤5, ordered poor→rich, index 0..K-1)
and `.assign(equip_value, money_start=None) -> int`. Plus the empirical **transition model**:
`P(next_cat | cur_cat, won_round: bool, loss_bonus_level: int)` as a numpy array
`T[cur, won, lb, next]`, rows summing to 1. Pistol rounds (1, 13) and OT round 1 are a special
fixed state outside the K categories (`PISTOL`).

## DP engine (produced by `cs2pred.dp`)
- `p_round(ctx) -> float`: P(team A wins the round) where ctx has
  `side_a ('ct'|'t'), buy_a:int|'pistol', buy_b:int|'pistol', score_a, score_b, round_num`.
- `map_win_prob(p_round, transition_a, transition_b, a_start_side) -> float` exact DP (MR12, first
  to 13; OT MR3 first to 4 of 6, repeating; money resets at round 1, 13 and each OT start).
- `map_state_table(...)` → P(A wins map | score_a, score_b, buy state) for the heatmap page.
- `series_win_prob(p_map: dict[map_name, float], veto_dist, best_of) -> float`.
- `bracket_probs(teams, qf_pairs, p_series(a,b,best_of)) -> DataFrame`
  columns: `team, p_sf, p_final, p_champion, p_third`.

## Veto model (`cs2pred.model.veto`)
Team args are HLTV team ids; `asof` str/date/datetime (only vetoes strictly before it are used).
- `veto_distribution(team_a, team_b, best_of, asof, first=None, top_n=None) -> list[(prob, [maps in played order])]`
  — feeds `series_win_prob`. `first=None` averages over who starts the veto (starter rule not recoverable from data).
- `map_set_distribution(team_a, team_b, best_of, asof, first=None, top_n=None) -> list[(prob, sorted maps)]`
  — orders merged. **Use this for display and the veto simulator**: with independent maps P(series) depends
  only on the set (Bo3: p1p2+p1p3+p2p3−2p1p2p3). Ordered sequences matter only for score distributions.
- `map_play_probabilities(team_a, team_b, best_of, asof, first=None) -> {map: P(played)}`
- `team_veto_profile(team_id, asof) -> pl.DataFrame[map, ban_rate, pick_rate, first_ban_rate, n_series, ban_share, pick_share]`
- Bo3 format default `bo3_format="pgl"` (last two bans B then A, as at the Major). Pool Sep–Dec 2026: ancient, anubis, cache, dust2, inferno, mirage, nuke.

## predictions/ (append-only)
- `bracket_<UTC yyyymmddTHHMMSS>.parquet`: `team, p_sf, p_final, p_champion, p_third, generated_at, model_version, trigger` (trigger = what caused the update, e.g. `pre-QF`, `after map 2 VIT-MOUZ`).
- `series_<ts>.parquet`: `match_id?, team_a, team_b, best_of, p_a, maps_json, generated_at, model_version`.
- `pairwise_<ts>.parquet` — **every ordered pair** of the 8 playoff teams × best_of ∈ {3, 5}, so the app can
  re-run `bracket_dp` live for what-if scenarios:
  `team_a, team_b (int64 team_id), best_of (int8), p_a (float, P(a wins series)), p_2_0, p_2_1, p_1_2, p_0_2`
  (Bo3 score distribution; for Bo5 use `score_json`), `maps_json` (list of `{map, p_played, p_a_map}`),
  `generated_at, model_version`. Invariant: p_a(a,b) + p_a(b,a) = 1.

### Producing snapshots: CLI (`cs2pred.predict`, `cs2pred.live`)
```
PYTHONPATH=src python -m cs2pred.predict --trigger "<text>" [--asof <iso>] [--dry-run]
PYTHONPATH=src python -m cs2pred.live [--once] [--max-pages 6] [--cached-only] [--dry-run]
```
- `predict` writes `pairwise_/bracket_/series_<UTC yyyymmddTHHMMSS>.parquet` with one shared timestamp, atomically
  (tmp file then rename) and never over an existing file. `--dry-run` prints the summary only (~15 s).
  `model_version = rm-<sha7 round_model.npz+json>_vp-<sha7 veto_params.json>_<yyyymmdd>`.
- `pairwise` also has `score_json` (`{"2-1": p, ...}`, Bo3 and Bo5); `p_2_0..p_0_2` are NaN for Bo5. Each unordered pair
  is computed once and mirrored, so p_a(a,b)+p_a(b,a)=1 holds exactly.
- `series_<ts>` extra columns: `slot` (QF1, SF1, FINAL, THIRD), `maps_won_a/b`, `veto_source` (`real` = veto read from the
  match page, `model` = veto model). Only undecided matches whose teams are known are listed; `maps_json` for a real veto has
  `p_played=1` for the vetoed maps. In-progress series are conditioned on maps won so far; the score of the map in play is ignored.
- `bracket_<ts>` uses `results` from `config/bracket.yaml` (decided slots fixed) and, for series with a real veto / maps won, that
  series' `p_a` replaces the pairwise value for that match.
- `live` reads each undecided playoff match page (`/matches/<match_id>/x`, `refresh=True`, <= 6 per pass), writes the winner of a
  finished series into the `results` key of `config/bracket.yaml` (text edit, other keys/comments untouched; `{slot: winner_team_id}`),
  and runs `predict` when a veto is published, a map ends or a series ends (trigger e.g. `veto QF1 publicado`,
  `após mapa 2 QF1 (G2 1-1 Ninjas in Pyjamas)`, `QF1 final: G2 2-1`). Idempotency state: `data/interim/live_state.json`.
  Without `--once` it loops every 10 min until every slot has a result. The round model is not updated during the playoffs.

## Round-win model (produced by `cs2pred.model`)

### maps.parquet — extra columns (half scores, from match pages; `collect --reparse` rebuilds them from the HTML cache)
`team1_ct_rounds, team1_t_rounds, team2_ct_rounds, team2_t_rounds` (int16, regulation rounds won by each team on each side),
`team1_ot_rounds, team2_ot_rounds` (int16, overtime rounds won). Invariant: ct+t+ot = team score for each team.

### features_team_map.parquet — one row per (map, team), features strictly from calendar days < match day (UTC)
`match_id, map_id, map_number, date, team_id, opp_id, map_name, is_team1`, then
`elo_overall` (team Elo, updated per map; warm-up series Jun-Sep applied first), `elo_map` (map-specific Elo, initialised from
the overall Elo at first play), `elo_map_n` (#prior plays of that map), `rating_form`, `kast_form` (mean over the 5 players of the
team's previous map of their last 15 maps' Rating 3.0 / KAST, shrunk n/(n+5) to the population mean), `n_player_maps`,
`ct_rate, t_rate` (team-map round-win rate on CT / T, half-life 60 d, shrunk to the team's overall side rate then the global rate),
`ct_n, t_n` (effective rounds), `gbar_ct` (global CT win rate), autoregressive: `resid_share` (recency-weighted mean of actual
- Elo-expected round share over last 5 maps), `resid_map` (actual - Elo-expected P(map)), `lag_winrate`, `lag_rd` (last 10 maps),
`n_lag`, and `recency_w` (0.5**(age/45 d) relative to the last map date).
Point-in-time access: `cs2pred.model.features.History.features(team_id, map_name, asof)`.

### data/interim/model/ (artefacts; `cs2pred.model.round_model.load_model()` loads them)
`round_model.npz` (econ CT logit table (4x4), pistol logit, transition tensor T, g grids, beta), `round_model.json` (column names, beta,
metadata, backtest betas), `round_model_history.pkl` (point-in-time Elo/form/side-rate state as of 2026-12-07),
`backtest_maps.parquet`, `backtest_series.parquet`, `elo_tuning.csv`. Report: `data/reports/model/backtest.md` (+ `calibration.png`).

### RoundModel interface
`p_round_fn(team_a, team_b, map_name, asof) -> (RoundCtx -> float)`, `p_round_batch_fn(...)` (list of ctx -> array),
`p_map(team_a, team_b, map_name, asof, a_start_side=None)` (None = average of both start sides; p(a,b)+p(b,a)=1),
`deltas(...)` -> {'ct': delta, 't': delta} logit shifts added to the economy logit. Buy args: int category 0..3, 'pistol', 'ot' (= full vs full).
